use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use duckdb::Connection;

use super::{placeholders, DuckDbHnswBackend};
use crate::cancellation::StopToken;
use crate::error::DbError;
use crate::types::{BatchResult, ChunkRecord, DbWriterBatch, FileRecord};

struct BatchInner {
    file_ids: Vec<i64>,
    chunks_written: u64,
    embedding_pairs: Vec<(i64, usize, usize)>,
}

impl DuckDbHnswBackend {
    /// Batch size for IN-list bind parameters, shared by reads and writes
    /// (delete_paths, pre_delete_for_upsert, read_file_chunks). 500 per batch
    /// balances SQL round-trip overhead vs memory usage for IN-list binding.
    pub(crate) const IN_LIST_BATCH: usize = 500;

    fn collect_dims_and_count(batch: &DbWriterBatch) -> (HashSet<u32>, usize) {
        let mut dims = HashSet::new();
        let mut count = 0usize;
        for file in &batch.files {
            for chunk in &file.chunks {
                if let Some(e) = &chunk.embedding {
                    if !e.is_empty() {
                        dims.insert(e.len() as u32);
                        count += 1;
                    }
                }
            }
        }
        (dims, count)
    }

    /// Chunk-diff language decision, shared by the fast and slow upsert
    /// paths: write `language` only when the stored value is NULL (a
    /// previously skipped/errored row) and no chunk rows reference the file
    /// yet — with children present, updating the indexed `language` column
    /// trips bundled DuckDB's spurious FK error (see `upsert_file`). A
    /// non-NULL stored language is always kept. DB errors propagate: a
    /// failed probe must fail the write, not silently pick a rule.
    fn chunk_diff_include_language(
        conn: &Connection,
        file_id: i64,
        stored_language: &Option<String>,
    ) -> Result<bool, DbError> {
        if stored_language.is_some() {
            return Ok(false);
        }
        let has_chunks: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE file_id = ?)",
            [file_id],
            |r| r.get(0),
        )?;
        Ok(!has_chunks)
    }

    fn upsert_file(conn: &Connection, file: &FileRecord) -> Result<i64, DbError> {
        let path = Path::new(&file.path);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(file.path.as_str())
            .to_string();
        let ext: Option<String> = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_string());

        // Chunk-diff files keep their unchanged chunk rows while
        // the file row is updated. This bundled DuckDB rejects an UPDATE of a
        // parent row that touches an INDEXED column (files.language has
        // idx_files_language) while child chunks reference that row — a
        // spurious FK error even though no FK is violated. It also matches
        // Python's `_executor_update_file`, which never rewrites a non-NULL
        // `language` on an existing row (language is derived from the path's
        // extension; only a brand-new row sets it). So for chunk-diff
        // upserts the UPDATE leaves a stored `language` alone — with one
        // exception below: a stored NULL (a previously skipped/errored row,
        // which has no chunks) gets the parsed language written, instead of
        // keeping NULL forever. Bulk batches pre-delete every chunk first,
        // so they keep the full UPDATE unchanged.
        let keep_existing_chunks = file.replaced_chunk_ids.is_some();

        // The UPDATE below has multiple call shapes (id+path fast path and
        // id-only slow path, each with/without `language`); build the SQL
        // and the leading params once, varying only the language inclusion,
        // the WHERE clause, and trailing ids.
        let update_sql = |include_language: bool, where_clause: &str| {
            let language_clause = if include_language {
                "language = ?, "
            } else {
                ""
            };
            format!(
                "UPDATE files SET size = ?, modified_time = CASE WHEN ? IS NOT NULL THEN to_timestamp(?) ELSE NULL END, content_hash = ?, {language_clause}skip_reason = ?, updated_at = now() WHERE {where_clause}"
            )
        };
        let opt_text = |value: &Option<String>| {
            value.as_ref().map_or(duckdb::types::Value::Null, |s| {
                duckdb::types::Value::Text(s.clone())
            })
        };
        let update_params = |include_language: bool, tail: Vec<duckdb::types::Value>| {
            let mut params = vec![
                file.size_bytes
                    .map_or(duckdb::types::Value::Null, duckdb::types::Value::BigInt),
                file.mtime
                    .map_or(duckdb::types::Value::Null, duckdb::types::Value::Double),
                file.mtime
                    .map_or(duckdb::types::Value::Null, duckdb::types::Value::Double),
                opt_text(&file.content_hash),
            ];
            if include_language {
                params.push(opt_text(&file.language));
            }
            params.push(opt_text(&file.skip_reason));
            params.extend(tail);
            params
        };

        // Fast path: the diff phase already knows this file's DB id (incremental re-index).
        // Skip the SELECT and go straight to UPDATE — but require the id to still match
        // this exact path and to have actually matched a row before trusting it. A stale
        // id (e.g. the diff snapshot outliving a concurrent delete/rename) must not be
        // reported as success: insert_chunks_for_file would either violate the
        // files->chunks FK on a nonexistent id, or — worse — silently attach this file's
        // chunks to an unrelated file's row. On a mismatch, fall through to the
        // path-keyed slow path below instead of trusting the stale id.
        if let Some(id) = file.existing_file_id {
            // Chunk-diff only: write `language` when the stored value is NULL
            // (previously skipped/errored row) and no chunk rows reference
            // this file yet — with children present the indexed-column
            // UPDATE above would trip DuckDB's spurious FK error, so those
            // rare NULL+chunks rows keep NULL rather than fail the write.
            let include_language = if keep_existing_chunks {
                // No matching row: the UPDATE below affects 0 rows and the
                // slow path handles the file, so the flag is irrelevant;
                // any other query error fails the write instead.
                match conn.query_row(
                    "SELECT language FROM files WHERE id = ? AND path = ?",
                    duckdb::params![id, file.path],
                    |r| r.get::<_, Option<String>>(0),
                ) {
                    Ok(stored_language) => {
                        Self::chunk_diff_include_language(conn, id, &stored_language)?
                    }
                    Err(duckdb::Error::QueryReturnedNoRows) => false,
                    Err(e) => return Err(DbError::DuckDb(e)),
                }
            } else {
                true
            };
            let rows_updated = conn.execute(
                &update_sql(include_language, "id = ? AND path = ?"),
                duckdb::params_from_iter(update_params(
                    include_language,
                    vec![
                        duckdb::types::Value::BigInt(id),
                        duckdb::types::Value::Text(file.path.clone()),
                    ],
                )),
            )?;
            if rows_updated == 1 {
                return Ok(id);
            }
        }

        // Slow path (new files or non-incremental runs): DuckDB rejects ON CONFLICT DO UPDATE
        // inside an explicit transaction when a FK child table (chunks) has rows referencing
        // the conflicting parent row, even if those children were deleted earlier in the same
        // transaction. Work around by doing an explicit SELECT then UPDATE-or-INSERT.
        let existing_row: Option<(i64, Option<String>)> = match conn.query_row(
            "SELECT id, language FROM files WHERE path = ?",
            [&file.path],
            |r| Ok((r.get(0)?, r.get(1)?)),
        ) {
            Ok(row) => Some(row),
            Err(duckdb::Error::QueryReturnedNoRows) => None,
            Err(e) => return Err(DbError::DuckDb(e)),
        };

        if let Some((id, stored_language)) = existing_row {
            // Same NULL-language rule as the fast path above.
            let include_language = if keep_existing_chunks {
                Self::chunk_diff_include_language(conn, id, &stored_language)?
            } else {
                true
            };
            conn.execute(
                &update_sql(include_language, "id = ?"),
                duckdb::params_from_iter(update_params(
                    include_language,
                    vec![duckdb::types::Value::BigInt(id)],
                )),
            )?;
            Ok(id)
        } else {
            let id: i64 = conn.query_row(
                "INSERT INTO files (path, name, extension, size, modified_time, content_hash, language, skip_reason)
                 VALUES (?, ?, ?, ?, CASE WHEN ? IS NOT NULL THEN to_timestamp(?) ELSE NULL END, ?, ?, ?)
                 RETURNING id",
                duckdb::params![
                    file.path,
                    name,
                    ext,
                    file.size_bytes,
                    file.mtime,
                    file.mtime,
                    file.content_hash,
                    file.language,
                    file.skip_reason,
                ],
                |row| row.get(0),
            )?;
            Ok(id)
        }
    }

    fn insert_chunks_for_file(
        conn: &Connection,
        file_id: i64,
        chunks: &[ChunkRecord],
        insert_batch_size: usize,
    ) -> Result<Vec<i64>, DbError> {
        if chunks.is_empty() {
            return Ok(vec![]);
        }

        // Insert directly into chunks with RETURNING id, batched to cut round-trips.
        // Avoids CREATE/DROP TEMPORARY TABLE DDL so this function is safe to call
        // inside an open transaction (DDL would cause implicit commits in some
        // DuckDB versions).
        let mut ids: Vec<i64> = Vec::with_capacity(chunks.len());

        for chunk_slice in chunks.chunks(insert_batch_size.max(1)) {
            let row_ph = std::iter::repeat_n("(?,?,?,?,?,?,?,?,?,?)", chunk_slice.len())
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!(
                "INSERT INTO chunks \
                 (file_id, chunk_type, symbol, code, start_line, end_line, \
                  start_byte, end_byte, language, metadata) VALUES {row_ph} RETURNING id"
            );
            let mut params: Vec<duckdb::types::Value> = Vec::with_capacity(chunk_slice.len() * 10);
            for chunk in chunk_slice {
                params.push(duckdb::types::Value::BigInt(file_id));
                params.push(duckdb::types::Value::Text(chunk.chunk_type.clone()));
                params.push(
                    chunk
                        .symbol
                        .as_deref()
                        .map_or(duckdb::types::Value::Null, |s| {
                            duckdb::types::Value::Text(s.to_string())
                        }),
                );
                params.push(duckdb::types::Value::Text(chunk.code.clone()));
                params.push(
                    chunk
                        .start_line
                        .map_or(duckdb::types::Value::Null, duckdb::types::Value::BigInt),
                );
                params.push(
                    chunk
                        .end_line
                        .map_or(duckdb::types::Value::Null, duckdb::types::Value::BigInt),
                );
                params.push(
                    chunk
                        .start_byte
                        .map_or(duckdb::types::Value::Null, duckdb::types::Value::BigInt),
                );
                params.push(
                    chunk
                        .end_byte
                        .map_or(duckdb::types::Value::Null, duckdb::types::Value::BigInt),
                );
                params.push(
                    chunk
                        .language
                        .as_deref()
                        .map_or(duckdb::types::Value::Null, |s| {
                            duckdb::types::Value::Text(s.to_string())
                        }),
                );
                params.push(
                    chunk
                        .metadata
                        .as_deref()
                        .map_or(duckdb::types::Value::Null, |s| {
                            duckdb::types::Value::Text(s.to_string())
                        }),
                );
            }
            let mut stmt = conn.prepare(&sql)?;
            let batch_ids: Vec<i64> = stmt
                .query_map(duckdb::params_from_iter(params), |row| row.get(0))?
                .collect::<Result<Vec<i64>, _>>()
                .map_err(DbError::DuckDb)?;
            ids.extend(batch_ids);
        }

        Ok(ids)
    }

    fn insert_embeddings_txn(
        conn: &Connection,
        batch: &DbWriterBatch,
        embedding_pairs: &[(i64, usize, usize)], // (chunk_id, file_idx, chunk_idx)
        insert_batch_size: usize,
    ) -> Result<u64, DbError> {
        if embedding_pairs.is_empty() {
            return Ok(0);
        }

        // Group by dims
        let mut by_dims: HashMap<u32, Vec<(i64, &ChunkRecord)>> = HashMap::new();
        for &(chunk_id, file_idx, chunk_idx) in embedding_pairs {
            let chunk = &batch.files[file_idx].chunks[chunk_idx];
            if let Some(emb) = &chunk.embedding {
                if !emb.is_empty() {
                    by_dims
                        .entry(emb.len() as u32)
                        .or_default()
                        .push((chunk_id, chunk));
                }
            }
        }

        // Insert directly into embeddings_N, batched to cut round-trips.
        // Avoids CREATE/DROP TEMPORARY TABLE DDL so this function is safe to call
        // inside an open transaction (DDL would cause implicit commits in some
        // DuckDB versions).
        let insert_batch_size = insert_batch_size.max(1);
        let mut total = 0u64;
        for (dims, items) in &by_dims {
            let table = Self::embedding_table_name(*dims);

            for chunk_slice in items.chunks(insert_batch_size) {
                let row_ph = std::iter::repeat_n("(?,?,?,?::FLOAT[{dims}],?)", chunk_slice.len())
                    .collect::<Vec<_>>()
                    .join(",")
                    .replace("{dims}", &dims.to_string());
                let sql = format!(
                    "INSERT INTO \"{table}\" (chunk_id, provider, model, embedding, dims) \
                     VALUES {row_ph} \
                     ON CONFLICT (chunk_id, provider, model) DO UPDATE \
                     SET embedding = EXCLUDED.embedding, dims = EXCLUDED.dims"
                );
                let mut params: Vec<duckdb::types::Value> =
                    Vec::with_capacity(chunk_slice.len() * 5);
                for (chunk_id, chunk) in chunk_slice.iter() {
                    let emb = chunk.embedding.as_ref().expect(
                        "embedding is Some: only chunks with Some(emb) are in embedding_pairs",
                    );
                    let emb_json = serde_json::to_string(emb).map_err(DbError::Json)?;
                    params.push(duckdb::types::Value::BigInt(*chunk_id));
                    params.push(duckdb::types::Value::Text(
                        chunk.provider.as_deref().unwrap_or("unknown").to_string(),
                    ));
                    params.push(duckdb::types::Value::Text(
                        chunk.model.as_deref().unwrap_or("unknown").to_string(),
                    ));
                    params.push(duckdb::types::Value::Text(emb_json));
                    params.push(duckdb::types::Value::BigInt(*dims as i64));
                }
                let rows = conn.execute(&sql, duckdb::params_from_iter(params))?;
                total += rows as u64;
            }
        }
        Ok(total)
    }

    /// Delete the chunks selected by `chunk_where` (a WHERE fragment against
    /// the `chunks` table, e.g. `file_id IN (?)`) together with their
    /// embedding rows in every known dimension table. Embeddings go first:
    /// embeddings_N has no FK to chunks, so deleting chunks first would
    /// leave ghost embedding rows. `params` binds both statements (the same
    /// placeholders appear in each).
    fn delete_chunks_and_embeddings(
        conn: &Connection,
        emb_tables: &[(String, u32)],
        chunk_where: &str,
        params: Vec<duckdb::types::Value>,
    ) -> Result<(), DbError> {
        for (table_name, _dims) in emb_tables {
            conn.execute(
                &format!(
                    "DELETE FROM \"{table_name}\" WHERE chunk_id IN (SELECT id FROM chunks WHERE {chunk_where})"
                ),
                duckdb::params_from_iter(params.clone()),
            )?;
        }
        conn.execute(
            &format!("DELETE FROM chunks WHERE {chunk_where}"),
            duckdb::params_from_iter(params),
        )?;
        Ok(())
    }

    // delete_paths (explicit path removals from the caller) run outside the transaction
    // to avoid the DuckDB limitation where ON CONFLICT DO UPDATE on a FK parent row
    // is rejected inside an explicit transaction even after child rows are deleted.
    // The pre-deletes inside write_batch_inner work because upsert_file uses an explicit
    // SELECT + UPDATE/INSERT rather than ON CONFLICT DO UPDATE syntax.
    fn delete_paths(
        conn: &Connection,
        paths: &[String],
        known_dims: &HashSet<u32>,
    ) -> Result<u64, DbError> {
        Self::delete_paths_cancellable(conn, paths, known_dims, &StopToken::default())
    }

    /// Like [`Self::delete_paths`], returning how many `files` rows were
    /// actually removed and honouring `stop` between delete batches so a
    /// shutdown can abort a large delete instead of blocking the join.
    ///
    /// A cancellation observed in Phase 1 rolls the transaction back; one seen
    /// in Phase 2 may leave the file-row deletes already executed applied.
    fn delete_paths_cancellable(
        conn: &Connection,
        paths: &[String],
        known_dims: &HashSet<u32>,
        stop: &StopToken,
    ) -> Result<u64, DbError> {
        if paths.is_empty() {
            return Ok(0);
        }
        stop.check()?;
        let emb_tables: Vec<(String, u32)> = known_dims
            .iter()
            .map(|&dims| (Self::embedding_table_name(dims), dims))
            .collect();

        // Phase 1: atomically delete embeddings + chunks together.
        // embeddings_N tables have no FK to chunks — delete embeddings first
        // to avoid ghost rows accumulating on re-index (CF-1).
        // Wrapping in a transaction ensures emb and chunk deletes are atomic
        // with each other (no ghost emb rows if the process crashes mid-batch).
        conn.execute_batch("BEGIN")?;
        let result = (|| -> Result<(), DbError> {
            for batch in paths.chunks(Self::IN_LIST_BATCH) {
                stop.check()?;
                let ph = placeholders(batch.len());
                let params: Vec<duckdb::types::Value> = batch
                    .iter()
                    .map(|p| duckdb::types::Value::Text(p.clone()))
                    .collect();
                Self::delete_chunks_and_embeddings(
                    conn,
                    &emb_tables,
                    &format!("file_id IN (SELECT id FROM files WHERE path IN ({ph}))"),
                    params,
                )?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => conn.execute_batch("COMMIT").map_err(DbError::DuckDb)?,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }

        // Phase 2: delete parent rows (files) in auto-commit mode.
        // Must be separate from Phase 1: DuckDB's FK check engine reads the committed
        // DB state, not the current transaction's in-progress deletes.  If Phase 1's
        // chunk deletes were in the same transaction as the files delete, the engine
        // would still see the (not-yet-committed) chunks referencing the file and
        // reject the DELETE with a FK constraint error.
        let mut removed = 0u64;
        for batch in paths.chunks(Self::IN_LIST_BATCH) {
            stop.check()?;
            let ph = placeholders(batch.len());
            let params: Vec<duckdb::types::Value> = batch
                .iter()
                .map(|p| duckdb::types::Value::Text(p.clone()))
                .collect();
            removed += conn.execute(
                &format!("DELETE FROM files WHERE path IN ({ph})"),
                duckdb::params_from_iter(params),
            )? as u64;
        }
        Ok(removed)
    }

    // Pre-deletes chunks (and orphaned embeddings) for files about to be upserted.
    // Must run OUTSIDE the write transaction: DuckDB's FK check engine sees the committed
    // state of the DB, not the current transaction's state. Any UPDATE on files inside a
    // transaction where child chunks were deleted earlier in the same transaction is rejected
    // with a FK constraint error — even though no FK is actually violated at commit time.
    // The same limitation affects delete_paths; both are handled identically (pre-txn commit).
    //
    // Atomicity gap — two cases:
    //
    // (a) Upsert files: chunks/embeddings are deleted here and the file row is marked
    //     dirty (`modified_time` and `content_hash` set to NULL) in the same COMMIT.
    //     If the process crashes before the write transaction below, the next
    //     incremental run sees NULL mtime and reprocesses the file (differ.rs treats
    //     NULL modified_time as "changed" and does not hash-confirm skip). Leaving
    //     mtime/hash intact would look "unchanged" after a force-reindex crash and
    //     skip rewrite, leaving the file with zero chunks.
    //     The dirty UPDATE runs *before* the chunk DELETEs in this transaction so we
    //     do not trip DuckDB's FK check (UPDATE on files after deleting child chunks
    //     in the same txn is rejected). Successful upsert_file overwrites the NULLs.
    //
    // (b) delete_paths (handled in Step 0a): files ARE removed from the DB.  If the process
    //     crashes after delete_paths commits but before the write transaction below commits,
    //     those files are absent from the DB and will not be re-populated unless the caller
    //     explicitly re-requests them.  This is an inherent limitation of the two-phase
    //     commit approach — the caller must be prepared to re-submit deletes after a crash.
    fn pre_delete_for_upsert(
        conn: &Connection,
        batch: &DbWriterBatch,
        known_dims: &HashSet<u32>,
    ) -> Result<(), DbError> {
        // Files split into two write modes:
        //  - legacy (`replaced_chunk_ids == None`, bulk path): every existing
        //    chunk row of the file is deleted and `chunks` re-inserted.
        //  - chunk diff (`replaced_chunk_ids == Some(ids)`, realtime): only
        //    the listed chunk ids are deleted (with their embedding rows);
        //    unchanged chunks stay in place and keep their embeddings.
        let legacy: Vec<&FileRecord> = batch
            .files
            .iter()
            .filter(|f| f.replaced_chunk_ids.is_none())
            .collect();
        let chunk_diff: Vec<&FileRecord> = batch
            .files
            .iter()
            .filter(|f| f.replaced_chunk_ids.is_some())
            .collect();

        // Verify each candidate id still points at the same path before trusting it — a
        // stale id (e.g. the diff snapshot outliving a concurrent delete/rename) must fall
        // back to the path-keyed path below instead of dirtying/deleting an unrelated
        // file's row. Mirrors upsert_file's `id = ? AND path = ?` fast-path guard.
        let candidate_ids: Vec<i64> = legacy.iter().filter_map(|f| f.existing_file_id).collect();
        let mut id_to_path: HashMap<i64, String> = HashMap::new();
        for batch in candidate_ids.chunks(Self::IN_LIST_BATCH) {
            let ph = placeholders(batch.len());
            let params: Vec<duckdb::types::Value> = batch
                .iter()
                .map(|&id| duckdb::types::Value::BigInt(id))
                .collect();
            let mut stmt =
                conn.prepare(&format!("SELECT id, path FROM files WHERE id IN ({ph})"))?;
            let rows = stmt
                .query_map(duckdb::params_from_iter(params), |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()
                .map_err(DbError::DuckDb)?;
            id_to_path.extend(rows);
        }

        let by_id: Vec<i64> = legacy
            .iter()
            .filter_map(|f| {
                f.existing_file_id
                    .filter(|id| id_to_path.get(id) == Some(&f.path))
            })
            .collect();
        let by_path: Vec<String> = legacy
            .iter()
            .filter(|f| match f.existing_file_id {
                None => true,
                Some(id) => id_to_path.get(&id) != Some(&f.path),
            })
            .map(|f| f.path.clone())
            .collect();

        // Chunk-diff files: resolve their current row by path so the dirty
        // marker and the targeted chunk deletes always hit the row
        // `upsert_file` will update. A file with no row yet (new file) has no
        // chunks to delete; its `replaced_chunk_ids` is empty in practice and
        // anything stale resolves to nothing.
        let mut diff_row_ids: HashMap<String, i64> = HashMap::new();
        if !chunk_diff.is_empty() {
            let paths: Vec<String> = chunk_diff.iter().map(|f| f.path.clone()).collect();
            for batch in paths.chunks(Self::IN_LIST_BATCH) {
                let ph = placeholders(batch.len());
                let params: Vec<duckdb::types::Value> = batch
                    .iter()
                    .map(|p| duckdb::types::Value::Text(p.clone()))
                    .collect();
                let mut stmt =
                    conn.prepare(&format!("SELECT id, path FROM files WHERE path IN ({ph})"))?;
                let rows = stmt
                    .query_map(duckdb::params_from_iter(params), |r| {
                        Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
                    })?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(DbError::DuckDb)?;
                for (id, path) in rows {
                    diff_row_ids.insert(path, id);
                }
            }
        }
        let diff_dirty_ids: Vec<i64> = chunk_diff
            .iter()
            .filter_map(|f| diff_row_ids.get(&f.path).copied())
            .collect();
        // `diff_dirty_ids` is non-empty whenever any chunk-diff file has a
        // row, so it alone covers the chunk-diff dirty-marker work.
        let has_work = !by_id.is_empty() || !by_path.is_empty() || !diff_dirty_ids.is_empty();

        if !has_work {
            return Ok(());
        }

        let emb_tables: Vec<(String, u32)> = known_dims
            .iter()
            .map(|&dims| (Self::embedding_table_name(dims), dims))
            .collect();
        conn.execute_batch("BEGIN")?;
        let result = (|| -> Result<(), DbError> {
            if !by_id.is_empty() {
                let ph = placeholders(by_id.len());
                let params: Vec<duckdb::types::Value> = by_id
                    .iter()
                    .map(|&id| duckdb::types::Value::BigInt(id))
                    .collect();
                // Dirty marker first — see comment (a) above.
                conn.execute(
                    &format!(
                        "UPDATE files SET modified_time = NULL, content_hash = NULL \
                         WHERE id IN ({ph})"
                    ),
                    duckdb::params_from_iter(params.clone()),
                )?;
                Self::delete_chunks_and_embeddings(
                    conn,
                    &emb_tables,
                    &format!("file_id IN ({ph})"),
                    params,
                )?;
            }
            if !by_path.is_empty() {
                let ph = placeholders(by_path.len());
                let params: Vec<duckdb::types::Value> = by_path
                    .iter()
                    .map(|p| duckdb::types::Value::Text(p.clone()))
                    .collect();
                conn.execute(
                    &format!(
                        "UPDATE files SET modified_time = NULL, content_hash = NULL \
                         WHERE path IN ({ph})"
                    ),
                    duckdb::params_from_iter(params.clone()),
                )?;
                Self::delete_chunks_and_embeddings(
                    conn,
                    &emb_tables,
                    &format!("file_id IN (SELECT id FROM files WHERE path IN ({ph}))"),
                    params,
                )?;
            }
            // Chunk-diff files: dirty marker first (same crash-consistency
            // contract as comment (a): a crash before the write transaction
            // leaves mtime/hash NULL so the next incremental run reprocesses
            // the file and re-inserts whatever chunks are missing), then
            // delete only the listed chunk ids for that file row.
            for batch in diff_dirty_ids.chunks(Self::IN_LIST_BATCH) {
                let ph = placeholders(batch.len());
                let params: Vec<duckdb::types::Value> = batch
                    .iter()
                    .map(|&id| duckdb::types::Value::BigInt(id))
                    .collect();
                conn.execute(
                    &format!(
                        "UPDATE files SET modified_time = NULL, content_hash = NULL \
                         WHERE id IN ({ph})"
                    ),
                    duckdb::params_from_iter(params),
                )?;
            }
            // `chunk_diff` was filtered to `Some(replaced_chunk_ids)` above;
            // filter_map carries the ids alongside so no dead branch remains.
            for (file, ids) in chunk_diff
                .iter()
                .filter_map(|f| f.replaced_chunk_ids.as_ref().map(|ids| (f, ids)))
            {
                let Some(&file_id) = diff_row_ids.get(&file.path) else {
                    // No existing row (new file): normally `ids` is empty
                    // and there is nothing to delete. Non-empty ids here
                    // mean the plan referenced chunks of a row that is gone
                    // (stale baseline) — warn instead of dropping silently.
                    if !ids.is_empty() {
                        log::warn!(
                            "chunk-diff file '{}' has no existing row; dropping {} replaced chunk id(s)",
                            file.path,
                            ids.len()
                        );
                    }
                    continue;
                };
                if ids.is_empty() {
                    continue;
                }
                for batch_ids in ids.chunks(Self::IN_LIST_BATCH) {
                    let ph = placeholders(batch_ids.len());
                    let mut params: Vec<duckdb::types::Value> =
                        Vec::with_capacity(batch_ids.len() + 1);
                    params.push(duckdb::types::Value::BigInt(file_id));
                    params.extend(batch_ids.iter().map(|&id| duckdb::types::Value::BigInt(id)));
                    Self::delete_chunks_and_embeddings(
                        conn,
                        &emb_tables,
                        &format!("file_id = ? AND id IN ({ph})"),
                        params,
                    )?;
                }
            }
            Ok(())
        })();
        match result {
            Ok(()) => conn.execute_batch("COMMIT").map_err(DbError::DuckDb),
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    // Runs inside an already-open BEGIN/COMMIT envelope managed by the caller.
    // Handles file upserts and chunk inserts; returns intermediate state needed
    // for the embedding insert step that follows in the same transaction.
    // Pre-deletes for upserted files are handled by pre_delete_for_upsert (called
    // before BEGIN to avoid DuckDB's intra-transaction FK check limitation).
    fn write_batch_inner(
        conn: &Connection,
        batch: &DbWriterBatch,
        insert_batch_size: usize,
    ) -> Result<BatchInner, DbError> {
        // Upsert files → collect file_ids
        let mut file_ids = Vec::with_capacity(batch.files.len());
        for file in &batch.files {
            let fid = Self::upsert_file(conn, file)?;
            file_ids.push(fid);
        }

        // Insert chunks per file; collect (chunk_id, file_idx, chunk_idx) for embeddings
        let mut total_chunks = 0u64;
        let mut embedding_pairs: Vec<(i64, usize, usize)> = Vec::new();

        for (file_idx, (file, &file_id)) in batch.files.iter().zip(file_ids.iter()).enumerate() {
            let chunk_ids =
                Self::insert_chunks_for_file(conn, file_id, &file.chunks, insert_batch_size)?;
            total_chunks += chunk_ids.len() as u64;

            for (chunk_idx, chunk_id) in chunk_ids.into_iter().enumerate() {
                if file.chunks[chunk_idx]
                    .embedding
                    .as_ref()
                    .map(|e| !e.is_empty())
                    .unwrap_or(false)
                {
                    embedding_pairs.push((chunk_id, file_idx, chunk_idx));
                }
            }
        }

        Ok(BatchInner {
            file_ids,
            chunks_written: total_chunks,
            embedding_pairs,
        })
    }
}

/// Normalize a directory prefix to the database's POSIX-relative key form.
///
/// Strips a leading `./` and any trailing `/`, so a prefix like `"a/"` matches
/// the same rows as `"a"` instead of building a `"a//%"` pattern that matches
/// nothing. Returns `None` for prefixes that cannot name a directory below the
/// project root (empty, `"."`, absolute, or containing `..`) so the caller can
/// reject them instead of silently deleting nothing.
fn normalize_directory_prefix(raw: &str) -> Option<String> {
    let mut normalized = raw;
    while let Some(rest) = normalized.strip_prefix("./") {
        normalized = rest;
    }
    let normalized = normalized.trim_end_matches('/');
    if normalized.is_empty()
        || normalized == "."
        || normalized.starts_with('/')
        || normalized.split('/').any(|segment| segment == "..")
    {
        return None;
    }
    Some(normalized.to_string())
}

/// Delete the given exact database paths plus every file row at or under each
/// normalized POSIX-relative directory prefix. Returns the number of `files`
/// rows actually removed and honours `stop` between delete batches.
///
/// Exact paths and prefix matches are resolved into one deduplicated target
/// list and deleted in a single call, so the backend chunks and transacts once
/// rather than per-caller-batch. A prefix that cannot name a directory below
/// the project root (including the project root itself) is an error: skipping
/// it with only a log line would let the caller report the batch as done while
/// nothing was deleted.
pub(super) fn delete_paths_and_prefixes(
    backend: &mut DuckDbHnswBackend,
    paths: &[String],
    prefixes: &[String],
    stop: &StopToken,
) -> Result<u64, DbError> {
    stop.check()?;
    let mut targets: std::collections::BTreeSet<String> = paths.iter().cloned().collect();
    if !prefixes.is_empty() {
        let conn = backend.conn_or_err()?;
        for raw in prefixes {
            let Some(prefix) = normalize_directory_prefix(raw) else {
                return Err(DbError::Other(format!(
                    "delete_paths: directory prefix {raw:?} cannot be normalized to a key below \
                     the project root"
                )));
            };
            let escaped = prefix
                .replace('\\', "\\\\")
                .replace('%', "\\%")
                .replace('_', "\\_");
            let like = format!("{escaped}/%");
            let mut stmt =
                conn.prepare(r"SELECT path FROM files WHERE path = ? OR path LIKE ? ESCAPE '\'")?;
            let rows =
                stmt.query_map(duckdb::params![prefix, like], |row| row.get::<_, String>(0))?;
            for row in rows {
                targets.insert(row?);
            }
        }
    }
    if targets.is_empty() {
        return Ok(0);
    }
    let matching: Vec<String> = targets.into_iter().collect();
    let known_dims = backend.known_dims.clone();
    let conn = backend.conn_or_err()?;
    DuckDbHnswBackend::delete_paths_cancellable(conn, &matching, &known_dims, stop)
}

pub(super) fn prepare_write(
    backend: &mut DuckDbHnswBackend,
    batch: &DbWriterBatch,
) -> Result<(), DbError> {
    // Step 0a: Handle delete_paths OUTSIDE transaction.
    if !batch.delete_paths.is_empty() {
        let conn = backend.conn_or_err()?;
        DuckDbHnswBackend::delete_paths(conn, &batch.delete_paths, &backend.known_dims)?;
    }

    // Step 0b: Pre-delete chunks/embeddings for files being upserted, OUTSIDE transaction.
    {
        let conn = backend.conn_or_err()?;
        DuckDbHnswBackend::pre_delete_for_upsert(conn, batch, &backend.known_dims)?;
    }

    // Step 0c: Ensure embedding tables outside txn (Invariant 13).
    let (unique_dims, total_emb) = DuckDbHnswBackend::collect_dims_and_count(batch);
    {
        let conn = backend.conn_or_err()?;
        for &dims in &unique_dims {
            DuckDbHnswBackend::ensure_embedding_table_dims(conn, dims)?;
        }
    }
    backend.known_dims.extend(unique_dims.iter().copied());

    // Lazy VSS load — only when embeddings are actually present.
    if total_emb > 0 {
        backend.ensure_vss()?;
    }

    Ok(())
}

pub(super) fn write_batch_incremental(
    backend: &mut DuckDbHnswBackend,
    batch: &DbWriterBatch,
) -> Result<BatchResult, DbError> {
    // BEGIN + write inner.
    let batch_inner = {
        let conn = backend.conn_or_err()?;
        conn.execute_batch("BEGIN")?;

        match DuckDbHnswBackend::write_batch_inner(conn, batch, backend.config.insert_batch_size) {
            Ok(inner) => inner,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
    };
    let (file_ids, chunks_written, embedding_pairs) = (
        batch_inner.file_ids,
        batch_inner.chunks_written,
        batch_inner.embedding_pairs,
    );

    // Insert embeddings (still inside txn).
    let embeddings_written = {
        let insert_batch_size = backend.config.insert_batch_size;
        let conn = backend
            .conn
            .as_ref()
            .expect("conn is Some: open() succeeded and BEGIN passed");
        match DuckDbHnswBackend::insert_embeddings_txn(
            conn,
            batch,
            &embedding_pairs,
            insert_batch_size,
        ) {
            Ok(n) => n,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
    };

    // COMMIT. DuckDB runs its automatic WAL checkpoint synchronously on
    // COMMIT once the WAL exceeds checkpoint_threshold, so this timing
    // isolates checkpoint cost from the inserts above — the key signal for
    // diagnosing whether write-stage slowdown is checkpoint-driven.
    {
        let conn = backend
            .conn
            .as_ref()
            .expect("conn is Some: open() succeeded and BEGIN passed");
        let t_commit = Instant::now();
        if let Err(e) = conn.execute_batch("COMMIT") {
            let _ = conn.execute_batch("ROLLBACK");
            return Err(DbError::DuckDb(e));
        }
        log::debug!(
            "[store]   commit+checkpoint {:.1}ms",
            t_commit.elapsed().as_secs_f64() * 1e3
        );
    }

    Ok(BatchResult {
        file_ids,
        chunks_written,
        embeddings_written,
    })
}

/// Write all `batches` inside a single BEGIN/COMMIT, reducing checkpoint
/// frequency versus one commit per batch. `prepare_write` must already
/// have been called for each batch (per the trait's documented contract),
/// so all embedding tables this loop needs already exist and `known_dims`
/// is already up to date — this function only touches `conn`, never
/// `backend.known_dims` or other `&mut` backend state.
pub(super) fn write_batches_in_one_txn(
    backend: &mut DuckDbHnswBackend,
    batches: &[DbWriterBatch],
) -> Result<Vec<BatchResult>, DbError> {
    if batches.is_empty() {
        return Ok(Vec::new());
    }

    let insert_batch_size = backend.config.insert_batch_size;
    let conn = backend.conn_or_err()?;
    conn.execute_batch("BEGIN")?;

    let mut results = Vec::with_capacity(batches.len());
    for batch in batches {
        let batch_inner = match DuckDbHnswBackend::write_batch_inner(conn, batch, insert_batch_size)
        {
            Ok(inner) => inner,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        };
        let embeddings_written = match DuckDbHnswBackend::insert_embeddings_txn(
            conn,
            batch,
            &batch_inner.embedding_pairs,
            insert_batch_size,
        ) {
            Ok(n) => n,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        };
        results.push(BatchResult {
            file_ids: batch_inner.file_ids,
            chunks_written: batch_inner.chunks_written,
            embeddings_written,
        });
    }

    if let Err(e) = conn.execute_batch("COMMIT") {
        let _ = conn.execute_batch("ROLLBACK");
        return Err(DbError::DuckDb(e));
    }

    Ok(results)
}

#[cfg(test)]
mod upsert_tests {
    use super::*;
    use crate::db::{DbBackend, DbConfig};

    #[test]
    fn test_upsert_file_with_known_id_skips_insert() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("test.db").to_string_lossy().into_owned();
        let config = DbConfig {
            db_path,
            compaction_threshold: Some(0.3),
            compaction_min_size_bytes: 52_428_800,
            insert_batch_size: 100,
        };
        let mut backend = DuckDbHnswBackend::new(config);
        backend.open().expect("open");

        let batch1 = crate::types::DbWriterBatch {
            files: vec![crate::types::FileRecord {
                existing_file_id: None,
                path: "a.py".into(),
                mtime: Some(1.0),
                size_bytes: Some(100),
                content_hash: Some("abc".into()),
                language: Some("python".into()),
                skip_reason: None,
                replaced_chunk_ids: None,
                chunks: vec![],
            }],
            delete_paths: vec![],
        };
        let result1 = backend.write_batch(&batch1).expect("first write");
        let original_id = result1.file_ids[0];

        // Second write: same path, different mtime, but now we know the file's DB id.
        let batch2 = crate::types::DbWriterBatch {
            files: vec![crate::types::FileRecord {
                existing_file_id: Some(original_id),
                path: "a.py".into(),
                mtime: Some(2.0),
                size_bytes: Some(200),
                content_hash: Some("def".into()),
                language: Some("python".into()),
                skip_reason: None,
                replaced_chunk_ids: None,
                chunks: vec![],
            }],
            delete_paths: vec![],
        };
        let result2 = backend.write_batch(&batch2).expect("second write");

        assert_eq!(
            result2.file_ids[0], original_id,
            "upsert with known id must return the same id (UPDATE path, not INSERT)"
        );

        // Verify no phantom row was inserted.
        let conn = backend.conn_or_err().expect("conn");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
            .expect("count");
        assert_eq!(
            count, 1,
            "files table must have exactly one row after two writes to the same path"
        );
    }

    #[test]
    fn test_upsert_file_with_stale_id_falls_back_to_path_lookup() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("test.db").to_string_lossy().into_owned();
        let config = DbConfig {
            db_path,
            compaction_threshold: Some(0.3),
            compaction_min_size_bytes: 52_428_800,
            insert_batch_size: 100,
        };
        let mut backend = DuckDbHnswBackend::new(config);
        backend.open().expect("open");

        // Write two distinct files so we have a real "someone else's id" to collide with.
        let batch1 = crate::types::DbWriterBatch {
            files: vec![
                crate::types::FileRecord {
                    existing_file_id: None,
                    path: "a.py".into(),
                    mtime: Some(1.0),
                    size_bytes: Some(100),
                    content_hash: Some("abc".into()),
                    language: Some("python".into()),
                    skip_reason: None,
                    replaced_chunk_ids: None,
                    chunks: vec![],
                },
                crate::types::FileRecord {
                    existing_file_id: None,
                    path: "b.py".into(),
                    mtime: Some(1.0),
                    size_bytes: Some(50),
                    content_hash: Some("xyz".into()),
                    language: Some("python".into()),
                    skip_reason: None,
                    replaced_chunk_ids: None,
                    chunks: vec![],
                },
            ],
            delete_paths: vec![],
        };
        let result1 = backend.write_batch(&batch1).expect("first write");
        let a_id = result1.file_ids[0];
        let b_id = result1.file_ids[1];

        // Simulate a stale diff snapshot: "b.py" is written carrying a's id (e.g. a
        // rename/delete race between the diff snapshot and this write). The fast path
        // must not blindly trust this and must not corrupt a's row.
        let batch2 = crate::types::DbWriterBatch {
            files: vec![crate::types::FileRecord {
                existing_file_id: Some(a_id),
                path: "b.py".into(),
                mtime: Some(2.0),
                size_bytes: Some(200),
                content_hash: Some("def".into()),
                language: Some("python".into()),
                skip_reason: None,
                replaced_chunk_ids: None,
                chunks: vec![],
            }],
            delete_paths: vec![],
        };
        let result2 = backend.write_batch(&batch2).expect("second write");

        assert_eq!(
            result2.file_ids[0], b_id,
            "a mismatched (id, path) pair must fall back to the path-keyed row for b.py, \
             not silently report success against a's row"
        );

        let conn = backend.conn_or_err().expect("conn");
        let a_hash: String = conn
            .query_row("SELECT content_hash FROM files WHERE id = ?", [a_id], |r| {
                r.get(0)
            })
            .expect("a row must still exist untouched");
        assert_eq!(
            a_hash, "abc",
            "a's row must not have been overwritten by b's stale-id update"
        );

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
            .expect("count");
        assert_eq!(count, 2, "no phantom row should be created for b.py");
    }

    #[test]
    fn pre_delete_for_upsert_nulls_mtime_and_hash() {
        // Crash window after prepare_write / before insert: chunks are gone and
        // the file row must look dirty so the next incremental differ reprocesses.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        let mut backend = DuckDbHnswBackend::new(super::super::test_support::config(
            db_path.to_string_lossy().into_owned(),
        ));
        backend.open().expect("open");

        let result = backend
            .write_batch(&super::super::test_support::single_file_batch("a.py"))
            .expect("seed write");
        let file_id = result.file_ids[0];
        assert!(
            result.chunks_written > 0,
            "seed must insert at least one chunk"
        );

        let dirty = crate::types::DbWriterBatch {
            files: vec![crate::types::FileRecord {
                existing_file_id: Some(file_id),
                path: "a.py".into(),
                mtime: Some(1.0),
                size_bytes: Some(100),
                content_hash: Some("abc123".into()),
                language: Some("python".into()),
                skip_reason: None,
                replaced_chunk_ids: None,
                chunks: vec![],
            }],
            delete_paths: vec![],
        };
        {
            let conn = backend.conn_or_err().expect("conn");
            DuckDbHnswBackend::pre_delete_for_upsert(conn, &dirty, &backend.known_dims)
                .expect("pre_delete");
        }

        let conn = backend.conn_or_err().expect("conn");
        let chunk_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .expect("chunk count");
        assert_eq!(chunk_count, 0, "pre_delete must remove chunks");

        let (mtime_is_null, hash_is_null): (bool, bool) = conn
            .query_row(
                "SELECT modified_time IS NULL, content_hash IS NULL FROM files WHERE id = ?",
                [file_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("file dirty flags");
        assert!(
            mtime_is_null,
            "modified_time must be NULL so differ reprocesses"
        );
        assert!(
            hash_is_null,
            "content_hash must be NULL so hash-confirm cannot skip"
        );
    }
}

#[cfg(test)]
mod insert_batch_size_tests {
    use super::*;
    use crate::db::DbBackend;

    #[test]
    fn chunks_persist_correctly_at_non_default_batch_size() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = DuckDbHnswBackend::new(
            super::super::test_support::config_with_insert_batch_size(db_path, 3),
        );
        backend.open().expect("open");

        // 7 chunks, no embeddings — doesn't evenly divide the batch size of 3
        // (batches of 3, 3, 1), exercising insert_chunks_for_file's chunking.
        let batch = DbWriterBatch {
            files: vec![super::super::test_support::file_with_n_chunks(
                "a.py", 7, None,
            )],
            delete_paths: vec![],
        };
        let result = backend.write_batch(&batch).expect("write");
        backend.close().expect("close");

        assert_eq!(result.chunks_written, 7);
        let conn = Connection::open(tmp.path().join("t.duckdb")).expect("reopen");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .expect("count");
        assert_eq!(
            count, 7,
            "all 7 chunks must persist despite the 3-row batch boundary"
        );
    }

    #[test]
    fn embeddings_persist_correctly_at_non_default_batch_size() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = DuckDbHnswBackend::new(
            super::super::test_support::config_with_insert_batch_size(db_path, 3),
        );
        backend.open().expect("open");

        // 7 chunks each with a 4-dim embedding, in one file — doesn't evenly
        // divide the batch size of 3, exercising insert_embeddings_txn's
        // chunking (grouped by dims).
        let batch = DbWriterBatch {
            files: vec![super::super::test_support::file_with_n_chunks(
                "a.py",
                7,
                Some(4),
            )],
            delete_paths: vec![],
        };
        let result = backend.write_batch(&batch).expect("write");
        backend.close().expect("close");

        assert_eq!(result.embeddings_written, 7);
        let conn = Connection::open(tmp.path().join("t.duckdb")).expect("reopen");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM embeddings_4", [], |r| r.get(0))
            .expect("count");
        assert_eq!(
            count, 7,
            "all 7 embeddings must persist despite the 3-row batch boundary"
        );
    }
}

#[cfg(test)]
mod write_batches_in_one_txn_tests {
    use super::*;
    use crate::db::DbBackend;

    #[test]
    fn commits_all_batches_and_preserves_order() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = DuckDbHnswBackend::new(super::super::test_support::config(db_path));
        backend.open().expect("open");

        let batch_a = super::super::test_support::embedding_batch("a", 4, 2);
        let batch_b = super::super::test_support::embedding_batch("b", 4, 3);
        backend.prepare_write(&batch_a).expect("prepare a");
        backend.prepare_write(&batch_b).expect("prepare b");

        let results = backend
            .write_batches_in_one_txn(&[batch_a, batch_b])
            .expect("write batches in one txn");
        backend.close().expect("close");

        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].file_ids.len(),
            2,
            "results[0] must correspond to batch_a (2 files), preserving input order"
        );
        assert_eq!(
            results[1].file_ids.len(),
            3,
            "results[1] must correspond to batch_b (3 files), preserving input order"
        );
        assert_eq!(results[0].chunks_written, 2);
        assert_eq!(results[1].chunks_written, 3);

        let conn = Connection::open(tmp.path().join("t.duckdb")).expect("reopen");
        let files_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
            .expect("count files");
        let chunks_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .expect("count chunks");
        let emb_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM embeddings_4", [], |r| r.get(0))
            .expect("count embeddings_4");
        assert_eq!(files_count, 5, "both batches' files must persist");
        assert_eq!(chunks_count, 5, "both batches' chunks must persist");
        assert_eq!(emb_count, 5, "both batches' embeddings must persist");
    }

    #[test]
    fn rolls_back_entire_window_on_mid_window_failure() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = DuckDbHnswBackend::new(super::super::test_support::config(db_path));
        backend.open().expect("open");

        let batch0 = super::super::test_support::single_file_batch("a.py");
        // Deliberately built with an 8-dim embedding but prepare_write is
        // never called for it below, so embeddings_8 is never created —
        // insert_embeddings_txn's INSERT into it will fail with a real
        // DuckDB catalog error, deterministically forcing a mid-window
        // failure without any test-only hooks.
        let batch1 = super::super::test_support::embedding_batch("b", 8, 1);
        let batch2 = super::super::test_support::single_file_batch("c.py");

        backend.prepare_write(&batch0).expect("prepare batch0");
        backend.prepare_write(&batch2).expect("prepare batch2");

        let result = backend.write_batches_in_one_txn(&[batch0, batch1, batch2]);
        assert!(
            result.is_err(),
            "missing embeddings_8 table must surface as an error"
        );

        let conn = backend.conn_or_err().expect("conn");
        let files_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
            .expect("count files");
        let chunks_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .expect("count chunks");
        assert_eq!(
            files_count, 0,
            "batch0's already-written file row must be rolled back with the rest of the window"
        );
        assert_eq!(
            chunks_count, 0,
            "batch0's already-written chunk must be rolled back with the rest of the window"
        );

        // Sanity check: the manual ROLLBACK must leave the connection usable,
        // not stuck inside a broken transaction.
        let post_rollback = super::super::test_support::single_file_batch("d.py");
        backend
            .write_batch(&post_rollback)
            .expect("connection must remain usable after rollback");
    }

    #[test]
    fn empty_slice_returns_empty_vec() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = DuckDbHnswBackend::new(super::super::test_support::config(db_path));
        backend.open().expect("open");

        let results = backend
            .write_batches_in_one_txn(&[])
            .expect("empty slice must not error");
        assert!(results.is_empty());

        let conn = backend.conn_or_err().expect("conn");
        let files_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
            .expect("count files");
        assert_eq!(files_count, 0, "empty slice must not touch the DB");
    }
}

#[cfg(test)]
mod delete_tests {
    use super::*;
    use crate::db::DbBackend;

    fn open_backend(db_path: String) -> DuckDbHnswBackend {
        let mut backend = DuckDbHnswBackend::new(super::super::test_support::config(db_path));
        backend.open().expect("open");
        backend
    }

    fn remaining_paths(backend: &DuckDbHnswBackend) -> Vec<String> {
        let conn = backend.conn_or_err().expect("conn");
        let mut stmt = conn
            .prepare("SELECT path FROM files ORDER BY path")
            .expect("prepare");
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .expect("query");
        rows.map(|row| row.expect("row")).collect()
    }

    #[test]
    fn normalize_directory_prefix_strips_slashes_and_rejects_root() {
        assert_eq!(normalize_directory_prefix("a/"), Some("a".to_string()));
        assert_eq!(
            normalize_directory_prefix("./a/b//"),
            Some("a/b".to_string())
        );
        assert_eq!(normalize_directory_prefix("a/b"), Some("a/b".to_string()));
        assert_eq!(normalize_directory_prefix(""), None);
        assert_eq!(normalize_directory_prefix("./"), None);
        assert_eq!(normalize_directory_prefix("/"), None);
        assert_eq!(normalize_directory_prefix("/abs/path"), None);
        assert_eq!(normalize_directory_prefix("."), None);
        assert_eq!(normalize_directory_prefix("../up"), None);
        assert_eq!(normalize_directory_prefix("a/../b"), None);
    }

    #[test]
    fn delete_paths_and_prefixes_counts_actual_rows_and_normalizes_prefixes() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp
            .path()
            .join("delete.duckdb")
            .to_string_lossy()
            .into_owned();
        let mut backend = open_backend(db_path);
        for path in ["a.py", "b.py", "sub/c.py", "sub2/d.py"] {
            backend
                .write_batch(&super::super::test_support::single_file_batch(path))
                .expect("seed row");
        }

        // "a.py" matches one row, "missing.py" none; the trailing-slash prefix
        // "sub/" must normalize to "sub" and delete only sub/c.py, never
        // sub2/d.py, and the count must be rows deleted (2), not input length.
        let removed = backend
            .delete_paths_and_prefixes(
                &["a.py".to_string(), "missing.py".to_string()],
                &["sub/".to_string()],
                &StopToken::default(),
            )
            .expect("delete");
        assert_eq!(removed, 2, "one exact row plus one row under the prefix");
        assert_eq!(
            remaining_paths(&backend),
            vec!["b.py".to_string(), "sub2/d.py".to_string()]
        );
    }

    #[test]
    fn delete_paths_and_prefixes_honours_a_cancelled_token() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp
            .path()
            .join("cancel.duckdb")
            .to_string_lossy()
            .into_owned();
        let mut backend = open_backend(db_path);
        for path in ["a.py", "b.py"] {
            backend
                .write_batch(&super::super::test_support::single_file_batch(path))
                .expect("seed row");
        }

        let stop = StopToken::default();
        stop.cancel();
        let error = backend
            .delete_paths_and_prefixes(&["a.py".to_string()], &[], &stop)
            .expect_err("a cancelled delete must not report success");
        assert!(matches!(error, DbError::Cancelled));
        assert_eq!(
            remaining_paths(&backend),
            vec!["a.py".to_string(), "b.py".to_string()],
            "a cancelled delete must not remove rows"
        );
    }

    #[test]
    fn delete_paths_and_prefixes_rejects_the_project_root_prefix() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp
            .path()
            .join("root-prefix.duckdb")
            .to_string_lossy()
            .into_owned();
        let mut backend = open_backend(db_path);
        for path in ["a.py", "sub/b.py"] {
            backend
                .write_batch(&super::super::test_support::single_file_batch(path))
                .expect("seed row");
        }

        // A deleted project root has no key to delete under. It must fail the
        // delete instead of logging a warning and reporting zero rows deleted
        // (which made the realtime batch report Done).
        let error = backend
            .delete_paths_and_prefixes(&[], &[".".to_string()], &StopToken::default())
            .expect_err("the project root prefix must not be skipped silently");
        assert!(
            matches!(&error, DbError::Other(message) if message.contains("project root")),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            remaining_paths(&backend),
            vec!["a.py".to_string(), "sub/b.py".to_string()],
            "a rejected prefix must not delete rows"
        );
    }
}

/// Chunk-diff write path: a realtime batch replaces only the
/// chunk rows the plan marked removed, leaving unchanged chunks and their
/// embeddings in place. Bulk batches (`replaced_chunk_ids: None`) keep the
/// legacy replace-all behavior covered by the other suites in this file.
#[cfg(test)]
mod chunk_diff_write_tests {
    use super::*;
    use crate::db::DbBackend;

    fn chunk_with_dims(code: &str, start_line: i64, emb: f32, dims: usize) -> ChunkRecord {
        let mut record = chunk(code, start_line, emb);
        record.embedding = Some(vec![emb; dims]);
        record
    }

    fn embedding_chunk_ids(backend: &DuckDbHnswBackend, dims: u32) -> Vec<i64> {
        let conn = backend.conn_or_err().expect("conn");
        let mut stmt = conn
            .prepare(&format!(
                "SELECT chunk_id FROM embeddings_{dims} ORDER BY chunk_id"
            ))
            .expect("prepare emb");
        let rows = stmt
            .query_map([], |r| r.get::<_, i64>(0))
            .expect("query emb")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect emb");
        rows
    }

    fn chunk(code: &str, start_line: i64, emb: f32) -> ChunkRecord {
        ChunkRecord {
            chunk_type: "function".into(),
            symbol: Some(format!("fn_{start_line}")),
            code: code.into(),
            start_line: Some(start_line),
            end_line: Some(start_line),
            start_byte: None,
            end_byte: None,
            language: Some("python".into()),
            metadata: None,
            embedding: Some(vec![emb; 4]),
            provider: Some("test".into()),
            model: Some("m".into()),
        }
    }

    fn file_batch(
        path: &str,
        existing_id: Option<i64>,
        chunks: Vec<ChunkRecord>,
        replaced: Option<Vec<i64>>,
    ) -> DbWriterBatch {
        DbWriterBatch {
            files: vec![FileRecord {
                existing_file_id: existing_id,
                path: path.into(),
                mtime: Some(1.0),
                size_bytes: Some(10),
                content_hash: Some("hash1".into()),
                language: Some("python".into()),
                skip_reason: None,
                replaced_chunk_ids: replaced,
                chunks,
            }],
            delete_paths: vec![],
        }
    }

    fn open_backend(db_path: String) -> DuckDbHnswBackend {
        let mut backend = DuckDbHnswBackend::new(super::super::test_support::config(db_path));
        backend.open().expect("open");
        backend
    }

    fn chunk_rows(backend: &DuckDbHnswBackend) -> Vec<(i64, String)> {
        let conn = backend.conn_or_err().expect("conn");
        let mut stmt = conn
            .prepare("SELECT id, code FROM chunks ORDER BY code")
            .expect("prepare chunks");
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))
            .expect("query chunks")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect chunks");
        rows
    }

    fn embedding_rows(backend: &DuckDbHnswBackend) -> Vec<(i64, f32)> {
        let conn = backend.conn_or_err().expect("conn");
        let mut stmt = conn
            .prepare("SELECT chunk_id, embedding[1] FROM embeddings_4 ORDER BY chunk_id")
            .expect("prepare emb");
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f32>(1)?)))
            .expect("query emb")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect emb");
        rows
    }

    fn seed_three_chunks(backend: &mut DuckDbHnswBackend) -> (i64, Vec<i64>) {
        backend
            .write_batch(&file_batch(
                "a.py",
                None,
                vec![
                    chunk("alpha", 1, 1.5),
                    chunk("beta", 2, 2.5),
                    chunk("gamma", 3, 3.5),
                ],
                None,
            ))
            .expect("seed");
        // Read through the backend's open connection; `read_file_states()`
        // opens a second raw DuckDB connection to the same file, which Windows
        // refuses while this connection holds the database open.
        let conn = backend.conn_or_err().expect("conn");
        let file_id: i64 = conn
            .query_row("SELECT id FROM files WHERE path = 'a.py'", [], |r| r.get(0))
            .expect("file row");
        let rows = chunk_rows(backend);
        assert_eq!(rows.len(), 3);
        let id_of = |code: &str| rows.iter().find(|(_, c)| c == code).unwrap().0;
        (file_id, vec![id_of("alpha"), id_of("beta"), id_of("gamma")])
    }

    #[test]
    fn chunk_diff_replaces_only_listed_chunks_and_keeps_embeddings() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, ids) = seed_three_chunks(&mut backend);
        let (alpha_id, beta_id, gamma_id) = (ids[0], ids[1], ids[2]);

        // Replace only beta with a new chunk delta.
        let batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5)],
            Some(vec![beta_id]),
        );
        let result = backend.write_batch(&batch).expect("chunk diff write");
        assert_eq!(result.chunks_written, 1);
        assert_eq!(result.embeddings_written, 1);

        let rows = chunk_rows(&backend);
        let codes: Vec<&str> = rows.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(codes, vec!["alpha", "delta", "gamma"]);
        // Unchanged chunks keep their original ids and embeddings.
        assert!(rows.iter().any(|(id, c)| *id == alpha_id && c == "alpha"));
        assert!(rows.iter().any(|(id, c)| *id == gamma_id && c == "gamma"));
        let delta_id = rows.iter().find(|(_, c)| c == "delta").unwrap().0;
        assert!(!rows.iter().any(|(id, _)| *id == beta_id));

        let embs = embedding_rows(&backend);
        assert_eq!(
            embs.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![alpha_id, gamma_id, delta_id]
        );
        let emb_of = |id: i64| embs.iter().find(|(cid, _)| *cid == id).unwrap().1;
        assert_eq!(emb_of(alpha_id), 1.5f32);
        assert_eq!(emb_of(gamma_id), 3.5f32);
        assert_eq!(emb_of(delta_id), 9.5f32);

        let conn = backend.conn_or_err().expect("conn");
        let (mtime_is_null, hash): (bool, Option<String>) = conn
            .query_row(
                "SELECT modified_time IS NULL, content_hash FROM files WHERE id = ?",
                [file_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("file row");
        assert!(
            !mtime_is_null,
            "write transaction must rewrite the file row"
        );
        assert_eq!(hash.as_deref(), Some("hash1"));
    }

    #[test]
    fn chunk_diff_with_no_replaced_ids_adds_without_touching_existing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, ids) = seed_three_chunks(&mut backend);

        let batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5)],
            Some(vec![]),
        );
        backend.write_batch(&batch).expect("chunk diff add");
        let rows = chunk_rows(&backend);
        assert_eq!(
            rows.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>(),
            vec!["alpha", "beta", "delta", "gamma"]
        );
        for id in &ids {
            assert!(rows.iter().any(|(cid, _)| cid == id));
        }
        assert_eq!(embedding_rows(&backend).len(), 4);
    }

    #[test]
    fn chunk_diff_empty_chunks_and_all_ids_replaced_deletes_everything() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, ids) = seed_three_chunks(&mut backend);

        let batch = file_batch("a.py", Some(file_id), vec![], Some(ids));
        let result = backend.write_batch(&batch).expect("chunk diff clear");
        assert_eq!(result.chunks_written, 0);
        assert_eq!(result.embeddings_written, 0);
        assert!(chunk_rows(&backend).is_empty());
        assert!(
            embedding_rows(&backend).is_empty(),
            "deleted chunk embeddings must not linger"
        );
        let conn = backend.conn_or_err().expect("conn");
        let file_rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))
            .expect("file rows");
        assert_eq!(file_rows, 1);
    }

    #[test]
    fn chunk_diff_prepare_only_marks_file_dirty_and_removes_only_listed_chunks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, ids) = seed_three_chunks(&mut backend);
        let (alpha_id, beta_id, gamma_id) = (ids[0], ids[1], ids[2]);

        let batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5)],
            Some(vec![beta_id]),
        );
        backend.prepare_write(&batch).expect("prepare");

        // Crash between pre-delete and the write transaction: the file row is
        // dirty so the next incremental run reprocesses it, the unchanged
        // chunks survive, and only the removed chunk is gone.
        let conn = backend.conn_or_err().expect("conn");
        let (mtime_is_null, hash_is_null): (bool, bool) = conn
            .query_row(
                "SELECT modified_time IS NULL, content_hash IS NULL FROM files WHERE id = ?",
                [file_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("file row");
        assert!(mtime_is_null && hash_is_null);
        let rows = chunk_rows(&backend);
        assert_eq!(
            rows.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>(),
            vec!["alpha", "gamma"]
        );
        assert!(rows.iter().any(|(id, _)| *id == alpha_id));
        assert!(rows.iter().any(|(id, _)| *id == gamma_id));
        assert!(!rows.iter().any(|(id, _)| *id == beta_id));
        let embs = embedding_rows(&backend);
        assert_eq!(
            embs.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![alpha_id, gamma_id]
        );

        // Finishing the write completes the replacement.
        backend.write_batch_incremental(&batch).expect("write");
        let rows = chunk_rows(&backend);
        assert_eq!(
            rows.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>(),
            vec!["alpha", "delta", "gamma"]
        );
        assert_eq!(embedding_rows(&backend).len(), 3);
        let conn = backend.conn_or_err().expect("conn");
        let mtime_is_null: bool = conn
            .query_row(
                "SELECT modified_time IS NULL FROM files WHERE id = ?",
                [file_id],
                |r| r.get(0),
            )
            .expect("file row");
        assert!(!mtime_is_null);
    }

    #[test]
    fn chunk_diff_update_with_a_new_language_succeeds_and_keeps_the_stored_one() {
        // Regression: this bundled DuckDB rejects an UPDATE on a parent row
        // that touches an indexed column (files.language) while child chunks
        // reference it. Chunk-diff upserts must therefore leave `language`
        // alone (like Python's `_executor_update_file`), or every realtime
        // edit of a multi-chunk file fails with a spurious FK error.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, _ids) = seed_three_chunks(&mut backend);

        let mut batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5)],
            Some(vec![]),
        );
        batch.files[0].language = Some("rust".into());
        backend
            .write_batch(&batch)
            .expect("chunk-diff upsert must not update the indexed language column");

        let conn = backend.conn_or_err().expect("conn");
        let (language, size): (Option<String>, Option<i64>) = conn
            .query_row(
                "SELECT language, size FROM files WHERE id = ?",
                [file_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("file row");
        assert_eq!(language.as_deref(), Some("python"));
        assert_eq!(size, Some(10));
        assert_eq!(chunk_rows(&backend).len(), 4);
    }

    #[test]
    fn chunk_diff_writes_language_only_when_stored_language_is_null() {
        // A previously skipped/errored row has NULL language (and normally
        // no chunks). Chunk-diff upserts must fill that NULL in on the first
        // successful parse instead of keeping NULL forever — but writing the
        // indexed `language` column on a row that already has chunk children
        // would trip DuckDB's spurious FK error, so NULL+chunks rows keep
        // NULL rather than fail the write.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);

        // a.py: skipped-style row — NULL language, no chunks.
        let mut seed_a = file_batch("a.py", None, vec![], None);
        seed_a.files[0].language = None;
        seed_a.files[0].skip_reason = Some("large_config_file".into());
        backend.write_batch(&seed_a).expect("seed skipped a.py");
        // b.py: NULL language but already has a chunk row.
        let mut seed_b = file_batch("b.py", None, vec![chunk("beta", 1, 2.5)], None);
        seed_b.files[0].language = None;
        backend.write_batch(&seed_b).expect("seed b.py");

        let language_of = |backend: &DuckDbHnswBackend, path: &str| -> Option<String> {
            let conn = backend.conn_or_err().expect("conn");
            conn.query_row("SELECT language FROM files WHERE path = ?", [path], |r| {
                r.get(0)
            })
            .expect("file row")
        };
        let id_of = |backend: &DuckDbHnswBackend, path: &str| -> i64 {
            let conn = backend.conn_or_err().expect("conn");
            conn.query_row("SELECT id FROM files WHERE path = ?", [path], |r| r.get(0))
                .expect("file row")
        };
        assert_eq!(language_of(&backend, "a.py"), None);
        assert_eq!(language_of(&backend, "b.py"), None);

        let mut batch = file_batch(
            "a.py",
            Some(id_of(&backend, "a.py")),
            vec![chunk("alpha", 1, 1.5)],
            Some(vec![]),
        );
        batch.files.push(
            file_batch(
                "b.py",
                Some(id_of(&backend, "b.py")),
                vec![chunk("delta", 2, 9.5)],
                Some(vec![]),
            )
            .files
            .into_iter()
            .next()
            .expect("b file record"),
        );
        backend
            .write_batch(&batch)
            .expect("chunk-diff upserts must not fail on NULL language");

        assert_eq!(
            language_of(&backend, "a.py").as_deref(),
            Some("python"),
            "NULL language with no chunks must be filled in"
        );
        assert_eq!(
            language_of(&backend, "b.py"),
            None,
            "NULL language with existing chunks stays NULL (FK-quirk guard)"
        );
        let codes: Vec<String> = chunk_rows(&backend).into_iter().map(|(_, c)| c).collect();
        assert_eq!(codes, vec!["alpha", "beta", "delta"]);
    }

    #[test]
    fn bulk_batch_without_chunk_diff_still_replaces_all_chunks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, _ids) = seed_three_chunks(&mut backend);
        let before = chunk_rows(&backend);

        // Legacy batch (replaced_chunk_ids: None) for the same file: all old
        // chunks are deleted and replaced by the new list.
        let batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5), chunk("epsilon", 5, 10.5)],
            None,
        );
        let result = backend.write_batch(&batch).expect("bulk write");
        assert_eq!(result.chunks_written, 2);
        let rows = chunk_rows(&backend);
        assert_eq!(
            rows.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>(),
            vec!["delta", "epsilon"]
        );
        for (old_id, _) in before {
            assert!(!rows.iter().any(|(id, _)| *id == old_id));
        }
        assert_eq!(embedding_rows(&backend).len(), 2);
    }

    #[test]
    fn chunk_diff_replaced_id_of_another_file_is_not_deleted() {
        // The targeted delete is scoped by (file_id, id): a stale replaced id
        // that belongs to a different file must neither delete that chunk nor
        // its embedding row.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, _ids) = seed_three_chunks(&mut backend);
        backend
            .write_batch(&file_batch(
                "b.py",
                None,
                vec![chunk("other", 1, 7.5)],
                None,
            ))
            .expect("seed b");
        let other_id = chunk_rows(&backend)
            .iter()
            .find(|(_, c)| c == "other")
            .unwrap()
            .0;

        let batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5)],
            Some(vec![other_id]),
        );
        backend.write_batch(&batch).expect("chunk diff write");

        let rows = chunk_rows(&backend);
        let codes: Vec<&str> = rows.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(
            codes,
            vec!["alpha", "beta", "delta", "gamma", "other"],
            "another file's chunk must survive a.py's chunk-diff write"
        );
        assert!(rows.iter().any(|(id, c)| *id == other_id && c == "other"));
        assert!(
            embedding_chunk_ids(&backend, 4).contains(&other_id),
            "another file's embedding row must survive too"
        );
    }

    #[test]
    fn chunk_diff_delete_removes_embeddings_across_dimension_tables() {
        // One chunk-diff batch touches files whose embeddings live in
        // different embeddings_N tables (dims 4 and 8); replacing a chunk in
        // each must remove its embedding row from its own table, leaving no
        // ghosts in either, while kept chunks retain theirs.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, ids) = seed_three_chunks(&mut backend);
        let (alpha_id, beta_id, gamma_id) = (ids[0], ids[1], ids[2]);
        backend
            .write_batch(&file_batch(
                "c.py",
                None,
                vec![
                    chunk_with_dims("one", 1, 8.5, 8),
                    chunk_with_dims("two", 2, 9.5, 8),
                ],
                None,
            ))
            .expect("seed c");
        let conn = backend.conn_or_err().expect("conn");
        let c_file_id: i64 = conn
            .query_row("SELECT id FROM files WHERE path = 'c.py'", [], |r| r.get(0))
            .expect("c file row");
        let c_rows = chunk_rows(&backend);
        let one_id = c_rows.iter().find(|(_, c)| c == "one").unwrap().0;
        let two_id = c_rows.iter().find(|(_, c)| c == "two").unwrap().0;
        assert_eq!(embedding_chunk_ids(&backend, 8), vec![one_id, two_id]);

        let mut batch = file_batch(
            "a.py",
            Some(file_id),
            vec![chunk("delta", 4, 9.5)],
            Some(vec![beta_id]),
        );
        batch.files.push(
            file_batch(
                "c.py",
                Some(c_file_id),
                vec![chunk_with_dims("three", 3, 10.5, 8)],
                Some(vec![one_id]),
            )
            .files
            .into_iter()
            .next()
            .expect("c file record"),
        );
        backend.write_batch(&batch).expect("multi-dim chunk diff");

        let rows = chunk_rows(&backend);
        let codes: Vec<&str> = rows.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(codes, vec!["alpha", "delta", "gamma", "three", "two"]);
        let delta_id = rows.iter().find(|(_, c)| c == "delta").unwrap().0;
        let three_id = rows.iter().find(|(_, c)| c == "three").unwrap().0;
        let mut emb4 = vec![alpha_id, gamma_id, delta_id];
        emb4.sort_unstable();
        assert_eq!(
            embedding_chunk_ids(&backend, 4),
            emb4,
            "replaced chunk's dims-4 embedding must be gone, kept ones remain"
        );
        let mut emb8 = vec![two_id, three_id];
        emb8.sort_unstable();
        assert_eq!(
            embedding_chunk_ids(&backend, 8),
            emb8,
            "replaced chunk's dims-8 embedding must be gone, kept ones remain"
        );
    }

    fn file_id_of(backend: &DuckDbHnswBackend, path: &str) -> i64 {
        let conn = backend.conn_or_err().expect("conn");
        conn.query_row("SELECT id FROM files WHERE path = ?", [path], |r| r.get(0))
            .expect("file row")
    }

    #[test]
    fn read_file_chunks_while_backend_is_open() {
        // The pipeline store thread revalidates its chunk-diff baseline
        // through its already-open backend. `read_file_chunks` must read
        // through that connection rather than opening a second raw one
        // (rejected on Windows while the writer holds the file).
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (file_id, ids) = seed_three_chunks(&mut backend);

        let mut entries = backend
            .read_file_chunks(&[file_id])
            .expect("read through the open connection");
        entries.sort_by_key(|e| e.id);
        let mut expected = ids.clone();
        expected.sort_unstable();
        assert_eq!(entries.iter().map(|e| e.id).collect::<Vec<_>>(), expected);
        assert!(entries.iter().all(|e| e.file_id == file_id));
    }

    #[test]
    fn chunk_diff_delete_list_longer_than_in_list_batch() {
        // Replaced-id lists are deleted in IN_LIST_BATCH chunks; a list
        // longer than one batch must delete every listed chunk (and its
        // embedding), not just the first batch.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let count = DuckDbHnswBackend::IN_LIST_BATCH + 5;
        let chunks: Vec<ChunkRecord> = (0..count)
            .map(|i| chunk(&format!("c{i:04}"), i as i64 + 1, 1.5))
            .collect();
        backend
            .write_batch(&file_batch("big.py", None, chunks, None))
            .expect("seed big file");
        let file_id = file_id_of(&backend, "big.py");
        let conn = backend.conn_or_err().expect("conn");
        let mut stmt = conn
            .prepare("SELECT id FROM chunks WHERE file_id = ? ORDER BY id")
            .expect("prepare ids");
        let all_ids: Vec<i64> = stmt
            .query_map([file_id], |r| r.get::<_, i64>(0))
            .expect("query ids")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect ids");
        drop(stmt);
        assert_eq!(all_ids.len(), count);

        let batch = file_batch(
            "big.py",
            Some(file_id),
            vec![chunk("fresh", count as i64 + 1, 9.5)],
            Some(all_ids.clone()),
        );
        backend.write_batch(&batch).expect("chunk diff write");

        let rows = chunk_rows(&backend);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, "fresh");
        assert!(
            embedding_chunk_ids(&backend, 4)
                .iter()
                .all(|id| !all_ids.contains(id)),
            "no embedding row may survive for a deleted chunk"
        );
    }

    #[test]
    fn chunk_diff_file_without_existing_row_writes_new_file() {
        // A chunk-diff record for a path with no DB row yet has nothing to
        // delete: its (stale, non-empty) replaced ids resolve to nothing
        // and must not delete another file's chunk; the new file and its
        // chunk are inserted normally.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (_file_id, ids) = seed_three_chunks(&mut backend);
        let alpha_id = ids[0];

        let batch = file_batch(
            "new.py",
            None,
            vec![chunk("fresh", 1, 1.5)],
            Some(vec![alpha_id]),
        );
        backend.write_batch(&batch).expect("write new file");

        let rows = chunk_rows(&backend);
        let codes: Vec<&str> = rows.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(codes, vec!["alpha", "beta", "fresh", "gamma"]);
        assert!(
            rows.iter().any(|(id, c)| *id == alpha_id && c == "alpha"),
            "the stale replaced id must not delete a.py's chunk"
        );
        assert!(file_id_of(&backend, "new.py") > 0);
    }

    #[test]
    fn mixed_legacy_and_chunk_diff_batch() {
        // One batch mixing a legacy file (replaced_chunk_ids: None — all
        // chunks replaced) and a chunk-diff file (only listed ids deleted,
        // unchanged chunk keeps its id and embedding).
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb").to_string_lossy().into_owned();
        let mut backend = open_backend(db_path);
        let (a_id, a_chunks) = seed_three_chunks(&mut backend);
        backend
            .write_batch(&file_batch(
                "b.py",
                None,
                vec![chunk("balpha", 1, 1.5), chunk("bbeta", 2, 2.5)],
                None,
            ))
            .expect("seed b");
        let b_id = file_id_of(&backend, "b.py");
        let b_rows = chunk_rows(&backend);
        let balpha_id = b_rows.iter().find(|(_, c)| c == "balpha").unwrap().0;
        let bbeta_id = b_rows.iter().find(|(_, c)| c == "bbeta").unwrap().0;

        let mut batch = file_batch("a.py", Some(a_id), vec![chunk("areset", 1, 8.5)], None);
        batch.files.push(
            file_batch(
                "b.py",
                Some(b_id),
                vec![chunk("bdelta", 3, 9.5)],
                Some(vec![bbeta_id]),
            )
            .files
            .into_iter()
            .next()
            .expect("b file record"),
        );
        backend.write_batch(&batch).expect("mixed batch write");

        let rows = chunk_rows(&backend);
        let codes: Vec<&str> = rows.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(codes, vec!["areset", "balpha", "bdelta"]);
        for old in &a_chunks {
            assert!(
                !rows.iter().any(|(id, _)| id == old),
                "legacy file's old chunks must all be gone"
            );
        }
        assert!(rows.iter().any(|(id, c)| *id == balpha_id && c == "balpha"));
        assert!(!rows.iter().any(|(id, _)| *id == bbeta_id));
        assert!(
            embedding_chunk_ids(&backend, 4).contains(&balpha_id),
            "kept chunk-diff chunk retains its embedding"
        );
    }
}
