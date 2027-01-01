use std::path::{Path, PathBuf};

use duckdb::Connection;

use super::{placeholders, DuckDbHnswBackend};
use crate::error::DbError;
use crate::types::{DbChunkEntry, DbFileEntry};

/// Columns read by the pipeline's diff phase
/// (`pipeline::differ::compute_diff_cancellable`).
/// Keep in sync with `DuckDbHnswBackend::FILES_COLUMNS_DDL` in `schema.rs` — if
/// `modified_time`, `size`, or `content_hash` are renamed there, update this too.
///
/// `modified_time` is written via `to_timestamp(?)` (an epoch -> TIMESTAMPTZ
/// conversion), which DuckDB then implicitly casts down into this naive
/// TIMESTAMP column using the session's local timezone — so the stored wall-
/// clock digits already have a local-time shift baked in. Casting back to
/// TIMESTAMPTZ before extracting the epoch reverses that same shift (assuming
/// the session timezone hasn't changed between write and read), matching what
/// Python's `datetime.timestamp()` does when it reads the same naive value
/// back via the driver. Extracting the epoch directly from the naive column
/// would skip that reversal and return a value off by the full UTC offset.
const FILE_STATE_SELECT: &str =
    "SELECT id, path, EXTRACT(EPOCH FROM modified_time::TIMESTAMPTZ), size, content_hash FROM files";

/// Open a short-lived raw connection to `db_path`, running the same crash
/// recovery prelude as `read_file_states`. This is *not* a read-only
/// connection: `Connection::open` is read-write (the recovery prelude may
/// rename files aside/restore a swap, and DuckDB may checkpoint the WAL);
/// callers here only issue SELECTs, but the connection itself is not
/// opened read-only. Returns `Ok(None)` when the database file does not
/// exist yet (recovery may have restored a swapped-in replacement first,
/// so existence is only checked after it).
fn open_raw_connection(db_path: &Path) -> Result<Option<Connection>, DbError> {
    // Recover any crashed compaction swap *before* reading, mirroring
    // `open()`'s own recovery step (mod.rs). This function opens its own raw
    // connection rather than going through `open()`, so without this call a
    // leftover `.swap_intent` from a crashed phase-1 (the main file already
    // renamed aside to `.old`, or missing/empty) would make this read see an
    // empty or stale `files` table — the diff phase then concludes every
    // previously indexed file was deleted. Idempotent: by the time the store
    // thread's own `open()` runs later in this same run, the intent file is
    // already gone and this is a no-op there.
    DuckDbHnswBackend::preflight_index_formats(db_path)?;
    let recovered = DuckDbHnswBackend::recover_swap_intent(db_path)?;
    DuckDbHnswBackend::discard_incomplete_compact_if_phase1(recovered, db_path);
    if !db_path.exists() {
        return Ok(None);
    }
    // The caller's lease must outlive this connection.
    Ok(Some(Connection::open(db_path)?))
}

pub(super) fn read_file_states(db_path: &Path) -> Result<Vec<DbFileEntry>, DbError> {
    let Some(conn) = open_raw_connection(db_path)? else {
        return Ok(Vec::new());
    };
    let mut stmt = conn.prepare(FILE_STATE_SELECT)?;
    let rows = stmt
        .query_map([], |row| {
            Ok(DbFileEntry {
                id: row.get(0)?,
                path: row.get(1)?,
                mtime: row.get(2)?,
                size_bytes: row.get(3)?,
                content_hash: row.get(4)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Existing chunk rows for the given file ids, ordered per file the same way
/// Python's `_executor_get_chunks_by_file_id` orders them (`start_line`,
/// `start_byte`), so the realtime chunk-diff plan chooses the same duplicate
/// chunk ids as the Python path.
pub(super) fn read_file_chunks(
    db_path: &Path,
    file_ids: &[i64],
) -> Result<Vec<DbChunkEntry>, DbError> {
    if file_ids.is_empty() {
        return Ok(Vec::new());
    }
    let Some(conn) = open_raw_connection(db_path)? else {
        return Ok(Vec::new());
    };
    read_file_chunks_with_conn(&conn, file_ids)
}

/// `read_file_chunks` over an already-open connection. Used when the
/// backend itself holds the database open (the pipeline store thread
/// revalidating its chunk-diff baseline): opening a second raw connection
/// would be rejected by DuckDB on Windows while the writer connection is
/// live.
pub(super) fn read_file_chunks_with_conn(
    conn: &Connection,
    file_ids: &[i64],
) -> Result<Vec<DbChunkEntry>, DbError> {
    if file_ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for batch in file_ids.chunks(DuckDbHnswBackend::IN_LIST_BATCH) {
        let ph = placeholders(batch.len());
        let sql = format!(
            "SELECT id, file_id, code, start_line, end_line, start_byte, end_byte \
             FROM chunks WHERE file_id IN ({ph}) \
             ORDER BY file_id, start_line, start_byte"
        );
        let params: Vec<duckdb::types::Value> = batch
            .iter()
            .map(|&id| duckdb::types::Value::BigInt(id))
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map(duckdb::params_from_iter(params), |row| {
                Ok(DbChunkEntry {
                    id: row.get(0)?,
                    file_id: row.get(1)?,
                    code: row.get(2)?,
                    start_line: row.get(3)?,
                    end_line: row.get(4)?,
                    start_byte: row.get(5)?,
                    end_byte: row.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        entries.extend(rows);
    }
    Ok(entries)
}

/// Mirrors `indexing_coordinator.py`'s `_check_disk_usage_limit` for a
/// file-based (DuckDB) database: stats the exact `db_path` given (never a
/// WAL/`.compact`/`.old`/`.swap_intent` sidecar), compares with `>=`, and
/// fails OPEN (returns `None`) if the stat call itself errors or no limit is
/// configured — matching Python's "never block indexing on a measurement
/// error" behavior.
///
/// Returns `Some((size_mb, limit_mb))` when the limit is exceeded, `None`
/// otherwise.
pub(crate) fn check_disk_usage_limit(db_path: &Path, limit_mb: Option<f64>) -> Option<(f64, f64)> {
    let limit_mb = limit_mb?;
    let db_size = match std::fs::metadata(db_path) {
        Ok(meta) => meta.len(),
        Err(e) => {
            log::warn!(
                "Failed to check disk usage for {}: {}",
                db_path.display(),
                e
            );
            return None;
        }
    };
    // open() defers checkpoints until the WAL hits checkpoint_threshold (up to
    // 8GB by default), so writes can sit in the `.wal` sidecar well past the
    // main file's on-disk size — include it, or a deferred checkpoint lets
    // true usage silently blow past the configured limit before this trips.
    // A missing/unreadable WAL (e.g. already checkpointed) contributes 0
    // rather than failing the whole check open.
    let wal_path = PathBuf::from(format!("{}.wal", db_path.display()));
    let wal_size = std::fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0);
    let size_mb = (db_size + wal_size) as f64 / (1024.0 * 1024.0);
    (size_mb >= limit_mb).then_some((size_mb, limit_mb))
}

#[cfg(test)]
mod file_state_roundtrip_tests {
    use super::*;
    use crate::db::{DbBackend, DbConfig};

    #[test]
    fn mtime_roundtrip_is_timezone_symmetric() {
        // Regression test: the diff phase's read of `modified_time`
        // (FILE_STATE_SELECT) must reverse whatever local-timezone cast
        // `to_timestamp(?)` applied at write time, or every stored mtime
        // comes back shifted by the local UTC offset — pushing nearly every
        // file outside mtime_epsilon and forcing a full content-hash
        // re-verification (or reprocessing) of files that never changed.
        //
        // Rather than mutating the process's TZ (this crate forbids unsafe
        // code, and `std::env::set_var` requires it), set DuckDB's session
        // TimeZone explicitly and identically on both the write and read
        // connections — exactly what two connections opened by the same
        // process on the same non-UTC machine would see by default, and
        // deterministic regardless of the host running this test.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("test.db");

        let original_mtime = 1_735_689_600.123_456_f64; // arbitrary UTC epoch
        {
            let conn = Connection::open(&db_path).expect("open for write");
            conn.execute_batch("SET TimeZone = 'America/New_York';")
                .expect("set tz");
            conn.execute_batch(
                "CREATE TABLE files (id BIGINT, path TEXT, modified_time TIMESTAMP, \
                 size INTEGER, content_hash TEXT)",
            )
            .expect("create table");
            conn.execute(
                "INSERT INTO files VALUES (1, 'a.py', to_timestamp(?), 100, 'abc')",
                [original_mtime],
            )
            .expect("insert");
        }

        let entries = {
            let conn = Connection::open(&db_path).expect("open for read");
            conn.execute_batch("SET TimeZone = 'America/New_York';")
                .expect("set tz");
            let mut stmt = conn.prepare(FILE_STATE_SELECT).expect("prepare");
            stmt.query_map([], |row| {
                Ok(DbFileEntry {
                    id: row.get(0)?,
                    path: row.get(1)?,
                    mtime: row.get(2)?,
                    size_bytes: row.get(3)?,
                    content_hash: row.get(4)?,
                })
            })
            .expect("query")
            .collect::<Result<Vec<_>, _>>()
            .expect("rows")
        };

        assert_eq!(entries.len(), 1);
        let read_mtime = entries[0].mtime.expect("mtime must not be NULL");
        assert!(
            (read_mtime - original_mtime).abs() < 0.001,
            "read-back mtime {read_mtime} must match the written mtime {original_mtime} \
             (within float precision) even under a non-UTC session timezone"
        );
    }

    #[test]
    fn read_file_states_keeps_null_mtime_rows() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("test.db");
        {
            let conn = Connection::open(&db_path).expect("open");
            conn.execute_batch(
                "CREATE TABLE files (id BIGINT, path TEXT, modified_time TIMESTAMP, \
                 size INTEGER, content_hash TEXT)",
            )
            .expect("create table");
            conn.execute(
                "INSERT INTO files (id, path, modified_time, size, content_hash) \
                 VALUES (1, 'gone.py', NULL, NULL, NULL)",
                [],
            )
            .expect("insert null mtime");
        }

        let backend = DuckDbHnswBackend::new(DbConfig {
            db_path: db_path.to_string_lossy().into_owned(),
            compaction_threshold: Some(0.3),
            compaction_min_size_bytes: 52_428_800,
            insert_batch_size: 100,
        });
        let entries = backend.read_file_states().expect("read");
        assert_eq!(
            entries.len(),
            1,
            "NULL modified_time must not drop the row from the snapshot"
        );
        assert_eq!(entries[0].path, "gone.py");
        assert_eq!(entries[0].mtime, None);
        assert_eq!(entries[0].id, 1);
    }
}

#[cfg(test)]
mod disk_usage_limit_tests {
    use super::*;

    fn write_file_of_size(path: &Path, bytes: usize) {
        std::fs::write(path, vec![0u8; bytes]).expect("write fixture file");
    }

    #[test]
    fn no_limit_configured_never_exceeded() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        write_file_of_size(&db_path, 10 * 1024 * 1024);
        assert_eq!(check_disk_usage_limit(&db_path, None), None);
    }

    #[test]
    fn size_below_limit_not_exceeded() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        write_file_of_size(&db_path, 1024 * 1024); // 1 MB
        assert_eq!(check_disk_usage_limit(&db_path, Some(10.0)), None);
    }

    #[test]
    fn size_at_exact_limit_is_exceeded() {
        // Encodes Python's strict `>=` — a DB exactly at the limit already trips.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        write_file_of_size(&db_path, 5 * 1024 * 1024); // exactly 5 MB
        let result = check_disk_usage_limit(&db_path, Some(5.0));
        assert_eq!(result, Some((5.0, 5.0)));
    }

    #[test]
    fn size_above_limit_exceeded() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        write_file_of_size(&db_path, 10 * 1024 * 1024); // 10 MB
        let result = check_disk_usage_limit(&db_path, Some(5.0));
        assert_eq!(result, Some((10.0, 5.0)));
    }

    #[test]
    fn stat_failure_fails_open() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing_path = tmp.path().join("does_not_exist.duckdb");
        assert_eq!(check_disk_usage_limit(&missing_path, Some(0.0)), None);
    }

    #[test]
    fn sibling_wal_file_included_in_measurement() {
        // Main file well under the limit alone, but the deferred-checkpoint
        // `.wal` sidecar pushes combined usage over — must be counted, or a
        // large deferred checkpoint could let true usage silently exceed the
        // configured limit undetected.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        let wal_path = tmp.path().join("t.duckdb.wal");
        write_file_of_size(&db_path, 1024); // 1 KB
        write_file_of_size(&wal_path, 20 * 1024 * 1024); // 20 MB
        let result = check_disk_usage_limit(&db_path, Some(5.0));
        let (size_mb, limit_mb) = result.expect("combined size should exceed the 5MB limit");
        assert!((size_mb - (20.0 + 1.0 / 1024.0)).abs() < 0.01);
        assert_eq!(limit_mb, 5.0);
    }

    #[test]
    fn missing_wal_file_contributes_zero() {
        // No `.wal` sidecar at all (e.g. already checkpointed) — must not be
        // treated as a stat failure, and must not fail the check open.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        write_file_of_size(&db_path, 10 * 1024 * 1024); // 10 MB
        let result = check_disk_usage_limit(&db_path, Some(5.0));
        assert_eq!(result, Some((10.0, 5.0)));
    }
}

#[cfg(test)]
mod read_file_chunks_tests {
    use super::*;

    #[test]
    fn missing_database_returns_no_entries() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("missing.duckdb");
        let entries = read_file_chunks(&db_path, &[1, 2, 3]).expect("missing DB reads as empty");
        assert!(entries.is_empty());
    }

    #[test]
    fn ordering_and_batches_beyond_in_list_batch() {
        // `read_file_chunks` must return rows ordered by (file_id, start_line,
        // start_byte) — the order that makes the chunk-diff plan pick the
        // same duplicate ids as Python — regardless of insertion or request
        // order, and must span more than one IN_LIST_BATCH chunk.
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("t.duckdb");
        // File 1 (special, inserted out of order) plus 505 single-chunk files
        // => 506 file ids, crossing the 500-wide IN-list batch boundary.
        let extra_files: i64 = 505;
        let max_file_id = 1 + extra_files;
        {
            let conn = Connection::open(&db_path).expect("open for write");
            conn.execute_batch(
                "CREATE TABLE files (id BIGINT, path TEXT); \
                 CREATE TABLE chunks (id BIGINT, file_id BIGINT, code TEXT, \
                 start_line BIGINT, end_line BIGINT, start_byte BIGINT, end_byte BIGINT);",
            )
            .expect("schema");
            let mut files_sql = vec!["(1, 'special.py')".to_string()];
            let mut chunks_sql = vec![
                "(101, 1, 'late-line', 30, 30, 0, 0)".to_string(),
                "(102, 1, 'line10-byte50', 10, 10, 50, 60)".to_string(),
                "(103, 1, 'line5', 5, 5, 99, 100)".to_string(),
                "(104, 1, 'line10-byte10', 10, 10, 10, 20)".to_string(),
            ];
            for file_id in 2..=max_file_id {
                files_sql.push(format!("({file_id}, 'f{file_id}.py')"));
                chunks_sql.push(format!(
                    "({}, {file_id}, 'c{file_id}', 1, 1, 0, 0)",
                    1000 + file_id
                ));
            }
            conn.execute_batch(&format!(
                "INSERT INTO files (id, path) VALUES {}; \
                 INSERT INTO chunks (id, file_id, code, start_line, end_line, start_byte, end_byte) VALUES {};",
                files_sql.join(", "),
                chunks_sql.join(", "),
            ))
            .expect("seed rows");
        }

        // Ascending request (the production shape): entries come back
        // grouped by ascending file_id across both batches.
        let ids: Vec<i64> = (1..=max_file_id).collect();
        let entries = read_file_chunks(&db_path, &ids).expect("read chunks");
        assert_eq!(entries.len(), 4 + extra_files as usize);
        assert!(
            entries.windows(2).all(|w| w[0].file_id <= w[1].file_id),
            "entries must be grouped by ascending file_id across batches"
        );
        let special: Vec<(&str, Option<i64>, Option<i64>)> = entries[..4]
            .iter()
            .map(|e| (e.code.as_str(), e.start_line, e.start_byte))
            .collect();
        assert_eq!(
            special,
            vec![
                ("line5", Some(5), Some(99)),
                ("line10-byte10", Some(10), Some(10)),
                ("line10-byte50", Some(10), Some(50)),
                ("late-line", Some(30), Some(0)),
            ]
        );
        assert_eq!(
            entries.last().expect("last entry").file_id,
            max_file_id,
            "file ids past the first IN-list batch must be included"
        );

        // Reversed request: batches run in request order, so the overall
        // sequence is batch-grouped, but each file's own rows must still be
        // in (start_line, start_byte) order — that per-file subsequence is
        // what the chunk-diff baseline grouping relies on.
        let mut reversed_ids = ids;
        reversed_ids.reverse();
        let reversed = read_file_chunks(&db_path, &reversed_ids).expect("read reversed");
        assert_eq!(reversed.len(), entries.len());
        let special_reversed: Vec<&str> = reversed
            .iter()
            .filter(|e| e.file_id == 1)
            .map(|e| e.code.as_str())
            .collect();
        assert_eq!(
            special_reversed,
            vec!["line5", "line10-byte10", "line10-byte50", "late-line"]
        );
    }
}
