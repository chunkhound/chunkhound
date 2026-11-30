use std::path::{Path, PathBuf};

use duckdb::core::{LogicalTypeHandle, LogicalTypeId};
use duckdb::{Config, Connection};

use super::DuckDbHnswBackend;
use crate::error::DbError;

// Kept equal to chunkhound/core/index_format.py by native/Python contract tests.
const INDEX_FORMAT_VERSION: i64 = 1;
const LEGACY_INDEX_FORMAT_VERSION: i64 = 1;

const INSPECTION_FAILED: &str = "Cannot safely inspect index; format compatibility is unknown, \
    so automatic recovery is blocked. Some healthy WALs require writes to replay and cannot \
    be inspected read-only. Preserve the database and any WAL/recovery files. Restore a \
    known-good complete index or recover a copy using compatible DuckDB/VSS tooling, then \
    retry. Reopening writable does not bypass this check.";
const WAL_VSS_UNAVAILABLE: &str = "Cannot safely inspect index: WAL is present but local DuckDB \
    VSS support could not be loaded or configured; format compatibility is unknown, so \
    automatic recovery is blocked. Preserve the database and any WAL/recovery files. Make \
    a compatible VSS extension available using an explicit setup operation, then retry. \
    Reopening writable does not bypass this check.";

impl DuckDbHnswBackend {
    // Python decodes UNION to its active member, including nested UNIONs.
    // Use logical metadata rather than Rust Value: its Arrow representation
    // conflates scale-zero DECIMAL with HUGEINT, and cannot preserve UHUGEINT.
    fn decoded_type_sql(kind: &LogicalTypeHandle, expression: &str) -> String {
        if kind.id() != LogicalTypeId::Union {
            return format!("system.main.typeof({expression})");
        }
        let mut sql = format!("CASE system.main.union_tag({expression})");
        for index in 0..kind.num_children() {
            let member = kind.child_name(index).replace('\'', "''");
            let extracted = format!("system.main.union_extract({expression}, '{member}')");
            let member_type = Self::decoded_type_sql(&kind.child(index), &extracted);
            sql.push_str(&format!(" WHEN '{member}' THEN {member_type}"));
        }
        sql.push_str(" ELSE NULL END");
        sql
    }

    pub(super) fn check_index_format(conn: &Connection) -> Result<(), DbError> {
        Self::check_catalog_index_format(conn, false)
    }

    fn check_catalog_index_format(conn: &Connection, inspected: bool) -> Result<(), DbError> {
        let inspect = || -> Result<(), DbError> {
            // Native setup/read handles are newly opened, never caller-owned
            // sessions. Bind helpers to the system catalog too: persistent
            // macros can shadow builtins even on a newly opened handle.
            let catalog: String = if inspected {
                "inspected".into()
            } else {
                conn.query_row("SELECT system.main.current_database()", [], |row| {
                    row.get(0)
                })?
            };
            let table = format!("\"{}\".main.schema_version", catalog.replace('"', "\"\""));
            // Match DuckDB's ASCII case-insensitive identifier resolution, not
            // preserved catalogue spelling. Use direct engine primitives: even
            // system.information_schema views expand caller-resolved helpers.
            // Kind, canonical DDL and values must identify the same owned object.
            let (present, physical): (i64, i64) = conn.query_row(
                "SELECT system.main.count(*), \
                    system.main.count(*) FILTER (WHERE table_type='BASE TABLE') \
                    FROM (SELECT database_name, schema_name, table_name, \
                        'BASE TABLE' AS table_type FROM system.main.duckdb_tables() \
                        UNION ALL SELECT database_name, schema_name, view_name, \
                        'VIEW' AS table_type FROM system.main.duckdb_views()) \
                    WHERE database_name=? AND schema_name='main' \
                    AND system.main.translate(table_name, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', \
                    'abcdefghijklmnopqrstuvwxyz')='schema_version'",
                [&catalog],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            if present != physical {
                return Err(DbError::Other(
                    "Invalid stored index format: schema_version must be a physical table".into(),
                ));
            }
            let mut version = LEGACY_INDEX_FORMAT_VERSION as u128;
            if present != 0 {
                // is_generated is unset in DuckDB's column catalog; defaults
                // also contain generated expressions. Inspect canonical DDL
                // without binding/evaluating any publisher-defined columns.
                // Strip quoted identifiers/literals (with doubled escaping),
                // so ordinary defaults containing DDL words remain supported.
                let generated: bool = conn.query_row(
                    r#"SELECT system.main.regexp_matches(
                        system.main.regexp_replace(sql, ?, ' ', 'g'), '\bGENERATED\s+ALWAYS\s+AS\b')
                        FROM system.main.duckdb_tables()
                        WHERE database_name=? AND schema_name='main'
                        AND system.main.translate(table_name, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
                        'abcdefghijklmnopqrstuvwxyz')='schema_version'"#,
                    [r#""(?:[^"]|"")*"|'(?:[^']|'')*'"#, &catalog],
                    |row| row.get(0),
                )?;
                if generated {
                    return Err(DbError::Other(
                        "Owned metadata requires stored columns, not generated columns".into(),
                    ));
                }
                // Preserve integer type semantics: DuckDB/Rust numeric coercions
                // would otherwise accept booleans, decimals or numeric strings.
                // Text transport also avoids narrowing HUGEINT/UHUGEINT values.
                let metadata = conn.prepare(&format!("SELECT version FROM {table}"))?;
                let kind = Self::decoded_type_sql(&metadata.column_logical_type(0), "version");
                let mut stmt = conn.prepare(&format!(
                    "SELECT {kind}, CAST(version AS VARCHAR) FROM {table}"
                ))?;
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    let kind: Option<String> = row.get(0)?;
                    let stored: Option<String> = row.get(1)?;
                    let value = stored.and_then(|value| value.parse::<u128>().ok());
                    if !matches!(
                        kind.as_deref(),
                        Some(
                            "TINYINT"
                                | "SMALLINT"
                                | "INTEGER"
                                | "BIGINT"
                                | "HUGEINT"
                                | "UTINYINT"
                                | "USMALLINT"
                                | "UINTEGER"
                                | "UBIGINT"
                                | "UHUGEINT"
                        )
                    ) || value.is_none_or(|value| value < 1)
                    {
                        return Err(DbError::Other("Invalid stored index format".into()));
                    }
                    version = version.max(value.expect("validated positive integer"));
                }
            }
            if version != INDEX_FORMAT_VERSION as u128 {
                return Err(DbError::Other(
                    "Unsupported index format; upgrade ChunkHound or rebuild".into(),
                ));
            }
            Ok(())
        };
        inspect().map_err(|error| match error {
            DbError::DuckDb(_) => DbError::Other(INSPECTION_FAILED.into()),
            other => other,
        })
    }

    /// Inspect every recovery candidate before any rename, removal or writable
    /// replay. This is an inspection checkpoint, not lifetime/race protection.
    pub(super) fn preflight_index_formats(live: &Path) -> Result<(), DbError> {
        if live == Path::new(":memory:") {
            return Ok(());
        }
        for suffix in ["", ".compact_backup", ".compact_new", ".old", ".compact"] {
            let mut name = live.as_os_str().to_os_string();
            name.push(suffix);
            let path = PathBuf::from(name);
            match path.metadata() {
                Ok(meta) if meta.is_file() && meta.len() > 0 => {}
                Ok(_) => continue,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return Err(DbError::Other(INSPECTION_FAILED.into())),
            }
            let inspect = || -> Result<(), DbError> {
                let flags = Config::default()
                    .with("autoinstall_known_extensions", "false")?
                    .with("autoload_known_extensions", "false")?
                    .with("temp_directory", "")?;
                let conn = Connection::open_in_memory_with_flags(flags)?;
                let mut wal = path.as_os_str().to_os_string();
                wal.push(".wal");
                if PathBuf::from(wal)
                    .try_exists()
                    .map_err(|_| DbError::Other(INSPECTION_FAILED.into()))?
                {
                    // Never call try_load_vss here: it INSTALLs and swallows
                    // failures. Arbitrary WAL must not attach after failed LOAD.
                    conn.execute_batch("LOAD vss; SET hnsw_enable_experimental_persistence=true")
                        .map_err(|_| DbError::Other(WAL_VSS_UNAVAILABLE.into()))?;
                }
                let escaped = path
                    .to_str()
                    .ok_or_else(|| DbError::Other(INSPECTION_FAILED.into()))?
                    .replace('\'', "''");
                conn.execute_batch(&format!("ATTACH '{escaped}' AS inspected (READ_ONLY)"))?;
                Self::check_catalog_index_format(&conn, true)
            };
            inspect().map_err(|error| match error {
                DbError::DuckDb(_) => DbError::Other(INSPECTION_FAILED.into()),
                other => other,
            })?;
        }
        Ok(())
    }

    /// Column DDL for the `files` table. Shared by `setup_schema` (initial DB
    /// creation) and `run_attach_copy_compaction` (rebuilding the same table
    /// from scratch during compaction) so the two can't silently drift apart —
    /// previously each hardcoded its own copy of this list.
    pub(super) const FILES_COLUMNS_DDL: &str = "\
        id INTEGER PRIMARY KEY DEFAULT nextval('files_id_seq'),
        path TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        extension TEXT,
        size INTEGER,
        modified_time TIMESTAMP,
        content_hash TEXT,
        language TEXT,
        skip_reason TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP";

    /// Column DDL for the `chunks` table — see `FILES_COLUMNS_DDL`.
    pub(super) const CHUNKS_COLUMNS_DDL: &str = "\
        id INTEGER PRIMARY KEY DEFAULT nextval('chunks_id_seq'),
        file_id INTEGER REFERENCES files(id),
        chunk_type TEXT NOT NULL,
        symbol TEXT,
        code TEXT NOT NULL,
        start_line INTEGER,
        end_line INTEGER,
        start_byte INTEGER,
        end_byte INTEGER,
        language TEXT,
        metadata TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP";

    /// Column DDL for the `schema_version` table — see `FILES_COLUMNS_DDL`.
    pub(super) const SCHEMA_VERSION_COLUMNS_DDL: &str = "\
        version INTEGER PRIMARY KEY,
        applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        description TEXT";

    /// Column DDL for an `embeddings_{dims}` table. Shared by
    /// `ensure_embedding_table_dims` (initial creation) and
    /// `run_attach_copy_compaction` (rebuilding during compaction) — see
    /// `FILES_COLUMNS_DDL`.
    pub(super) fn embedding_columns_ddl(dims: u32) -> String {
        format!(
            "id INTEGER PRIMARY KEY DEFAULT nextval('embeddings_id_seq'),
            chunk_id INTEGER NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            embedding FLOAT[{dims}],
            dims INTEGER NOT NULL DEFAULT {dims},
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
        )
    }

    // SCHEMA PARITY: This DDL must stay in sync with the Python canonical source at
    // chunkhound/providers/database/duckdb/schema_constants.py (_FILES_TABLE_COLUMNS,
    // _CHUNKS_TABLE_COLUMNS, _SCHEMA_VERSION_TABLE_COLUMNS).  The cross-check test
    // tests/contracts/test_schema_parity.py::TestSchemaParity catches column-level drift at CI time.
    // When adding or renaming columns, update schema_constants.py FIRST, then mirror here.
    pub(super) fn setup_schema(conn: &Connection) -> Result<(), DbError> {
        Self::check_index_format(conn)?;
        conn.execute_batch(&format!(
            "
            CREATE SEQUENCE IF NOT EXISTS files_id_seq START 1;
            CREATE TABLE IF NOT EXISTS files ({files});
            ALTER TABLE files ADD COLUMN IF NOT EXISTS skip_reason TEXT;
            CREATE SEQUENCE IF NOT EXISTS chunks_id_seq START 1;
            CREATE TABLE IF NOT EXISTS chunks ({chunks});
            CREATE SEQUENCE IF NOT EXISTS embeddings_id_seq START 1;
            CREATE INDEX IF NOT EXISTS idx_files_path ON files(path);
            CREATE INDEX IF NOT EXISTS idx_files_language ON files(language);
            CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(chunk_type);
            CREATE INDEX IF NOT EXISTS idx_chunks_symbol ON chunks(symbol);
            CREATE TABLE IF NOT EXISTS schema_version ({schema_version});
            INSERT INTO schema_version (version, description)
                SELECT {format_version}, 'ChunkHound index format'
                WHERE NOT EXISTS (SELECT 1 FROM schema_version);
        ",
            files = Self::FILES_COLUMNS_DDL,
            chunks = Self::CHUNKS_COLUMNS_DDL,
            schema_version = Self::SCHEMA_VERSION_COLUMNS_DDL,
            format_version = INDEX_FORMAT_VERSION,
        ))?;
        Ok(())
    }

    pub(super) fn try_load_vss(conn: &Connection) -> bool {
        // INSTALL may fail in air-gapped environments or when the extension is already present
        // at a different version — that is non-fatal.  Mirror Python's connection_manager.py
        // which uses separate execute() calls so that LOAD is always attempted regardless of
        // INSTALL's outcome.
        let _ = conn.execute_batch("INSTALL vss");
        if let Err(e) = conn.execute_batch("LOAD vss") {
            log::warn!("VSS extension unavailable (vector search disabled): {e}");
            return false;
        }
        if let Err(e) = conn.execute_batch("SET hnsw_enable_experimental_persistence = true") {
            log::warn!(
                "HNSW persistence unavailable \
                 (hnsw_enable_experimental_persistence not supported by this DuckDB build): {e}"
            );
            return false;
        }
        true
    }

    /// Ensure VSS is loaded, lazily — only on first write with embeddings.
    pub(super) fn ensure_vss(&mut self) -> Result<bool, DbError> {
        if self.has_vss {
            return Ok(true);
        }
        let conn = self.conn_or_err()?;
        let ok = Self::try_load_vss(conn);
        self.has_vss = ok;
        Ok(ok)
    }

    pub(super) fn ensure_embedding_table_dims(conn: &Connection, dims: u32) -> Result<(), DbError> {
        let table = format!("embeddings_{dims}");
        // Legacy compat: the 1536-dimension chunk_id index was originally named
        // idx_embeddings_1536_chunk_id; newer dimensions use idx_{dims}_chunk_id.
        // Mirrors schema_constants._embedding_chunk_id_index_name in Python.
        let chunk_id_idx = if dims == 1536 {
            format!("idx_embeddings_{dims}_chunk_id")
        } else {
            format!("idx_{dims}_chunk_id")
        };
        let cols = Self::embedding_columns_ddl(dims);
        conn.execute_batch(&format!(
            "
            CREATE TABLE IF NOT EXISTS \"{table}\" ({cols});
            CREATE INDEX IF NOT EXISTS {chunk_id_idx}
            ON \"{table}\" (chunk_id);
            CREATE INDEX IF NOT EXISTS idx_{dims}_provider_model
            ON \"{table}\" (provider, model);
        "
        ))?;
        // Created separately, best-effort: unlike the two plain indexes above,
        // this can legitimately fail with a constraint violation if the table
        // already has duplicate (chunk_id, provider, model) rows — e.g. a
        // table rebuilt by compaction whose data predates this index ever
        // being enforced. Python's post-reconnect
        // _executor_ensure_embedding_upsert_contract dedupes and creates it
        // as a fallback when this doesn't succeed.
        if let Err(e) = conn.execute_batch(&format!(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_{dims}_chunk_provider_model_unique
             ON \"{table}\" (chunk_id, provider, model)"
        )) {
            log::warn!(
                "Could not create unique upsert-contract index on {table} \
                 (likely duplicate chunk_id/provider/model rows); Python's \
                 reconnect will repair this: {e}"
            );
        }
        Ok(())
    }

    pub(super) fn discover_embedding_tables(
        conn: &Connection,
    ) -> Result<Vec<(String, u32)>, DbError> {
        let mut stmt = conn.prepare(
            "SELECT table_name FROM information_schema.tables
             WHERE table_schema = 'main'
             AND table_name SIMILAR TO 'embeddings_[0-9]+'",
        )?;
        let names: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .filter_map(|r| r.ok())
            .collect();
        let result = names
            .into_iter()
            .filter_map(|name| {
                let dims: u32 = name.strip_prefix("embeddings_")?.parse().ok()?;
                Some((name, dims))
            })
            .collect();
        Ok(result)
    }
}

#[cfg(test)]
mod format_contract_tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::SystemTime;

    use super::*;
    use crate::db::duckdb_backend::test_support::config;
    use crate::db::DbBackend;

    const CANDIDATES: [&str; 5] = ["", ".compact_backup", ".compact_new", ".old", ".compact"];

    fn sidecar(path: &Path, suffix: &str) -> PathBuf {
        let mut name = path.as_os_str().to_os_string();
        name.push(suffix);
        PathBuf::from(name)
    }

    fn snapshot(root: &Path) -> BTreeMap<PathBuf, (Vec<u8>, SystemTime)> {
        std::fs::read_dir(root)
            .expect("snapshot directory")
            .map(|entry| {
                let path = entry.expect("directory entry").path();
                let bytes = std::fs::read(&path).expect("snapshot bytes");
                let modified = path
                    .metadata()
                    .expect("metadata")
                    .modified()
                    .expect("mtime");
                (path, (bytes, modified))
            })
            .collect()
    }

    fn database_with_version(path: &Path, version: i64) {
        let conn = Connection::open(path).expect("fixture connection");
        conn.execute_batch("CREATE TABLE schema_version(version BIGINT, description VARCHAR)")
            .expect("metadata table");
        conn.execute("INSERT INTO schema_version(version) VALUES (?)", [version])
            .expect("metadata row");
    }

    fn assert_open_refused_unchanged(root: &Path, live: &Path, expected: &str) {
        let before = snapshot(root);
        let mut backend = DuckDbHnswBackend::new(config(live.to_string_lossy().into_owned()));
        let message = backend
            .open()
            .expect_err("format must block open")
            .to_string();
        assert!(message.contains(expected), "{message}");
        assert!(
            !message.contains(&live.to_string_lossy().to_string()),
            "refusal leaks the database path: {message}"
        );
        assert_eq!(snapshot(root), before, "refusal changed the original files");
    }

    #[test]
    fn fresh_database_is_stamped_with_the_current_format() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let live = tmp.path().join("chunks.db");
        let mut backend = DuckDbHnswBackend::new(config(live.to_string_lossy().into_owned()));
        backend.open().expect("open");
        backend.close().expect("close");
        let conn = Connection::open(&live).expect("reopen");
        let stored: i64 = conn
            .query_row("SELECT max(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .expect("stored version");
        assert_eq!(stored, INDEX_FORMAT_VERSION);
    }

    #[test]
    fn future_format_is_refused_in_the_live_file_and_every_recovery_candidate() {
        for suffix in CANDIDATES {
            let tmp = tempfile::tempdir().expect("tempdir");
            let live = tmp.path().join("quoted' chunks.db");
            if !suffix.is_empty() {
                database_with_version(&live, INDEX_FORMAT_VERSION);
            }
            database_with_version(&sidecar(&live, suffix), INDEX_FORMAT_VERSION + 1);
            std::fs::write(sidecar(&live, ".swap_intent"), "phase1").expect("intent");
            assert_open_refused_unchanged(tmp.path(), &live, "Unsupported index format");
        }
    }

    #[test]
    fn unreadable_candidate_is_refused_not_treated_as_legacy() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let live = tmp.path().join("chunks.db");
        database_with_version(&live, INDEX_FORMAT_VERSION);
        std::fs::write(sidecar(&live, ".compact"), b"incomplete compaction").expect("candidate");
        std::fs::write(sidecar(&live, ".swap_intent"), "phase1").expect("intent");
        assert_open_refused_unchanged(tmp.path(), &live, "format compatibility is unknown");
    }

    #[test]
    fn file_state_read_refuses_future_candidate_before_recovery() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let live = tmp.path().join("chunks.db");
        {
            let conn = Connection::open(&live).expect("live");
            DuckDbHnswBackend::setup_schema(&conn).expect("live schema");
        }
        database_with_version(&sidecar(&live, ".old"), INDEX_FORMAT_VERSION + 1);
        std::fs::write(sidecar(&live, ".swap_intent"), "phase2").expect("intent");
        let before = snapshot(tmp.path());
        let backend = DuckDbHnswBackend::new(config(live.to_string_lossy().into_owned()));
        assert!(backend.read_file_states().is_err());
        assert_eq!(
            snapshot(tmp.path()),
            before,
            "read recovered before preflight"
        );
    }

    #[test]
    fn malformed_metadata_is_refused_before_any_setup_ddl() {
        for metadata in [
            "SELECT 2 AS version",
            "SELECT 0 AS version",
            "SELECT NULL::INTEGER AS version",
            "SELECT '1' AS version",
            "SELECT true AS version",
            "SELECT 1.5 AS version",
            "SELECT 1 AS missing_version",
        ] {
            let conn = Connection::open_in_memory().expect("memory");
            conn.execute_batch(&format!(
                "CREATE TABLE schema_version AS SELECT *, 'kept' AS description FROM ({metadata})"
            ))
            .expect("metadata");
            assert!(
                DuckDbHnswBackend::setup_schema(&conn).is_err(),
                "accepted {metadata}"
            );
            let tables: i64 = conn
                .query_row(
                    "SELECT count(*) FROM information_schema.tables",
                    [],
                    |row| row.get(0),
                )
                .expect("tables");
            assert_eq!(tables, 1, "DDL ran before rejection: {metadata}");
        }
    }

    #[test]
    fn view_and_generated_metadata_are_refused_before_setup_ddl() {
        for (ddl, expected) in [
            (
                "CREATE VIEW schema_version AS SELECT 1 AS version",
                "physical table",
            ),
            (
                "CREATE TABLE schema_version(seed INTEGER, version INTEGER GENERATED ALWAYS \
                 AS (CASE WHEN current_database()='memory' THEN 1 ELSE 2 END))",
                "stored column",
            ),
        ] {
            let conn = Connection::open_in_memory().expect("memory");
            conn.execute_batch(ddl).expect("fixture");
            let message = DuckDbHnswBackend::setup_schema(&conn)
                .expect_err("must block setup")
                .to_string();
            assert!(message.contains(expected), "{message}");
            let tables: i64 = conn
                .query_row(
                    "SELECT count(*) FROM information_schema.tables",
                    [],
                    |row| row.get(0),
                )
                .expect("tables");
            assert_eq!(tables, 1, "DDL ran before refusal");
        }
    }

    // A WAL written while an HNSW index was being created cannot be replayed
    // read-only. The producer runs in a child process that exits without
    // checkpointing, which leaves the committed WAL behind.
    fn produce_hnsw_creation_wal(path: &Path) {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "db::duckdb_backend::schema::format_contract_tests::hnsw_wal_producer",
                "--nocapture",
            ])
            .env("CH_WAL_PRODUCER_PATH", path)
            .output()
            .expect("producer subprocess");
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn hnsw_wal_producer() {
        let Some(path) = std::env::var_os("CH_WAL_PRODUCER_PATH") else {
            return;
        };
        let conn = Connection::open(PathBuf::from(path)).expect("producer");
        conn.execute_batch(
            "SET wal_autocheckpoint='1GB';
            CREATE TABLE schema_version(version INTEGER);
            INSERT INTO schema_version VALUES (1);
            INSTALL vss; LOAD vss; SET hnsw_enable_experimental_persistence=true;
            CREATE TABLE vectors(id INTEGER, vec FLOAT[3]);
            INSERT INTO vectors VALUES (0, [0, 0, 0]);
            CHECKPOINT;
            CREATE INDEX hnsw_idx ON vectors USING HNSW(vec);
            INSERT INTO vectors VALUES (1, [1, 1, 1])",
        )
        .expect("HNSW creation WAL");
        std::process::exit(0);
    }

    #[test]
    fn wal_left_by_hnsw_creation_is_refused_without_touching_the_files() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let live = tmp.path().join("chunks.db");
        produce_hnsw_creation_wal(&live);
        assert!(sidecar(&live, ".wal").metadata().expect("WAL").len() > 0);
        assert_open_refused_unchanged(tmp.path(), &live, "format compatibility is unknown");
    }
}
