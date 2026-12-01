//! Index-format inspection. Runs before recovery or setup DDL touches a file.

use std::path::{Path, PathBuf};

use duckdb::{Config, Connection};

use super::DuckDbHnswBackend;
use crate::error::DbError;

// Kept equal to chunkhound/core/index_format.py by native/Python contract tests.
pub(super) const INDEX_FORMAT_VERSION: i64 = 1;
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

/// Lock and permission failures are real operating conditions, not format
/// unknowns: callers (e.g. the CLI lock-conflict handling) match on their text.
fn is_lock_or_permission_error(error: &duckdb::Error) -> bool {
    let message = error.to_string().to_lowercase();
    [
        "could not set lock",
        "conflicting lock",
        "being used by another process",
        "permission denied",
    ]
    .iter()
    .any(|marker| message.contains(marker))
}

fn unknown_format(error: DbError) -> DbError {
    match error {
        DbError::DuckDb(inner) if !is_lock_or_permission_error(&inner) => {
            DbError::Other(INSPECTION_FAILED.into())
        }
        other => other,
    }
}

fn attach_read_only(conn: &Connection, path: &Path) -> Result<(), DbError> {
    let escaped = path
        .to_str()
        .ok_or_else(|| DbError::Other(INSPECTION_FAILED.into()))?
        .replace('\'', "''");
    conn.execute_batch(&format!("ATTACH '{escaped}' AS inspected (READ_ONLY)"))?;
    Ok(())
}

fn inspection_connection() -> Result<Connection, DbError> {
    let flags = Config::default()
        .with("autoinstall_known_extensions", "false")?
        .with("autoload_known_extensions", "false")?
        .with("temp_directory", "")?;
    Ok(Connection::open_in_memory_with_flags(flags)?)
}

impl DuckDbHnswBackend {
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
            // Match DuckDB's ASCII case-insensitive identifier resolution.
            // Use direct engine primitives: even system.information_schema
            // views expand caller-resolved helpers.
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
            let mut version = LEGACY_INDEX_FORMAT_VERSION;
            if present != 0 {
                // is_generated is unset in DuckDB's column catalog; defaults
                // also contain generated expressions. Inspect canonical DDL
                // without evaluating publisher-defined columns. Quoted
                // identifiers/literals are stripped first, so ordinary
                // defaults containing DDL words remain supported.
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
                // Only plain integer columns are valid metadata: DuckDB/Rust
                // coercions would otherwise accept booleans, decimals,
                // numeric strings, or UNION wrappers.
                let mut stmt = conn.prepare(&format!(
                    "SELECT system.main.typeof(version), CAST(version AS VARCHAR) FROM {table}"
                ))?;
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    let kind: String = row.get(0)?;
                    let stored: Option<String> = row.get(1)?;
                    let value = stored.and_then(|value| value.parse::<i64>().ok());
                    let integer =
                        matches!(kind.as_str(), "TINYINT" | "SMALLINT" | "INTEGER" | "BIGINT");
                    match value {
                        Some(value) if integer && value >= 1 => version = version.max(value),
                        _ => return Err(DbError::Other("Invalid stored index format".into())),
                    }
                }
            }
            if version != INDEX_FORMAT_VERSION {
                return Err(DbError::Other(
                    "Unsupported index format; upgrade ChunkHound or rebuild".into(),
                ));
            }
            Ok(())
        };
        inspect().map_err(unknown_format)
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
            let inspected = Self::inspect_candidate(&path).map_err(unknown_format);
            match inspected {
                Err(DbError::Other(message))
                    if message == INSPECTION_FAILED
                        && suffix == ".compact"
                        && Self::compact_is_discardable_partial_copy(live) => {}
                other => other?,
            }
        }
        Ok(())
    }

    /// A phase-1 crash leaves a partial `.compact` beside a healthy live file;
    /// recovery discards it, so being unreadable is expected, not a format
    /// unknown. The live file was already inspected earlier in the preflight.
    fn compact_is_discardable_partial_copy(live: &Path) -> bool {
        let mut intent = live.as_os_str().to_os_string();
        intent.push(".swap_intent");
        let phase = std::fs::read_to_string(PathBuf::from(intent)).unwrap_or_default();
        matches!(phase.trim(), "pre-swap" | "phase1") && !Self::is_missing_or_empty(live)
    }

    fn inspect_candidate(path: &Path) -> Result<(), DbError> {
        let conn = inspection_connection()?;
        match attach_read_only(&conn, path) {
            Ok(()) => return Self::check_catalog_index_format(&conn, true),
            Err(DbError::DuckDb(error)) if !is_lock_or_permission_error(&error) => {}
            Err(other) => return Err(other),
        }
        // A plain attach failed. Only a WAL needing an extension to replay
        // justifies loading VSS; otherwise the file is not inspectable.
        let mut wal = path.as_os_str().to_os_string();
        wal.push(".wal");
        if !PathBuf::from(wal)
            .try_exists()
            .map_err(|_| DbError::Other(INSPECTION_FAILED.into()))?
        {
            return Err(DbError::Other(INSPECTION_FAILED.into()));
        }
        // Never call try_load_vss here: it INSTALLs and swallows failures.
        let conn = inspection_connection()?;
        conn.execute_batch("LOAD vss; SET hnsw_enable_experimental_persistence=true")
            .map_err(|_| DbError::Other(WAL_VSS_UNAVAILABLE.into()))?;
        attach_read_only(&conn, path)?;
        Self::check_catalog_index_format(&conn, true)
    }
}

#[cfg(test)]
mod format_contract_tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::*;
    use crate::db::duckdb_backend::test_support::{config, snapshot_files};
    use crate::db::DbBackend;

    const CANDIDATES: [&str; 5] = ["", ".compact_backup", ".compact_new", ".old", ".compact"];

    fn sidecar(path: &Path, suffix: &str) -> PathBuf {
        let mut name = path.as_os_str().to_os_string();
        name.push(suffix);
        PathBuf::from(name)
    }

    fn database_with_version(path: &Path, version: i64) {
        let conn = Connection::open(path).expect("fixture connection");
        conn.execute_batch("CREATE TABLE schema_version(version BIGINT, description VARCHAR)")
            .expect("metadata table");
        conn.execute("INSERT INTO schema_version(version) VALUES (?)", [version])
            .expect("metadata row");
    }

    fn assert_open_refused_unchanged(root: &Path, live: &Path, expected: &str) {
        // The lease creates its stable coordination file; include it in the baseline.
        drop(crate::database_coordination::lease::acquire_shared(live).expect("primary lease"));
        let before = snapshot_files(root);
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
        assert_eq!(
            snapshot_files(root),
            before,
            "refusal changed the original files"
        );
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

    // DuckDB file locks are per process, so the writer runs in a child that
    // keeps the database open until its stdin closes.
    #[test]
    fn lock_holder() {
        let Some(path) = std::env::var_os("CH_LOCK_HOLDER_PATH") else {
            return;
        };
        let _conn = Connection::open(PathBuf::from(path)).expect("holder");
        println!("locked");
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }

    #[test]
    fn lock_held_elsewhere_is_reported_as_a_lock_not_an_unknown_format() {
        use std::io::{BufRead, BufReader};
        use std::process::Stdio;

        let tmp = tempfile::tempdir().expect("tempdir");
        let live = tmp.path().join("chunks.db");
        database_with_version(&live, INDEX_FORMAT_VERSION);
        let mut holder = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "db::duckdb_backend::format::format_contract_tests::lock_holder",
                "--nocapture",
            ])
            .env("CH_LOCK_HOLDER_PATH", &live)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("lock holder");
        let mut lines = BufReader::new(holder.stdout.take().expect("stdout")).lines();
        while lines.next().expect("holder output").expect("line") != "locked" {}
        let result = DuckDbHnswBackend::preflight_index_formats(&live);
        drop(holder.stdin.take());
        holder.wait().expect("holder exit");
        let message = result
            .expect_err("locked file cannot be inspected")
            .to_string();
        assert!(
            !message.contains("format compatibility is unknown"),
            "{message}"
        );
    }

    #[test]
    fn unreadable_candidate_is_refused_not_treated_as_legacy() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let live = tmp.path().join("chunks.db");
        database_with_version(&live, INDEX_FORMAT_VERSION);
        std::fs::write(sidecar(&live, ".old"), b"unreadable bytes").expect("candidate");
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
        // The lease creates its stable coordination file; include it in the baseline.
        drop(crate::database_coordination::lease::acquire_shared(&live).expect("primary lease"));
        let before = snapshot_files(tmp.path());
        let backend = DuckDbHnswBackend::new(config(live.to_string_lossy().into_owned()));
        assert!(backend.read_file_states().is_err());
        assert_eq!(
            snapshot_files(tmp.path()),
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
    fn produce_hnsw_creation_wal(path: &Path) -> bool {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "db::duckdb_backend::format::format_contract_tests::hnsw_wal_producer",
                "--nocapture",
            ])
            .env("CH_WAL_PRODUCER_PATH", path)
            .output()
            .expect("producer subprocess");
        if output.status.code() == Some(3) {
            return false;
        }
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }

    #[test]
    fn hnsw_wal_producer() {
        let Some(path) = std::env::var_os("CH_WAL_PRODUCER_PATH") else {
            return;
        };
        let conn = Connection::open(PathBuf::from(path)).expect("producer");
        // Exit code 3 tells the parent that VSS is unavailable (e.g. offline).
        if conn.execute_batch("INSTALL vss; LOAD vss").is_err() {
            std::process::exit(3);
        }
        conn.execute_batch(
            "SET wal_autocheckpoint='1GB';
            CREATE TABLE schema_version(version INTEGER);
            INSERT INTO schema_version VALUES (1);
            SET hnsw_enable_experimental_persistence=true;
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
        if !produce_hnsw_creation_wal(&live) {
            eprintln!("skipped: DuckDB VSS extension is not installable here");
            return;
        }
        assert!(sidecar(&live, ".wal").metadata().expect("WAL").len() > 0);
        // Even with VSS loaded, a read-only attach cannot replay the HNSW
        // creation WAL: refused as uninspectable, not as a missing extension.
        assert_open_refused_unchanged(tmp.path(), &live, "Some healthy WALs require writes");
    }
}
