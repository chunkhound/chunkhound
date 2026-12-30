use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub chunk_type: String,
    pub symbol: Option<String>,
    pub code: String,
    pub start_line: Option<i64>,
    pub end_line: Option<i64>,
    pub start_byte: Option<i64>,
    pub end_byte: Option<i64>,
    pub language: Option<String>,
    pub metadata: Option<String>,
    pub embedding: Option<Vec<f32>>,
    pub provider: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub existing_file_id: Option<i64>,
    pub path: String,
    pub mtime: Option<f64>,
    pub size_bytes: Option<i64>,
    pub content_hash: Option<String>,
    pub language: Option<String>,
    /// `None` clears any prior skip marker (written unconditionally on every
    /// upsert, so a file that later parses successfully automatically has
    /// its stale skip_reason overwritten). `Some(reason)` for a file with no
    /// chunks to index (parse error, or unrecognized/empty content).
    pub skip_reason: Option<String>,
    /// `None` keeps the bulk write path: every existing chunk row of this
    /// file is deleted before `chunks` is inserted. `Some(ids)` is chunk-diff
    /// mode (realtime batches, Milestone 3): only those existing chunk ids
    /// (and their embeddings) are deleted; unchanged chunks stay in place
    /// with their embeddings, and `chunks` holds only the added chunks.
    #[serde(default)]
    pub replaced_chunk_ids: Option<Vec<i64>>,
    pub chunks: Vec<ChunkRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbWriterBatch {
    pub files: Vec<FileRecord>,
    pub delete_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchResult {
    pub file_ids: Vec<i64>,
    pub chunks_written: u64,
    pub embeddings_written: u64,
}

/// One existing chunk row, as read by `DbBackend::read_file_chunks` for the
/// realtime chunk-diff plan (Milestone 3). Only the fields the match key
/// uses are loaded; embeddings stay in the database untouched.
#[derive(Debug, Clone)]
pub struct DbChunkEntry {
    pub id: i64,
    pub file_id: i64,
    pub code: String,
    pub start_line: Option<i64>,
    pub end_line: Option<i64>,
    pub start_byte: Option<i64>,
    pub end_byte: Option<i64>,
}

/// Snapshot of a single `files` row, as read from the DB by
/// `DbBackend::read_file_states` (implemented by `DuckDbHnswBackend`) and
/// consumed by the pipeline's diff phase
/// (`pipeline::differ::compute_diff_cancellable`). Shared between the two
/// modules so the `files` table's column shape has exactly one reader.
#[derive(Debug, Clone)]
pub struct DbFileEntry {
    pub id: i64,
    pub path: String,
    pub mtime: Option<f64>, // Unix timestamp; None if modified_time is NULL
    pub size_bytes: Option<i64>, // bytes; None if the `size` column is NULL
    pub content_hash: Option<String>,
}
