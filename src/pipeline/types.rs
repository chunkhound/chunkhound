//! Pipeline internal types — never exposed to Python directly.
//!
//! These types flow through the parse → embed → store pipeline inside Rust.

use std::path::PathBuf;

/// A single file after being parsed by the Python callback.
#[derive(Debug, Clone)]
pub(crate) struct ParsedFile {
    pub path: PathBuf,
    /// Project-relative DB key, computed by Python's `get_relative_path_safe()`
    /// and supplied via `IndexingPipeline::run()`'s `rel_keys` map — the
    /// single symlink-aware source of truth. Consumed verbatim by
    /// `build_db_batch` instead of being re-derived from `path`.
    pub rel_path: String,
    pub language: Option<String>,
    pub file_size: u64,
    pub mtime: f64,
    pub content_hash: String,
    pub chunks: Vec<NewChunk>,
    pub error: Option<String>,
    /// `None` for a normal successful parse. `Some(reason)` for a file that
    /// was attempted but produced nothing to index (parse error, or zero
    /// chunks with no detected language) — persisted to the DB instead of
    /// dropped, so the diff phase recognizes it as already-checked on future
    /// runs instead of rediscovering and reprocessing it forever.
    pub skip_reason: Option<String>,
    /// True when the parse callback reported a skip token (unknown type,
    /// binary, large structured config, timeout) or the file failed to parse
    /// (both error branches in `parse_one_batch` set this too, so consumers
    /// need no separate `error.is_some()` check). The Python realtime path
    /// never reaches its chunk planner for these, so chunk-diff mode leaves
    /// existing chunks and embeddings untouched (and the differential tests
    /// pin that parity).
    pub keep_existing_chunks: bool,
    /// `None` outside chunk-diff mode. In chunk-diff mode store: `Some(ids)`
    /// with the existing chunk ids the plan found unmatched (deleted before
    /// insert), and `chunks` holds only the added (validated) chunks.
    pub replaced_chunk_ids: Option<Vec<i64>>,
}

/// A chunk from the Python parse callback, before embedding.
#[derive(Debug, Clone)]
pub(crate) struct NewChunk {
    pub chunk_type: String,
    pub symbol: Option<String>,
    pub code: String,
    pub start_line: Option<i64>,
    pub end_line: Option<i64>,
    pub start_byte: Option<i64>,
    pub end_byte: Option<i64>,
    pub language: Option<String>,
    pub metadata: Option<String>,
    pub embed_text: Option<String>,

    // Filled by the embed thread
    pub embedding: Option<Vec<f32>>,
    pub provider: Option<String>,
    pub model: Option<String>,
}
