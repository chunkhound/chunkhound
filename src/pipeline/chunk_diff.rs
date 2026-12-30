//! Chunk diff port (Milestone 3) — a faithful Rust port of Python's
//! `ChunkCacheService.diff_chunks` and `IndexingCoordinator._validate_chunk_sizes`.
//!
//! Realtime batches use this to keep unchanged chunks (and their embeddings)
//! in place when a file is edited, exactly as the Python single-file store
//! path does. Bulk indexing does not use this module.
//!
//! ## Matching rule (pinned from Python, do not approximate)
//!
//! `ChunkCacheService._match_key` identifies a chunk by
//!
//! ```text
//! (normalize_content(code), start_line, end_line, start_byte, end_byte)
//! ```
//!
//! where `normalize_content` converts CRLF/CR line endings to LF and then
//! strips leading and trailing whitespace (`str.strip()`). Matching is
//! one-to-one: each stored chunk matches at most one new chunk. A chunk
//! whose code is identical but whose position moved is therefore deleted and
//! re-added. When duplicates share one key, Python's `diff_chunks` pushes
//! existing chunks in order into a per-key list and pops from the end for
//! each new chunk, so the *last* stored duplicate is the one kept; both
//! sides iterate chunks in the same order (new chunks as parsed, existing
//! chunks ordered by `start_line, start_byte` as
//! `_executor_get_chunks_by_file_id` returns them).

use std::collections::HashMap;

use crate::pipeline::types::NewChunk;
use crate::types::DbChunkEntry;

/// Non-whitespace character limit per chunk (`CASTConfig.max_chunk_size`).
pub(crate) const MAX_CHUNK_SIZE: usize = 1200;
/// Conservative token limit per chunk (`CASTConfig.safe_token_limit`).
pub(crate) const SAFE_TOKEN_LIMIT: usize = 6000;
/// Smallest fragment the emergency splitter shrinks to (`CASTConfig.min_chunk_size`).
pub(crate) const MIN_CHUNK_SIZE: usize = 50;
/// `EMBEDDING_CHARS_PER_TOKEN` in `chunkhound.core.utils.token_utils`.
const EMBEDDING_CHARS_PER_TOKEN: usize = 3;
/// `safe_token_limit * EMBEDDING_CHARS_PER_TOKEN`, the emergency splitter's
/// raw search window in characters.
const RAW_SEARCH_WINDOW: usize = SAFE_TOKEN_LIMIT * EMBEDDING_CHARS_PER_TOKEN;
/// `max_chunk_size * 0.2` (float 240.0; compared with `>` so 240 chars is not long).
const LONG_LINE_THRESHOLD: usize = 240;

/// Outcome of planning a chunk diff for one file.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ChunkDiffPlan {
    /// Indices into the new chunk slice that have no existing match, in order.
    pub added: Vec<usize>,
    /// Existing chunk ids that have no new match, in existing order.
    pub deleted_ids: Vec<i64>,
}

/// Python `str.isspace()` — Unicode `White_Space` plus the four C0 separator
/// controls (`\x1c`..`\x1f`) that Python's `Py_UNICODE_ISSPACE` accepts and
/// Rust's `char::is_whitespace` does not. `normalize_content`'s `str.strip()`
/// and `re.sub(r"\s", ...)` in `ChunkMetrics` both use this predicate.
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Port of `chunkhound.utils.normalization.normalize_content`: CRLF and CR
/// become LF, then leading/trailing Python whitespace is stripped.
pub(crate) fn normalize_content(content: &str) -> String {
    let mut normalized = String::with_capacity(content.len());
    let mut chars = content.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            normalized.push('\n');
        } else {
            normalized.push(c);
        }
    }
    normalized
        .trim_matches(|c: char| py_is_space(c))
        .to_string()
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct MatchKey {
    code: String,
    start_line: Option<i64>,
    end_line: Option<i64>,
    start_byte: Option<i64>,
    end_byte: Option<i64>,
}

fn match_key(
    code: &str,
    start_line: Option<i64>,
    end_line: Option<i64>,
    start_byte: Option<i64>,
    end_byte: Option<i64>,
) -> MatchKey {
    MatchKey {
        code: normalize_content(code),
        start_line,
        end_line,
        start_byte,
        end_byte,
    }
}

fn new_key(chunk: &NewChunk) -> MatchKey {
    match_key(
        &chunk.code,
        chunk.start_line,
        chunk.end_line,
        chunk.start_byte,
        chunk.end_byte,
    )
}

fn existing_key(chunk: &DbChunkEntry) -> MatchKey {
    match_key(
        &chunk.code,
        chunk.start_line,
        chunk.end_line,
        chunk.start_byte,
        chunk.end_byte,
    )
}

/// Port of `ChunkCacheService.diff_chunks`: one-to-one match of new chunks
/// against stored chunks by `(normalized code, position)`.
pub(crate) fn plan_chunk_diff(new_chunks: &[NewChunk], existing: &[DbChunkEntry]) -> ChunkDiffPlan {
    let mut unmatched: HashMap<MatchKey, Vec<usize>> = HashMap::new();
    for (idx, chunk) in existing.iter().enumerate() {
        unmatched.entry(existing_key(chunk)).or_default().push(idx);
    }

    let mut matched = vec![false; existing.len()];
    let mut added = Vec::new();
    for (idx, chunk) in new_chunks.iter().enumerate() {
        let key = new_key(chunk);
        if let Some(indices) = unmatched.get_mut(&key) {
            if let Some(existing_idx) = indices.pop() {
                matched[existing_idx] = true;
                continue;
            }
        }
        added.push(idx);
    }

    let deleted_ids = existing
        .iter()
        .enumerate()
        .filter(|(idx, _)| !matched[*idx])
        .map(|(_, chunk)| chunk.id)
        .collect();

    ChunkDiffPlan { added, deleted_ids }
}

// ── Chunk size validation (Python `_validate_chunk_sizes` + `ChunkSplitter`) ──

fn non_whitespace_chars(slice: &[char]) -> usize {
    slice.iter().filter(|c| !py_is_space(**c)).count()
}

/// Python `ChunkSplitter.estimate_tokens_chunking`: `max(1, len(text) // 3)`
/// over code points, and 0 for empty text. Deliberately *not* the same
/// formula as `crate::embed::estimate_tokens` (UTF-8 byte length
/// `div_ceil(3)`, used for provider batching): this one is Python parity
/// for the splitter's token limit, where Python counts characters with
/// floor division. Named `_chunking` to keep the two from being conflated.
fn estimate_tokens_chunking(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (len / EMBEDDING_CHARS_PER_TOKEN).max(1)
    }
}

fn fits_chars(slice: &[char]) -> bool {
    non_whitespace_chars(slice) <= MAX_CHUNK_SIZE
        && estimate_tokens_chunking(slice.len()) <= SAFE_TOKEN_LIMIT
}

fn fits(content: &str) -> bool {
    // Fast path: byte length <= MAX_CHUNK_SIZE bounds both the char count
    // (hence the non-whitespace count) and the token estimate under their
    // limits, so the common small chunk skips the Vec<char> allocation.
    if content.len() <= MAX_CHUNK_SIZE {
        return true;
    }
    let chars: Vec<char> = content.chars().collect();
    fits_chars(&chars)
}

/// `UniversalChunk` fields the splitter reads, plus the lines it covers.
struct SplitNode {
    name: String,
    content: String,
    start_line: i64,
    end_line: i64,
}

fn compute_end_line(content: &str, start_line: i64) -> i64 {
    let newline_count = content.matches('\n').count() as i64;
    let end_line = if content.ends_with('\n') {
        start_line + newline_count - 1
    } else {
        start_line + newline_count
    };
    start_line.max(end_line)
}

fn recursive_split(node: SplitNode) -> Vec<SplitNode> {
    if fits(&node.content) {
        return vec![node];
    }
    let lines: Vec<String> = node.content.split('\n').map(|s| s.to_string()).collect();
    let has_very_long_lines = lines
        .iter()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0)
        > LONG_LINE_THRESHOLD;
    let line_span = node.end_line - node.start_line;
    if lines.len() <= 2 || has_very_long_lines || line_span < 2 {
        return emergency_split(node);
    }
    split_by_lines_simple(node, &lines)
}

fn split_by_lines_simple(node: SplitNode, lines: &[String]) -> Vec<SplitNode> {
    let mid_point = lines.len() / 2;
    let chunk1_content = lines[..mid_point].join("\n");
    let chunk2_content = lines[mid_point..].join("\n");

    let chunk1_lines = mid_point as i64;
    let chunk1_end_line = node.start_line + chunk1_lines - 1;
    let chunk2_start_line = chunk1_end_line + 1;

    let chunk1_end_line = node.start_line.max(chunk1_end_line.min(node.end_line));
    let chunk2_start_line = (chunk1_end_line + 1).max(chunk2_start_line.min(node.end_line));

    if chunk2_start_line >= node.end_line {
        return emergency_split(node);
    }

    let chunk1 = SplitNode {
        name: format!("{}_part1", node.name),
        content: chunk1_content,
        start_line: node.start_line,
        end_line: chunk1_end_line,
    };
    let chunk2 = SplitNode {
        name: format!("{}_part2", node.name),
        content: chunk2_content,
        start_line: chunk2_start_line,
        end_line: node.end_line,
    };
    let mut out = recursive_split(chunk1);
    out.extend(recursive_split(chunk2));
    out
}

/// Python `text.rfind(split_char, 0, search_end)` over a char slice: the
/// highest index `< search_end` whose char equals `split_char`.
fn rfind_in_prefix(slice: &[char], split_char: char, search_end: usize) -> Option<usize> {
    let upper = search_end.min(slice.len());
    slice[..upper].iter().rposition(|c| *c == split_char)
}

/// `_fitting_prefix_length`: longest prefix of `slice[:upper]` within both limits.
fn fitting_prefix_length(slice: &[char], upper: usize) -> usize {
    let mut low = 0usize;
    let mut high = upper.min(slice.len());
    while low < high {
        let mid = (low + high).div_ceil(2);
        if fits_chars(&slice[..mid]) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

fn emergency_split(node: SplitNode) -> Vec<SplitNode> {
    if fits(&node.content) {
        return vec![node];
    }

    let split_chars = ['\n', ';', '}', '{', ',', ' '];
    let chars: Vec<char> = node.content.chars().collect();
    let total_content_length = chars.len();
    let original_line_span = node.end_line - node.start_line + 1;

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut part_num = 1usize;

    while start < total_content_length {
        let remaining = &chars[start..];
        if fits_chars(remaining) {
            chunks.push(create_split_chunk(
                &node,
                remaining,
                part_num,
                start,
                total_content_length,
                original_line_span,
            ));
            break;
        }

        let mut best_split = 0usize;
        let fit_end = fitting_prefix_length(remaining, RAW_SEARCH_WINDOW);
        for split_char in split_chars {
            if let Some(pos) = rfind_in_prefix(remaining, split_char, fit_end) {
                if pos > best_split && fits_chars(&remaining[..pos + 1]) {
                    best_split = pos + 1;
                    break;
                }
            }
        }

        if best_split == 0 {
            best_split = RAW_SEARCH_WINDOW.min(remaining.len());
            while !fits_chars(&remaining[..best_split]) && best_split > MIN_CHUNK_SIZE {
                best_split /= 2;
            }
            if !fits_chars(&remaining[..best_split]) {
                log::warn!(
                    "chunk '{}' still exceeds size limits after max splitting",
                    node.name
                );
            }
        }

        chunks.push(create_split_chunk(
            &node,
            &remaining[..best_split],
            part_num,
            start,
            total_content_length,
            original_line_span,
        ));
        start += best_split;
        part_num += 1;
    }
    chunks
}

fn create_split_chunk(
    original: &SplitNode,
    content: &[char],
    part_num: usize,
    content_start_pos: usize,
    total_content_length: usize,
    original_line_span: i64,
) -> SplitNode {
    let original_newline_count = original.content.matches('\n').count() as i64;
    let content: String = content.iter().collect();

    let (start_line, end_line) = if original_newline_count < original_line_span {
        let newlines_before = original
            .content
            .chars()
            .take(content_start_pos)
            .filter(|c| *c == '\n')
            .count() as i64;
        let start_line = original.start_line + newlines_before;
        let end_line = compute_end_line(&content, start_line);
        (start_line, end_line)
    } else if total_content_length > 0 {
        let position_ratio = content_start_pos as f64 / total_content_length as f64;
        let content_ratio = content.chars().count() as f64 / total_content_length as f64;
        let line_offset = (position_ratio * original_line_span as f64) as i64;
        let line_span = ((content_ratio * original_line_span as f64) as i64).max(1);
        let start_line = original.start_line + line_offset;
        let end_line = original.end_line.min(start_line + line_span - 1);
        let start_line = start_line.min(original.end_line);
        let end_line = end_line.max(start_line);
        (start_line, end_line)
    } else {
        (original.start_line, original.end_line)
    };

    SplitNode {
        name: format!("{}_part{}", original.name, part_num),
        content: content.trim_end_matches('\n').to_string(),
        start_line,
        end_line,
    }
}

/// Port of `IndexingCoordinator._validate_chunk_sizes`: split any chunk over
/// the non-whitespace or token limit before it is embedded and inserted.
/// Chunks that fit pass through untouched.
pub(crate) fn validate_and_split_chunks(chunks: Vec<NewChunk>) -> Vec<NewChunk> {
    let mut result = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if fits(&chunk.code) {
            result.push(chunk);
            continue;
        }
        let node = SplitNode {
            name: chunk.symbol.clone().unwrap_or_default(),
            content: chunk.code.clone(),
            start_line: chunk.start_line.unwrap_or(1),
            end_line: chunk.end_line.unwrap_or(1),
        };
        for part in recursive_split(node) {
            result.push(NewChunk {
                chunk_type: chunk.chunk_type.clone(),
                symbol: Some(part.name),
                code: part.content,
                start_line: Some(part.start_line),
                end_line: Some(part.end_line),
                // Byte offsets are dropped here, exactly as Python's
                // `universal_to_chunk` does for split parts. Stored split
                // chunks therefore have NULL byte offsets while a freshly
                // parsed oversize chunk carries Some(..), so the two never
                // match in `plan_chunk_diff`: split chunks are re-split and
                // re-embedded on every save. Parity with Python, not a bug.
                start_byte: None,
                end_byte: None,
                language: chunk.language.clone(),
                metadata: chunk.metadata.clone(),
                embed_text: None,
                embedding: None,
                provider: None,
                model: None,
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_chunk(
        code: &str,
        start_line: i64,
        end_line: i64,
        start_byte: Option<i64>,
        end_byte: Option<i64>,
    ) -> NewChunk {
        NewChunk {
            chunk_type: "function".to_string(),
            symbol: Some("f".to_string()),
            code: code.to_string(),
            start_line: Some(start_line),
            end_line: Some(end_line),
            start_byte,
            end_byte,
            language: Some("python".to_string()),
            metadata: None,
            embed_text: None,
            embedding: None,
            provider: None,
            model: None,
        }
    }

    fn existing_chunk(
        id: i64,
        code: &str,
        start_line: i64,
        end_line: i64,
        start_byte: Option<i64>,
        end_byte: Option<i64>,
    ) -> DbChunkEntry {
        DbChunkEntry {
            id,
            file_id: 1,
            code: code.to_string(),
            start_line: Some(start_line),
            end_line: Some(end_line),
            start_byte,
            end_byte,
        }
    }

    #[test]
    fn normalize_content_matches_python_line_endings_and_strip() {
        assert_eq!(normalize_content("a\r\nb\rc\n"), "a\nb\nc");
        assert_eq!(
            normalize_content("  \n\tdef f():\n    pass\n\n"),
            "def f():\n    pass"
        );
        assert_eq!(normalize_content("\u{1c}x\u{1f} "), "x");
        assert_eq!(normalize_content(""), "");
    }

    #[test]
    fn identical_normalized_code_and_position_is_unchanged() {
        let new = vec![new_chunk("def f():\n    return 1", 1, 2, Some(0), Some(20))];
        // Trailing newline / CRLF differences match through normalization.
        let existing = vec![existing_chunk(
            7,
            "def f():\r\n    return 1\r\n\r\n",
            1,
            2,
            Some(0),
            Some(20),
        )];
        let plan = plan_chunk_diff(&new, &existing);
        assert!(plan.added.is_empty());
        assert!(plan.deleted_ids.is_empty());
    }

    #[test]
    fn every_match_key_field_counts() {
        // Changing each single field turns the pair into added + deleted.
        let cases: Vec<(NewChunk, DbChunkEntry)> = vec![
            (
                new_chunk("def f(): return 2", 1, 1, None, None),
                existing_chunk(1, "def f(): return 1", 1, 1, None, None),
            ),
            (
                new_chunk("def f(): return 1", 2, 2, None, None),
                existing_chunk(1, "def f(): return 1", 1, 2, None, None),
            ),
            (
                new_chunk("def f(): return 1", 1, 3, None, None),
                existing_chunk(1, "def f(): return 1", 1, 2, None, None),
            ),
            (
                new_chunk("def f(): return 1", 1, 2, Some(1), None),
                existing_chunk(1, "def f(): return 1", 1, 2, Some(0), None),
            ),
            (
                new_chunk("def f(): return 1", 1, 2, None, Some(9)),
                existing_chunk(1, "def f(): return 1", 1, 2, None, Some(10)),
            ),
        ];
        for (new, existing) in cases {
            let plan = plan_chunk_diff(&[new], &[existing]);
            assert_eq!(plan.added, vec![0]);
            assert_eq!(plan.deleted_ids, vec![1]);
        }
    }

    #[test]
    fn duplicates_match_one_to_one_and_keep_the_last_stored_chunk() {
        let new = vec![
            new_chunk("dup()", 1, 1, None, None),
            new_chunk("dup()", 1, 1, None, None),
        ];
        let existing = vec![
            existing_chunk(10, "dup()", 1, 1, None, None),
            existing_chunk(11, "dup()", 1, 1, None, None),
            existing_chunk(12, "dup()", 1, 1, None, None),
        ];
        let plan = plan_chunk_diff(&new, &existing);
        // Both new chunks matched; the last two stored ids (popped from the
        // end, Python `matches.pop()`) are kept and the first is deleted.
        assert!(plan.added.is_empty());
        assert_eq!(plan.deleted_ids, vec![10]);

        // More new chunks than stored: extras are added.
        let new3 = vec![
            new_chunk("dup()", 1, 1, None, None),
            new_chunk("dup()", 1, 1, None, None),
            new_chunk("dup()", 1, 1, None, None),
        ];
        let two_existing = &existing[..2];
        let plan = plan_chunk_diff(&new3, two_existing);
        assert_eq!(plan.added, vec![2]);
        assert!(plan.deleted_ids.is_empty());
    }

    #[test]
    fn reorder_and_rename_are_add_plus_delete() {
        let existing = vec![
            existing_chunk(1, "def a(): pass", 1, 1, None, None),
            existing_chunk(2, "def b(): pass", 3, 3, None, None),
        ];
        // Reordered: a moved to line 3, b to line 1.
        let reordered = vec![
            new_chunk("def b(): pass", 1, 1, None, None),
            new_chunk("def a(): pass", 3, 3, None, None),
        ];
        let plan = plan_chunk_diff(&reordered, &existing);
        assert_eq!(plan.added, vec![0, 1]);
        assert_eq!(plan.deleted_ids, vec![1, 2]);

        // Renamed: only the renamed chunk changes.
        let renamed = vec![
            new_chunk("def a(): pass", 1, 1, None, None),
            new_chunk("def c(): pass", 3, 3, None, None),
        ];
        let plan = plan_chunk_diff(&renamed, &existing);
        assert_eq!(plan.added, vec![1]);
        assert_eq!(plan.deleted_ids, vec![2]);
    }

    #[test]
    fn empty_new_chunk_list_deletes_everything() {
        let existing = vec![
            existing_chunk(1, "a", 1, 1, None, None),
            existing_chunk(2, "b", 2, 2, None, None),
        ];
        let plan = plan_chunk_diff(&[], &existing);
        assert!(plan.added.is_empty());
        assert_eq!(plan.deleted_ids, vec![1, 2]);
    }

    fn chunk_with_code(code: &str, start_line: i64, end_line: i64) -> NewChunk {
        new_chunk(code, start_line, end_line, None, None)
    }

    #[test]
    fn validate_passes_small_chunks_through_untouched() {
        let chunk = chunk_with_code("def f(): pass", 1, 1);
        let out = validate_and_split_chunks(vec![chunk.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].code, chunk.code);
        assert_eq!(out[0].symbol, chunk.symbol);
        assert_eq!(out[0].start_line, Some(1));
        assert_eq!(out[0].end_line, Some(1));
    }

    #[test]
    fn validate_splits_over_non_whitespace_limit_by_lines() {
        // 20 lines of 100 non-space chars each: 2000 non-ws > 1200.
        let body: String = (0..20)
            .map(|i| format!("x{:099}", i).replace(' ', "y"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(non_whitespace_chars(&body.chars().collect::<Vec<_>>()) > MAX_CHUNK_SIZE);
        let out = validate_and_split_chunks(vec![chunk_with_code(&body, 1, 20)]);
        assert!(out.len() >= 2, "expected split, got {}", out.len());
        assert_eq!(out[0].symbol.as_deref(), Some("f_part1"));
        assert_eq!(out[1].symbol.as_deref(), Some("f_part2"));
        for part in &out {
            assert!(
                fits(&part.code),
                "part still oversized: {}",
                part.code.len()
            );
            assert!(part.start_byte.is_none() && part.end_byte.is_none());
            assert_eq!(part.chunk_type, "function");
            assert_eq!(part.language.as_deref(), Some("python"));
        }
        // Every part is inside the original line range and they don't overlap.
        for pair in out.windows(2) {
            assert!(pair[0].end_line.unwrap() < pair[1].start_line.unwrap());
        }
    }

    #[test]
    fn validate_splits_over_token_limit_even_when_chars_fit() {
        // Whitespace-heavy: few non-ws chars, but > 18000 code points so the
        // token estimate exceeds 6000.
        let code = format!("{}{}", "a", " ".repeat(19_000));
        let chars: Vec<char> = code.chars().collect();
        assert!(non_whitespace_chars(&chars) <= MAX_CHUNK_SIZE);
        assert!(estimate_tokens_chunking(chars.len()) > SAFE_TOKEN_LIMIT);
        let out = validate_and_split_chunks(vec![chunk_with_code(&code, 1, 1)]);
        assert!(out.len() >= 2, "expected split, got {}", out.len());
        for part in &out {
            assert!(fits(&part.code));
        }
    }

    #[test]
    fn validate_emergency_splits_long_single_line() {
        let code = format!("{};", "a".repeat(3000));
        let out = validate_and_split_chunks(vec![chunk_with_code(&code, 1, 1)]);
        assert!(out.len() >= 3, "expected split, got {}", out.len());
        for part in &out {
            assert!(fits(&part.code));
        }
    }
}
