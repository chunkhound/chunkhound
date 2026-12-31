"""Differential and integration tests for the Milestone 3 chunk-diff port.

The realtime Rust consumer (Milestone 2) originally replaced every chunk of a
saved file, which re-embedded every chunk on each edit. Milestone 3 ports
Python's ``ChunkCacheService.diff_chunks`` + ``_validate_chunk_sizes`` to Rust
and adds a chunk-diff write path, so a realtime batch keeps unchanged chunks
(and their embeddings) in place.

These tests drive the *same* edit sequence through both implementations and
compare the database:

- the Python single-file store path (``IndexingCoordinator.process_file``,
  which runs ``ChunkCacheService.diff_chunks``), and
- the Rust pipeline with ``chunk_diff=True`` (the exact call the realtime
  consumer's ``_run_batch`` makes) against a real DuckDB database.

They also cover the realtime consumer end to end (native OpenAI adapter
pointed at a loopback server), the chunk-size validation port, and a bulk
regression proving ``chunk_diff=False`` still replaces every chunk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest

# Native-module import policy: skip the whole module at collection time before
# any project import can pull in the compiled extension.
pytest.importorskip("chunkhound_native")


def _native() -> Any:
    """Return the live ``chunkhound_native`` module from sys.modules."""
    return sys.modules["chunkhound_native"]


from chunkhound.core.config.config import Config  # noqa: E402
from chunkhound.core.config.embedding_factory import (  # noqa: E402
    EmbeddingProviderFactory,
)
from chunkhound.core.models.chunk import Chunk  # noqa: E402
from chunkhound.core.types.common import (  # noqa: E402
    ChunkType,
    FileId,
    Language,
    LineNumber,
)
from chunkhound.database_factory import create_services  # noqa: E402
from chunkhound.pipeline_bridge import run_rust_pipeline_sync  # noqa: E402
from chunkhound.providers.database.duckdb_provider import (  # noqa: E402
    DuckDBProvider,
)
from chunkhound.providers.database.serial_executor import (  # noqa: E402
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import (  # noqa: E402
    IndexingCoordinator,
)
from chunkhound.services.realtime.rust_consumer import (  # noqa: E402
    RustRealtimeConsumer,
)
from tests.contracts.mock_embed import (  # noqa: E402
    MOCK_MODEL,
    MOCK_PROVIDER,
    MockEmbeddingProvider,
    embed_texts,
)
from tests.contracts.pipeline_harness import (  # noqa: E402
    default_rust_config,
    loopback_embedding_server,
)

# ── shared fixture content ─────────────────────────────────────────


def fn(name: str, value: str) -> str:
    return f"def {name}():\n    y = '{value}'\n    return y\n"


def join_blocks(*blocks: str) -> str:
    return "\n".join(blocks)


INITIAL = join_blocks(
    fn("alpha", "alpha-v1"), fn("beta", "beta-v1"), fn("gamma", "gamma-v1")
)
INITIAL_CHUNKS = 7

# The same edit sequence run through both paths. The expected numbers are the
# Python path's result (pinned by the differential test below): (chunks after
# edit, embeddings generated for the edit, chunk ids kept from before).
DIFFERENTIAL_SCENARIOS: dict[str, tuple[str, int, int, int]] = {
    "edit_one_function": (
        join_blocks(
            fn("alpha", "alpha-v1"), fn("beta", "beta-v9"), fn("gamma", "gamma-v1")
        ),
        7,
        3,
        4,
    ),
    "add_function": (
        join_blocks(
            fn("alpha", "alpha-v1"),
            fn("beta", "beta-v1"),
            fn("gamma", "gamma-v1"),
            fn("delta", "delta-v1"),
        ),
        9,
        3,
        6,
    ),
    "remove_function": (
        join_blocks(fn("alpha", "alpha-v1"), fn("beta", "beta-v1")),
        5,
        1,
        4,
    ),
    "reorder": (
        join_blocks(
            fn("gamma", "gamma-v1"), fn("beta", "beta-v1"), fn("alpha", "alpha-v1")
        ),
        7,
        5,
        2,
    ),
    "rename": (
        join_blocks(
            fn("alpha", "alpha-v1"), fn("betamax", "beta-v1"), fn("gamma", "gamma-v1")
        ),
        7,
        5,
        2,
    ),
    "whole_file_rewrite": (
        join_blocks(
            "def one():\n    return 111\n", "def two():\n    return 222\n"
        ),
        2,
        2,
        0,
    ),
    "unchanged_resave": (INITIAL, INITIAL_CHUNKS, 0, INITIAL_CHUNKS),
    "becomes_empty": ("", 0, 0, 0),
}

# Eight functions, 17 chunks (the file, and each function and its variable),
# edited with a same-length replacement inside one function so no byte offset
# shifts: only that function's chunks are re-embedded.
LARGE_FILE = "".join(
    f"def func_{i}(x):\n    y = x + {i}\n    return y * {i + 1}\n\n" for i in range(8)
)
LARGE_FILE_EDITED = LARGE_FILE.replace("return y * 4", "return y * 9")

SMALL_CONFIG = json.dumps({"a": 1, "b": [1, 2, 3]})
LARGE_CONFIG = json.dumps({"items": list(range(5000))})  # > 20 KB -> skip token
SMALL_CONFIG_EDITED = json.dumps({"a": 2, "c": 4})


class _CountingEmbeddingProvider(MockEmbeddingProvider):
    """Deterministic mock provider that records every embedded text."""

    def __init__(self) -> None:
        self.embedded_texts: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return await super().embed(texts)

    async def embed_batch(
        self, texts: list[str], batch_size: int | None = None
    ) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return await super().embed_batch(texts, batch_size)

    async def embed_single(self, text: str) -> list[float]:
        self.embedded_texts.append(text)
        return await super().embed_single(text)

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return await super().embed_query(texts)

    async def shutdown(self) -> None:
        return None


@dataclass
class _FakeEmbeddingConfig:
    """Minimal EmbeddingConfig stand-in with a non-Literal mock provider."""

    provider: str = MOCK_PROVIDER
    model: str = MOCK_MODEL
    api_key: Any = None
    base_url: Any = None
    output_dims: Any = None
    client_side_truncation: bool = False
    azure_endpoint: Any = None
    azure_deployment: Any = None
    api_version: Any = None
    ssl_verify: bool = True
    batch_size: int = 200
    max_concurrent_batches: int = 1

    def model_copy(self, update: dict[str, Any] | None = None) -> _FakeEmbeddingConfig:
        data = dict(self.__dict__)
        data.update(update or {})
        return _FakeEmbeddingConfig(**data)


def _rust_pipeline_config() -> SimpleNamespace:
    """Coordinator-shaped config for run_rust_pipeline_sync with the mock provider."""
    return SimpleNamespace(
        indexing=SimpleNamespace(
            max_concurrent=1,
            detect_embedded_sql=True,
            per_file_timeout_seconds=0.0,
            per_file_timeout_min_size_kb=128,
            config_file_size_threshold_kb=20,
            index_unknown_files=False,
            db_batch_size=100,
            mtime_epsilon_seconds=0.01,
        ),
        embedding=_FakeEmbeddingConfig(),
        database=SimpleNamespace(
            max_disk_usage_mb=None, fragmentation_threshold_pct=30.0
        ),
        embeddings_disabled=False,
    )


@dataclass
class _Step:
    """Database + embedding-call state captured after one index operation."""

    rows: list[tuple[Any, ...]]
    embeddings: dict[int, tuple[float, ...]]
    embed_count: int

    @property
    def chunk_keys(self) -> Counter:
        return Counter(_chunk_key(row) for row in self.rows)

    def ids_by_key(self) -> dict[tuple[Any, ...], int]:
        return {_chunk_key(row): row[0] for row in self.rows}

    def kept_keys_from(self, previous: _Step) -> set[tuple[Any, ...]]:
        previous_rows = {row[0]: row for row in previous.rows}
        return {
            _chunk_key(row)
            for row in self.rows
            if row[0] in previous_rows
            and _chunk_key(previous_rows[row[0]]) == _chunk_key(row)
        }


def _chunk_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    # row = (id, path, chunk_type, symbol, code, start_line, end_line,
    #        start_byte, end_byte, language)
    # `metadata` is deliberately excluded: the pre-M3 Rust pipeline drops the
    # parse callback's metadata dicts (Python stores them as JSON), which is
    # unrelated to the chunk diff under test.
    return (row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9])


def _snapshot(
    db_path: Path,
) -> tuple[list[tuple[Any, ...]], dict[int, tuple[float, ...]]]:
    con = duckdb.connect(str(db_path))
    try:
        tables = [
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables"
            ).fetchall()
        ]
        rows = con.execute(
            """
            SELECT c.id, f.path, c.chunk_type, c.symbol, c.code, c.start_line,
                   c.end_line, c.start_byte, c.end_byte, c.language
            FROM chunks c JOIN files f ON f.id = c.file_id
            ORDER BY f.path, c.start_line, c.start_byte, c.code, c.id
            """
        ).fetchall()
        embeddings: dict[int, tuple[float, ...]] = {}
        for table in tables:
            if table.startswith("embeddings_"):
                for chunk_id, vector in con.execute(
                    f'SELECT chunk_id, embedding FROM "{table}"'
                ).fetchall():
                    embeddings[int(chunk_id)] = tuple(float(v) for v in vector)
        return [tuple(r) for r in rows], embeddings
    finally:
        con.close()


def _assert_embedding_integrity(
    rows: list[tuple[Any, ...]], embeddings: dict[int, tuple[float, ...]]
) -> None:
    chunk_ids = {row[0] for row in rows}
    assert set(embeddings) == chunk_ids, (
        "every chunk must have exactly one embedding row and no embedding may "
        f"be orphaned (chunks={len(chunk_ids)}, embeddings={len(embeddings)})"
    )


class _PythonPath:
    """The Python single-file store path (ChunkCacheService.diff_chunks)."""

    def __init__(self, root: Path, db_dir: Path) -> None:
        self.root = root
        self.db_path = db_dir / "chunks.db"
        db_dir.mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        self.provider = DuckDBProvider(db_path=self.db_path, base_directory=root)
        self.provider.connect()
        self.embedder = _CountingEmbeddingProvider()
        config = Config(
            target_dir=root,
            database={"path": str(db_dir), "provider": "duckdb"},
            indexing={"include": ["*.py", "*.json"], "exclude": []},
            embeddings_disabled=False,
        )
        self.coordinator = IndexingCoordinator(
            self.provider, root, embedding_provider=self.embedder, config=config
        )

    def index(self, rel_paths: list[str]) -> _Step:
        self.embedder.embedded_texts.clear()
        for rel in rel_paths:
            asyncio.run(self.coordinator.process_file(self.root / rel))
        rows, embeddings = _snapshot(self.db_path)
        _assert_embedding_integrity(rows, embeddings)
        return _Step(rows, embeddings, len(self.embedder.embedded_texts))

    def close(self) -> None:
        self.provider.disconnect()


class _RustPath:
    """The Rust pipeline in chunk-diff mode (what the realtime consumer runs)."""

    def __init__(
        self,
        root: Path,
        db_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        chunk_diff: bool = True,
    ) -> None:
        self.root = root
        self.db_path = db_dir / "chunks.db"
        self.chunk_diff = chunk_diff
        db_dir.mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        self.embedder = _CountingEmbeddingProvider()
        self.config = _rust_pipeline_config()
        monkeypatch.setattr(
            EmbeddingProviderFactory,
            "create_provider",
            staticmethod(lambda cfg: self.embedder),
        )

    def index(self, rel_paths: list[str]) -> _Step:
        self.embedder.embedded_texts.clear()
        report = run_rust_pipeline_sync(
            [(self.root / rel, None) for rel in rel_paths],
            db_path=self.db_path,
            project_root=self.root,
            cleanup_scope=None,
            force_reindex=False,
            skip_embeddings=False,
            do_cleanup=False,
            chunk_diff=self.chunk_diff,
            config=self.config,
        )
        assert report["errors"] == [], report["errors"]
        rows, embeddings = _snapshot(self.db_path)
        _assert_embedding_integrity(rows, embeddings)
        return _Step(rows, embeddings, len(self.embedder.embedded_texts))


def _write(root: Path, rel: str, content: str, mtime: float) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


class _DifferentialScenario:
    """Runs one edit sequence through both paths and compares each step."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        initial_files: dict[str, str],
    ) -> None:
        self.py = _PythonPath(tmp_path / "py_root", tmp_path / "py_db")
        self.rs = _RustPath(tmp_path / "rs_root", tmp_path / "rs_db", monkeypatch)
        self.mtime = 1_700_000_000.0
        for rel, content in initial_files.items():
            _write(self.py.root, rel, content, self.mtime)
            _write(self.rs.root, rel, content, self.mtime)
        self.previous_py = self.py.index(list(initial_files))
        self.previous_rs = self.rs.index(list(initial_files))
        self._assert_steps_match(self.previous_py, self.previous_rs, label="initial")

    def edit(self, rel: str, content: str) -> tuple[_Step, _Step]:
        self.mtime += 5.0
        _write(self.py.root, rel, content, self.mtime)
        _write(self.rs.root, rel, content, self.mtime)
        py_step = self.py.index([rel])
        rs_step = self.rs.index([rel])
        self._assert_steps_match(py_step, rs_step, label=f"edit {rel}")
        kept_py = py_step.kept_keys_from(self.previous_py)
        kept_rs = rs_step.kept_keys_from(self.previous_rs)
        assert kept_py == kept_rs, {
            "kept_by_python_only": kept_py - kept_rs,
            "kept_by_rust_only": kept_rs - kept_py,
        }
        self.kept_py = kept_py
        self.kept_rs = kept_rs
        for step, previous in (
            (py_step, self.previous_py),
            (rs_step, self.previous_rs),
        ):
            # Chunks kept across the edit keep their original embedding bytes.
            previous_by_id = {r[0]: r for r in previous.rows}
            for row in step.rows:
                prev_row = previous_by_id.get(row[0])
                if prev_row is not None and _chunk_key(prev_row) == _chunk_key(row):
                    assert step.embeddings[row[0]] == previous.embeddings[row[0]]
        self.previous_py = py_step
        self.previous_rs = rs_step
        return py_step, rs_step

    @staticmethod
    def _assert_steps_match(py_step: _Step, rs_step: _Step, *, label: str) -> None:
        assert py_step.chunk_keys == rs_step.chunk_keys, (
            f"{label}: chunk sets differ\n"
            f"  only python: {py_step.chunk_keys - rs_step.chunk_keys}\n"
            f"  only rust:   {rs_step.chunk_keys - py_step.chunk_keys}"
        )
        assert py_step.embed_count == rs_step.embed_count, (
            f"{label}: embeddings generated differ: "
            f"python={py_step.embed_count} rust={rs_step.embed_count}"
        )

    def close(self) -> None:
        self.py.close()


# ── differential tests ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "scenario_name",
    list(DIFFERENTIAL_SCENARIOS),
)
def test_differential_edit_sequences_match_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario_name: str
) -> None:
    content, expected_chunks, expected_embeds, expected_kept = DIFFERENTIAL_SCENARIOS[
        scenario_name
    ]
    scenario = _DifferentialScenario(
        tmp_path, monkeypatch, {"mod.py": INITIAL}
    )
    try:
        assert len(scenario.previous_py.rows) == INITIAL_CHUNKS
        assert scenario.previous_py.embed_count == INITIAL_CHUNKS
        assert scenario.previous_rs.embed_count == INITIAL_CHUNKS

        py_step, rs_step = scenario.edit("mod.py", content)

        # Pinned Python-path expectations (the differential oracle), matched by
        # the Rust chunk-diff path chunk-for-chunk.
        assert len(py_step.rows) == expected_chunks
        assert py_step.embed_count == expected_embeds
        assert len(scenario.kept_py) == expected_kept
        assert len(rs_step.rows) == expected_chunks
        assert rs_step.embed_count == expected_embeds
        assert len(scenario.kept_rs) == expected_kept
        assert scenario.kept_py == scenario.kept_rs
    finally:
        scenario.close()


def test_differential_skipped_file_keeps_existing_chunks_like_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parse skip leaves the existing chunks in place on both paths.

    The Python realtime path never enters its chunk planner for a parser skip
    token: it records a skip row and leaves the existing chunks and embeddings
    untouched. The Rust chunk-diff path matches that (verified here), and the
    file can be edited back below the threshold afterwards.
    """
    scenario = _DifferentialScenario(
        tmp_path, monkeypatch, {"config.json": SMALL_CONFIG}
    )
    try:
        initial = scenario.previous_py
        assert len(initial.rows) >= 1

        # Grow past config_file_size_threshold_kb -> parser skip token.
        skip_py, skip_rs = scenario.edit("config.json", LARGE_CONFIG)
        assert skip_py.chunk_keys == initial.chunk_keys
        assert skip_rs.chunk_keys == initial.chunk_keys
        assert skip_py.embed_count == 0
        assert skip_rs.embed_count == 0
        # Both paths also record the skip row (hash NULL + skip_reason) while
        # leaving the chunks in place — that upsert is what makes change
        # detection bypass the file next run (Python `record_skipped_file`).
        for db_path in (scenario.py.db_path, scenario.rs.db_path):
            con = duckdb.connect(str(db_path))
            try:
                row = con.execute(
                    "SELECT content_hash, skip_reason FROM files "
                    "WHERE path = 'config.json'"
                ).fetchone()
            finally:
                con.close()
            assert row == (None, "large_config_file"), (db_path, row)
        assert scenario.kept_py == scenario.kept_rs == {
            _chunk_key(row) for row in initial.rows
        }

        # Recovering with a small edited config still diffs against the kept chunks.
        recover_py, recover_rs = scenario.edit("config.json", SMALL_CONFIG_EDITED)
        assert recover_py.chunk_keys == recover_rs.chunk_keys
        assert recover_py.embed_count == recover_rs.embed_count
        assert len(recover_py.rows) >= 1
    finally:
        scenario.close()


def test_editing_one_function_in_large_file_reembeds_only_changed_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = _DifferentialScenario(
        tmp_path, monkeypatch, {"large.py": LARGE_FILE}
    )
    try:
        initial = scenario.previous_py
        assert len(initial.rows) == 17
        assert initial.embed_count == 17

        py_step, rs_step = scenario.edit("large.py", LARGE_FILE_EDITED)
        # Same-length edit inside one function: only that function's chunk and
        # the file chunk change, so just 2 embeddings are generated out of 17
        # chunks (Python baseline; the Rust path matches).
        assert py_step.embed_count == 2
        assert rs_step.embed_count == 2
        assert len(py_step.rows) == 17
        assert len(rs_step.rows) == 17
        assert len(scenario.kept_py) == len(scenario.kept_rs) == 15
    finally:
        scenario.close()


# ── chunk size validation differential ─────────────────────────────


def _oversized_cases() -> list[tuple[str, str, int]]:
    long_lines = "\n".join(
        f"x{i:02d}" + "a" * 97 for i in range(20)
    )  # 20 lines x 100 chars, line span 20
    return [
        ("line_split", long_lines, 20),
        ("emergency_single_line", "a" * 3000 + ";", 1),
        ("token_limit_whitespace", "a" + " " * 19000, 1),
    ]


@pytest.mark.parametrize(
    "case_name,code,end_line",
    _oversized_cases(),
    ids=[name for name, _, _ in _oversized_cases()],
)
def test_chunk_size_validation_matches_python_splitter(
    tmp_path: Path, case_name: str, code: str, end_line: int
) -> None:
    """The Rust validation port splits exactly like Python `_validate_chunk_sizes`."""
    # Python oracle: run the real Python validator on a raw Chunk.
    py_root = tmp_path / "py_root"
    py_root.mkdir()
    py_db_dir = tmp_path / "py_db"
    py_db_dir.mkdir()
    py_provider = DuckDBProvider(
        db_path=py_db_dir / "chunks.db", base_directory=py_root
    )
    py_provider.connect()
    try:
        coordinator = IndexingCoordinator(py_provider, py_root)
        raw = Chunk(
            symbol="big",
            start_line=LineNumber(1),
            end_line=LineNumber(end_line),
            code=code,
            chunk_type=ChunkType.FUNCTION,
            file_id=FileId(0),
            language=Language.PYTHON,
        )
        expected = coordinator._validate_chunk_sizes([raw])
    finally:
        py_provider.disconnect()
    assert len(expected) > 1, "fixture chunk must actually be split"

    # Rust side: custom parse callback feeds the same oversized chunk dict.
    rs_root = tmp_path / "rs_root"
    rs_root.mkdir()
    target = rs_root / "big.py"
    target.write_text("placeholder\n")
    rs_db_dir = tmp_path / "rs_db"
    rs_db_dir.mkdir()
    chunk_dict = {
        "chunk_type": "function",
        "symbol": "big",
        "code": code,
        "start_line": 1,
        "end_line": end_line,
        "language": "python",
    }

    def fake_parse_batch(
        file_paths: list[str], parse_config: Any = None
    ) -> list[tuple[str, list[dict[str, Any]], None, None]]:
        return [("python", [dict(chunk_dict)], None, None) for _ in file_paths]

    pipeline = _native().IndexingPipeline(
        default_rust_config(
            rs_db_dir,
            skip_embeddings=True,
            embedding_provider="",
            embedding_model="",
            parse_thread_pool_size=1,
            chunk_diff=True,
        )
    )
    report = pipeline.run(
        files=[(str(target), "big.py")],
        parse_batch_callback=fake_parse_batch,
        embed_batch_callback=None,
        progress_callback=None,
        incremental=False,
    )
    assert list(report.errors) == []

    con = duckdb.connect(str(rs_db_dir / "chunks.db"))
    try:
        rust_rows = con.execute(
            "SELECT chunk_type, symbol, code, start_line, end_line, start_byte, "
            "end_byte, language FROM chunks ORDER BY id"
        ).fetchall()
    finally:
        con.close()

    py_rows = [
        (
            c.chunk_type.value,
            c.symbol,
            c.code,
            int(c.start_line),
            int(c.end_line),
            c.start_byte,
            c.end_byte,
            c.language.value,
        )
        for c in expected
    ]
    assert len(rust_rows) == len(py_rows)
    assert Counter(rust_rows) == Counter(py_rows), case_name


# ── bulk regression ────────────────────────────────────────────────


def test_bulk_path_still_replaces_every_chunk_and_reembeds_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`chunk_diff=False` (bulk) keeps the pre-M3 replace-all behavior."""
    scenario = _DifferentialScenario(
        tmp_path, monkeypatch, {"mod.py": INITIAL}
    )
    try:
        # Contrast: chunk_diff mode keeps unchanged rows and embeds only 3.
        _py_step, rs_step = scenario.edit(
            "mod.py", INITIAL.replace("'beta-v1'", "'beta-v9'")
        )
        assert rs_step.embed_count == 3
        assert len(scenario.kept_rs) == 4

        # A second Rust path runs the bulk default (chunk_diff=False) on the
        # same content in its own DB. Created after the scenario edit so its
        # embedding-factory patch does not intercept the scenario's runs.
        bulk = _RustPath(
            tmp_path / "bulk_root",
            tmp_path / "bulk_db",
            monkeypatch,
            chunk_diff=False,
        )
        _write(bulk.root, "mod.py", INITIAL, 1_700_000_010.0)
        bulk_initial = bulk.index(["mod.py"])
        assert len(bulk_initial.rows) == INITIAL_CHUNKS
        initial_ids = {row[0] for row in bulk_initial.rows}

        _write(
            bulk.root,
            "mod.py",
            INITIAL.replace("'beta-v1'", "'beta-v9'"),
            1_700_000_020.0,
        )
        bulk_edited = bulk.index(["mod.py"])

        # Same length edit, but bulk replaces every chunk row and re-embeds all.
        assert len(bulk_edited.rows) == INITIAL_CHUNKS
        assert bulk_edited.embed_count == INITIAL_CHUNKS
        assert not ({row[0] for row in bulk_edited.rows} & initial_ids)
        _assert_embedding_integrity(bulk_edited.rows, bulk_edited.embeddings)
    finally:
        scenario.close()


# ── realtime consumer end-to-end (native OpenAI adapter + loopback) ─


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 60.0,
    interval: float = 0.05,
    message: str = "condition",
) -> None:
    # Poll on the actual condition (not a fixed sleep): the timeout is only
    # a cap for a genuine hang, the 50ms interval just bounds CPU spin. The
    # generous cap absorbs slow Windows CI scheduling. Transient DB-lock
    # errors (the serial executor's unavailable error, or a raw DuckDB
    # IOException while the writer holds the file) mean "not yet", not
    # failure; anything else propagates.
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except (DatabaseTemporarilyUnavailableError, duckdb.IOException) as error:
            last_error = error
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {message} (last error: {last_error})")


def test_realtime_consumer_end_to_end_edits_reembed_only_changed_chunks(
    tmp_path: Path,
) -> None:
    """Real consumer + real handover + native OpenAI adapter over loopback."""
    root = tmp_path / "project"
    root.mkdir()
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    target = root / "large.py"
    target.write_text(LARGE_FILE, encoding="utf-8")

    def respond(handler: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
        inputs = body["input"]
        if isinstance(inputs, str):
            inputs = [inputs]
        # Deterministic 8-dim vectors derived from the text, response order
        # intentionally reversed so the adapter must reorder by index.
        vectors = embed_texts(inputs)
        payload = {
            "data": [
                {"index": index, "embedding": vector}
                for index, vector in reversed(list(enumerate(vectors)))
            ],
            "model": body.get("model", "text-embedding-3-small"),
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
        encoded = json.dumps(payload).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(encoded)))
        handler.end_headers()
        handler.wfile.write(encoded)

    def embedded_count(requests: list[dict[str, Any]]) -> int:
        total = 0
        for body in requests:
            inputs = body["input"]
            total += 1 if isinstance(inputs, str) else len(inputs)
        return total

    with loopback_embedding_server(respond) as (base_url, requests):
        config = Config(
            target_dir=root,
            database={"path": str(db_dir), "provider": "duckdb"},
            indexing={
                "include": ["*.py"],
                "exclude": [],
                "realtime_backend": "watchdog",
                "realtime_consumer": "rust",
            },
            embedding={
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "loopback-test-key",
                "base_url": base_url,
            },
            embeddings_disabled=False,
        )
        services = create_services(config.database.path, config)
        provider = services.provider
        provider.connect()
        consumer = RustRealtimeConsumer(
            services=services,
            config=config,
            project_root=root,
            max_files=100,
            max_wait_seconds=0.5,
            poll_interval_seconds=0.02,
        )

        def current_chunks() -> list[dict[str, Any]]:
            row = provider.get_file_by_path(str(target))
            if row is None:
                return []
            return provider.get_chunks_by_file_id(row["id"], as_model=False)

        consumer.start()
        try:
            consumer.submit_event("created", str(target))
            _wait_until(
                lambda: len(current_chunks()) == 17,
                message="initial batch",
            )
            _wait_until(
                lambda: consumer.status().get("state") not in ("running", "releasing"),
                message="consumer idle after initial batch",
            )
            initial_requests = embedded_count(requests)
            row = provider.get_file_by_path(str(target))
            assert row is not None
            initial_chunks = provider.get_chunks_by_file_id(row["id"], as_model=False)
            assert len(initial_chunks) == 17
            assert initial_requests == 17
            initial_ids = {int(c["id"]) for c in initial_chunks}

            # Same-length edit inside one function -> only 2 chunks change.
            target.write_text(LARGE_FILE_EDITED, encoding="utf-8")
            now = time.time() + 5.0
            os.utime(target, (now, now))
            consumer.submit_event("modified", str(target))
            _wait_until(
                lambda: any("y * 9" in c["code"] for c in current_chunks()),
                message="edited batch",
            )
            _wait_until(
                lambda: consumer.status().get("state") not in ("running", "releasing"),
                message="consumer idle after edited batch",
            )
            after_chunks = provider.get_chunks_by_file_id(row["id"], as_model=False)
            edited_requests = embedded_count(requests) - initial_requests

            assert len(after_chunks) == 17
            after_ids = {int(c["id"]) for c in after_chunks}
            kept_ids = initial_ids & after_ids
            assert edited_requests == 2, (
                f"editing one function must embed only its changed chunks, "
                f"got {edited_requests} embeddings"
            )
            assert len(kept_ids) >= 15, (
                "unchanged chunks must keep their rows/embeddings; kept "
                f"{len(kept_ids)}/17"
            )
        finally:
            consumer.stop()
            try:
                provider.disconnect()
            except Exception:
                # Cleanup must not mask the test's own result, but a failed
                # disconnect can leave the DB file locked for later checks —
                # log it instead of silently swallowing it.
                logging.getLogger(__name__).warning(
                    "provider.disconnect() failed during cleanup; "
                    "the database file may stay locked",
                    exc_info=True,
                )

    # Offline DB check: every chunk (kept + new) has exactly one embedding row,
    # and the kept chunk ids are the same rows that existed before the edit.
    con = duckdb.connect(str(db_dir / "chunks.db"))
    try:
        chunk_ids = {r[0] for r in con.execute("SELECT id FROM chunks").fetchall()}
        embedding_ids = {
            r[0] for r in con.execute("SELECT chunk_id FROM embeddings_8").fetchall()
        }
    finally:
        con.close()
    assert chunk_ids == embedding_ids
    assert len(kept_ids) >= 15
