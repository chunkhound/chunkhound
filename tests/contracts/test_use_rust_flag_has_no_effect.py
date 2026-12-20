"""CHUNKHOUND_USE_RUST is retired: the Rust pipeline always runs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.registry import configure_registry, create_indexing_coordinator


def test_flag_off_no_longer_selects_a_python_pipeline(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "0")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    config = Config(
        target_dir=root,
        database={"provider": "duckdb", "path": tmp_path / "chunks.db"},
        indexing={"include": ["**/*"], "exclude": []},
        embeddings_disabled=True,
    )
    configure_registry(config)

    result = asyncio.run(
        create_indexing_coordinator().process_directory(
            root, patterns=["**/*"], exclude_patterns=[]
        )
    )

    assert result["pipeline"] == "rust", result


def test_flag_module_is_gone() -> None:
    with pytest.raises(ImportError):
        import chunkhound.utils.rust_pipeline_flag  # noqa: F401
