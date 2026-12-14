import pytest
from pathlib import Path

try:
    from chunkhound_native import scan_files as _scan_files
    _RUST_AVAILABLE = True
except (ImportError, AttributeError):
    _scan_files = None
    _RUST_AVAILABLE = False

requires_rust = pytest.mark.skipif(not _RUST_AVAILABLE, reason="Rust extension not built")


@requires_rust
def test_anchored_include_keeps_a_heavy_dir_subtree(tmp_path):
    """An include pattern anchoring into a HEAVY_DIRS name keeps that subtree.

    The skip list is by name only, so it must not swallow a subtree the caller
    explicitly asked for. Before the Phase 6 cutover the fast path declined to the
    Python fallback in that case; the fallback is gone, so the skip list itself is
    anchor-aware.
    """
    import chunkhound.utils.file_patterns as fp

    pkg = tmp_path / "node_modules" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "dep.ts").write_text("export const x = 1")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.ts").write_text("export const y = 2")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "bundle.ts").write_text("export const z = 3")

    def rel(patterns):
        files, _ = fp.walk_directory_tree(tmp_path, tmp_path, patterns, [], {})
        return sorted(p.relative_to(tmp_path).as_posix() for p in files)

    # `**/*` is the sentinel index_unknown_files injects, so the anchored pattern
    # and the wildcard union: the anchored subtree is walked AND everything else.
    anchored = rel(["node_modules/**/*.ts", "**/*"])
    assert "node_modules/pkg/dep.ts" in anchored, "anchored heavy dir was pruned"
    assert "src/app.ts" in anchored
    # Anchoring one heavy name must not un-skip the others.
    assert "dist/bundle.ts" not in anchored, "an unrelated heavy dir stopped pruning"

    # With no anchor into it, node_modules is still pruned wholesale.
    unanchored = rel(["**/*"])
    assert "node_modules/pkg/dep.ts" not in unanchored
    assert "src/app.ts" in unanchored


@requires_rust
def test_scan_files_matches_python_walker(tmp_path, monkeypatch):
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.md").write_text("# hi")
    (tmp_path / "c.txt").write_text("skip")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.py").write_text("y = 2")

    rust_files = set(_scan_files(str(tmp_path), ["py", "md"]))

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "0")
    python_files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*.md"], [], {}
    )

    assert rust_files == {str(p) for p in python_files}


@requires_rust
def test_skip_dirs_prunes_excluded(tmp_path):
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "mod.cpython-312.pyc").write_bytes(b"")
    (tmp_path / "real.py").write_text("x = 1")

    pruned = set(_scan_files(str(tmp_path), ["py", "pyc"], skip_dirs=["__pycache__"]))
    assert all("__pycache__" not in p for p in pruned)


@requires_rust
def test_returns_empty_for_unknown_extension(tmp_path):
    (tmp_path / "file.py").write_text("x = 1")
    result = _scan_files(str(tmp_path), ["xyz_never_exists"])
    assert result == []


@requires_rust
def test_include_all_matches_unknown_extensions(tmp_path):
    (tmp_path / "known.py").write_text("x = 1")
    (tmp_path / "unknown.xyz").write_text("?")

    result = set(_scan_files(str(tmp_path), ["py"], include_all=True))

    assert result == {str(tmp_path / "known.py"), str(tmp_path / "unknown.xyz")}


def test_walk_directory_tree_applies_include_patterns(tmp_path, monkeypatch):
    """Discovery filters by include patterns; file discovery always runs the
    native scanner, so CHUNKHOUND_USE_RUST no longer selects a Python path."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.rs").write_text("fn main() {}")

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "0")
    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py"], [], {}
    )

    assert {p.name for p in files} == {"a.py"}


@requires_rust
def test_walk_directory_tree_uses_rust_path(tmp_path, monkeypatch):
    """Integration: env-var gate + _fnmatch_to_gitignore + scan_files all wired together."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.md").write_text("# hi")
    (tmp_path / "c.txt").write_text("skip")

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "1")
    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*.md"], [], {}
    )

    assert {p.name for p in files} == {"a.py", "b.md"}


@requires_rust
def test_index_unknown_files_sentinel_uses_rust_fast_path(tmp_path, monkeypatch):
    """`"**/*"` (the index_unknown_files sentinel) must still take the Rust
    fast path (the native scanner) rather than returning nothing.
    """
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "known.py").write_text("x = 1")
    (tmp_path / "unknown.xyz").write_text("?")

    calls = []
    real_scan_files = fp._rust_scan_files

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_scan_files(*args, **kwargs)

    monkeypatch.setattr(fp, "_rust_scan_files", spy)
    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "1")

    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*"], [], {}
    )

    assert calls, (
        "the Rust fast path should have been invoked, not the slow os.walk fallback"
    )
    assert calls[0]["include_all"] is True
    assert {p.name for p in files} == {"known.py", "unknown.xyz"}


@requires_rust
def test_index_unknown_files_sentinel_parity(tmp_path, monkeypatch):
    """Rust and Python paths must agree on results for the "**/*" sentinel."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "known.py").write_text("x = 1")
    (tmp_path / "unknown.xyz").write_text("?")
    (tmp_path / "noext").write_text("?")

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "1")
    rust_files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*"], [], {}
    )

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "0")
    python_files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*"], [], {}
    )

    assert {str(p) for p in rust_files} == {str(p) for p in python_files}
    assert {p.name for p in rust_files} == {"known.py", "unknown.xyz", "noext"}


@requires_rust
def test_exclude_patterns_parity(tmp_path, monkeypatch):
    """Both paths must produce identical results when exclude_patterns are supplied."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "keep.py").write_text("x = 1")
    nm = tmp_path / "node_modules"
    nm.mkdir()
    (nm / "dep.py").write_text("y = 2")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "mod.pyc").write_bytes(b"")

    exclude = ["**/node_modules/**", "**/__pycache__/**"]

    rust_files = set(
        _scan_files(
            str(tmp_path),
            ["py", "pyc"],
            skip_dirs=[],
            exclude_patterns=[fp._fnmatch_to_gitignore(p) for p in exclude],
        )
    )

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "0")
    python_files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*.pyc"], exclude, {}
    )

    assert rust_files == {str(p) for p in python_files}


@requires_rust
def test_exact_names_parity(tmp_path, monkeypatch):
    """Parity: exact filename patterns like Makefile are found by both paths."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "Makefile").write_text("all:")
    (tmp_path / "skip.py").write_text("x = 1")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "Makefile").write_text("build:")

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "1")
    rust_files, _ = fp.walk_directory_tree(tmp_path, tmp_path, ["Makefile"], [], {})

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "0")
    python_files, _ = fp.walk_directory_tree(tmp_path, tmp_path, ["Makefile"], [], {})

    assert {str(p) for p in rust_files} == {str(p) for p in python_files}
    assert len(rust_files) == 2


def test_max_files_caps_results(tmp_path, monkeypatch):
    """max_files caps the discovered set; the native scanner has no cap, so the
    walk truncates its result."""
    import chunkhound.utils.file_patterns as fp

    for i in range(5):
        (tmp_path / f"f{i}.py").write_text("x = 1")

    monkeypatch.setenv("CHUNKHOUND_USE_RUST", "1")

    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py"], [], {}, max_files=2
    )
    assert len(files) == 2


@requires_rust
def test_native_extra_has_exact_names():
    """Installed chunkhound-native wheel must expose the exact_names parameter."""
    import inspect
    sig = inspect.signature(_scan_files)
    assert "exact_names" in sig.parameters, (
        "chunkhound-native wheel is too old — missing exact_names. "
        "Install chunkhound-native>=0.2.0"
    )


@requires_rust
def test_native_extra_has_include_all():
    """Installed chunkhound-native wheel must expose the include_all parameter."""
    import inspect
    sig = inspect.signature(_scan_files)
    assert "include_all" in sig.parameters, (
        "chunkhound-native wheel is too old — missing include_all. "
        "Install a newer chunkhound-native."
    )
