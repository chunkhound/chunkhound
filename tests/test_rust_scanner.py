import pytest

try:
    from chunkhound_native import scan_files_with_errors as _scan_files_counted
    _RUST_AVAILABLE = True
except (ImportError, AttributeError):
    _scan_files_counted = None
    _RUST_AVAILABLE = False

requires_rust = pytest.mark.skipif(not _RUST_AVAILABLE, reason="Rust extension not built")


def _scan_files(*args, **kwargs):
    """Return just the discovered files, discarding the walk-error count."""
    files, _errors = _scan_files_counted(*args, **kwargs)
    return files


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


@requires_rust
def test_walk_directory_tree_applies_include_patterns(tmp_path):
    """Discovery filters by include patterns (one scanner path, always native)."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.rs").write_text("fn main() {}")

    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py"], [], {}
    )

    assert {p.name for p in files} == {"a.py"}


@requires_rust
def test_walk_directory_tree_returns_only_included_extensions(tmp_path):
    """The walker keeps files matching the include patterns and drops the rest."""
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.md").write_text("# hi")
    (tmp_path / "c.txt").write_text("skip")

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
    real_scan_files = fp._rust_scan_files_counted

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_scan_files(*args, **kwargs)

    monkeypatch.setattr(fp, "_rust_scan_files_counted", spy)

    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*"], [], {}
    )

    assert calls, (
        "the Rust fast path should have been invoked, not the slow os.walk fallback"
    )
    assert calls[0]["include_all"] is True
    assert {p.name for p in files} == {"known.py", "unknown.xyz"}


@requires_rust
def test_index_unknown_files_sentinel_returns_every_extension(tmp_path):
    """The "**/*" sentinel (index_unknown_files) returns files of any extension.

    Asserted against a literal expected set. There is one walker now, so running
    it twice and comparing (the old "python vs rust" parity shape) would only be
    comparing the walk against itself — a bug in that one path would pass.
    """
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "known.py").write_text("x = 1")
    (tmp_path / "unknown.xyz").write_text("?")
    (tmp_path / "noext").write_text("?")

    files, _ = fp.walk_directory_tree(tmp_path, tmp_path, ["**/*.py", "**/*"], [], {})

    assert {p.name for p in files} == {"known.py", "unknown.xyz", "noext"}


@requires_rust
def test_walk_applies_exclude_patterns_like_a_direct_scan(tmp_path):
    """The walker transforms and forwards exclude_patterns, as a direct scan does.

    Kept as a wiring check, not as engine parity: there is one walker now, so the
    two sides are the walker and a hand-built equivalent native scanner call. It
    cannot judge `_fnmatch_to_gitignore` itself, because both sides call it —
    `test_fnmatch_to_gitignore.py` covers that transform directly.
    """
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "keep.py").write_text("x = 1")
    nm = tmp_path / "node_modules"
    nm.mkdir()
    (nm / "dep.py").write_text("y = 2")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "mod.pyc").write_bytes(b"")

    exclude = ["**/node_modules/**", "**/__pycache__/**"]

    direct = set(
        _scan_files(
            str(tmp_path),
            ["py", "pyc"],
            skip_dirs=[],
            exclude_patterns=[fp._fnmatch_to_gitignore(p) for p in exclude],
        )
    )

    walker_files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py", "**/*.pyc"], exclude, {}
    )

    assert direct == {str(p) for p in walker_files}
    assert {p.name for p in walker_files} == {"keep.py"}


@requires_rust
def test_exact_name_pattern_matches_at_any_depth(tmp_path):
    """An exact filename pattern ("Makefile") is found at every depth.

    A literal expectation, not a two-run comparison: with one walker left, running
    it twice and comparing would assert nothing about the code.
    """
    import chunkhound.utils.file_patterns as fp

    (tmp_path / "Makefile").write_text("all:")
    (tmp_path / "skip.py").write_text("x = 1")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "Makefile").write_text("build:")

    files, _ = fp.walk_directory_tree(tmp_path, tmp_path, ["Makefile"], [], {})

    assert {p.name for p in files} == {"Makefile"}
    assert len(files) == 2


@requires_rust
def test_max_files_caps_results(tmp_path):
    """max_files caps the discovered set; the native scanner has no cap, so the
    walk truncates its result."""
    import chunkhound.utils.file_patterns as fp

    for i in range(5):
        (tmp_path / f"f{i}.py").write_text("x = 1")

    files, _ = fp.walk_directory_tree(
        tmp_path, tmp_path, ["**/*.py"], [], {}, max_files=2
    )
    assert len(files) == 2


@requires_rust
def test_native_extra_has_exact_names():
    """Installed chunkhound-native wheel must expose the exact_names parameter."""
    import inspect
    sig = inspect.signature(_scan_files_counted)
    assert "exact_names" in sig.parameters, (
        "chunkhound-native wheel is too old — missing exact_names. "
        "Install chunkhound-native>=0.2.0"
    )


@requires_rust
def test_native_extra_has_include_all():
    """Installed chunkhound-native wheel must expose the include_all parameter."""
    import inspect
    sig = inspect.signature(_scan_files_counted)
    assert "include_all" in sig.parameters, (
        "chunkhound-native wheel is too old — missing include_all. "
        "Install a newer chunkhound-native."
    )


@requires_rust
def test_file_symlinks_are_not_scanned(tmp_path):
    """Only the real file is indexed, as in polling and new-directory indexing."""
    real = tmp_path / "real.py"
    real.write_text("R = 1\n")
    try:
        (tmp_path / "alias.py").symlink_to(real)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlink creation unavailable: {error}")
    assert _scan_files(str(tmp_path), ["py"]) == [str(real)]


@requires_rust
def test_max_files_is_a_deterministic_sorted_prefix(tmp_path):
    """max_files keeps a stable, sorted prefix — not an arbitrary walk slice.

    the scanner walks in parallel and does not sort, so truncating the result
    without sorting picks a subset that can differ between runs and is never the
    natural first-N. Callers like code_mapper/scope.py's max_scope_files need a
    reproducible result.
    """
    import chunkhound.utils.file_patterns as fp

    for i in range(40):
        (tmp_path / f"f{i:03d}.py").write_text("x")

    def first(max_files):
        files, _ = fp.walk_directory_tree(
            tmp_path, tmp_path, ["**/*.py"], [], {}, max_files=max_files
        )
        return [p.name for p in files]

    expected = ["f000.py", "f001.py", "f002.py", "f003.py", "f004.py"]
    assert first(5) == expected, "max_files did not return the sorted prefix"
    assert first(5) == first(5), "max_files was not deterministic"
