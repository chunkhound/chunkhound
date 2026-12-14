"""Tests for Python import path resolution via resolve_import_paths()."""

import pytest

from chunkhound.parsers.mappings.python import PythonMapping


def _write_tree(tmp_path, files: dict[str, str], dirs: list[str]) -> None:
    """Materialise a file tree under tmp_path (keys are relative paths)."""
    for rel in dirs:
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


# Each case: (id, files, dirs, source file, import statement, expected resolved paths).
# All cases exercise PythonMapping.resolve_import_paths().
CASES = [
    pytest.param(
        {"foo.py": ""},
        [],
        "main.py",
        "import foo",
        ["foo.py"],
        id="single_import_file",
    ),
    pytest.param(
        {"foo/__init__.py": ""},
        [],
        "main.py",
        "import foo",
        ["foo/__init__.py"],
        id="single_import_package",
    ),
    pytest.param(
        {"foo.py": "bar = 42"},
        [],
        "main.py",
        "from foo import bar",
        ["foo.py"],
        id="single_from_import_symbol",
    ),
    pytest.param(
        {"foo/bar.py": ""},
        [],
        "main.py",
        "from foo import bar",
        ["foo/bar.py"],
        id="single_from_import_submodule",
    ),
    pytest.param(
        {"a/b/c.py": ""},
        [],
        "main.py",
        "import a.b.c",
        ["a/b/c.py"],
        id="nested_module_import",
    ),
    pytest.param(
        {"a/b/c/__init__.py": ""},
        [],
        "main.py",
        "import a.b.c",
        ["a/b/c/__init__.py"],
        id="nested_package_import",
    ),
    pytest.param(
        {"a/b/c.py": "d = 42"},
        [],
        "main.py",
        "from a.b.c import d",
        ["a/b/c.py"],
        id="nested_from_import",
    ),
    pytest.param(
        {"a.py": "", "b.py": "", "c.py": ""},
        [],
        "main.py",
        "import a, b, c",
        ["a.py", "b.py", "c.py"],
        id="multi_import_direct",
    ),
    pytest.param(
        {"a/b.py": "", "x/y.py": ""},
        [],
        "main.py",
        "import a.b, x.y",
        ["a/b.py", "x/y.py"],
        id="multi_import_nested",
    ),
    pytest.param(
        {"a.py": "", "b.py": ""},
        [],
        "main.py",
        "import a, b, c",
        ["a.py", "b.py"],
        id="multi_import_partial",
    ),
    pytest.param(
        {"pkg.py": "class Cls: pass\ndef func(): pass"},
        [],
        "main.py",
        "from pkg import Cls, func",
        ["pkg.py"],
        id="from_import_symbols_from_file",
    ),
    pytest.param(
        {"pkg/a.py": "", "pkg/b.py": ""},
        [],
        "main.py",
        "from pkg import a, b",
        ["pkg/a.py", "pkg/b.py"],
        id="from_import_submodules_from_package",
    ),
    pytest.param(
        {"pkg/__init__.py": "class Cls: pass", "pkg/a.py": ""},
        [],
        "main.py",
        "from pkg import a, Cls",
        ["pkg/__init__.py", "pkg/a.py"],
        id="from_import_mixed_submod_and_symbol",
    ),
    pytest.param(
        {"pkg.py": "name = 42"},
        [],
        "main.py",
        "from pkg import (name)",
        ["pkg.py"],
        id="from_import_parens_single",
    ),
    pytest.param(
        {"pkg/a.py": "", "pkg/b.py": "", "pkg/c.py": ""},
        [],
        "main.py",
        "from pkg import (a, b, c)",
        ["pkg/a.py", "pkg/b.py", "pkg/c.py"],
        id="from_import_parens_multi",
    ),
    pytest.param(
        {"pkg/__init__.py": "class Cls: pass", "pkg/sub.py": ""},
        [],
        "main.py",
        "from pkg import (sub, Cls)",
        ["pkg/__init__.py", "pkg/sub.py"],
        id="from_import_parens_submod_and_symbol",
    ),
    pytest.param(
        {"pkg/a.py": "", "pkg/b.py": ""},
        [],
        "main.py",
        "from pkg import (\n    a,\n    b\n)",
        ["pkg/a.py", "pkg/b.py"],
        id="multiline_from_import",
    ),
    pytest.param(
        {"pkg/a.py": "", "pkg/b.py": ""},
        [],
        "main.py",
        "from pkg import (\n    a,  # module a\n    b  # module b\n)",
        ["pkg/a.py", "pkg/b.py"],
        id="multiline_from_import_with_comments",
    ),
    pytest.param(
        {"pkg/a.py": "", "pkg/b.py": ""},
        [],
        "main.py",
        "from pkg import (\n    a,\n    b,\n)",
        ["pkg/a.py", "pkg/b.py"],
        id="multiline_from_import_trailing_comma",
    ),
    pytest.param(
        {"pkg/__init__.py": "__all__ = ['a', 'b']"},
        [],
        "main.py",
        "from pkg import *",
        ["pkg/__init__.py"],
        id="from_import_star",
    ),
    pytest.param(
        {"pkg.py": "__all__ = ['foo', 'bar']"},
        [],
        "main.py",
        "from pkg import *",
        ["pkg.py"],
        id="from_import_star_file",
    ),
    pytest.param(
        {"foo.py": ""},
        [],
        "main.py",
        "import foo as bar",
        ["foo.py"],
        id="single_import_alias",
    ),
    pytest.param(
        {"a.py": "", "b.py": ""},
        [],
        "main.py",
        "import a as x, b as y",
        ["a.py", "b.py"],
        id="multi_import_all_aliases",
    ),
    pytest.param(
        {"a.py": "", "b.py": "", "c.py": ""},
        [],
        "main.py",
        "import a, b as y, c",
        ["a.py", "b.py", "c.py"],
        id="multi_import_mixed_aliases",
    ),
    pytest.param(
        {"pkg.py": "name = 42"},
        [],
        "main.py",
        "from pkg import name as alias",
        ["pkg.py"],
        id="from_import_alias_single",
    ),
    pytest.param(
        {"pkg/a.py": "", "pkg/b.py": ""},
        [],
        "main.py",
        "from pkg import a as x, b as y",
        ["pkg/a.py", "pkg/b.py"],
        id="from_import_alias_multi",
    ),
    pytest.param(
        {"pkg/sub/foo.py": "bar = 42"},
        [],
        "pkg/sub/source.py",
        "from .foo import bar",
        ["pkg/sub/foo.py"],
        id="relative_import_single_dot_module",
    ),
    pytest.param(
        {"main/pkg/bar.py": ""},
        [],
        "main/source.py",
        "from .pkg import bar",
        ["main/pkg/bar.py"],
        id="relative_import_single_dot_submodule",
    ),
    pytest.param(
        {"pkg/foo.py": ""},
        [],
        "pkg/source.py",
        "from . import foo",
        ["pkg/foo.py"],
        id="relative_import_dot_only",
    ),
    pytest.param(
        {"pkg/utils.py": ""},
        [],
        "pkg/sub/source.py",
        "from .. import utils",
        ["pkg/utils.py"],
        id="relative_import_double_dot",
    ),
    pytest.param(
        {"pkg/foo.py": "bar = 42"},
        [],
        "pkg/sub/source.py",
        "from ..foo import bar",
        ["pkg/foo.py"],
        id="relative_import_double_dot_module",
    ),
    pytest.param(
        {"root/sub/pkg/a.py": "", "root/sub/pkg/b.py": "", "root/sub/pkg/c.py": ""},
        [],
        "root/sub/deep/source.py",
        "from ..pkg import a, b, c",
        ["root/sub/pkg/a.py", "root/sub/pkg/b.py", "root/sub/pkg/c.py"],
        id="relative_import_multi",
    ),
    pytest.param(
        {},
        ["pkg"],
        "pkg/source.py",
        "from ..... import foo",
        [],
        id="relative_import_too_many_dots",
    ),
    pytest.param(
        {},
        ["pkg"],
        "pkg/source.py",
        "from .nonexistent import bar",
        [],
        id="relative_import_nonexistent",
    ),
    pytest.param(
        {"main/pkg/sub/x.py": ""},
        [],
        "main/source.py",
        "from .pkg.sub import x",
        ["main/pkg/sub/x.py"],
        id="relative_import_dotted_path",
    ),
    pytest.param(
        {"pkg.py": "bar = 42"},
        [],
        "main.py",
        "from pkg import bar",
        ["pkg.py"],
        id="absolute_import",
    ),
    pytest.param(
        {"a.py": "", "pkg/b.py": ""},
        [],
        "main.py",
        "import a, pkg.b",
        ["a.py", "pkg/b.py"],
        id="mixed_file_and_package_imports",
    ),
    pytest.param(
        {},
        [],
        "main.py",
        "import os",
        [],
        id="external_package",
    ),
    pytest.param(
        {},
        [],
        "main.py",
        "import nonexistent",
        [],
        id="nonexistent_module",
    ),
    pytest.param(
        {},
        [],
        "main.py",
        "import x, y, z",
        [],
        id="all_unresolvable",
    ),
]


@pytest.mark.parametrize("files, dirs, source, import_text, expected", CASES)
def test_resolve_import_paths(tmp_path, files, dirs, source, import_text, expected):
    _write_tree(tmp_path, files, dirs)
    mapping = PythonMapping()
    resolved = mapping.resolve_import_paths(import_text, tmp_path, tmp_path / source)
    resolved_rel = {p.relative_to(tmp_path).as_posix() for p in resolved}
    assert resolved_rel == set(expected)
    assert len(resolved) == len(expected), (
        f"expected {len(expected)} resolved path(s), got {len(resolved)}: {resolved}"
    )
