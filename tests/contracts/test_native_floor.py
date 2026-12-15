"""Source installs get chunkhound-native from PyPI, so its floor must carry the API.

`uv sync`, editable, `pip install .` and git installs satisfy the
chunkhound-native floor in pyproject.toml with a published wheel. Only official
release artifacts pin the native built from the same commit, and CI and
`make dev` build it from this checkout, so nothing else notices a floor that
names a release without an API the package uses (#575). This test installs the
floor release from PyPI into an isolated environment outside the checkout and
checks the exported names and the batch scanner's keyword arguments. When
the package uses a new API, raise the floor to a published build that has it.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]

# Runs in the isolated environment: report which names the installed native
# lacks, and where it was imported from.
_PROBE = """
import json
import sys
from pathlib import Path

import chunkhound_native

names = json.loads(sys.argv[1])
missing = [name for name in names if not hasattr(chunkhound_native, name)]
if not missing:
    # A wheel can export scan_files but lack the keywords used by the batch walk.
    root = Path("scan").resolve()
    root.mkdir()
    target = root / "example.py"
    target.touch()
    files = chunkhound_native.scan_files(
        str(root), ["py"], sources=["gitignore"], gitignore_backend="python",
        workspace_root_only_gitignore=None, exclude_patterns=[],
    )
    assert target in {Path(path).resolve() for path in files}, files
print(json.dumps({"module": chunkhound_native.__file__, "missing": missing}))
"""


def _native_floor() -> str:
    """Return the version named by the chunkhound-native floor in pyproject.toml."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = config["tool"]["hatch"]["metadata"]["hooks"]["custom"][
        "dependencies"
    ]
    (requirement,) = [
        Requirement(value)
        for value in dependencies
        if canonicalize_name(Requirement(value).name) == "chunkhound-native"
    ]
    (specifier,) = requirement.specifier
    assert specifier.operator == ">=", f"expected a version floor: {requirement}"
    return specifier.version


def _native_names_used_by_package() -> dict[str, list[str]]:
    """Map each chunkhound_native name the package uses to its source lines.

    Covers `from chunkhound_native import X`, `chunkhound_native.X`, and
    `getattr`/`hasattr(chunkhound_native, "X")`, at module level or lazily.
    """
    uses: dict[str, list[str]] = {}
    for path in sorted((ROOT / "chunkhound").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
            if alias.name == "chunkhound_native"
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "chunkhound_native":
                names = [alias.name for alias in node.names]
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in modules
            ):
                names = [node.attr]
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "hasattr"}
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in modules
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                names = [node.args[1].value]
            else:
                continue
            location = f"{path.relative_to(ROOT).as_posix()}:{node.lineno}"
            for name in names:
                uses.setdefault(name, []).append(location)
    return uses


@pytest.mark.integration
def test_native_floor_supports_the_package_api(tmp_path: Path) -> None:
    floor = _native_floor()
    uses = _native_names_used_by_package()
    assert uses, "found no chunkhound_native usage in chunkhound/"

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "VIRTUAL_ENV"}
    }
    # The working directory is outside the checkout, so the source-tree
    # chunkhound_native/ stub cannot shadow the published wheel.
    result = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--isolated",
            "--python",
            sys.executable,
            "--with",
            f"chunkhound-native=={floor}",
            "python",
            "-c",
            _PROBE,
            json.dumps(sorted(uses)),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert not Path(report["module"]).resolve().is_relative_to(ROOT), report

    missing = {name: uses[name] for name in report["missing"]}
    assert not missing, (
        f"chunkhound-native {floor}, the floor in pyproject.toml, lacks names "
        f"the package uses: {missing}. Raise the floor to the first published "
        "chunkhound-native release that exports them."
    )
