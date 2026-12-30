"""
Tests for site/scripts/generate-llms-txt.mjs (llms.txt + llms-full.txt).

The script derives the agent-facing summary from the canonical
site/src/lib/positioning.json and concatenates the docs Markdown into
llms-full.txt. CHUNKHOUND_ROOT redirects it at a fake repo for hermetic runs.
"""

import json
import pathlib
import shutil
import subprocess
import tempfile

import pytest

from tests.site.process_runner import run_text_process
from tests.site.tsx_runner import NODE, ROOT, isolated_subprocess_env

GENERATE_SCRIPT = ROOT / "site" / "scripts" / "generate-llms-txt.mjs"

POSITIONING = {
    "description": "Canonical description used as the llms.txt summary.",
    "subheadline": "Canonical subheadline rendered as the llms.txt intro paragraph.",
}
DOCS = {
    "configuration.md": ("Configuration", "Config body line."),
    "enterprise.md": ("Enterprise Setup", "Enterprise body line."),
    "cli-reference.md": ("CLI Reference", "CLI body line."),
    "changelog.md": ("Changelog", "Changelog body line."),
}


def _write_fake_repo(repo_root: pathlib.Path, positioning: dict | None = None) -> None:
    """Create a fake repo with positioning.json, docs pages, and site/public."""
    lib_dir = repo_root / "site" / "src" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "positioning.json").write_text(
        json.dumps(positioning if positioning is not None else POSITIONING, indent=2),
        encoding="utf-8",
    )
    docs_dir = repo_root / "site" / "src" / "pages" / "docs"
    docs_dir.mkdir(parents=True)
    for name, (title, body) in DOCS.items():
        (docs_dir / name).write_text(
            f"---\ntitle: {title}\n---\n\n{body}\n", encoding="utf-8"
        )
    (repo_root / "site" / "public").mkdir(parents=True)


def _run_generate(repo_root: pathlib.Path, *extra: str) -> subprocess.CompletedProcess:
    """Run generate-llms-txt.mjs against a fake repo directory."""
    with isolated_subprocess_env(CHUNKHOUND_ROOT=str(repo_root)) as env:
        return run_text_process(
            [NODE, str(GENERATE_SCRIPT), *extra],
            cwd=ROOT,
            env=env,
        )


def _output(repo_root: pathlib.Path, name: str) -> str:
    return (repo_root / "site" / "public" / name).read_text(encoding="utf-8")


def test_check_mode_detects_drift_without_writing() -> None:
    """--check is non-zero before generating and after tampering, zero when in sync."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)

        assert _run_generate(repo_root, "--check").returncode != 0

        assert _run_generate(repo_root).returncode == 0
        assert _run_generate(repo_root, "--check").returncode == 0

        (repo_root / "site" / "public" / "llms.txt").write_text(
            "tampered", encoding="utf-8"
        )
        tampered = _run_generate(repo_root, "--check")
        assert tampered.returncode != 0
        assert "Drifted" in tampered.stderr
        # Check mode must not repair the drifted file.
        assert _output(repo_root, "llms.txt") == "tampered"


@pytest.mark.parametrize("field", ["description", "subheadline"])
@pytest.mark.parametrize("value", [None, "   "])
def test_missing_or_blank_positioning_field_fails_loudly(
    field: str, value: str | None
) -> None:
    """positioning.json is the single source; absent or blank fields abort the run."""
    positioning = dict(POSITIONING)
    if value is None:
        positioning.pop(field)
    else:
        positioning[field] = value

    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root, positioning)

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert field in result.stderr


def test_missing_positioning_file_fails_loudly() -> None:
    """repo-context.mjs is the single source; a missing file aborts naming it."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "lib" / "positioning.json").unlink()

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert "positioning.json" in result.stderr


def test_missing_docs_dir_fails_loudly() -> None:
    """A missing docs tree aborts naming the absent docs page (not silently)."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        shutil.rmtree(repo_root / "site" / "src" / "pages" / "docs")

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert "Docs page not found" in result.stderr


def test_frontmatter_without_trailing_newline_does_not_leak() -> None:
    """A page whose closing fence has no trailing newline is frontmatter-only:
    emit nothing, never fall back to slicing from index 0 and leaking YAML."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "pages" / "docs" / "configuration.md").write_text(
            "---\ntitle: Configuration\n---", encoding="utf-8"
        )

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr
        full = _output(repo_root, "llms-full.txt")
        assert "title: Configuration" not in full


def test_unterminated_frontmatter_fails_loudly() -> None:
    """A page opening with `---` but never closing it aborts with a clear error
    instead of emitting raw YAML into the agent-facing corpus."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "pages" / "docs" / "configuration.md").write_text(
            "---\ntitle: Configuration\n\nbody without a closing fence",
            encoding="utf-8",
        )

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert "rontmatter" in result.stderr
