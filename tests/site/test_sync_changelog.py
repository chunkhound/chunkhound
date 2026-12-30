"""
Tests for the site/scripts/sync-changelog.mjs build script.

The script reads the root CHANGELOG.md, prepends Astro frontmatter,
and writes to site/src/pages/docs/changelog.md.
"""

import pathlib
import subprocess
import tempfile

from tests.site.process_runner import run_text_process
from tests.site.tsx_runner import NODE, ROOT, isolated_subprocess_env

SYNC_SCRIPT = ROOT / "site" / "scripts" / "sync-changelog.mjs"


def _run_sync(repo_root: pathlib.Path) -> subprocess.CompletedProcess:
    """Run sync-changelog.mjs against a fake repo directory."""
    with isolated_subprocess_env(CHUNKHOUND_ROOT=str(repo_root)) as env:
        return run_text_process(
            [NODE, str(SYNC_SCRIPT)],
            cwd=ROOT,
            env=env,
        )


def test_sync_missing_source_errors() -> None:
    """Script exits non-zero with descriptive error when CHANGELOG.md missing."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        output_dir = repo_root / "site" / "src" / "pages" / "docs"
        output_dir.mkdir(parents=True)

        result = _run_sync(repo_root)
        assert result.returncode != 0
        assert "CHANGELOG.md" in result.stderr
        assert "not found" in result.stderr
