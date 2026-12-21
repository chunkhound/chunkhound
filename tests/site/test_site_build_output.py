import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.site.process_runner import run_text_process
from tests.site.tsx_runner import (
    ROOT,
    isolated_subprocess_env,
    run_tsx_raw,
)

VERSION_RESOLUTION_FAILURE = "Unable to resolve ChunkHound version for docs build"


def _run(command: list[str], cwd: Path) -> None:
    run_text_process(command, cwd=cwd, check=True)


def _create_tagged_repo(repo_dir: Path, version_tag: str) -> None:
    _run(["git", "init"], repo_dir)
    _run(["git", "config", "user.name", "ChunkHound Tests"], repo_dir)
    _run(["git", "config", "user.email", "tests@chunkhound.invalid"], repo_dir)
    (repo_dir / "README.md").write_text("test\n", encoding="utf-8")
    _run(["git", "add", "README.md"], repo_dir)
    _run(["git", "commit", "-m", "initial"], repo_dir)
    _run(["git", "tag", version_tag], repo_dir)


def _write_version_file(repo_dir: Path, version: str) -> Path:
    version_file = repo_dir / "chunkhound" / "_version.py"
    version_file.parent.mkdir()
    version_file.write_text(
        f"__version__ = version = {version!r}\n",
        encoding="utf-8",
    )
    return version_file


def _run_version_helper(
    repo_dir: Path, env: dict[str, str]
) -> subprocess.CompletedProcess:
    version_module_uri = (ROOT / "site" / "src" / "lib" / "version.ts").as_uri()
    script = f"""
import process from "node:process";

(async () => {{
  process.chdir({str(repo_dir)!r});

  try {{
    const {{ getChunkhoundVersion }} = await import({version_module_uri!r});
    console.log(getChunkhoundVersion());
  }} catch (error) {{
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  }}
}})();
"""
    return run_tsx_raw(script, check=False, env=env)


@pytest.mark.parametrize(
    ("scenario", "expected_version"),
    [
        ("env_only", "4.1.0b1"),
        ("env_over_file_and_git", "4.1.0b2"),
        ("version_file_only", "4.2.0b1"),
        ("file_over_git", "4.2.1"),
        ("git_tag_only", "4.3.0rc1"),
        ("no_sources", None),
    ],
)
def test_version_helper_contract(scenario: str, expected_version: str | None) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        repo_dir = Path(temp_dir)
        with isolated_subprocess_env() as env:
            if scenario == "env_only":
                env["CHUNKHOUND_DOCS_VERSION"] = "v4.1.0b1"
            elif scenario == "env_over_file_and_git":
                env["CHUNKHOUND_DOCS_VERSION"] = "v4.1.0b2"
                _write_version_file(repo_dir, "4.2.0b1.dev3")
                _create_tagged_repo(repo_dir, "v4.3.0rc1")
            elif scenario == "version_file_only":
                _write_version_file(repo_dir, "4.2.0b1.dev3")
            elif scenario == "file_over_git":
                _write_version_file(repo_dir, "4.2.1.dev2")
                _create_tagged_repo(repo_dir, "v4.3.0rc1")
            elif scenario == "git_tag_only":
                _create_tagged_repo(repo_dir, "v4.3.0rc1")
            elif scenario != "no_sources":
                raise AssertionError(f"Unhandled scenario {scenario}")

            result = _run_version_helper(repo_dir, env)
        combined_output = f"{result.stdout}\n{result.stderr}"

    if expected_version is not None:
        assert result.returncode == 0
        assert result.stdout.strip() == expected_version
        assert VERSION_RESOLUTION_FAILURE not in combined_output
    else:
        assert result.returncode != 0
        assert VERSION_RESOLUTION_FAILURE in combined_output
