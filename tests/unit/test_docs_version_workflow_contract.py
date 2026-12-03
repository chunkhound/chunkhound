from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import yaml  # type: ignore[import-untyped]

from tests.utils.windows_subprocess import get_safe_subprocess_env

ROOT = Path(__file__).resolve().parents[2]
RESOLVER = ROOT / "scripts" / "resolve_docs_version.sh"
RESOLVER_RUN = "bash scripts/resolve_docs_version.sh"
CI_PYTHON_SETUP_USES = "./.github/actions/ci-python-setup"
CI_PYTHON_SETUP_ACTION = ".github/actions/ci-python-setup/action.yml"
CI_WORKFLOW = ".github/workflows/ci.yml"
PUBLISH_SITE_WORKFLOW = ".github/workflows/publish-site.yml"
RELEASE_WORKFLOW = ".github/workflows/release.yml"
BUILD_SITE_USES = "./.github/actions/build-site"
BUILD_SITE_ACTION = ".github/actions/build-site/action.yml"
MUSL_UV_INSTALLER = ROOT / "scripts" / "install_pinned_musl_uv.sh"
INLINE_RESOLVE_SNIPPET = (
    "CHUNKHOUND_DOCS_VERSION=$(git describe --tags --abbrev=0 | sed 's/^v//')"
)
_SUBPROCESS_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SystemRoot",
    "ComSpec",
    "PATHEXT",
    "APPDATA",
    "LOCALAPPDATA",
    "SHELL",
)


def _run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)


def _is_windows() -> bool:
    return os.name == "nt"


def _git_bash_from_git_path(git_path: str) -> str | None:
    git_executable = Path(git_path).resolve()
    candidates = [
        git_executable.parent / "bash.exe",
        git_executable.parent.parent / "bin" / "bash.exe",
        git_executable.parent.parent / "usr" / "bin" / "bash.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _is_trusted_windows_bash_path(bash_path: str) -> bool:
    bash_executable = Path(bash_path).resolve()
    if bash_executable.name.lower() != "bash.exe":
        return False

    normalized_parts = tuple(part.lower() for part in bash_executable.parts)
    trusted_layouts = (
        ("git", "cmd", "bash.exe"),
        ("git", "bin", "bash.exe"),
        ("git", "usr", "bin", "bash.exe"),
        ("msys64", "usr", "bin", "bash.exe"),
        ("mingw64", "bin", "bash.exe"),
    )
    return any(normalized_parts[-len(layout) :] == layout for layout in trusted_layouts)


def _resolver_command() -> list[str]:
    if not _is_windows():
        return ["bash", str(RESOLVER)]

    git_path = shutil.which("git")
    if git_path is not None:
        git_bash = _git_bash_from_git_path(git_path)
        if git_bash is not None and _is_trusted_windows_bash_path(git_bash):
            return [git_bash, str(RESOLVER)]

    bash_path = shutil.which("bash")
    if bash_path is not None and _is_trusted_windows_bash_path(bash_path):
        return [bash_path, str(RESOLVER)]

    pytest.skip(
        "Skipping docs resolver contract test on Windows: no trusted Windows "
        "bash was found."
    )


def _resolver_env() -> dict[str, str]:
    base_env = {
        key: os.environ[key] for key in _SUBPROCESS_ENV_ALLOWLIST if key in os.environ
    }
    return get_safe_subprocess_env(base_env)


def _run_resolver(
    repo_dir: Path,
    *,
    check: bool,
    env_updates: dict[str, str] | None = None,
    env_remove: set[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = _resolver_env()
    if env_remove:
        for key in env_remove:
            env.pop(key, None)
    if env_updates:
        env.update(env_updates)

    return subprocess.run(
        _resolver_command(),
        cwd=repo_dir,
        check=check,
        capture_output=True,
        text=True,
        timeout=10,
        env=env,
    )


def _create_tagged_repo(repo_dir: Path, version_tag: str) -> None:
    _run(["git", "init"], repo_dir)
    _run(["git", "config", "user.name", "ChunkHound Tests"], repo_dir)
    _run(["git", "config", "user.email", "tests@chunkhound.invalid"], repo_dir)
    (repo_dir / "README.md").write_text("test\n", encoding="utf-8")
    _run(["git", "add", "README.md"], repo_dir)
    _run(["git", "commit", "-m", "initial"], repo_dir)
    _run(["git", "tag", version_tag], repo_dir)


def _load_workflow(path: str) -> dict[str, Any]:
    with (ROOT / path).open(encoding="utf-8") as handle:
        return cast(dict[str, Any], yaml.safe_load(handle))


def _job(path: str, job_name: str) -> dict[str, Any]:
    workflow = _load_workflow(path)
    return cast(dict[str, Any], workflow["jobs"][job_name])


def _job_steps(path: str, job_name: str) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], _job(path, job_name)["steps"])


def _build_site_steps() -> list[dict[str, Any]]:
    """Steps of the shared build-site composite action."""
    action = _load_workflow(BUILD_SITE_ACTION)
    return cast(list[dict[str, Any]], action["runs"]["steps"])


def _build_site_step(job: dict[str, Any]) -> dict[str, Any]:
    """The shared build-site step within a job."""
    return next(
        step
        for step in cast(list[dict[str, Any]], job["steps"])
        if step.get("uses") == BUILD_SITE_USES
    )


def _find_step_index(
    steps: list[dict], description: str, predicate: Callable[[dict], bool]
) -> int:
    for index, step in enumerate(steps):
        if predicate(step):
            return index
    raise AssertionError(f"Could not find step matching {description}")


def _setup_steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Setup steps a job executes, resolved through the composite action boundary."""
    steps = cast(list[dict[str, Any]], job["steps"])
    for step in steps:
        if step.get("uses") == CI_PYTHON_SETUP_USES:
            action = _load_workflow(CI_PYTHON_SETUP_ACTION)
            return cast(list[dict[str, Any]], action["runs"]["steps"])
    return steps


def _assert_checkout_uses_full_history(steps: list[dict]) -> None:
    checkout_index = _find_step_index(
        steps,
        "actions/checkout step",
        lambda step: str(step.get("uses", "")).startswith("actions/checkout@"),
    )
    checkout_step = steps[checkout_index]
    assert checkout_step.get("with", {}).get("fetch-depth") == 0


class TestResolveDocsVersionScript:
    def test_exports_normalized_version_to_github_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_dir = Path(temp_dir)
            _create_tagged_repo(repo_dir, "v4.1.0b1")
            github_env = repo_dir / "github.env"
            github_env.touch()

            _run_resolver(
                repo_dir,
                check=True,
                env_updates={"GITHUB_ENV": str(github_env)},
            )

            exported = github_env.read_text(encoding="utf-8")

        assert exported == "CHUNKHOUND_DOCS_VERSION=4.1.0b1\n"

    def test_fails_without_git_tags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_dir = Path(temp_dir)
            _run(["git", "init"], repo_dir)
            _run(["git", "config", "user.name", "ChunkHound Tests"], repo_dir)
            _run(["git", "config", "user.email", "tests@chunkhound.invalid"], repo_dir)
            (repo_dir / "README.md").write_text("test\n", encoding="utf-8")
            _run(["git", "add", "README.md"], repo_dir)
            _run(["git", "commit", "-m", "initial"], repo_dir)
            github_env = repo_dir / "github.env"
            github_env.touch()

            result = _run_resolver(
                repo_dir,
                check=False,
                env_updates={"GITHUB_ENV": str(github_env)},
            )

        assert result.returncode != 0
        assert "Unable to resolve docs version" in result.stderr

    def test_fails_without_github_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_dir = Path(temp_dir)
            _create_tagged_repo(repo_dir, "v4.1.0")

            result = _run_resolver(repo_dir, check=False, env_remove={"GITHUB_ENV"})

        assert result.returncode != 0
        assert "GITHUB_ENV must be set" in result.stderr


class TestResolverCommand:
    def test_non_windows_uses_bash_directly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        module = sys.modules[__name__]
        monkeypatch.setattr(module, "_is_windows", lambda: False)

        assert _resolver_command() == ["bash", str(RESOLVER)]

    def test_windows_prefers_git_derived_bash_over_path_bash(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        git_executable = tmp_path / "Git" / "cmd" / "git.exe"
        git_executable.parent.mkdir(parents=True)
        git_executable.touch()
        derived_bash = tmp_path / "Git" / "bin" / "bash.exe"
        derived_bash.parent.mkdir(parents=True)
        derived_bash.touch()
        path_bash = "C:/Windows/System32/bash.exe"

        module = sys.modules[__name__]
        monkeypatch.setattr(module, "_is_windows", lambda: True)
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: (
                str(git_executable)
                if name == "git"
                else path_bash
                if name == "bash"
                else None
            ),
        )

        assert _resolver_command() == [str(derived_bash), str(RESOLVER)]

    def test_windows_skips_when_git_derived_bash_is_untrusted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        git_executable = tmp_path / "PortableGit" / "cmd" / "git.exe"
        git_executable.parent.mkdir(parents=True)
        git_executable.touch()
        untrusted_git_bash = tmp_path / "PortableGit" / "embedded" / "bash.exe"
        untrusted_git_bash.parent.mkdir(parents=True)
        untrusted_git_bash.touch()

        module = sys.modules[__name__]
        monkeypatch.setattr(module, "_is_windows", lambda: True)
        monkeypatch.setattr(
            module, "_git_bash_from_git_path", lambda path: str(untrusted_git_bash)
        )
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: str(git_executable) if name == "git" else None,
        )

        with pytest.raises(pytest.skip.Exception, match="no trusted Windows bash"):
            _resolver_command()

    def test_windows_accepts_trusted_path_bash_when_git_bash_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path_bash = tmp_path / "msys64" / "usr" / "bin" / "bash.exe"
        path_bash.parent.mkdir(parents=True)
        path_bash.touch()

        module = sys.modules[__name__]
        monkeypatch.setattr(module, "_is_windows", lambda: True)
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: str(path_bash) if name == "bash" else None,
        )

        assert _resolver_command() == [str(path_bash), str(RESOLVER)]

    def test_windows_falls_back_to_trusted_path_bash_when_git_derived_bash_is_untrusted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        git_executable = tmp_path / "PortableGit" / "cmd" / "git.exe"
        git_executable.parent.mkdir(parents=True)
        git_executable.touch()
        untrusted_git_bash = tmp_path / "PortableGit" / "embedded" / "bash.exe"
        untrusted_git_bash.parent.mkdir(parents=True)
        untrusted_git_bash.touch()
        trusted_path_bash = tmp_path / "msys64" / "usr" / "bin" / "bash.exe"
        trusted_path_bash.parent.mkdir(parents=True)
        trusted_path_bash.touch()

        module = sys.modules[__name__]
        monkeypatch.setattr(module, "_is_windows", lambda: True)
        monkeypatch.setattr(
            module, "_git_bash_from_git_path", lambda path: str(untrusted_git_bash)
        )
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: (
                str(git_executable)
                if name == "git"
                else str(trusted_path_bash)
                if name == "bash"
                else None
            ),
        )

        assert _resolver_command() == [str(trusted_path_bash), str(RESOLVER)]

    def test_windows_skips_without_runnable_bash(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        git_executable = tmp_path / "Git" / "cmd" / "git.exe"
        git_executable.parent.mkdir(parents=True)
        git_executable.touch()
        untrusted_bash = tmp_path / "Windows" / "System32" / "bash.exe"
        untrusted_bash.parent.mkdir(parents=True)
        untrusted_bash.touch()

        module = sys.modules[__name__]
        monkeypatch.setattr(module, "_is_windows", lambda: True)
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: (
                str(git_executable)
                if name == "git"
                else str(untrusted_bash)
                if name == "bash"
                else None
            ),
        )

        with pytest.raises(pytest.skip.Exception, match="no trusted Windows bash"):
            _resolver_command()

    def test_resolver_env_allowlists_variables_and_uses_safe_subprocess_helper(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        module = sys.modules[__name__]
        allowlisted_key = "TMPDIR"
        allowlisted_value = "C:/temp/chunkhound"
        blocked_key = "CHUNKHOUND_UNTRUSTED_ENV"
        blocked_value = "should-not-leak"
        observed: dict[str, str] = {}

        monkeypatch.setenv(allowlisted_key, allowlisted_value)
        monkeypatch.setenv(blocked_key, blocked_value)

        def fake_get_safe_subprocess_env(base_env: dict[str, str]) -> dict[str, str]:
            observed.update(base_env)
            return {**base_env, "SAFE_SUBPROCESS_ENV": "1"}

        monkeypatch.setattr(
            module, "get_safe_subprocess_env", fake_get_safe_subprocess_env
        )

        env = _resolver_env()

        assert observed[allowlisted_key] == allowlisted_value
        assert blocked_key not in observed
        assert env[allowlisted_key] == allowlisted_value
        assert blocked_key not in env
        assert env["SAFE_SUBPROCESS_ENV"] == "1"


class TestDocsVersionWorkflowContract:
    @pytest.mark.parametrize(
        ("path", "job_name"),
        [
            (".github/workflows/ci.yml", "site-build"),
            (".github/workflows/ci.yml", "site-build-validation"),
            (".github/workflows/ci.yml", "tests"),
            (".github/workflows/ci.yml", "site-tests"),
            (PUBLISH_SITE_WORKFLOW, "build"),
        ],
    )
    def test_docs_build_jobs_checkout_with_full_history(
        self, path: str, job_name: str
    ) -> None:
        _assert_checkout_uses_full_history(_job_steps(path, job_name))

    def test_site_build_resolves_docs_version_once_and_exports_it(self) -> None:
        # The shared build-site action resolves the version once (into
        # GITHUB_ENV); site-build republishes it as a job output and must not
        # re-run the resolver itself.
        assert any(step.get("run") == RESOLVER_RUN for step in _build_site_steps())
        job = _job(".github/workflows/ci.yml", "site-build")
        steps = cast(list[dict[str, Any]], job["steps"])
        export_index = _find_step_index(
            steps,
            "docs version job-output export step",
            lambda step: step.get("id") == "docs-version",
        )

        assert export_index >= 0
        assert all(step.get("run") != RESOLVER_RUN for step in steps)
        assert job["outputs"]["docs_version"] == (
            "${{ steps.docs-version.outputs.docs_version }}"
        )

    def test_site_build_validation_uses_site_build_docs_version_output(self) -> None:
        job = _job(".github/workflows/ci.yml", "site-build-validation")

        assert job["needs"] in ("site-build", ["site-build"])
        assert job["env"]["CHUNKHOUND_DOCS_VERSION"] == (
            "${{ needs.site-build.outputs.docs_version }}"
        )
        assert all(
            step.get("run") != "bash scripts/resolve_docs_version.sh"
            for step in cast(list[dict[str, Any]], job["steps"])
        )
        # Reuses the shared build with checks on and version resolution off.
        build = _build_site_step(job)
        assert build["with"]["resolve-version"] == "false"
        assert build["with"]["check"] == "true"

    def test_workflows_do_not_inline_docs_version_resolution(self) -> None:
        for path in (CI_WORKFLOW, PUBLISH_SITE_WORKFLOW, BUILD_SITE_ACTION):
            contents = (ROOT / path).read_text(encoding="utf-8")

            assert INLINE_RESOLVE_SNIPPET not in contents, path

    def test_site_build_uploads_site_dist_artifact_after_nojekyll(self) -> None:
        steps = _job_steps(".github/workflows/ci.yml", "site-build")
        nojekyll_index = _find_step_index(
            steps,
            ".nojekyll creation step",
            lambda step: step.get("run") == "touch site/dist/.nojekyll",
        )
        upload_index = _find_step_index(
            steps,
            "site artifact upload step",
            lambda step: str(step.get("uses", "")).startswith(
                "actions/upload-artifact@"
            ),
        )
        upload_step = steps[upload_index]

        assert nojekyll_index < upload_index
        assert upload_step["with"]["name"] == "site-dist"
        assert upload_step["with"]["path"] == "site/dist/"

    def test_site_tests_job_downloads_site_dist_and_uses_existing_build(self) -> None:
        job = _job(".github/workflows/ci.yml", "site-tests")
        steps = cast("list[dict[str, Any]]", job["steps"])
        download_step = _setup_steps(job)[
            _find_step_index(
                _setup_steps(job),
                "site artifact download step",
                lambda step: str(step.get("uses", "")).startswith(
                    "actions/download-artifact@"
                ),
            )
        ]
        composite_index = _find_step_index(
            steps,
            "ci-python-setup composite action step",
            lambda step: step.get("uses") == CI_PYTHON_SETUP_USES,
        )
        tests_index = _find_step_index(
            steps,
            "retry-backed site test runner step",
            lambda step: step.get("id") == "site-tests"
            and str(step.get("uses", "")).startswith("nick-fields/retry@"),
        )
        tests_step = steps[tests_index]

        assert job["needs"] == "site-build"
        # `site` input enables the site-dist artifact download inside the action.
        assert steps[composite_index]["with"]["site"] == "true"
        assert composite_index < tests_index
        assert download_step["with"]["name"] == "site-dist"
        assert download_step["with"]["path"] == "site/dist"
        assert tests_step["env"]["CHUNKHOUND_USE_EXISTING_SITE_DIST"] == "1"
        load_index = _find_step_index(
            steps,
            "load artifact version",
            lambda step: step.get("name") == "Load built docs version",
        )
        assert composite_index < load_index < tests_index
        assert not any(
            "resolve_docs_version.sh" in step.get("run", "") for step in steps
        )

    def test_reused_site_keeps_build_version_after_git_tags_change(self) -> None:
        build_steps = _job_steps(".github/workflows/ci.yml", "site-build")
        record_index = _find_step_index(
            build_steps,
            "record artifact version",
            lambda step: step.get("name") == "Record built docs version",
        )
        upload_index = _find_step_index(
            build_steps,
            "upload artifact",
            lambda step: step.get("with", {}).get("name") == "site-dist",
        )
        # The build itself lives in the shared composite; record and upload stay
        # in the job and must run after it.
        assert any(
            step.get("run") == "npm run build --prefix site"
            for step in _build_site_steps()
        )
        assert record_index < upload_index
        record_step = build_steps[record_index]
        test_steps = _job_steps(".github/workflows/ci.yml", "site-tests")
        load_step = test_steps[
            _find_step_index(
                test_steps,
                "load artifact version",
                lambda step: step.get("name") == "Load built docs version",
            )
        ]
        assert record_step["shell"] == load_step["shell"] == "bash"

        with tempfile.TemporaryDirectory() as temp_dir:
            repo_dir = Path(temp_dir)
            _create_tagged_repo(repo_dir, "v6.1.0")
            github_env = repo_dir / "github.env"
            _run_resolver(
                repo_dir, check=True, env_updates={"GITHUB_ENV": str(github_env)}
            )
            build_version = (
                github_env.read_text(encoding="utf-8").strip().split("=", 1)[1]
            )
            (repo_dir / "site" / "dist").mkdir(parents=True)
            env = {**_resolver_env(), "CHUNKHOUND_DOCS_VERSION": build_version}
            subprocess.run(
                [_resolver_command()[0], "-eu", "-c", record_step["run"]],
                cwd=repo_dir,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )

            # Simulate a later retry seeing a new tag but reusing the old dist.
            _run(["git", "tag", "-d", "v6.1.0"], repo_dir)
            _run(["git", "tag", "v6.2.0a1"], repo_dir)
            github_env.write_text("", encoding="utf-8")
            _run_resolver(
                repo_dir, check=True, env_updates={"GITHUB_ENV": str(github_env)}
            )
            assert (
                github_env.read_text(encoding="utf-8")
                == "CHUNKHOUND_DOCS_VERSION=6.2.0a1\n"
            )
            github_env.write_text("", encoding="utf-8")
            subprocess.run(
                [_resolver_command()[0], "-eu", "-c", load_step["run"]],
                cwd=repo_dir,
                env={**_resolver_env(), "GITHUB_ENV": str(github_env)},
                check=True,
                capture_output=True,
                text=True,
            )
            assert (
                github_env.read_text(encoding="utf-8")
                == "CHUNKHOUND_DOCS_VERSION=6.1.0\n"
            )

    def test_tests_job_matrix_uses_pytest_timeout_minutes_consistently(self) -> None:
        matrix = cast(
            list[dict[str, Any]],
            _job(".github/workflows/ci.yml", "tests")["strategy"]["matrix"]["include"],
        )

        assert all("pytest_timeout_minutes" in entry for entry in matrix)
        assert all("retry_timeout_minutes" not in entry for entry in matrix)

    def test_site_build_validation_job_contract(self) -> None:
        job = _job(".github/workflows/ci.yml", "site-build-validation")
        steps = cast(list[dict[str, Any]], job["steps"])

        assert job["runs-on"] == "ubuntu-latest"
        assert "strategy" not in job
        assert not any(
            str(step.get("uses", "")).startswith("actions/upload-artifact@")
            for step in steps
        )

    def test_site_tests_job_runs_on_linux_only(self) -> None:
        job = _job(".github/workflows/ci.yml", "site-tests")

        assert job["strategy"]["matrix"]["os"] == ["ubuntu-latest"]
        assert {e["os"] for e in job["strategy"]["matrix"]["include"]} == {
            "ubuntu-latest"
        }

    def test_publish_site_build_job_uses_shared_action_and_uploads_pages(self) -> None:
        steps = _job_steps(PUBLISH_SITE_WORKFLOW, "build")
        _assert_checkout_uses_full_history(steps)
        composite_index = _find_step_index(
            steps,
            "build-site composite action step",
            lambda step: step.get("uses") == BUILD_SITE_USES,
        )
        upload_index = _find_step_index(
            steps,
            "pages artifact upload step",
            lambda step: str(step.get("uses", "")).startswith(
                "actions/upload-pages-artifact@"
            ),
        )

        assert composite_index < upload_index
        assert steps[upload_index]["with"]["path"] == "site/dist/"
        # No site-dist round-trip to the deploy job.
        assert not any(
            str(step.get("uses", "")).startswith("actions/download-artifact@")
            for step in steps
        )

    def test_build_site_action_gates_optional_steps(self) -> None:
        steps = _build_site_steps()
        resolve = next(step for step in steps if step.get("run") == RESOLVER_RUN)
        check = next(
            step
            for step in steps
            if step.get("run") == "npm run check --prefix site"
        )

        assert resolve["if"] == "inputs.resolve-version == 'true'"
        assert check["if"] == "inputs.check == 'true'"
        # The build itself is unconditional.
        assert any(
            step.get("run") == "npm run build --prefix site" for step in steps
        )

    def test_checks_run_once_per_ci_run(self) -> None:
        # site-build produces the artifact without the source checks; only
        # site-build-validation opts in, so `astro check` is not run twice.
        build = _build_site_step(_job(".github/workflows/ci.yml", "site-build"))
        validation = _build_site_step(
            _job(".github/workflows/ci.yml", "site-build-validation")
        )
        publish = _build_site_step(_job(PUBLISH_SITE_WORKFLOW, "build"))

        assert build["with"].get("check") != "true"
        assert validation["with"]["check"] == "true"
        assert publish["with"]["check"] == "true"

    def test_pinned_musl_uv_installer_verifies_archives_before_extracting(self) -> None:
        installer = MUSL_UV_INSTALLER.read_text(encoding="utf-8")

        # A downloaded bootstrap binary must never be unpacked unverified.
        assert installer.index("sha256sum --check") < installer.index("tar -xzf")

    def test_workflow_concurrency_contract(self) -> None:
        workflow = _load_workflow(".github/workflows/ci.yml")
        concurrency = cast(dict[str, Any], workflow.get("concurrency", {}))

        # Main builds must not replace each other before allocating an alpha.
        assert concurrency["group"] == "ci-${{ github.run_id }}"
        assert concurrency["cancel-in-progress"] is False

    def test_publish_site_deploy_job_contract(self) -> None:
        job = _job(PUBLISH_SITE_WORKFLOW, "deploy")
        steps = _job_steps(PUBLISH_SITE_WORKFLOW, "deploy")
        permissions = cast(dict[str, Any], job.get("permissions", {}))

        assert job["needs"] == "build"
        assert job["environment"]["name"] == "github-pages"
        # Serialize only Pages deployments, not the validation/release builds.
        concurrency = cast(dict[str, Any], job["concurrency"])
        assert concurrency["group"] == "chunkhound-pages-deploy"
        assert concurrency["cancel-in-progress"] is False
        assert permissions["contents"] == "read"
        assert permissions["pages"] == "write"
        assert permissions["id-token"] == "write"
        # A superseded stable release must not roll the docs back; manual
        # dispatch (empty release_tag) is exempt and always deploys.
        guard = next(step for step in steps if step.get("id") == "guard")
        assert guard["if"] == "inputs.release_tag != ''"
        assert "releases/latest" in guard["run"]
        # A stale skip must be visible, not a silently green run.
        assert "::warning::" in guard["run"]
        deployment = next(step for step in steps if step.get("id") == "deployment")
        assert deployment["if"] == "steps.guard.outputs.deploy != 'false'"

    def test_release_docs_job_is_stable_only_and_follows_release(self) -> None:
        job = _job(RELEASE_WORKFLOW, "docs")
        needs = [job["needs"]] if isinstance(job["needs"], str) else job["needs"]

        assert needs == ["release"]
        assert job["if"] == "github.event.release.prerelease == false"
        assert job["uses"] == "./.github/workflows/publish-site.yml"
        assert job["with"]["release_tag"] == "${{ github.event.release.tag_name }}"
        permissions = cast(dict[str, Any], job.get("permissions", {}))
        assert permissions["pages"] == "write"
        assert permissions["id-token"] == "write"
