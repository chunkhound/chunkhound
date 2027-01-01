"""Behaviour contracts for the path-gated macOS CI work (issue #709).

GitHub bills macOS runner minutes at 10x, so ``ci.yml`` runs the macOS test
shards only on PRs that touch macOS-sensitive paths, while pushes to main,
merge-queue runs and manual dispatches always run them (``make dev`` and the
cheaper checks stay on every PR).

The gate is exercised rather than re-implemented: the ``changes`` job's
detection script is run in a throwaway git repository, so a gate that would skip
macOS where the issue requires it (or run it where it must be skipped) fails
here.  The remaining job guards are pinned as the literal string the workflow
writes, and the ``concurrency:`` strings are asserted literally in
``tests/unit/test_docs_version_workflow_contract.py``.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"

GATE_JOB = "changes"
GATE_OUTPUT = "macos"
MACOS_TEST_JOB = "tests-macos"
# The cheap macOS signal: it must keep running on every PR (issue item A5), so
# only its wheel-smoke step is main/dispatch-only (item B2).
CHEAP_MACOS_JOB = "native-dev-macos"

# The guards the workflow states, pinned as written.
GATE_CONDITION = (
    "github.event_name != 'pull_request' || needs.changes.outputs.macos == 'true'"
)
MAIN_PUSH_ONLY = (
    "github.repository == 'chunkhound/chunkhound' && github.event_name == 'push' "
    "&& github.ref == 'refs/heads/main'"
)
PR_ONLY = "github.event_name != 'pull_request'"
LINUX_ONLY = "matrix.os != 'windows-latest'"
WINDOWS_ONLY = "matrix.os == 'windows-latest'"

# Paths whose change can alter macOS behaviour: the Rust/native build, the
# realtime (FSEvents) and ignore code paths, and the build inputs around them.
# Item A2 of the issue locks this list; every entry must make the gate return
# macos=true.  Concrete files, not globs, so a pattern that matches nothing
# cannot pass these tests.
MACOS_SENSITIVE_PATHS = (
    "src/embed/mod.rs",
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
    "chunkhound_native/__init__.py",
    "chunkhound/services/realtime/fsevents_backend.py",
    "chunkhound/services/realtime_path_filter.py",
    "chunkhound/watchman_runtime/runner.py",
    "chunkhound/utils/ignore_engine.py",
    "chunkhound/utils/gitignore_rules.py",
    "chunkhound/utils/rust_ignore_matcher.py",
    "scripts/install_native.py",
    "scripts/copy_duckdb_runtime.py",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    ".github/workflows/ci.yml",
    "tests/realtime/test_watchman_realtime.py",
    "tests/ignore/test_gitignore_rules.py",
)


def _workflow() -> dict[str, Any]:
    with CI.open(encoding="utf-8") as handle:
        return cast(dict[str, Any], yaml.safe_load(handle))


def _jobs() -> dict[str, Any]:
    return cast(dict[str, Any], _workflow()["jobs"])


def _needs(job: dict[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    )
    return completed.stdout


def _write(repo: Path, relative_path: str, *, changed: bool = False) -> None:
    path = repo / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    body = f"{relative_path}\n" + ("changed\n" if changed else "")
    path.write_text(body, encoding="utf-8")


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(repo, "init", "--initial-branch", "main")
    _git(repo, "config", "user.name", "ChunkHound Tests")
    _git(repo, "config", "user.email", "tests@chunkhound.invalid")
    _write(repo, "README.md")
    _git(repo, "add", "--all")
    _git(repo, "commit", "--message", "base")


def _pull_request_repo(tmp_path: Path, changed_paths: Sequence[str]) -> Path:
    """A repo whose ``feature`` branch changes ``changed_paths`` off ``main``."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    # The gate fetches ``origin/$BASE_REF``; a file remote stands in for GitHub.
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "switch", "--create", "feature")
    for relative_path in changed_paths:
        _write(repo, relative_path, changed=True)
    _git(repo, "add", "--all")
    _git(repo, "commit", "--message", "change")
    return repo


def _gate_step() -> dict[str, Any]:
    steps = cast(list[dict[str, Any]], _jobs()[GATE_JOB]["steps"])
    return next(step for step in steps if "GITHUB_OUTPUT" in str(step.get("run", "")))


def _gate_pathspecs() -> list[str]:
    """The macOS-sensitive pathspecs the gate diffs against, as written."""
    run = cast(str, _gate_step()["run"])
    block = re.search(r"macos_paths=\((.*?)\n\s*\)", run, re.DOTALL)
    assert block is not None, "the gate step no longer defines macos_paths=(...)"
    return re.findall(r"'([^']+)'", block.group(1))


# Bash must be resolved by hand on Windows: ``subprocess`` resolves a bare
# ``bash`` through CreateProcess, which prefers System32 over PATH, and the
# System32 one is the WSL launcher stub -- no distribution installed, exit 1.
_GIT_BASH_LAYOUTS = (
    ("git", "cmd", "bash.exe"),
    ("git", "bin", "bash.exe"),
    ("git", "usr", "bin", "bash.exe"),
    ("msys64", "usr", "bin", "bash.exe"),
    ("mingw64", "bin", "bash.exe"),
)


def _is_git_bash(path: str) -> bool:
    candidate = Path(path)
    if candidate.name.lower() != "bash.exe":
        return False
    parts = tuple(part.lower() for part in candidate.resolve().parts)
    return any(parts[-len(layout) :] == layout for layout in _GIT_BASH_LAYOUTS)


def _bash_command() -> list[str]:
    if os.name != "nt":
        return ["bash"]
    git = shutil.which("git")
    if git is not None:
        executable = Path(git).resolve()
        for candidate in (
            executable.parent / "bash.exe",
            executable.parent.parent / "bin" / "bash.exe",
            executable.parent.parent / "usr" / "bin" / "bash.exe",
        ):
            if candidate.is_file() and _is_git_bash(str(candidate)):
                return [str(candidate)]
    found = shutil.which("bash")
    if found is not None and _is_git_bash(found):
        return [found]
    pytest.skip("no Git Bash on this machine: the gate script needs a POSIX shell")


def _run_gate_script(
    repo: Path, *, event_name: str, base_ref: str | None
) -> tuple[int, dict[str, str]]:
    """Run the `changes` job's detection script as GitHub would invoke it."""
    step = _gate_step()
    # The gate step reads the event and base ref from its env.  Substitute the
    # two context expressions the workflow writes, without a general evaluator.
    step_env = {
        key: str(value)
        .replace("${{ github.event_name }}", event_name)
        .replace("${{ github.base_ref }}", base_ref or "")
        for key, value in cast(dict[str, str], step.get("env", {})).items()
    }
    output_file = repo.parent / f"gate-output-{event_name}-{base_ref or 'none'}.txt"
    output_file.write_text("", encoding="utf-8")
    completed = subprocess.run(
        [*_bash_command(), "-c", cast(str, step["run"])],
        cwd=repo,
        env={**os.environ, **step_env, "GITHUB_OUTPUT": str(output_file)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    outputs = {
        key: value
        for key, _, value in (
            line.partition("=")
            for line in output_file.read_text(encoding="utf-8").splitlines()
        )
        if key
    }
    return completed.returncode, outputs


# --- A1/A2: the gate itself ----------------------------------------------------


def test_changes_job_diff_has_the_base_history_it_needs() -> None:
    steps = cast(list[dict[str, Any]], _jobs()[GATE_JOB]["steps"])
    checkout = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )

    # A shallow checkout cannot resolve the PR base, and the gate must never read
    # that as "no macOS-sensitive changes".
    assert checkout["with"]["fetch-depth"] == 0


@pytest.mark.parametrize("changed_path", MACOS_SENSITIVE_PATHS)
def test_gate_runs_macos_for_every_macos_sensitive_path(
    tmp_path: Path, changed_path: str
) -> None:
    repo = _pull_request_repo(tmp_path, [changed_path])

    returncode, outputs = _run_gate_script(
        repo, event_name="pull_request", base_ref="main"
    )

    assert returncode == 0
    assert outputs.get(GATE_OUTPUT) == "true", changed_path


def test_gate_skips_macos_for_a_docs_only_pull_request(tmp_path: Path) -> None:
    repo = _pull_request_repo(tmp_path, ["README.md", "docs/getting-started.md"])

    returncode, outputs = _run_gate_script(
        repo, event_name="pull_request", base_ref="main"
    )

    assert returncode == 0
    assert outputs.get(GATE_OUTPUT) == "false"


@pytest.mark.parametrize("event_name", ["push", "workflow_dispatch", "merge_group"])
def test_gate_runs_macos_off_pull_requests_without_a_base_ref(
    tmp_path: Path, event_name: str
) -> None:
    # No origin remote and no base branch: main pushes, the merge queue (the last
    # gate before main) and manual dispatches must not need one.
    repo = tmp_path / "repo"
    _init_repo(repo)

    returncode, outputs = _run_gate_script(repo, event_name=event_name, base_ref=None)

    assert returncode == 0
    assert outputs.get(GATE_OUTPUT) == "true"


def test_gate_fails_loudly_when_the_base_ref_cannot_be_resolved(
    tmp_path: Path,
) -> None:
    repo = _pull_request_repo(tmp_path, ["README.md"])

    returncode, outputs = _run_gate_script(
        repo, event_name="pull_request", base_ref="no-such-base"
    )

    # A silent `false` here would skip macOS on every PR.
    assert returncode != 0
    assert outputs.get(GATE_OUTPUT) != "false"


def test_gate_runs_macos_for_a_diff_larger_than_a_pipe_buffer(tmp_path: Path) -> None:
    # A `... | grep -q .` gate dies of SIGPIPE once the diff output fills the
    # pipe buffer (grep exits on its first match), and with `pipefail` that
    # reads as macos=false.  Thousands of changed native files push the diff far
    # past the 64 KiB buffer, so this case fails closed only if the gate tests
    # `git diff`'s exit status instead of piping its output.
    changed = [f"src/generated/module_{index:04d}.rs" for index in range(4000)]
    repo = _pull_request_repo(tmp_path, changed)

    returncode, outputs = _run_gate_script(
        repo, event_name="pull_request", base_ref="main"
    )

    assert returncode == 0
    assert outputs.get(GATE_OUTPUT) == "true"


def test_every_gate_pathspec_is_covered_by_a_case() -> None:
    # The pathspecs live in ci.yml and the concrete paths live above: without
    # this, a pathspec added to the workflow could quietly go untested, and a
    # glob matching nothing would pass the parametrized case above.
    uncovered = [
        pathspec
        for pathspec in _gate_pathspecs()
        if not any(fnmatch.fnmatch(path, pathspec) for path in MACOS_SENSITIVE_PATHS)
    ]

    assert not uncovered, uncovered


# --- the job guards, as the workflow states them -------------------------------


def test_macos_test_shards_are_a_job_gated_by_the_changes_output() -> None:
    job = _jobs()[MACOS_TEST_JOB]

    # A job-level `if` reports the skipped legs as "skipped" rather than
    # dropping them from the checks list (item A4), reading the gate's output
    # (item A3).
    assert _needs(job) == [GATE_JOB]
    assert job["if"] == GATE_CONDITION


def test_the_macos_wheel_smoke_runs_off_pull_requests_only() -> None:
    builds = [
        step
        for step in _jobs()[CHEAP_MACOS_JOB]["steps"]
        if str(step.get("uses", "")).endswith("/build-native-wheel")
    ]

    # Item B2: PRs run `make dev` (+ `make rust-test`), main keeps the wheel
    # smoke. The step stays in the YAML so the watchman contract still finds it.
    assert len(builds) == 1
    assert builds[0]["with"]["out-dir"] == "native-dist"
    assert builds[0]["if"] == PR_ONLY


def test_alpha_gate_waits_for_the_macos_jobs_on_main_pushes() -> None:
    job = _jobs()["alpha-current-main"]

    assert {MACOS_TEST_JOB, CHEAP_MACOS_JOB} <= set(_needs(job))
    assert job["if"] == MAIN_PUSH_ONLY
    assert _jobs()["release-alpha"]["needs"] == "alpha-current-main"


def test_rust_lint_is_linux_only_while_cargo_test_keeps_windows() -> None:
    steps = cast(list[dict[str, Any]], _jobs()["rust-checks"]["steps"])
    lint = [
        step
        for step in steps
        if any(
            token in str(step.get("run", ""))
            for token in ("cargo fmt", "cargo clippy", "rust-check")
        )
    ]
    windows_tests = [step for step in steps if "cargo test" in str(step.get("run", ""))]

    # Item C1 keeps rustfmt/clippy on Linux only; C2 keeps `cargo test` where
    # behaviour can differ.
    assert lint and all(step["if"] == LINUX_ONLY for step in lint)
    assert windows_tests and all(step["if"] == WINDOWS_ONLY for step in windows_tests)


# --- both shard jobs share one composite action -------------------------------


def _step_definitions(job_name: str) -> list[dict[str, Any]]:
    return [
        {key: step[key] for key in ("name", "uses", "run", "if", "with") if key in step}
        for step in cast(list[dict[str, Any]], _jobs()[job_name]["steps"])
    ]


def test_macos_shards_run_the_same_steps_as_the_other_platforms() -> None:
    # Checkout stays in each job (a local action needs it first); everything
    # after it is the shared run-test-shard composite, fed the same matrix
    # expressions, so a fix to the shard steps cannot land on one job only.
    steps = _step_definitions("tests")
    assert _step_definitions(MACOS_TEST_JOB) == steps
    assert [step.get("uses") for step in steps] == [
        "actions/checkout@v6",
        "./.github/actions/run-test-shard",
    ]
    assert steps[0]["with"]["fetch-depth"] == 0  # hatch-vcs needs the tags
    action = ROOT / ".github" / "actions" / "run-test-shard" / "action.yml"
    assert action.is_file()
