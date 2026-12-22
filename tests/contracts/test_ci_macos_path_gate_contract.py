"""Behaviour contracts for the path-gated macOS CI work (issue #709).

GitHub bills macOS runner minutes at 10x, so ``ci.yml`` runs the macOS test
shards, the macOS native workflow and the Rust checks only on PRs that touch
macOS-sensitive paths, while pushes to main, merge-queue runs and manual
dispatches always run them (`make dev` plus the cheaper checks stay on every
PR).

The gate is exercised rather than grepped: the ``changes`` job's detection
script is run in a throwaway git repository, and the job/step ``if`` conditions
are evaluated against modelled event contexts.  A gate that would skip macOS
where the issue requires it (or run it where it must be skipped) fails here.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import yaml  # type: ignore[import-untyped]

from tests.helpers.github_expressions import evaluate, render_template

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"
MAKEFILE = ROOT / "Makefile"

GATE_JOB = "changes"
GATE_OUTPUT = "macos"
MACOS_TEST_JOB = "tests-macos"
# The cheap macOS signal: it must keep running on every PR (issue item A5), so
# only its wheel-smoke step is main/dispatch-only (item B2).
CHEAP_MACOS_JOB = "native-dev-macos"

# Paths whose change can alter macOS behaviour: the Rust/native build, the
# realtime (FSEvents) and ignore code paths, and the build inputs around them.
# Item A2 of the issue locks this list; every entry must make the gate return
# macos=true.  Concrete files, not globs, so a pattern that matches nothing
# cannot pass this test.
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


def _needs(job: Mapping[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _commands(job: Mapping[str, Any]) -> list[str]:
    steps = cast(list[dict[str, Any]], job["steps"])
    return [
        str(step.get("run") or step.get("with", {}).get("command", ""))
        for step in steps
    ]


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


def _event_context(
    event_name: str, *, macos: str = "true", matrix_os: str | None = None
) -> dict[str, Any]:
    """The event context a workflow ``if`` sees for one simulated run."""
    refs = {
        "pull_request": "refs/pull/12/merge",
        "push": "refs/heads/main",
        "workflow_dispatch": "refs/heads/main",
        "merge_group": "refs/heads/gh-readonly-queue/main/pr-12-0f1e2d",
    }
    context: dict[str, Any] = {
        "github.event_name": event_name,
        "github.ref": refs[event_name],
        "github.repository": "chunkhound/chunkhound",
        "github.run_id": "4242",
        "github.sha": "0" * 40,
        "needs": {
            GATE_JOB: {"outputs": {GATE_OUTPUT: macos}, "result": "success"},
            "alpha-current-main": {"outputs": {"publish": "true"}, "result": "success"},
        },
    }
    if matrix_os is not None:
        context["matrix"] = {"os": matrix_os}
    return context


def _runs(step_or_job: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    """Whether a job or step runs, given its `if:` condition (absent means run)."""
    condition = step_or_job.get("if")
    if condition is None:
        return True
    return bool(evaluate(str(condition), context))


def _macos_jobs() -> dict[str, dict[str, Any]]:
    """Jobs that execute work on a macOS runner."""
    macos: dict[str, dict[str, Any]] = {}
    for name, job in _jobs().items():
        if "uses" in job:  # reusable workflow: no runner of its own
            continue
        matrix = cast(dict[str, Any], job.get("strategy", {}).get("matrix", {}))
        runner_is_macos = "macos" in str(job.get("runs-on", ""))
        matrix_is_macos = "macos" in str(matrix.get("os", ""))
        include_is_macos = any(
            "macos" in str(entry.get("os", "")) for entry in matrix.get("include", [])
        )
        if runner_is_macos or matrix_is_macos or include_is_macos:
            macos[name] = job
    return macos


def _gate_step() -> dict[str, Any]:
    steps = cast(list[dict[str, Any]], _jobs()[GATE_JOB]["steps"])
    return next(step for step in steps if "GITHUB_OUTPUT" in str(step.get("run", "")))


def _run_gate_script(
    repo: Path, *, event_name: str, base_ref: str | None
) -> tuple[int, dict[str, str]]:
    """Run the `changes` job's detection script as GitHub would invoke it."""
    if os.name == "nt":
        # The gate only ever runs on ubuntu-latest, and spawning a bare `bash`
        # on Windows resolves (via CreateProcess, which prefers System32 over
        # PATH) to the WSL launcher stub, which has no distribution installed
        # and exits 1.  Resolving Git Bash would still test the script against
        # a platform it does not run on, so these cases are skipped instead.
        pytest.skip("the `changes` job runs on ubuntu-latest only")
    step = _gate_step()
    context: dict[str, Any] = {
        "github.event_name": event_name,
        "github.base_ref": base_ref or "",
        "github.ref": "refs/heads/main",
        "github.repository": "chunkhound/chunkhound",
        "github.run_id": "4242",
        "github.sha": "0" * 40,
    }
    step_env = {
        key: render_template(str(value), context)
        for key, value in cast(Mapping[str, str], step.get("env", {})).items()
    }
    output_file = repo.parent / f"gate-output-{event_name}-{base_ref or 'none'}.txt"
    output_file.write_text("", encoding="utf-8")
    completed = subprocess.run(
        ["bash", "-c", cast(str, step["run"])],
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


# --- A1/A2: the `changes` job and the paths it treats as macOS-sensitive ------


def test_changes_job_publishes_a_macos_output_from_a_linux_runner() -> None:
    job = _jobs()[GATE_JOB]

    assert job["runs-on"] == "ubuntu-latest"
    assert GATE_OUTPUT in job["outputs"]
    step_ids = {step.get("id") for step in job["steps"]}
    referenced = re.findall(
        r"steps\.([\w-]+)\.outputs", str(job["outputs"][GATE_OUTPUT])
    )
    assert referenced, job["outputs"][GATE_OUTPUT]
    assert set(referenced) <= step_ids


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


# --- A3/A4/A5: which macOS work each event runs --------------------------------


def test_macos_test_shards_are_a_job_gated_by_the_changes_output() -> None:
    job = _jobs()[MACOS_TEST_JOB]

    assert _needs(job) == [GATE_JOB]
    # A job-level `if` reports the skipped legs as "skipped" (item A4).
    assert _runs(job, _event_context("pull_request", macos="true"))
    assert not _runs(job, _event_context("pull_request", macos="false"))


def test_macos_shards_run_the_same_suite_as_the_other_platforms() -> None:
    macos = _jobs()[MACOS_TEST_JOB]
    linux = _jobs()["tests"]

    assert macos["strategy"]["matrix"]["os"] == ["macos-latest"]
    assert macos["strategy"]["matrix"]["split"] == linux["strategy"]["matrix"]["split"]
    assert all(
        "pytest_timeout_minutes" in entry
        for entry in macos["strategy"]["matrix"]["include"]
    )
    assert any("tests/ --ignore=tests/site" in command for command in _commands(macos))


def test_linux_tests_job_no_longer_carries_macos_legs() -> None:
    matrix = cast(dict[str, Any], _jobs()["tests"]["strategy"]["matrix"])

    assert "macos-latest" not in matrix["os"]
    assert {entry["os"] for entry in matrix["include"]} == {
        "ubuntu-latest",
        "windows-latest",
    }


def test_cheap_macos_signal_still_runs_on_every_pull_request() -> None:
    job = _jobs()[CHEAP_MACOS_JOB]

    # Item A5: no path gate on this job's existence; `make dev` is the cheap
    # macOS signal PRs rely on.
    assert _runs(job, _event_context("pull_request", macos="false"))
    assert any("make dev" in command for command in _commands(job))


def test_macos_wheel_smoke_runs_off_pull_requests_only() -> None:
    job = _jobs()[CHEAP_MACOS_JOB]
    builds = [
        step
        for step in job["steps"]
        if str(step.get("uses", "")).endswith("/build-native-wheel")
    ]

    # Item B2: PRs run `make dev` (+ `make rust-test`), main keeps the wheel
    # smoke. The step stays in the YAML so the watchman contract still finds it.
    assert len(builds) == 1
    smoke = builds[0]
    assert smoke["with"]["out-dir"] == "native-dist"
    assert _runs(smoke, _event_context("push"))
    assert _runs(smoke, _event_context("workflow_dispatch"))
    assert not _runs(smoke, _event_context("pull_request"))


def test_macos_keeps_cargo_test_on_pull_requests() -> None:
    job = _jobs()[CHEAP_MACOS_JOB]
    rust_tests = [
        step
        for step in job["steps"]
        if "cargo test" in str(step.get("run", ""))
        or "make rust-test" in str(step.get("run", ""))
    ]

    # Item C2: `native-dev-macos` is the only place macOS `cargo test` runs.
    assert rust_tests
    assert any(_runs(step, _event_context("pull_request")) for step in rust_tests)


def test_every_macos_job_runs_on_main_pushes_and_dispatches() -> None:
    macos_jobs = _macos_jobs()

    assert MACOS_TEST_JOB in macos_jobs
    assert CHEAP_MACOS_JOB in macos_jobs
    for name, job in macos_jobs.items():
        for event_name in ("push", "workflow_dispatch", "merge_group"):
            assert _runs(job, _event_context(event_name)), name


def test_macos_jobs_are_path_gated_except_the_cheap_native_signal() -> None:
    for name, job in _macos_jobs().items():
        if name == CHEAP_MACOS_JOB:
            continue
        assert not _runs(job, _event_context("pull_request", macos="false")), name
        assert _runs(job, _event_context("pull_request", macos="true")), name


# --- A6/A7: the alpha gate keeps the full macOS matrix ------------------------


def test_alpha_gate_waits_for_the_macos_shards_on_main_pushes() -> None:
    job = _jobs()["alpha-current-main"]

    assert {MACOS_TEST_JOB, CHEAP_MACOS_JOB} <= set(_needs(job))
    # Publishing stays gated to a current main push.
    assert _runs(job, _event_context("push"))
    assert not _runs(job, _event_context("workflow_dispatch"))
    assert not _runs(job, _event_context("merge_group"))
    assert _jobs()["release-alpha"]["needs"] == "alpha-current-main"


# --- C1/C2: the Rust lint is Linux-only, cargo test keeps Windows and macOS ---


def test_rust_lint_is_linux_only_while_cargo_test_keeps_windows() -> None:
    job = _jobs()["rust-checks"]

    assert "macos-latest" not in job["strategy"]["matrix"]["os"]
    lint_steps = [
        step
        for step in job["steps"]
        if any(
            token in str(step.get("run", ""))
            for token in ("cargo fmt", "cargo clippy", "rust-check")
        )
    ]
    assert lint_steps
    for step in lint_steps:
        assert _runs(step, _event_context("push", matrix_os="ubuntu-latest"))
        assert not _runs(step, _event_context("push", matrix_os="windows-latest"))

    windows_tests = [
        step
        for step in job["steps"]
        if "cargo test" in str(step.get("run", ""))
        or "make rust-test" in str(step.get("run", ""))
    ]
    assert any(
        _runs(step, _event_context("push", matrix_os="windows-latest"))
        for step in windows_tests
    )


def test_rust_checks_job_is_path_gated_on_pull_requests() -> None:
    job = _jobs()["rust-checks"]

    # Item A3: the Rust checks run on PRs only when the macOS-sensitive output
    # is true.  Every Rust input (src/**, build.rs, Cargo.toml, Cargo.lock) is
    # in that list, so no Rust change can slip past the gate, and the `tests`
    # job still compiles the extension on every PR.
    assert _needs(job) == [GATE_JOB]
    assert _runs(job, _event_context("pull_request", macos="true"))
    assert not _runs(job, _event_context("pull_request", macos="false"))
    for event_name in ("push", "workflow_dispatch", "merge_group"):
        assert _runs(job, _event_context(event_name)), event_name


# --- E1/E2/E3: superseded PR runs are cancelled, main runs never are ----------


def _concurrency_context(event_name: str, *, ref: str, run_id: str) -> dict[str, str]:
    return {
        "github.event_name": event_name,
        "github.ref": ref,
        "github.run_id": run_id,
        "github.repository": "chunkhound/chunkhound",
    }


def test_concurrency_cancels_superseded_pull_request_runs_only() -> None:
    concurrency = cast(dict[str, str], _workflow()["concurrency"])
    group, cancel = concurrency["group"], concurrency["cancel-in-progress"]

    def render(event_name: str, *, ref: str, run_id: str) -> tuple[str, str]:
        context = _concurrency_context(event_name, ref=ref, run_id=run_id)
        return render_template(group, context), render_template(cancel, context)

    pr_group, pr_cancel = render(
        "pull_request", ref="refs/pull/12/merge", run_id="1000"
    )
    later_pr_group, later_pr_cancel = render(
        "pull_request", ref="refs/pull/12/merge", run_id="1001"
    )
    other_pr_group, _ = render("pull_request", ref="refs/pull/13/merge", run_id="1002")

    # Two pushes to one PR share a group, so the first run is cancelled.
    assert pr_group == later_pr_group
    assert pr_group != other_pr_group
    assert pr_cancel == later_pr_cancel == "true"

    for event_name, ref in (
        ("push", "refs/heads/main"),
        ("merge_group", "refs/heads/gh-readonly-queue/main/pr-12-0f1e2d"),
    ):
        first_group, first_cancel = render(event_name, ref=ref, run_id="2000")
        second_group, second_cancel = render(event_name, ref=ref, run_id="2001")

        # Item E3: main (and merge-queue) runs keep their own group and never
        # replace each other, even while a newer run is queued.
        assert first_group != second_group, event_name
        assert first_cancel == second_cancel == "false", event_name


# --- B1: `make dev` no longer re-runs the smoke suite -------------------------


def _makefile_target(target: str) -> list[str]:
    recipe: list[str] = []
    collecting = False
    for line in MAKEFILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("\t"):
            if collecting:
                recipe.append(line.strip())
            continue
        if not line.strip() or line.startswith(("#", " ")) or ":" not in line:
            continue
        collecting = line.split(":", 1)[0].strip() == target
    return recipe


def test_make_dev_no_longer_reruns_the_smoke_suite() -> None:
    dev = _makefile_target("dev")

    # The build/install steps stay; only the trailing pytest re-run goes.
    assert any("maturin build" in line for line in dev)
    assert any("scripts/install_native.py" in line for line in dev)
    assert any("scripts/copy_duckdb_runtime.py" in line for line in dev)
    assert not any("test_smoke.py" in line or "pytest" in line for line in dev)


def test_dev_and_dev_release_do_not_drift_on_the_smoke_suite() -> None:
    def reruns_smoke(target: str) -> bool:
        return any("test_smoke.py" in line for line in _makefile_target(target))

    assert reruns_smoke("dev") == reruns_smoke("dev-release")


def test_makefile_keeps_the_rust_targets_ci_runs() -> None:
    rust_check = _makefile_target("rust-check")
    rust_test = _makefile_target("rust-test")

    assert any("cargo fmt --check" in line for line in rust_check)
    assert any("cargo clippy" in line for line in rust_check)
    assert any("cargo test" in line for line in rust_test)
