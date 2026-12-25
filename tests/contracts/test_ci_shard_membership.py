"""CI must execute every collected test in exactly one shard."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_ci_shards.py"
EXPECTED_SHARDS = [
    [f"test_sample.py::test_sample[{value}]" for value in (0, 3, 6, 9)],
    [f"test_sample.py::test_sample[{value}]" for value in (1, 4, 7, 10)],
    [f"test_sample.py::test_sample[{value}]" for value in (2, 5, 8)],
]


def _write_sample(tmp_path: Path, source: str) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")


def _run_checker(tmp_path: Path, evidence: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(evidence),
            "--",
            "test_sample.py",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _load_shards(evidence: Path) -> tuple[list[str], list[list[str]]]:
    unsplit = json.loads((evidence / "unsplit.json").read_text(encoding="utf-8"))
    shards = [
        json.loads((evidence / f"shard-{group}.json").read_text(encoding="utf-8"))
        for group in range(1, 4)
    ]
    return unsplit, shards


def test_ci_shards_are_deterministic_equal_round_robin_slices(tmp_path: Path) -> None:
    _write_sample(
        tmp_path,
        "import pytest\n"
        "@pytest.mark.parametrize('value', range(11))\n"
        "def test_sample(value):\n"
        "    assert value >= 0\n",
    )
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_result = _run_checker(tmp_path, first)
    second_result = _run_checker(tmp_path, second)
    assert first_result.returncode == 0, first_result.stdout + first_result.stderr
    assert second_result.returncode == 0, second_result.stdout + second_result.stderr

    unsplit, shards = _load_shards(first)
    _, repeated_shards = _load_shards(second)
    assert len(unsplit) == 11
    assert [len(shard) for shard in shards] == [4, 4, 3]
    assert shards == EXPECTED_SHARDS
    assert shards == repeated_shards
    assert sorted(shards[0] + shards[1] + shards[2], key=unsplit.index) == unsplit
    assert Counter(node for shard in shards for node in shard) == Counter(unsplit)


@pytest.mark.parametrize("broken_collection", [False, True])
def test_ci_shard_check_requires_a_complete_collection(
    tmp_path: Path, broken_collection: bool
) -> None:
    source = (
        "raise RuntimeError('collection-contract-failure')\n"
        if broken_collection
        else (
            "import pytest\n"
            "@pytest.mark.parametrize('value', range(11))\n"
            "def test_sample(value):\n"
            "    assert value >= 0\n"
        )
    )
    _write_sample(tmp_path, source)
    evidence = tmp_path / "evidence"
    result = _run_checker(tmp_path, evidence)
    if broken_collection:
        assert result.returncode != 0
        assert not (evidence / "summary.json").exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    unsplit, shards = _load_shards(evidence)
    assert len(unsplit) == 11
    assert Counter(node for shard in shards for node in shard) == Counter(unsplit)
    assert all(len(shard) == len(set(shard)) for shard in shards)
    assert all(shards)


def test_workflow_shards_every_test_job_by_the_checked_count() -> None:
    """Matrix length, --ci-splits and the checker's --shards must all agree."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    jobs = yaml.safe_load(workflow)["jobs"]
    for name in ("tests", "tests-macos", "site-tests"):
        matrix = jobs[name]["strategy"]["matrix"]["split"]
        assert matrix == list(range(1, len(matrix) + 1)), name
        text = str(jobs[name]) + ((REPO_ROOT / ".github/actions/run-test-shard/action.yml").read_text(encoding="utf-8") if "run-test-shard" in str(jobs[name]) else "")
        assert {int(c) for c in re.findall(r"--ci-splits (\d+)", text)} == {
            len(matrix)
        }, name
        assert {int(c) for c in re.findall(r"--shards (\d+)", text)} == {len(matrix)}, (
            name
        )
    assert "--splits" not in workflow and "--group" not in workflow


def test_shard_plugin_loads_without_pythonpath_via_the_attempt_runner(
    tmp_path: Path,
) -> None:
    """The CI runner must make the plugin importable on every OS."""
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    (tmp_path / "test_sample.py").write_text(
        "def test_a(): pass\ndef test_b(): pass\n", encoding="utf-8"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    runner = REPO_ROOT / "scripts" / "run_ci_attempt.py"
    evidence = tmp_path / "evidence"
    run = subprocess.run(
        [
            sys.executable,
            str(runner),
            "run",
            "--evidence",
            str(evidence),
            "--results",
            str(tmp_path / "results.xml"),
            "--",
            "test_sample.py",
            "--ci-splits",
            "2",
            "--ci-group",
            "1",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed" in run.stdout
    gate = subprocess.run(
        [sys.executable, str(runner), "require", "--evidence", str(evidence)],
        capture_output=True,
        text=True,
    )
    assert gate.returncode == 0, gate.stderr
