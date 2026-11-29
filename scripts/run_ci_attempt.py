"""Run one CI pytest attempt and record evidence that it ran to completion.

``run`` executes pytest with the shard plugin and stores the log, junit XML,
exit status and timestamps under ``<evidence>/attempt-N``. ``require`` fails
unless the latest attempt completed with exit status 0 or 1, so collection
errors, interrupts and killed attempts can never be excused by flaky-test relief.
"""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARD_PLUGIN = "scripts.pytest_equal_shard"
COMPLETED_EXIT_STATUSES = {"0", "1"}  # pytest: passed / completed with failures


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(evidence: Path, results: Path, pytest_arguments: list[str]) -> int:
    """Run pytest for one attempt, recording evidence; return pytest's status."""
    evidence.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (evidence / f"attempt-{attempt}").exists():
        attempt += 1
    directory = evidence / f"attempt-{attempt}"
    directory.mkdir()
    (evidence / "latest-attempt").write_text(directory.name + "\n", encoding="utf-8")
    results.unlink(missing_ok=True)
    (directory / "started").write_text(_now() + "\n", encoding="utf-8")
    junit = directory / "test-results.xml"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        SHARD_PLUGIN,
        f"--junit-xml={junit}",
        *pytest_arguments,
    ]
    # The plugin lives in scripts/, which is not a package on sys.path by default.
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])
        ),
    }
    with (directory / "pytest.log").open("wb") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
        )
        if process.stdout is None:
            raise RuntimeError("pytest stdout pipe was not created")
        for line in process.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            log.write(line)
        status = process.wait()
    (directory / "exit").write_text(f"{status}\n", encoding="utf-8")
    (directory / "finished").write_text(_now() + "\n", encoding="utf-8")
    if junit.is_file():
        shutil.copyfile(junit, results)
    return status


def require(evidence: Path) -> int:
    """Return 0 only if the latest attempt finished with a usable status."""
    marker = evidence / "latest-attempt"
    if not marker.is_file():
        sys.stderr.write(f"No test attempt was recorded in {evidence}\n")
        return 1
    directory = evidence / marker.read_text(encoding="utf-8").strip()
    exit_file = directory / "exit"
    junit = directory / "test-results.xml"
    if not (exit_file.is_file() and (directory / "finished").is_file()):
        sys.stderr.write(f"{directory} did not finish\n")
        return 1
    if not junit.is_file() or junit.stat().st_size == 0:
        sys.stderr.write(f"{directory} produced no junit results\n")
        return 1
    status = exit_file.read_text(encoding="utf-8").strip()
    if status not in COMPLETED_EXIT_STATUSES:
        sys.stderr.write(f"{directory} exited with status {status}\n")
        return 1
    return 0


def main() -> int:
    """Dispatch the ``run`` and ``require`` subcommands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--evidence", required=True, type=Path)
    run_parser.add_argument("--results", required=True, type=Path)
    run_parser.add_argument("pytest_arguments", nargs=argparse.REMAINDER)
    require_parser = commands.add_parser("require")
    require_parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "require":
        return require(args.evidence)
    arguments = args.pytest_arguments
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    return run(args.evidence, args.results, arguments)


if __name__ == "__main__":
    raise SystemExit(main())
