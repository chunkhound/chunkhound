"""Verify actual pytest shard membership without running test bodies."""

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARD_PLUGIN = "scripts.pytest_equal_shard"


class ShardContractError(RuntimeError):
    """Raised when the shard plugin or the shard partition is unusable."""


def require_shard_plugin() -> Callable[[list[str], int, int], list[str]]:
    """Import the shared plugin and return its selection function."""
    try:
        module = importlib.import_module(SHARD_PLUGIN)
    except ImportError as error:
        raise ShardContractError(f"cannot import {SHARD_PLUGIN}: {error}") from error
    return module.select_shard  # type: ignore[no-any-return]


def capture(output: Path, arguments: list[str]) -> int:
    import pytest

    class Capture:
        def pytest_collection_finish(self, session: pytest.Session) -> None:
            output.write_text(
                json.dumps([item.nodeid for item in session.items], indent=2) + "\n",
                encoding="utf-8",
            )

    return int(
        pytest.main(
            ["-p", SHARD_PLUGIN, *arguments, "--collect-only", "-q"],
            plugins=[Capture()],
        )
    )


def main() -> int:
    """Collect the unsplit and every shard, then verify the partition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("pytest_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    shard_count = args.shards
    arguments = args.pytest_arguments
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    if not arguments:
        parser.error("provide a test target after --")
    output = args.output.resolve()
    if args.capture:
        return capture(output, arguments)
    select_shard = require_shard_plugin()
    if any(
        item == option or item.startswith(option + "=")
        for item in arguments
        for option in ("--group", "--splits", "--ci-group", "--ci-splits")
    ):
        parser.error("the checker owns shard groups; use the caller's test target only")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    memberships: dict[str, list[str]] = {}
    for group in range(shard_count + 1):
        name = "unsplit" if group == 0 else f"shard-{group}"
        shard_arguments = (
            [] if group == 0 else [f"--ci-splits={shard_count}", f"--ci-group={group}"]
        )
        destination = output / f"{name}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--capture",
            "--output",
            str(destination),
            "--",
            *arguments,
            *shard_arguments,
        ]
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(
                        filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])
                    ),
                },
            )
        (output / f"{name}.exit").write_text(
            str(completed.returncode) + "\n", encoding="utf-8"
        )
        if completed.returncode != 0 or not destination.is_file():
            sys.stderr.write(f"Collection failed: {name}; inspect {output}\n")
            return 1
        memberships[name] = json.loads(destination.read_text(encoding="utf-8"))
    unsplit = memberships["unsplit"]
    shards = [memberships[f"shard-{group}"] for group in range(1, shard_count + 1)]
    sizes = [len(shard) for shard in shards]
    expected = [
        select_shard(unsplit, shard_count, group) for group in range(1, shard_count + 1)
    ]
    if not unsplit or len(unsplit) != len(set(unsplit)) or shards != expected:
        sys.stderr.write(f"Shards are not a complete, disjoint partition: {output}\n")
        return 1
    summary = {
        "unsplit": len(unsplit),
        "shards": sizes,
        "collection_seconds": time.monotonic() - started,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ShardContractError as error:
        sys.stderr.write(f"Shard contract error: {error}\n")
        raise SystemExit(1) from error
