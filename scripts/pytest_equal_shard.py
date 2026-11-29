"""Pytest plugin that splits a run into equal-count, round-robin CI shards."""

from __future__ import annotations

from typing import TypeVar

import pytest

T = TypeVar("T")


def select_shard(items: list[T], splits: int, shard: int) -> list[T]:
    """Return shard ``shard`` (1-based) of ``splits``: every Nth item by order.

    Counts differ by at most one and membership depends only on collection
    order. Dealing round-robin spreads each directory across all shards, so no
    single shard inherits a slow cluster of tests.
    """
    return items[shard - 1 :: splits]


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ci equal-count sharding")
    group.addoption(
        "--ci-splits",
        type=int,
        default=None,
        help="Total number of CI shards; requires --ci-group.",
    )
    group.addoption(
        "--ci-group",
        type=int,
        default=None,
        help="1-based shard to run out of --ci-splits.",
    )


def pytest_configure(config: pytest.Config) -> None:
    splits = config.getoption("ci_splits")
    shard = config.getoption("ci_group")
    if splits is None and shard is None:
        return
    if splits is None or shard is None:
        raise pytest.UsageError("--ci-splits and --ci-group must be supplied together")
    if splits < 1:
        raise pytest.UsageError("--ci-splits must be at least 1")
    if shard < 1 or shard > splits:
        raise pytest.UsageError("--ci-group must be between 1 and --ci-splits")


def pytest_collection_modifyitems(
    session: pytest.Session,
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    del session
    splits = config.getoption("ci_splits")
    shard = config.getoption("ci_group")
    if splits is None or shard is None:
        return
    selected = select_shard(items, splits, shard)
    kept = {id(item) for item in selected}
    deselected = [item for item in items if id(item) not in kept]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected
