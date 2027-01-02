from typing import Any

from loguru import logger

from chunkhound.code_mapper.coverage import compute_db_scope_stats

# Indexed files and their chunk counts. "scope/empty.txt" has no chunks but is
# still an indexed file, so it counts toward the scope's file total.
FILES = {"scope/a.py": 4, "scope/b.py": 6, "scope/empty.txt": 0, "other/c.py": 15}


class _PathOnlyProvider:
    """Answers path-only and COUNT queries; a full chunk scan fails the test."""

    def __init__(self, files: dict[str, int] = FILES) -> None:
        self.files = files
        self.queries: list[tuple[str, list[Any] | None]] = []

    def list_file_paths_under_directory(self, directory_prefix: str) -> list[str]:
        return [
            p
            for p in self.files
            if p == directory_prefix or p.startswith(f"{directory_prefix}/")
        ]

    def execute_query(
        self, query: str, params: list[Any] | None = None
    ) -> list[dict[str, Any]]:
        self.queries.append((query, params))
        if query.startswith("SELECT path FROM files"):
            return [{"path": p} for p in self.files]
        if query.startswith("SELECT COUNT(*) AS n FROM files"):
            return [{"n": len(self.files)}]
        if "LIKE" in query:
            assert params is not None
            prefix = params[0].removesuffix("%").replace("\\", "")
            n = sum(c for p, c in self.files.items() if p.startswith(prefix))
            return [{"n": n}]
        return [{"n": sum(self.files.values())}]

    def get_all_chunks_with_metadata(self) -> list[dict[str, Any]]:
        raise AssertionError("compute_db_scope_stats should not call legacy chunk scan")


class _Services:
    def __init__(self, provider: Any) -> None:
        self.provider = provider


def test_compute_db_scope_stats_uses_path_and_count_queries() -> None:
    services = _Services(_PathOnlyProvider())

    files_total, chunks_total, scoped_files = compute_db_scope_stats(services, "scope")
    assert files_total == 3
    assert chunks_total == 10
    assert scoped_files == {"scope/a.py", "scope/b.py", "scope/empty.txt"}


def test_compute_db_scope_stats_root_scope_counts_everything() -> None:
    services = _Services(_PathOnlyProvider())

    files_total, chunks_total, scoped_files = compute_db_scope_stats(services, "/")
    assert files_total == 4
    assert chunks_total == 25
    assert scoped_files == set()


def test_compute_db_scope_stats_escapes_like_metacharacters() -> None:
    provider = _PathOnlyProvider({"scope_/a.py": 2, "scopeX/b.py": 3})
    services = _Services(provider)

    files_total, chunks_total, _ = compute_db_scope_stats(services, "scope_")
    assert (files_total, chunks_total) == (1, 2)
    like_params = [params for query, params in provider.queries if "LIKE" in query]
    assert like_params == [["scope\\_/%"]]


def test_compute_db_scope_stats_normalizes_backslash_paths() -> None:
    provider = _PathOnlyProvider({"scope\\win.py": 1})
    provider.list_file_paths_under_directory = lambda _prefix: ["scope\\win.py"]
    services = _Services(provider)

    _, _, scoped_files = compute_db_scope_stats(services, "scope")
    assert scoped_files == {"scope/win.py"}


def test_compute_db_scope_stats_logs_and_returns_zero_on_errors() -> None:
    class _Broken(_PathOnlyProvider):
        def execute_query(
            self, query: str, params: list[Any] | None = None
        ) -> list[dict[str, Any]]:
            raise RuntimeError("db down")

    warnings: list[str] = []
    sink = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        assert compute_db_scope_stats(_Services(_Broken()), "scope") == (0, 0, set())
    finally:
        logger.remove(sink)
    assert any("failed to compute scope stats" in w for w in warnings)
