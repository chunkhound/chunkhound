from typing import Any

from chunkhound.code_mapper.coverage import compute_unreferenced_scope_files

FILES = ["scope/a.py", "scope/b.py", "scope/c.py", "scope/empty.txt", "other/d.py"]


class _Provider:
    """Path-only provider; a full chunk scan fails the test."""

    def list_file_paths_under_directory(self, directory_prefix: str) -> list[str]:
        return [p for p in FILES if p.startswith(f"{directory_prefix}/")]

    def execute_query(
        self, query: str, params: list[Any] | None = None
    ) -> list[dict[str, Any]]:
        return [{"path": p} for p in FILES]

    def get_all_chunks_with_metadata(self) -> list[dict[str, Any]]:
        raise AssertionError("unreferenced files should not need a chunk scan")


class _Services:
    def __init__(self) -> None:
        self.provider = _Provider()


def test_compute_unreferenced_scope_files_filters_referenced() -> None:
    services = _Services()
    referenced = ["scope/a.py", "scope/b.py"]

    unreferenced = compute_unreferenced_scope_files(
        services=services,
        scope_label="scope",
        referenced_files=referenced,
    )

    # Files without chunks are indexed files too, so they are listed.
    assert unreferenced == ["scope/c.py", "scope/empty.txt"]


def test_compute_unreferenced_scope_files_root_scope() -> None:
    unreferenced = compute_unreferenced_scope_files(
        services=_Services(),
        scope_label="/",
        referenced_files=["scope\\a.py", "other/d.py"],
    )

    assert unreferenced == ["scope/b.py", "scope/c.py", "scope/empty.txt"]
