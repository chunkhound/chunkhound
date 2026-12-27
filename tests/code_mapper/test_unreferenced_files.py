from typing import Any

from chunkhound.code_mapper.coverage import compute_unreferenced_scope_files


class _Provider:
    def __init__(self) -> None:
        self._files = ["scope/a.py", "scope/b.py", "scope/c.py", "other/d.py"]

    def get_all_chunks_with_metadata(self) -> list[dict[str, Any]]:
        return [{"file_path": p} for p in self._files]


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

    assert unreferenced == ["scope/c.py"]
