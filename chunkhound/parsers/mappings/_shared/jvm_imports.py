"""Shared import resolution for JVM languages (Java, Kotlin, Groovy)."""

from collections.abc import Iterator, Sequence
from pathlib import Path

_SOURCE_DIRS = ("java", "kotlin", "groovy")


def resolve_jvm_import(
    class_path: str, extensions: Sequence[str], base_dir: Path, source_file: Path
) -> list[Path]:
    """Find the file that declares an imported class.

    Args:
        class_path: Dotted path as imported, without ``static``, ``.*`` or an alias.
            It can go on past the class: ``com.acme.Order.Status``.
        extensions: File extensions to look for, preferred one first
        base_dir: Project root directory
        source_file: File containing the import

    Returns:
        The declaring file, or an empty list if it is not part of the project
    """
    roots = list(dict.fromkeys(_source_roots(base_dir, source_file)))
    parts = class_path.split(".")

    while parts:
        for root in roots:
            for extension in extensions:
                candidate = root.joinpath(*parts).with_suffix(extension)
                if candidate.is_file():
                    return [candidate]

        # A nested class or a static member is declared in the file of the class
        # around it. Packages are lower case, so stop there.
        parts.pop()
        if not parts or not parts[-1][:1].isupper():
            break

    return []


def _source_roots(base_dir: Path, source_file: Path) -> Iterator[Path]:
    """Yield directories that packages can start in, nearest to the file first."""
    for directory in source_file.parents:
        yield directory
        if directory.parent.parent.name == "src":
            # .../src/test/java also sees .../src/main/java and .../src/main/kotlin
            yield from _module_roots(directory.parent.parent.parent)
        if directory == base_dir:
            break

    yield base_dir / "src"
    yield from _module_roots(base_dir)
    for module in sorted(base_dir.glob("*/src")):
        yield from _module_roots(module.parent)


def _module_roots(module_dir: Path) -> Iterator[Path]:
    for name in _SOURCE_DIRS:
        yield module_dir / "src" / "main" / name
