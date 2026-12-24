"""Shared import resolution for JVM languages (Java, Kotlin, Groovy)."""

import os
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

_SOURCE_DIRS = ("java", "kotlin", "groovy")

# Dependencies and build output: no module of the project is declared in them
_SKIPPED_DIRS = frozenset({"node_modules", "build", "target", "out", "dist"})


def resolve_jvm_import(
    class_path: str, extensions: Sequence[str], base_dir: Path, source_file: Path
) -> list[Path]:
    """Find the file that declares an imported class.

    The importing file's own roots are searched first. The other modules of the
    project are only looked for when that finds nothing.

    Args:
        class_path: Dotted path as imported, without ``static``, ``.*`` or an alias.
            It can go on past the class: ``com.acme.Order.Status``.
        extensions: File extensions to look for, preferred one first
        base_dir: Project root directory
        source_file: File containing the import

    Returns:
        The declaring file, or an empty list if it is not part of the project
    """
    roots = tuple(dict.fromkeys(_near_roots(base_dir, source_file)))
    found = _find_class(class_path, extensions, roots)
    if found is None:
        # Only the modules that have the first package can declare the class,
        # so an import of a library costs no further lookups
        others = _module_packages(base_dir).get(class_path.split(".")[0], ())
        found = _find_class(class_path, extensions, others)
    return [found] if found else []


def clear_module_cache() -> None:
    """Forget the modules found so far, for when the project has changed."""
    _module_packages.cache_clear()


def _find_class(
    class_path: str, extensions: Sequence[str], roots: Sequence[Path]
) -> Path | None:
    parts = class_path.split(".")

    while parts:
        for root in roots:
            for extension in extensions:
                candidate = root.joinpath(*parts).with_suffix(extension)
                if candidate.is_file():
                    return candidate

        # A nested class or a static member is declared in the file of the class
        # around it. Packages are lower case, so stop there.
        parts.pop()
        if not parts or not parts[-1][:1].isupper():
            break

    return None


def _near_roots(base_dir: Path, source_file: Path) -> Iterator[Path]:
    """Yield the roots that need no search, nearest to the file first."""
    if source_file.is_relative_to(base_dir):
        for directory in source_file.parents:
            yield directory
            if directory.parent.parent.name == "src":
                # .../src/test/java also sees .../src/main/java and .../src/main/kotlin
                yield from _module_roots(directory.parent.parent.parent)
            if directory == base_dir:
                break
    else:
        yield base_dir

    yield base_dir / "src"
    yield from _module_roots(base_dir)


@lru_cache(maxsize=8)
def _module_packages(base_dir: Path) -> dict[str, tuple[Path, ...]]:
    """Map each top-level package to the module roots that have it, however deep.

    Shallower modules come first.
    """
    modules = []
    for directory, subdirs, _ in os.walk(base_dir):
        if "src" in subdirs:
            modules.append(Path(directory))
        # A source set holds packages, not further modules
        in_src = os.path.basename(directory) == "src"
        subdirs[:] = [
            name
            for name in subdirs
            if not (in_src and name in ("main", "test"))
            and name not in _SKIPPED_DIRS
            and not name.startswith(".")
        ]

    packages: dict[str, list[Path]] = {}
    for module in sorted(modules, key=lambda path: (len(path.parts), path)):
        for root in _module_roots(module):
            if root.is_dir():
                for child in root.iterdir():
                    if child.is_dir():
                        packages.setdefault(child.name, []).append(root)
    return {name: tuple(roots) for name, roots in packages.items()}


def _module_roots(module_dir: Path) -> Iterator[Path]:
    for name in _SOURCE_DIRS:
        yield module_dir / "src" / "main" / name
