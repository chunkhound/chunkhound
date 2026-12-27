"""Shared import resolution for JVM languages (Java, Kotlin, Groovy)."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

_SOURCE_DIRS = ("java", "kotlin", "groovy")

# Extensions tried for an import, the importing file's own language first
JAVA_EXTENSIONS = (".java", ".kt", ".groovy")
KOTLIN_EXTENSIONS = (".kt", ".java", ".groovy")
GROOVY_EXTENSIONS = (".groovy", ".java", ".kt")


@dataclass
class _ProjectSources:
    """The files under every ``src/main/<language>`` root of a project."""

    # Path below the root, without extension -> (root, file)
    classes: dict[tuple[str, ...], list[tuple[Path, Path]]] = field(
        default_factory=dict
    )
    # Package -> (root, file) of its Kotlin files, which can declare any name
    kotlin_files: dict[tuple[str, ...], list[tuple[Path, Path]]] = field(
        default_factory=dict
    )


class JvmImportResolver:
    """Find the file that declares an imported class.

    The importing file's own roots are probed first. When that finds nothing,
    the project is listed once, with the file walker and ignore rules that
    indexing uses, and the listing is kept for the life of this object.
    """

    def __init__(self) -> None:
        self._projects: dict[Path, _ProjectSources] = {}

    def resolve(
        self,
        class_path: str,
        extensions: Sequence[str],
        base_dir: Path,
        source_file: Path,
    ) -> list[Path]:
        """Resolve one import.

        Args:
            class_path: Dotted path as imported, without ``static``, ``.*`` or an
                alias. It can go on past the class: ``com.acme.Order.Status``.
            extensions: File extensions to look for, preferred one first
            base_dir: Project root directory
            source_file: File containing the import, absolute or below base_dir

        Returns:
            The declaring file, or an empty list if it is not part of the project
        """
        base_dir = base_dir.absolute()
        source_file = base_dir / source_file  # unchanged if already absolute
        parts = class_path.split(".")

        roots = tuple(dict.fromkeys(_near_roots(base_dir, source_file)))
        found = _probe(parts, extensions, roots)
        if found is None:
            if base_dir not in self._projects:
                self._projects[base_dir] = _list_sources(base_dir)
            found = _search(self._projects[base_dir], parts, extensions, source_file)
        return [found] if found else []


def _probe(
    parts: Sequence[str], extensions: Sequence[str], roots: Sequence[Path]
) -> Path | None:
    for length in range(len(parts), 0, -1):
        # A nested class or a static member is declared in the file of the class
        # around it. A lower case name is taken for a package here; _search
        # handles classes that are named that way.
        if length < len(parts) and not parts[length - 1][:1].isupper():
            break
        for root in roots:
            for extension in extensions:
                candidate = root.joinpath(*parts[:length]).with_suffix(extension)
                if candidate.is_file():
                    return candidate
    return None


def _search(
    sources: _ProjectSources,
    parts: Sequence[str],
    extensions: Sequence[str],
    source_file: Path,
) -> Path | None:
    def nearest(entry: tuple[Path, Path]) -> tuple[bool, int, Path, int]:
        root, file = entry
        # <module>/src/main/<language>: the importing file's module comes first
        own = source_file.is_relative_to(root.parent.parent.parent)
        return (not own, len(root.parts), root, extensions.index(file.suffix))

    for length in range(len(parts), 0, -1):
        name = parts[length - 1]
        entries = sources.classes.get(tuple(parts[:length]), [])
        for _, file in sorted(entries, key=nearest):
            # A file named like a package is not the class around the import
            if length == len(parts) or name[:1].isupper() or _declares(file, name):
                return file

    # Kotlin does not require a file to be named after its class
    for length in range(len(parts) - 1, 0, -1):
        entries = sources.kotlin_files.get(tuple(parts[:length]), [])
        for _, file in sorted(entries, key=nearest):
            if _declares(file, parts[length]):
                return file

    return None


def _declares(file: Path, name: str) -> bool:
    declaration = (
        r"^[ \t]*(?:[\w@()]+[ \t]+)*(?:class|@?interface|object|typealias|trait|enum"
        rf"|record)[ \t]+{re.escape(name)}(?![\w$])"
    )
    text = file.read_text(encoding="utf-8", errors="ignore")
    return re.search(declaration, text, re.MULTILINE) is not None


def _list_sources(base_dir: Path) -> _ProjectSources:
    # Imported here: indexing config and the walker both depend on the parsers
    from chunkhound.core.config.indexing_config import IndexingConfig
    from chunkhound.utils.file_patterns import walk_directory_tree
    from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine

    ignore_engine = build_repo_aware_ignore_engine(
        root=base_dir,
        sources=["gitignore"],
        config_exclude=IndexingConfig().get_effective_config_excludes(),
    )
    files, _ = walk_directory_tree(
        base_dir,
        base_dir,
        [f"**/*{extension}" for extension in JAVA_EXTENSIONS],
        [],
        {base_dir: []},
        ignore_engine=ignore_engine,
    )

    sources = _ProjectSources()
    for file in files:
        parts = file.relative_to(base_dir).parts
        for index in range(len(parts) - 3):
            if parts[index : index + 2] == ("src", "main") and (
                parts[index + 2] in _SOURCE_DIRS
            ):
                root = base_dir.joinpath(*parts[: index + 3])
                package = parts[index + 3 : -1]
                entry = (root, file)
                sources.classes.setdefault((*package, file.stem), []).append(entry)
                if file.suffix == ".kt":
                    sources.kotlin_files.setdefault(package, []).append(entry)
                break
    return sources


def _near_roots(base_dir: Path, source_file: Path) -> Iterator[Path]:
    """Yield the roots that need no listing, nearest to the file first."""
    if source_file.is_relative_to(base_dir):
        yield from _own_roots(base_dir, source_file)
    yield base_dir
    yield base_dir / "src"
    yield from _module_roots(base_dir)


def _own_roots(base_dir: Path, source_file: Path) -> Iterator[Path]:
    """Yield the source root of a file and the other roots of its module."""
    ancestors = []
    for directory in source_file.parents:
        if directory == base_dir:
            break
        if directory.name in _SOURCE_DIRS and directory.parent.parent.name == "src":
            # .../src/test/java also sees .../src/main/java and .../src/main/kotlin
            yield directory
            yield from _module_roots(directory.parent.parent.parent)
            return
        if directory.name == "src":
            yield directory
            return
        ancestors.append(directory)
    # No standard layout, so any directory above the file may be its root
    yield from ancestors


def _module_roots(module_dir: Path) -> Iterator[Path]:
    for name in _SOURCE_DIRS:
        yield module_dir / "src" / "main" / name
