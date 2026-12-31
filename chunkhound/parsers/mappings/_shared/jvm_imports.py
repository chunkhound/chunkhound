"""Shared import resolution for JVM languages (Java, Kotlin, Groovy)."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from chunkhound.core.config.indexing_config import IndexingConfig

_SOURCE_DIRS = ("java", "kotlin", "groovy")

# Extensions tried for an import, the importing file's own language first
JAVA_EXTENSIONS = (".java", ".kt", ".groovy")
KOTLIN_EXTENSIONS = (".kt", ".java", ".groovy")
GROOVY_EXTENSIONS = (".groovy", ".java", ".kt")


class _SourceFile(NamedTuple):
    root: Path
    module: Path
    file: Path


@dataclass
class _ProjectSources:
    """The files under every source root of a project."""

    # Path below the root, without extension -> files
    classes: dict[tuple[str, ...], list[_SourceFile]] = field(default_factory=dict)
    # Package -> its Kotlin files, which can declare any name
    kotlin_files: dict[tuple[str, ...], list[_SourceFile]] = field(default_factory=dict)


class JvmImportResolver:
    """Find the file that declares an imported class.

    The importing file's own roots are probed first. When that finds nothing,
    the project is listed once, with the file walker and ignore rules that
    indexing uses. The listing is kept until ``clear_cache``.
    """

    def __init__(self) -> None:
        self._indexing: IndexingConfig | None = None
        self._projects: dict[Path, _ProjectSources] = {}
        self._declared: dict[tuple[Path, str], bool] = {}

    def configure(self, indexing: "IndexingConfig | None") -> None:
        """Use the exclude rules that the project is indexed with."""
        if indexing is not self._indexing:
            self._indexing = indexing
            self.clear_cache()

    def clear_cache(self) -> None:
        """Forget the project listing and what its files declare."""
        self._projects.clear()
        self._declared.clear()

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
        named_alike = None
        # _listed only lists the project if no probed file declares the name
        for file, length in chain(
            _probe(parts, extensions, roots),
            self._listed(base_dir, parts, extensions, source_file),
        ):
            if self._holds(file, parts, length):
                return [file]
            if length == len(parts) and file.stem == parts[-1]:
                named_alike = named_alike or file
        # A top level function or a Groovy script declares no type of its name
        return [named_alike] if named_alike else []

    def _listed(
        self,
        base_dir: Path,
        parts: Sequence[str],
        extensions: Sequence[str],
        source_file: Path,
    ) -> Iterator[tuple[Path, int]]:
        """Yield files of the whole project, with the length of path they match."""
        if base_dir not in self._projects:
            self._projects[base_dir] = _list_sources(base_dir, self._indexing)
        sources = self._projects[base_dir]

        def nearest(entry: _SourceFile) -> tuple[bool, int, bool, Path, int]:
            # The importing file's module comes first, and main before test
            return (
                not source_file.is_relative_to(entry.module),
                len(entry.root.parts),
                entry.root.parent.name != "main",
                entry.root,
                extensions.index(entry.file.suffix.lower()),
            )

        for length in range(len(parts), 0, -1):
            entries = sources.classes.get(tuple(parts[:length]), [])
            for entry in sorted(entries, key=nearest):
                yield entry.file, length

        # Kotlin does not require a file to be named after its class
        for length in range(len(parts) - 1, 0, -1):
            entries = sources.kotlin_files.get(tuple(parts[:length]), [])
            for entry in sorted(entries, key=nearest):
                yield entry.file, length + 1

    def _holds(self, file: Path, parts: Sequence[str], length: int) -> bool:
        """Whether a file is where ``parts[length - 1]`` is declared."""
        name = parts[length - 1]
        # A Java file carries the name of its class; Kotlin and Groovy need not.
        # A lower case Java name can also be a file that is named like a package.
        if file.suffix.lower() == ".java":
            if length == len(parts) or name[:1].isupper():
                return True
        if (file, name) not in self._declared:
            self._declared[file, name] = _declares(file, name)
        return self._declared[file, name]


class JvmImportMapping:
    """Import cache hooks of the mappings that use ``JvmImportResolver``."""

    _jvm_imports: JvmImportResolver

    def configure_import_resolution(self, indexing: "IndexingConfig | None") -> None:
        self._jvm_imports.configure(indexing)

    def clear_import_cache(self) -> None:
        self._jvm_imports.clear_cache()


def _probe(
    parts: Sequence[str], extensions: Sequence[str], roots: Sequence[Path]
) -> Iterator[tuple[Path, int]]:
    for length in range(len(parts), 0, -1):
        # A nested class or a static member is declared in the file of the class
        # around it. A lower case name is taken for a package here; the project
        # listing handles classes that are named that way.
        if length < len(parts) and not parts[length - 1][:1].isupper():
            break
        for root in roots:
            for extension in extensions:
                candidate = root.joinpath(*parts[:length]).with_suffix(extension)
                if candidate.is_file():
                    yield candidate, length


def _declares(file: Path, name: str) -> bool:
    modifier = r"(?:@[\w.]+(?:\([^)\n]*\))?|[\w@()]+)[ \t]+"
    declaration = (
        rf"^[ \t]*(?:{modifier})*(?:class|@?interface|object|typealias|trait|enum"
        rf"|record)[ \t]+{re.escape(name)}(?![\w$])"
    )
    text = file.read_text(encoding="utf-8", errors="ignore")
    return re.search(declaration, text, re.MULTILINE) is not None


def _source_root(base_dir: Path, file: Path) -> tuple[Path, Path] | None:
    """Return the source root and the module of a file in a standard layout."""
    for directory in file.parents:
        if directory == base_dir:
            break
        # <module>/src/<main, test, ...>/<language>
        if directory.name in _SOURCE_DIRS and directory.parent.parent.name == "src":
            return directory, directory.parent.parent.parent
        if directory.name == "src":
            return directory, directory.parent
    return None


def _project_files(base_dir: Path, indexing: "IndexingConfig | None") -> list[Path]:
    # Imported here: indexing config and the walker both depend on the parsers
    from chunkhound.core.config.indexing_config import IndexingConfig
    from chunkhound.utils.file_patterns import walk_directory_tree
    from chunkhound.utils.ignore_engine import (
        build_repo_aware_ignore_engine,
        global_gitignore_excludes,
    )

    indexing = indexing or IndexingConfig()
    excludes = indexing.get_effective_config_excludes() + global_gitignore_excludes()
    ignore_engine = build_repo_aware_ignore_engine(
        root=base_dir,
        sources=indexing.resolve_ignore_sources(),
        config_exclude=excludes,
    )
    patterns = [f"**/*{extension}" for extension in JAVA_EXTENSIONS]
    files, _ = walk_directory_tree(
        base_dir,
        base_dir,
        patterns,
        excludes,
        {base_dir: []},
        ignore_engine=ignore_engine,
    )
    return files


def _list_sources(base_dir: Path, indexing: "IndexingConfig | None") -> _ProjectSources:
    sources = _ProjectSources()
    for file in _project_files(base_dir, indexing):
        _add_source(sources, base_dir, file)
    return sources


def _add_source(sources: _ProjectSources, base_dir: Path, file: Path) -> None:
    found = _source_root(base_dir, file)
    if found is None:
        return
    root, module = found
    package = file.parent.relative_to(root).parts
    entry = _SourceFile(root, module, file)
    sources.classes.setdefault((*package, file.stem), []).append(entry)
    if file.suffix.lower() == ".kt":
        sources.kotlin_files.setdefault(package, []).append(entry)


def _near_roots(base_dir: Path, source_file: Path) -> Iterator[Path]:
    """Yield the roots that need no listing, nearest to the file first."""
    if source_file.is_relative_to(base_dir):
        yield from _own_roots(base_dir, source_file)
    yield base_dir
    yield base_dir / "src"
    yield from _module_roots(base_dir)


def _own_roots(base_dir: Path, source_file: Path) -> Iterator[Path]:
    """Yield the source root of a file and the other roots of its module."""
    found = _source_root(base_dir, source_file)
    if found is None:
        # No standard layout, so any directory above the file may be its root
        for directory in source_file.parents:
            if directory == base_dir:
                return
            yield directory
        return
    root, module = found
    yield root
    if root.name in _SOURCE_DIRS:
        # .../src/test/java also sees .../src/main/java and .../src/main/kotlin
        yield from _module_roots(module)


def _module_roots(module_dir: Path) -> Iterator[Path]:
    for name in _SOURCE_DIRS:
        yield module_dir / "src" / "main" / name
