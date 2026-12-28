"""Import resolution service for deep research synthesis.

This module provides utilities for resolving import statements to their source files
by delegating to language-specific import resolution logic in parser mappings.

The ImportResolverService uses the existing tree-sitter parser infrastructure to
extract imports and then calls language-specific resolvers to map imports to file paths.

Architecture:
- Extract imports using ImportContextService (via tree-sitter parsers)
- Resolve each import using LanguageMapping.resolve_import_paths()
- Cache resolved imports to avoid redundant resolution
- Handle external imports gracefully (returns empty list, skipped from results)

Usage:
    service = ImportResolverService(parser_factory)

    # Resolve all imports in a file
    paths = await service.resolve_imports(
        file_path="src/main.py",
        content="import os\\nfrom pathlib import Path",
        base_dir=Path("/project")
    )

    # Clear cache when needed
    service.clear_cache()
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from chunkhound.parsers.mappings.base import BaseMapping
from chunkhound.parsers.parser_factory import ParserFactory
from chunkhound.services.research.shared.import_context import ImportContextService

if TYPE_CHECKING:
    from chunkhound.core.config.indexing_config import IndexingConfig


class ImportResolverService:
    """Resolve import statements to source file paths."""

    def __init__(
        self,
        parser_factory: ParserFactory,
        indexing: "IndexingConfig | None" = None,
    ):
        """Initialize import resolver service.

        Args:
            parser_factory: Factory for creating parsers
            indexing: Settings the project is indexed with, so that imports only
                resolve to files that can be in the database
        """
        self._parser_factory = parser_factory
        self._indexing = indexing
        # Mappings used so far, which can keep what they learned about a project
        self._mappings: set[BaseMapping] = set()
        self._import_context_service = ImportContextService(parser_factory)
        # Cache: (file_path, import_text) -> resolved_paths
        self._resolution_cache: dict[tuple[str, str], list[Path]] = {}

    async def resolve_imports(
        self,
        file_path: str,
        content: str,
        base_dir: Path,
    ) -> list[Path]:
        """Resolve all imports in a file to their source file paths.

        Extracts import statements using ImportContextService, then resolves each
        import to a file path using language-specific mapping logic.

        Args:
            file_path: File path (for language detection and caching)
            content: File content to parse
            base_dir: Project root directory for import resolution

        Returns:
            List of resolved file paths (external/unresolvable imports skipped)

        Examples:
            >>> service = ImportResolverService(parser_factory)
            >>> paths = await service.resolve_imports(
            ...     "src/main.py",
            ...     "import utils\\nfrom pathlib import Path",
            ...     Path("/project")
            ... )
            >>> paths
            [Path('/project/src/utils.py')]  # pathlib is external, skipped
        """
        # A relative base would be joined twice when a mapping anchors to it
        base_dir = base_dir.absolute()

        # Extract imports using ImportContextService
        import_statements = self._import_context_service.get_file_imports(
            file_path, content
        )

        if not import_statements:
            logger.debug(f"No imports found in {file_path}")
            return []

        # Create parser for this file to get language mapping
        parser: Any = self._parser_factory.create_parser_for_file(Path(file_path))

        # Check if parser has extractor with mapping
        if not hasattr(parser, "extractor") or not hasattr(parser.extractor, "mapping"):
            logger.debug(f"Parser lacks mapping for import resolution: {file_path}")
            return []

        mapping = parser.extractor.mapping
        if isinstance(mapping, BaseMapping):
            mapping.configure_import_resolution(self._indexing)
            self._mappings.add(mapping)
        # Mappings anchor dotted imports to source_file.parent, so a relative
        # database path would resolve imports against the process working directory.
        source_file = Path(file_path)
        if not source_file.is_absolute():
            source_file = base_dir / source_file

        # Resolve each import
        resolved_paths: list[Path] = []
        for import_text in import_statements:
            try:
                # Check cache first
                cache_key = (file_path, import_text)
                if cache_key in self._resolution_cache:
                    cached_paths = self._resolution_cache[cache_key]
                    if cached_paths:
                        resolved_paths.extend(cached_paths)
                    continue

                # Call language-specific resolver (supports multi-import)
                paths_for_import = mapping.resolve_import_paths(
                    import_text, base_dir, source_file
                )

                # Cache result (including empty list for external imports)
                self._resolution_cache[cache_key] = paths_for_import

                # Add to results if resolved (skip empty)
                if paths_for_import:
                    resolved_paths.extend(paths_for_import)
                    logger.debug(
                        f"Resolved import '{import_text}' -> {paths_for_import}"
                    )
                else:
                    logger.debug(
                        f"Skipped external/unresolvable import: '{import_text}'"
                    )

            except Exception as e:
                logger.warning(
                    f"Failed to resolve import '{import_text}' in {file_path}: {e}"
                )
                # Cache empty list to avoid retrying failed resolutions
                self._resolution_cache[(file_path, import_text)] = []

        logger.debug(
            f"Resolved {len(resolved_paths)}/{len(import_statements)} imports "
            f"in {file_path}"
        )
        return resolved_paths

    def clear_cache(self) -> None:
        """Clear all caches (import extraction and resolution).

        Useful for freeing memory after synthesis or when file contents
        may have changed.
        """
        import_cache_size = len(self._import_context_service._import_cache)
        resolution_cache_size = len(self._resolution_cache)

        self._import_context_service.clear_cache()
        self._resolution_cache.clear()
        for mapping in self._mappings:
            mapping.clear_import_cache()

        logger.debug(
            f"Cleared import resolver caches "
            f"(imports: {import_cache_size}, resolutions: {resolution_cache_size})"
        )
