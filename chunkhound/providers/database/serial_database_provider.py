"""Base class for database providers requiring single-threaded execution."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from chunkhound.core.exceptions import DatabaseError
from chunkhound.core.models import Chunk, File
from chunkhound.core.types.common import ChunkId
from chunkhound.embeddings import EmbeddingManager
from chunkhound.file_discovery_cache import FileDiscoveryCache
from chunkhound.providers.database.lifecycle import (
    Readiness,
    owns_readiness,
    readiness_owner,
)
from chunkhound.providers.database.serial_executor import (
    DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS,
    SerialDatabaseExecutor,
)
from chunkhound.utils.logging_guard import log_if_not_mcp

# Type hinting only
if TYPE_CHECKING:
    from chunkhound.core.config.database_config import DatabaseConfig
    from chunkhound.services.embedding_service import EmbeddingService
    from chunkhound.services.indexing_coordinator import IndexingCoordinator
    from chunkhound.services.search_service import SearchService

# Executor operations that open or close the connection themselves, so they must
# not wait for the database to be open.
_LIFECYCLE_OPERATIONS = frozenset({"connect", "disconnect"})


class SerialDatabaseProvider(ABC):
    """Base class for database providers requiring single-threaded execution.

    This class provides the common serial execution pattern for providers
    whose connection must be driven from a single thread. ChunkHound drives
    DuckDB this way so locking and checkpointing stay predictable.

    Subclasses must implement:
    - _create_connection(): Create and return a database connection
    - _get_schema_sql(): Return SQL for creating the schema (if applicable)
    - Additional _executor_* methods for provider-specific operations
    """

    def __init__(
        self,
        db_path: Path | str,
        base_directory: Path,
        embedding_manager: EmbeddingManager | None = None,
        config: "DatabaseConfig | None" = None,
    ):
        """Initialize serial database provider.

        Args:
            db_path: Path to database file or directory
            base_directory: Base directory for path normalization (always set)
            embedding_manager: Optional embedding manager for vector generation
            config: Database configuration for provider-specific settings
        """
        self._services_initialized = False
        self.embedding_manager = embedding_manager
        self.config = config
        self._db_path = db_path

        # Create serial executor for all database operations.
        # Timeout comes from DatabaseConfig (JSON/env/CLI); None keeps the
        # built-in per-operation defaults (30s normal, 660s compaction).
        execute_timeout = (
            config.execute_timeout_seconds if config is not None else None
        )
        drain_timeout = (
            config.shutdown_drain_timeout_seconds
            if config is not None
            else DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS
        )
        self._executor = SerialDatabaseExecutor(
            execute_timeout_seconds=execute_timeout,
            shutdown_drain_timeout_seconds=drain_timeout,
        )

        # Service layer components
        self._indexing_coordinator: IndexingCoordinator | None = None
        self._search_service: SearchService | None = None
        self._embedding_service: EmbeddingService | None = None

        # File discovery cache for performance optimization
        self._file_discovery_cache = FileDiscoveryCache()

        # Base directory for path normalization (immutable after initialization)
        self._base_directory: Path = base_directory

        # The database opens on connect() or on the first operation.
        self._readiness = Readiness()
        self._closed = False

    @abstractmethod
    def _create_connection(self) -> Any:
        """Create and return a database connection.

        This method is called from within the executor thread to create
        a thread-local connection.

        Returns:
            Database connection object
        """
        ...

    @abstractmethod
    def _get_schema_sql(self) -> list[str] | None:
        """Get SQL statements for creating the database schema.

        Returns:
            List of SQL statements, or None if not applicable
        """
        ...

    @property
    def db_path(self) -> Path | str:
        """Database connection path or identifier."""
        return self._db_path

    @property
    def is_connected(self) -> bool:
        """Check if database connection is active."""
        # For serial providers, we consider it connected if executor exists
        return self._executor is not None

    @property
    def last_activity_time(self) -> float | None:
        """Get the last database activity time.

        Returns:
            Unix timestamp of last activity, or None if no activity yet
        """
        if self._executor:
            return self._executor.get_last_activity_time()
        return None

    def connect(self) -> None:
        """Open the database now, even if it is already open.

        This reopens the connection after a compaction or a Rust run released
        it. A failed open leaves the provider usable: the next ``connect()`` or
        ``ensure_ready*`` call tries again.
        """
        self._ensure_ready(force=True)

    def ensure_ready(self) -> None:
        """Open the database if it is not open yet.

        Idempotent. Concurrent callers share one open and all get its failure.
        """
        self._ensure_ready(force=False)

    async def ensure_ready_async(self) -> None:
        """Open the database if it is not open yet, without blocking the loop."""
        if owns_readiness(self):
            return
        self._raise_if_closed()
        claim = self._readiness.claim(force=False)
        if claim is not None:
            await self._readiness.wait_async(claim, self._open_ready)

    def _ensure_ready(self, *, force: bool) -> None:
        if owns_readiness(self):
            return
        self._raise_if_closed()
        claim = self._readiness.claim(force)
        if claim is not None:
            self._readiness.wait(claim, self._open_ready)

    def _raise_if_closed(self) -> None:
        # close() shuts the executor down, so the database cannot be reopened.
        if self._closed:
            raise RuntimeError(f"{self.__class__.__name__} is closed")

    def _open_ready(self) -> None:
        with readiness_owner(self):
            self._open()

    def _open(self) -> None:
        """Compose the services if needed, then open the database.

        Runs once per readiness attempt; subclasses extend it.
        """
        try:
            # A directly built provider composes its own services. Compose before
            # opening, so a composition failure leaves no connection or file lock.
            self._initialize_shared_instances()

            # Execute connection in DB thread to ensure proper initialization
            self._execute_in_db_thread_sync("connect")

            logger.info(f"{self.__class__.__name__} initialization complete")

        except Exception as e:
            logger.error(f"{self.__class__.__name__} connection failed: {e}")
            raise

    def close(self) -> None:
        """Close database connection and cleanup resources.

        This is the primary method tests and external code should use for cleanup.
        """
        self.disconnect(skip_checkpoint=False)

    def disconnect(self, skip_checkpoint: bool = False) -> None:
        """Close database connection with optional checkpointing."""
        if self._closed:
            return
        opened = self._readiness.ready
        self._closed = True
        self._readiness.reset()
        try:
            # Perform final operations in DB thread. A provider that never opened
            # has nothing to checkpoint, and running the disconnect would open a
            # connection just to close it; the shutdown below closes any left.
            if opened:
                self._execute_in_db_thread_sync("disconnect", skip_checkpoint)
        finally:
            # Clear thread-local storage
            self._executor.clear_thread_local()
            # Shutdown executor with Windows-specific handling
            self._executor.shutdown(wait=True)

    def release_for_rust_pipeline(self) -> None:
        """Close the DuckDB connection without shutting down the executor.

        Called before handing write ownership to the Rust pipeline.  Unlike
        disconnect(), this keeps the ThreadPoolExecutor alive so connect()
        can reopen the connection once the Rust pipeline has finished.

        Raises:
            DatabaseError: if the connection could not be closed. The caller
                must not proceed to hand write ownership to the Rust pipeline
                in that case — Python's DuckDB connection would still be open
                on the same file Rust is about to write to.
        """
        # Whatever the outcome, the connection must be reopened before use.
        self._readiness.reset()
        try:
            self._execute_in_db_thread_sync(
                "disconnect", False, _bypass_rust_pipeline_guard=True
            )
        except Exception as e:
            raise DatabaseError(
                operation="release_for_rust_pipeline",
                reason=(
                    "failed to close the Python DuckDB connection before "
                    f"handing write ownership to the Rust pipeline: {e}"
                ),
            ) from e
        finally:
            self._executor.clear_thread_local()

    def set_rust_pipeline_in_progress(self, active: bool) -> None:
        """Publish whether the Rust pipeline currently owns the database file."""
        self._executor.set_rust_pipeline_in_progress(active)

    def is_rust_pipeline_in_progress(self) -> bool:
        """Return True when the Rust pipeline currently owns the database file."""
        return self._executor.is_rust_pipeline_in_progress()

    def note_rust_pipeline_progress(self, phase: str) -> None:
        """Record that the Rust run holding the file reported progress in phase."""
        self._executor.note_rust_pipeline_progress(phase)

    def rust_pipeline_progress(self) -> tuple[float, str | None] | None:
        """Return (seconds since any stage's progress, its phase) in a Rust hold."""
        return self._executor.rust_pipeline_progress()

    def rust_pipeline_store_phase(self) -> str | None:
        """Return the phase the store stage last reported during a Rust hold."""
        return self._executor.rust_pipeline_store_phase()

    def is_compaction_in_progress(self) -> bool:
        """Return True while a compaction holds the database file."""
        return self._executor.is_compaction_in_progress()

    def _execute_in_db_thread_sync(self, operation_name: str, *args, **kwargs) -> Any:
        """Execute operation synchronously in DB thread, once the database is open."""
        if self._opens_before(operation_name):
            self.ensure_ready()
        return self._executor.execute_sync(self, operation_name, *args, **kwargs)

    async def _execute_in_db_thread(self, operation_name: str, *args, **kwargs) -> Any:
        """Execute operation asynchronously in DB thread, once the database is open."""
        if self._opens_before(operation_name):
            await self.ensure_ready_async()
        return await self._executor.execute_async(self, operation_name, *args, **kwargs)

    def _opens_before(self, operation_name: str) -> bool:
        """Whether the database must be opened before running the operation.

        While a compaction or a Rust run holds the database file, the executor
        rejects the operation with its usual error, so there is nothing to open.
        """
        return not (
            operation_name in _LIFECYCLE_OPERATIONS
            or self.is_compaction_in_progress()
            or self.is_rust_pipeline_in_progress()
        )

    def get_base_directory(self) -> Path:
        """Get the current base directory for path normalization."""
        return self._base_directory

    def bind_services(
        self,
        indexing_coordinator: "IndexingCoordinator",
        search_service: "SearchService",
        embedding_service: "EmbeddingService",
    ) -> None:
        """Bind this provider to exactly one owner-retained service graph."""
        if self._services_initialized:
            if (
                self._indexing_coordinator is not indexing_coordinator
                or self._search_service is not search_service
                or self._embedding_service is not embedding_service
            ):
                raise RuntimeError("Provider already belongs to a service graph")
            return
        self._indexing_coordinator = indexing_coordinator
        self._search_service = search_service
        self._embedding_service = embedding_service
        self._services_initialized = True

    def _initialize_shared_instances(self) -> None:
        """Compose directly constructed providers locally, without reopening them."""
        if self._services_initialized:
            return
        # TODO(#856): delete once every provider is bound by the registry that owns
        # it; until then a directly built provider needs this standalone graph.
        # Imported here: the registry and config modules import this interface.
        from chunkhound.core.config.config import Config
        from chunkhound.core.config.database_config import DatabaseConfig
        from chunkhound.registry import ProviderRegistry

        config = Config(
            target_dir=self._base_directory,
            database=self.config or DatabaseConfig(),
            embeddings_disabled=self.embedding_manager is None,
            skip_layers={"env", "global", "local_config", "config_file", "cli"},
        )
        ProviderRegistry().configure_existing(self, config, self.embedding_manager)

    # Default _executor_* methods that subclasses can override

    def _executor_connect(self, conn: Any, state: dict[str, Any]) -> None:
        """Default executor method for connect - runs in DB thread.

        Subclasses can override to add provider-specific initialization.
        """
        logger.info("Database connection established in executor thread")

    def _executor_disconnect(
        self, conn: Any, state: dict[str, Any], skip_checkpoint: bool
    ) -> None:
        """Default executor method for disconnect - runs in DB thread.

        Subclasses should override to add provider-specific cleanup.
        """
        try:
            # Close connection
            if conn:
                conn.close()
            logger.info("Database connection closed in executor thread")
        except Exception as e:
            logger.error(f"Error closing connection: {e}")

    # Common capability detection pattern using hasattr()

    def search_semantic(
        self,
        query_embedding: list[float],
        provider: str,
        model: str,
        page_size: int = 10,
        offset: int = 0,
        threshold: float | None = None,
        path_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Perform semantic vector search if supported."""
        if not hasattr(self, "_executor_search_semantic"):
            return [], {"error": "Semantic search not supported by this provider"}

        return self._execute_in_db_thread_sync(
            "search_semantic",
            query_embedding,
            provider,
            model,
            page_size,
            offset,
            threshold,
            path_filter,
        )

    def search_regex(
        self,
        pattern: str,
        page_size: int = 10,
        offset: int = 0,
        path_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Perform regex search if supported (synchronous)."""
        if not hasattr(self, "_executor_search_regex"):
            return [], {"error": "Regex search not supported by this provider"}

        return self._execute_in_db_thread_sync(
            "search_regex", pattern, page_size, offset, path_filter
        )

    async def search_regex_async(
        self,
        pattern: str,
        page_size: int = 10,
        offset: int = 0,
        path_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Async variant of search_regex."""
        if not hasattr(self, "_executor_search_regex"):
            return [], {"error": "Regex search not supported by this provider"}

        return await self._execute_in_db_thread(
            "search_regex", pattern, page_size, offset, path_filter
        )

    async def get_chunk_similarities_async(
        self,
        chunk_ids: list[int],
        query_embedding: list[float],
        provider: str,
        model: str,
    ) -> dict[int, float]:
        """Async: batch cosine similarity between query embedding and stored chunk embeddings."""
        if not hasattr(self, "_executor_get_chunk_similarities"):
            return {}
        return cast(
            dict[int, float],
            await self._execute_in_db_thread(
                "get_chunk_similarities", chunk_ids, query_embedding, provider, model
            ),
        )

    async def get_stats_async(self) -> dict[str, int]:
        """Async variant of get_stats."""
        return cast(dict[str, int], await self._execute_in_db_thread("get_stats"))

    def delete_file_completely(self, file_path: str) -> bool:
        """Delete a file and all its associated chunks/embeddings."""
        return cast(
            bool,
            self._execute_in_db_thread_sync("delete_file_completely", file_path),
        )

    async def delete_file_completely_async(self, file_path: str) -> bool:
        """Async variant of delete_file_completely."""
        return cast(
            bool,
            await self._execute_in_db_thread("delete_file_completely", file_path),
        )

    async def delete_files_batch_async(self, file_paths: list[str]) -> int:
        """Async variant of delete_files_batch."""
        if not file_paths:
            return 0
        if hasattr(self, "_executor_delete_files_batch"):
            return cast(
                int,
                await self._execute_in_db_thread("delete_files_batch", file_paths),
            )

        deleted_count = 0
        for file_path in file_paths:
            if await self.delete_file_completely_async(file_path):
                deleted_count += 1
        return deleted_count

    async def begin_transaction_async(self) -> None:
        """Async variant of begin_transaction."""
        if not hasattr(self, "_executor_begin_transaction"):
            logger.debug("begin_transaction not supported by this provider")
            return
        await self._execute_in_db_thread("begin_transaction")

    async def commit_transaction_async(self, force_checkpoint: bool = False) -> None:
        """Async variant of commit_transaction."""
        if not hasattr(self, "_executor_commit_transaction"):
            logger.debug("commit_transaction not supported by this provider")
            return
        await self._execute_in_db_thread("commit_transaction", force_checkpoint)

    async def rollback_transaction_async(self) -> None:
        """Async variant of rollback_transaction."""
        if not hasattr(self, "_executor_rollback_transaction"):
            logger.debug("rollback_transaction not supported by this provider")
            return
        await self._execute_in_db_thread("rollback_transaction")

    async def store_file_result_async(
        self,
        file: File,
        plan_chunks: Callable[[int, list[Chunk]], tuple[list[int], list[Chunk]]],
    ) -> tuple[int, bool, list[Chunk]]:
        """Store one parsed file and its chunks in ONE executor submission."""
        return cast(
            tuple[int, bool, list[Chunk]],
            await self._execute_in_db_thread("store_file_result", file, plan_chunks),
        )

    def _executor_store_file_result(
        self,
        conn: Any,
        state: dict[str, Any],
        file: File,
        plan_chunks: Callable[[int, list[Chunk]], tuple[list[int], list[Chunk]]],
    ) -> tuple[int, bool, list[Chunk]]:
        """Upsert a file and apply its chunk changes inside one transaction.

        One submission, so no transaction is ever open between executor ops: a
        Rust handover's disconnect queues behind it and runs after the commit.
        Providers without transactions run the same steps plain.
        """
        transactional = hasattr(
            self, "_executor_begin_transaction"
        ) and not state.get("transaction_active", False)
        if transactional:
            self._executor_begin_transaction(conn, state)
        try:
            existing = cast(
                dict[str, Any] | None,
                self._executor_get_file_by_path(conn, state, str(file.path), False),
            )
            if existing:
                file_id = int(existing["id"])
                self._executor_update_file(
                    conn,
                    state,
                    file_id,
                    size_bytes=file.size_bytes,
                    mtime=file.mtime,
                    content_hash=file.content_hash,
                )
                existing_chunks = cast(
                    list[Chunk],
                    self._executor_get_chunks_by_file_id(conn, state, file_id, True),
                )
            else:
                file_id = self._executor_insert_file(conn, state, file)
                existing_chunks = []
            delete_ids, to_insert = plan_chunks(file_id, existing_chunks)
            if delete_ids and hasattr(self, "_executor_delete_chunks_batch"):
                self._executor_delete_chunks_batch(conn, state, delete_ids)
            inserted_ids = (
                self._executor_insert_chunks_batch(conn, state, to_insert)
                if to_insert
                else []
            )
            inserted = [
                chunk.with_id(ChunkId(chunk_id))
                for chunk, chunk_id in zip(to_insert, inserted_ids, strict=True)
            ]
            if transactional:
                self._executor_commit_transaction(conn, state, False)
        except BaseException:
            if transactional:
                try:
                    self._executor_rollback_transaction(conn, state)
                except Exception:
                    logger.warning(
                        f"Rollback failed after storing {file.path}", exc_info=True
                    )
            raise
        return file_id, bool(existing), inserted

    async def get_file_by_path_async(
        self, path: str, as_model: bool = False
    ) -> dict[str, Any] | File | None:
        """Async variant of get_file_by_path."""
        return cast(
            dict[str, Any] | File | None,
            await self._execute_in_db_thread("get_file_by_path", path, as_model),
        )

    async def update_file_async(self, file_id: int, **kwargs: Any) -> None:
        """Async variant of update_file."""
        await self._execute_in_db_thread("update_file", file_id, **kwargs)

    def refresh_file_mtimes(self, entries: list[tuple[str, float, str]]) -> int:
        """Store the mtime of hash-confirmed unchanged files (see the interface)."""
        if not entries:
            return 0
        return cast(
            int, self._execute_in_db_thread_sync("refresh_file_mtimes", entries)
        )

    async def refresh_file_mtimes_async(
        self, entries: list[tuple[str, float, str]]
    ) -> int:
        """Async variant of refresh_file_mtimes."""
        if not entries:
            return 0
        return cast(
            int, await self._execute_in_db_thread("refresh_file_mtimes", entries)
        )

    async def insert_file_async(self, file: File) -> int:
        """Async variant of insert_file."""
        return cast(int, await self._execute_in_db_thread("insert_file", file))

    async def record_skipped_file_async(
        self,
        path: str,
        name: str,
        extension: str,
        size: int,
        mtime: float,
        language: str | None,
        content_hash: str | None,
        skip_reason: str,
    ) -> None:
        """Async variant of record_skipped_file."""
        await self._execute_in_db_thread(
            "record_skipped_file",
            path,
            name,
            extension,
            size,
            mtime,
            language,
            content_hash,
            skip_reason,
        )

    async def get_chunks_by_file_id_async(
        self, file_id: int, as_model: bool = False
    ) -> list[dict[str, Any] | Chunk]:
        """Async variant of get_chunks_by_file_id."""
        return cast(
            list[dict[str, Any] | Chunk],
            await self._execute_in_db_thread(
                "get_chunks_by_file_id", file_id, as_model
            ),
        )

    async def insert_chunks_batch_async(self, chunks: list[Chunk]) -> list[int]:
        """Async variant of insert_chunks_batch."""
        return cast(
            list[int], await self._execute_in_db_thread("insert_chunks_batch", chunks)
        )

    async def delete_chunks_batch_async(self, chunk_ids: list[int]) -> None:
        """Async variant of delete_chunks_batch."""
        if not hasattr(self, "_executor_delete_chunks_batch"):
            logger.debug("delete_chunks_batch not supported by this provider")
            return
        await self._execute_in_db_thread("delete_chunks_batch", chunk_ids)

    def search_chunks_regex(
        self, pattern: str, file_path: str | None = None
    ) -> list[dict[str, Any]]:
        """Backward compatibility wrapper for legacy search_chunks_regex calls."""
        results, _ = self.search_regex(
            pattern=pattern,
            path_filter=file_path,
            page_size=1000,  # Large page for legacy behavior
        )
        return results

    def search_text(
        self, query: str, page_size: int = 10, offset: int = 0
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Perform text search if supported."""
        if not hasattr(self, "_executor_search_text"):
            return [], {"error": "Text search not supported by this provider"}

        return cast(
            tuple[list[dict[str, Any]], dict[str, Any]],
            self._execute_in_db_thread_sync("search_text", query, page_size, offset),
        )

    # Capability detection methods

    def supports_semantic_search(self) -> bool:
        """Check if this provider supports semantic search."""
        return hasattr(self, "_executor_search_semantic")

    def supports_regex_search(self) -> bool:
        """Check if this provider supports regex search."""
        return hasattr(self, "_executor_search_regex")

    def supports_text_search(self) -> bool:
        """Check if this provider supports text search."""
        return hasattr(self, "_executor_search_text")

    # Transaction management

    def begin_transaction(self) -> None:
        """Begin a database transaction if supported."""
        if not hasattr(self, "_executor_begin_transaction"):
            logger.debug("begin_transaction not supported by this provider")
            return
        self._execute_in_db_thread_sync("begin_transaction")

    def commit_transaction(self, force_checkpoint: bool = False) -> None:
        """Commit the current transaction if supported."""
        if not hasattr(self, "_executor_commit_transaction"):
            logger.debug("commit_transaction not supported by this provider")
            return
        self._execute_in_db_thread_sync("commit_transaction", force_checkpoint)

    def rollback_transaction(self) -> None:
        """Rollback the current transaction if supported."""
        if not hasattr(self, "_executor_rollback_transaction"):
            logger.debug("rollback_transaction not supported by this provider")
            return
        self._execute_in_db_thread_sync("rollback_transaction")

    def delete_chunks_batch(self, chunk_ids: list[int]) -> None:
        """Delete multiple chunks by ID efficiently (with embedding cleanup)."""
        if not hasattr(self, "_executor_delete_chunks_batch"):
            logger.debug("delete_chunks_batch not supported by this provider")
            return
        self._execute_in_db_thread_sync("delete_chunks_batch", chunk_ids)

    def delete_files_batch(self, file_paths: list[str]) -> int:
        """Delete multiple files and their associated chunks/embeddings."""
        if not file_paths:
            return 0
        if hasattr(self, "_executor_delete_files_batch"):
            return cast(
                int,
                self._execute_in_db_thread_sync("delete_files_batch", file_paths),
            )

        deleted_count = 0
        for file_path in file_paths:
            if self.delete_file_completely(file_path):
                deleted_count += 1
        return deleted_count

    # File processing integration

    async def process_file(
        self, file_path: Path, skip_embeddings: bool = False
    ) -> dict[str, Any]:
        """Process a file end-to-end: parse, chunk, and store in database.

        Delegates to IndexingCoordinator for actual processing.
        """
        try:
            logger.info(f"Processing file: {file_path}")

            # Check if file exists and is readable
            if not file_path.exists() or not file_path.is_file():
                raise ValueError(f"File not found or not readable: {file_path}")

            # Use IndexingCoordinator to process the file
            if not self._indexing_coordinator:
                raise RuntimeError("IndexingCoordinator not initialized")

            return await self._indexing_coordinator.process_file(
                file_path, skip_embeddings=skip_embeddings
            )

        except Exception as e:
            logger.error(f"Failed to process file {file_path}: {e}")
            return {"status": "error", "error": str(e), "chunks": 0}

    async def process_directory(
        self,
        directory: Path,
        patterns: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Process all supported files in a directory."""
        try:
            if patterns is None:
                patterns = [
                    "**/*.py",
                    "**/*.java",
                    "**/*.cs",
                    "**/*.ts",
                    "**/*.js",
                    "**/*.tsx",
                    "**/*.jsx",
                    "**/*.md",
                    "**/*.markdown",
                ]

            files_processed = 0
            total_chunks = 0
            total_embeddings = 0
            errors = []

            # Find files matching patterns
            all_files = []
            for pattern in patterns:
                files = list(directory.glob(pattern))
                all_files.extend(files)

            # Remove duplicates and filter out excluded patterns
            unique_files = list(set(all_files))
            if exclude_patterns:
                filtered_files = []
                for file_path in unique_files:
                    exclude = False
                    for exclude_pattern in exclude_patterns:
                        if file_path.match(exclude_pattern):
                            exclude = True
                            break
                    if not exclude:
                        filtered_files.append(file_path)
                unique_files = filtered_files

            logger.info(f"Processing {len(unique_files)} files in {directory}")

            # Compose once so a failure surfaces here, not as a per-file error
            self._initialize_shared_instances()

            # Process each file
            for file_path in unique_files:
                try:
                    # Delegate to IndexingCoordinator for file processing
                    result = await self._indexing_coordinator.process_file(
                        file_path, skip_embeddings=False
                    )

                    if result["status"] == "success":
                        files_processed += 1
                        total_chunks += result.get("chunks", 0)
                        total_embeddings += result.get("embeddings", 0)
                    elif result["status"] == "error":
                        errors.append(
                            f"{file_path}: {result.get('error', 'Unknown error')}"
                        )
                    # Skip files with status "up_to_date", "skipped", etc.

                except Exception as e:
                    error_msg = f"{file_path}: {str(e)}"
                    errors.append(error_msg)
                    logger.error(f"Error processing {file_path}: {e}")

            result = {
                "status": "success",
                "files_processed": files_processed,
                "total_files": len(unique_files),
                "total_chunks": total_chunks,
                "total_embeddings": total_embeddings,
            }

            if errors:
                result["errors"] = errors
                result["error_count"] = len(errors)

            logger.info(
                f"Directory processing complete: {files_processed}/{len(unique_files)} files, "
                f"{total_chunks} chunks, {total_embeddings} embeddings"
            )

            return result

        except Exception as e:
            logger.error(f"Failed to process directory {directory}: {e}")
            return {"status": "error", "error": str(e), "files_processed": 0}

    # Default implementations that raise NotImplementedError
    # Subclasses should implement these as _executor_* methods

    def create_schema(self) -> None:
        """Create database schema for files, chunks, and embeddings."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement create_schema"
        )

    def create_indexes(self) -> None:
        """Create database indexes for performance optimization."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement create_indexes"
        )

    def health_check(self) -> dict[str, Any]:
        """Perform health check and return status information."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement health_check"
        )

    def get_connection_info(self) -> dict[str, Any]:
        """Get information about the database connection."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_connection_info"
        )

    def optimize_tables(self) -> None:
        """Optimize tables by compacting fragments and rebuilding indexes."""
        # Default no-op implementation
        pass

    def should_optimize(self, operation: str = "") -> bool:
        """Check if optimization is warranted.

        Default returns False: assumes database self-manages optimization
        (e.g., DuckDB's WAL/MVCC automatic checkpointing).

        Override in providers that make an explicit optimization decision
        (for example, DuckDB compaction once `fragmentation_threshold_pct`
        is exceeded).
        """
        return False

    def ensure_all_hnsw_indexes(self) -> None:
        """Create provider-managed HNSW indexes when the backend exposes them.

        Compatibility no-op for providers whose vector layer is engine-managed
        or does not expose standalone HNSW index DDL.
        """
        pass

    def compact_database(self) -> int:
        """Compact the database file to eliminate fragmentation.

        Default raises NotImplementedError. Override in providers that
        support provider-specific file compaction.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support compaction"
        )

    async def ensure_all_hnsw_indexes_async(self) -> None:
        """Compatibility no-op for providers without standalone HNSW indexes."""
        pass

    async def compact_database_async(self) -> int:
        """Async variant of compact_database."""
        return await asyncio.get_running_loop().run_in_executor(
            None, self.compact_database
        )

    def measure_fragmentation(self) -> float:
        """Return fragmentation ratio. Stateless by default.

        Override in providers to use provider-specific metrics.
        """
        return 0.0

    def _executor_compact_if_needed(self, conn: Any, state: dict[str, Any]) -> bool:
        """Default executor method: no-op.

        Override in providers that support compaction (e.g. DuckDB).
        Must NOT call _execute_in_db_thread / _execute_in_db_thread_sync
        (would deadlock the single executor thread).
        """
        return False

    def compact_if_needed(self) -> bool:
        """Compact the database if fragmentation exceeds threshold.

        Delegates to the executor's _executor_compact_if_needed when available.
        Falls back to should_optimize + compact_database for providers without
        an executor.
        """
        if self._executor is not None:
            return cast(bool, self._execute_in_db_thread_sync("compact_if_needed"))
        # Fallback for providers without executor
        try:
            if not self.should_optimize():
                return False
            self.compact_database()
            return True
        except NotImplementedError:
            return False
        except Exception as e:
            log_if_not_mcp("warning", f"Compaction failed: {e}")
            return False

    async def compact_if_needed_async(self) -> bool:
        """Async variant of compact_if_needed."""
        if self._executor is not None:
            return cast(bool, await self._execute_in_db_thread("compact_if_needed"))
        return self.compact_if_needed()
