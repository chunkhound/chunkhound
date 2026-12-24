"""Embedding service for ChunkHound - manages embedding generation and caching."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger
from rich.progress import Progress, TaskID

from chunkhound.core.diagnostics.batch_metrics import BatchMetricsCollector, BatchTiming
from chunkhound.core.types.common import ChunkId
from chunkhound.core.utils import DEFAULT_CHARS_PER_TOKEN, estimate_tokens
from chunkhound.interfaces.database_provider import DatabaseProvider
from chunkhound.interfaces.embedding_provider import APIEmbeddingProvider
from chunkhound.providers.database.duckdb.schema_constants import (
    EMBEDDING_TABLE_SIMILAR_PATTERN,
)
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.providers.embeddings.shared_utils import (
    is_transient_provider_error,
)

from .base_service import BaseService


async def best_effort_embedding_result(
    generation: Awaitable[dict[str, Any]],
) -> dict[str, Any]:
    """Keep the embedding phase of a directory scan on its result-dict contract."""
    try:
        return await generation
    except DatabaseTemporarilyUnavailableError as error:
        logger.warning(f"Database unavailable during embedding generation: {error}")
        return {"status": "error", "error": str(error), "generated": 0}


class EmbeddingService(BaseService):
    """Service for managing embedding generation, caching, and optimization."""

    def __init__(
        self,
        database_provider: DatabaseProvider,
        embedding_provider: APIEmbeddingProvider | None = None,
        embedding_batch_size: int = 1000,
        db_batch_size: int = 5000,
        max_concurrent_batches: int | None = None,
        progress: Progress | None = None,
        metrics_collector: BatchMetricsCollector | None = None,
    ):
        """Initialize embedding service.

        Args:
            database_provider: Database provider for persistence
            embedding_provider: Embedding provider for vector generation
            embedding_batch_size: Number of texts per embedding API request
            db_batch_size: Number of records per database transaction
            max_concurrent_batches: Maximum concurrent batches (None = auto-detect from provider)
            progress: Optional Rich Progress instance for hierarchical progress display
            metrics_collector: Optional collector for per-batch timing metrics
        """
        super().__init__(database_provider)
        self._embedding_provider = embedding_provider
        self._embedding_batch_size = embedding_batch_size
        self._db_batch_size = db_batch_size
        self._metrics_collector = metrics_collector

        # Auto-detect optimal concurrency from provider if not explicitly set
        if max_concurrent_batches is None:
            if embedding_provider and hasattr(
                embedding_provider, "get_recommended_concurrency"
            ):
                self._max_concurrent_batches = (
                    embedding_provider.get_recommended_concurrency()
                )
                logger.info(
                    f"Auto-detected concurrency: {self._max_concurrent_batches} "
                    f"concurrent batches for {embedding_provider.name}"
                )
            else:
                self._max_concurrent_batches = 8  # Safe default
                if embedding_provider:
                    logger.warning(
                        f"Provider {embedding_provider.name} does not implement "
                        f"get_recommended_concurrency(), using default: {self._max_concurrent_batches}"
                    )
                else:
                    logger.debug(
                        f"No embedding provider, using default concurrency: {self._max_concurrent_batches}"
                    )
        else:
            self._max_concurrent_batches = max_concurrent_batches
            if embedding_provider:
                logger.info(
                    f"Using explicit concurrency: {self._max_concurrent_batches} "
                    f"concurrent batches (overrides provider recommendation)"
                )

        self.progress = progress

    def set_embedding_provider(self, provider: APIEmbeddingProvider) -> None:
        """Set or update the embedding provider.

        Args:
            provider: New embedding provider implementation
        """
        self._embedding_provider = provider

    def _update_progress_with_speed(
        self,
        embed_task: TaskID,
        batch_size: int,
        processed_count: int,
        batch_num: int,
    ) -> None:
        """Update progress bar with batch completion and speed calculation.

        This method handles all progress-related updates including advancing
        the progress bar and calculating/displaying the processing speed.
        All errors are caught and logged at DEBUG level since progress display
        is non-critical UI functionality.

        Args:
            embed_task: The Rich Progress task ID to update
            batch_size: Number of items in the completed batch
            processed_count: Total items processed so far
            batch_num: Current batch number (for logging context)
        """
        progress = self.progress
        if progress is None:
            return
        try:
            progress.advance(embed_task, batch_size)
            # Calculate and display speed
            task_obj = progress.tasks[embed_task]
            if task_obj.elapsed and task_obj.elapsed > 0:
                speed = processed_count / task_obj.elapsed
                progress.update(embed_task, speed=f"{speed:.1f} chunks/s")
        except (AttributeError, IndexError, TypeError, KeyError) as e:
            # Progress display is non-critical, but log for debugging
            logger.opt(exception=e).debug(
                "[EmbSvc] Progress update skipped: task={} batch={}",
                embed_task,
                batch_num,
            )

    async def generate_embeddings_for_chunks(
        self,
        chunk_ids: list[ChunkId],
        chunk_texts: list[str],
        show_progress: bool = True,
    ) -> int:
        """Generate embeddings for a list of chunks.

        Args:
            chunk_ids: List of chunk IDs to generate embeddings for
            chunk_texts: Corresponding text content for each chunk
            show_progress: Whether to show progress bar (default True)

        Returns:
            Number of embeddings successfully generated
        """
        generated, _, _ = await self._embed_chunks(
            chunk_ids, chunk_texts, show_progress
        )
        return generated

    async def _embed_chunks(
        self,
        chunk_ids: list[ChunkId],
        chunk_texts: list[str],
        show_progress: bool,
    ) -> tuple[int, int, bool]:
        """Return (stored embeddings, failed chunks, whether a retry may help)."""
        if not self._embedding_provider:
            logger.warning("No embedding provider configured")
            return 0, 0, False

        if len(chunk_ids) != len(chunk_texts):
            raise ValueError("chunk_ids and chunk_texts must have the same length")

        try:
            # Debug log entry point to confirm our code executes
            import os
            from datetime import datetime

            debug_file = os.getenv("CHUNKHOUND_DEBUG_FILE", "/tmp/chunkhound_debug.log")
            timestamp = datetime.now().isoformat()
            try:
                with open(debug_file, "a") as f:
                    f.write(
                        f"[{timestamp}] [ENTRY] Starting embedding generation for {len(chunk_ids)} chunks\n"
                    )
                    f.flush()
            except Exception:
                pass

            logger.debug(f"Generating embeddings for {len(chunk_ids)} chunks")

            # Filter out chunks that already have embeddings
            filtered_chunks = await self._filter_existing_embeddings(
                chunk_ids, chunk_texts
            )

            if not filtered_chunks:
                logger.debug("All chunks already have embeddings")
                return 0, 0, False

            # Generate embeddings in batches
            (
                total_generated,
                failed,
                retryable,
            ) = await self._generate_embeddings_in_batches(
                filtered_chunks, show_progress
            )

            logger.debug(f"Successfully generated {total_generated} embeddings")
            return total_generated, failed, retryable

        except DatabaseTemporarilyUnavailableError:
            raise
        except Exception as e:
            # Log chunk details for debugging oversized chunks
            chunk_sizes = [len(text) for text in chunk_texts]
            max_size = max(chunk_sizes) if chunk_sizes else 0
            total_chars = sum(chunk_sizes)
            # Debug log to trace execution path
            import os
            from datetime import datetime

            debug_file = os.getenv("CHUNKHOUND_DEBUG_FILE", "/tmp/chunkhound_debug.log")
            timestamp = datetime.now().isoformat()
            try:
                with open(debug_file, "a") as f:
                    f.write(
                        f"[{timestamp}] [TOP-LEVEL] Failed to generate embeddings (chunks: {len(chunk_sizes)}, total_chars: {total_chars}, max_chars: {max_size}): {e}\n"
                    )
                    f.flush()
            except Exception:
                pass

            logger.error(
                f"[EmbSvc-L101] Failed to generate embeddings (chunks: {len(chunk_sizes)}, total_chars: {total_chars}, max_chars: {max_size}): {e}"
            )
            return 0, len(chunk_ids), False

    def _embedding_target(
        self, provider_name: str | None = None, model_name: str | None = None
    ) -> tuple[str, str] | None:
        if self._embedding_provider is None:
            return None
        return (
            provider_name or self._embedding_provider.name,
            model_name or self._embedding_provider.model,
        )

    async def count_chunks_missing_embeddings(
        self, exclude_patterns: list[str] | None = None
    ) -> int | None:
        """Count chunks without a vector for the configured provider and model.

        exclude_patterns has the meaning it has for generate_missing_embeddings().
        """
        target = self._embedding_target()
        if target is None:
            return None
        return await asyncio.to_thread(
            self._count_chunks_without_embeddings, *target, exclude_patterns
        )

    async def generate_missing_embeddings(
        self,
        provider_name: str | None = None,
        model_name: str | None = None,
        exclude_patterns: list[str] | None = None,
        skip_paths: Callable[[set[str]], set[str]] | None = None,
    ) -> dict[str, Any]:
        """Generate embeddings for all chunks that don't have them yet.

        Args:
            provider_name: Optional specific provider to generate for
            model_name: Optional specific model to generate for
            exclude_patterns: Optional file patterns to exclude from embedding generation
            skip_paths: Optional function that takes the indexed file paths about
                to be sent and returns those whose text must not reach the
                provider. Called once, after the chunks are read.

        Returns:
            Dictionary with generation statistics. With status "partial",
            "retryable" says whether a provider failure looked temporary.

        Raises:
            DatabaseTemporarilyUnavailableError: Retry when the database is available.
        """
        try:
            target = self._embedding_target(provider_name, model_name)
            if target is None:
                return {
                    "status": "error",
                    "error": "No embedding provider configured",
                    "generated": 0,
                }

            target_provider, target_model = target

            chunk_ids_without_embeddings = await asyncio.to_thread(
                self._get_chunk_ids_without_embeddings, target_provider, target_model, exclude_patterns,
            )

            if not chunk_ids_without_embeddings:
                return {
                    "status": "complete",
                    "generated": 0,
                    "message": "All chunks have embeddings",
                }

            chunks_data = await asyncio.to_thread(
                self._get_chunks_by_ids, chunk_ids_without_embeddings,
            )
            if skip_paths is not None:
                skipped = skip_paths({chunk["path"] for chunk in chunks_data})
                chunks_data = [c for c in chunks_data if c["path"] not in skipped]
            chunk_id_list = [chunk["id"] for chunk in chunks_data]
            chunk_texts = [chunk["code"] for chunk in chunks_data]

            generated_count, failed_count, retryable = await self._embed_chunks(
                chunk_id_list, chunk_texts, show_progress=True
            )
            if failed_count:
                message = (
                    f"{failed_count} of {len(chunk_id_list)} chunks failed to embed"
                )
                logger.warning(f"Missing-embedding repair incomplete: {message}")
                return {
                    "status": "partial",
                    "error": message,
                    "generated": generated_count,
                    "failed": failed_count,
                    "retryable": retryable,
                    "total_chunks": len(chunk_ids_without_embeddings),
                    "provider": target_provider,
                    "model": target_model,
                }

            return {
                "status": "success",
                "generated": generated_count,
                "total_chunks": len(chunk_ids_without_embeddings),
                "provider": target_provider,
                "model": target_model,
            }

        except DatabaseTemporarilyUnavailableError:
            raise
        except Exception as e:
            logger.error(f"Failed to generate missing embeddings: {e}")
            return {"status": "error", "error": str(e), "generated": 0}

    async def regenerate_embeddings(
        self, file_path: str | None = None, chunk_ids: list[ChunkId] | None = None
    ) -> dict[str, Any]:
        """Regenerate embeddings for specific files or chunks.

        Args:
            file_path: Optional file path to regenerate embeddings for
            chunk_ids: Optional specific chunk IDs to regenerate

        Returns:
            Dictionary with regeneration statistics
        """
        try:
            if not self._embedding_provider:
                return {
                    "status": "error",
                    "error": "No embedding provider configured",
                    "regenerated": 0,
                }

            if chunk_ids:
                chunks_to_regenerate = await asyncio.to_thread(
                    self._get_chunks_by_ids, chunk_ids,
                )
            elif file_path:
                chunks_to_regenerate = await asyncio.to_thread(
                    self._get_chunks_by_file_path, file_path,
                )
            else:
                return {
                    "status": "error",
                    "error": "Must specify either file_path or chunk_ids",
                    "regenerated": 0,
                }

            if not chunks_to_regenerate:
                return {
                    "status": "complete",
                    "regenerated": 0,
                    "message": "No chunks found",
                }

            logger.info(
                f"Regenerating embeddings for {len(chunks_to_regenerate)} chunks"
            )

            # Delete existing embeddings
            provider_name = self._embedding_provider.name
            model_name = self._embedding_provider.model

            chunk_ids_to_regenerate = [chunk["id"] for chunk in chunks_to_regenerate]
            self._delete_embeddings_for_chunks(
                chunk_ids_to_regenerate, provider_name, model_name
            )

            # Generate new embeddings
            chunk_texts = [chunk["code"] for chunk in chunks_to_regenerate]
            regenerated_count = await self.generate_embeddings_for_chunks(
                chunk_ids_to_regenerate, chunk_texts
            )

            return {
                "status": "success",
                "regenerated": regenerated_count,
                "total_chunks": len(chunks_to_regenerate),
                "provider": provider_name,
                "model": model_name,
            }

        except Exception as e:
            logger.error(f"Failed to regenerate embeddings: {e}")
            return {"status": "error", "error": str(e), "regenerated": 0}

    def get_embedding_stats(self) -> dict[str, Any]:
        """Get statistics about embeddings in the database.

        Returns:
            Dictionary with embedding statistics by provider and model
        """
        try:
            # Get all embedding tables
            embedding_tables = self._get_all_embedding_tables()

            if not embedding_tables:
                return {
                    "total_embeddings": 0,
                    "total_unique_chunks": 0,
                    "providers": [],
                    "configured_provider": self._embedding_provider.name
                    if self._embedding_provider
                    else None,
                    "configured_model": self._embedding_provider.model
                    if self._embedding_provider
                    else None,
                }

            # Query each table and aggregate results
            all_results = []
            all_chunks: set[tuple[str, str, Any]] = set()

            for table_name in embedding_tables:
                query = f"""
                    SELECT
                        provider,
                        model,
                        dims,
                        COUNT(*) as count,
                        COUNT(DISTINCT chunk_id) as unique_chunks
                    FROM {table_name}
                    GROUP BY provider, model, dims
                    ORDER BY provider, model, dims
                """

                table_results = self._db.execute_query(query)
                all_results.extend(table_results)

                # Get chunk IDs for total unique calculation
                chunk_query = f"SELECT provider, model, chunk_id FROM {table_name}"
                chunk_results = self._db.execute_query(chunk_query)
                all_chunks.update(
                    (row["provider"], row["model"], row["chunk_id"])
                    for row in chunk_results
                )

            # Calculate totals
            total_embeddings = sum(row["count"] for row in all_results)
            total_unique_chunks = len(all_chunks)

            return {
                "total_embeddings": total_embeddings,
                "total_unique_chunks": total_unique_chunks,
                "providers": all_results,
                "configured_provider": self._embedding_provider.name
                if self._embedding_provider
                else None,
                "configured_model": self._embedding_provider.model
                if self._embedding_provider
                else None,
            }

        except Exception as e:
            logger.error(f"Failed to get embedding stats: {e}")
            return {"error": str(e)}

    async def _filter_existing_embeddings(
        self, chunk_ids: list[ChunkId], chunk_texts: list[str]
    ) -> list[tuple[ChunkId, str]]:
        """Filter out chunks that already have embeddings.

        Args:
            chunk_ids: List of chunk IDs
            chunk_texts: Corresponding chunk texts

        Returns:
            List of (chunk_id, text) tuples for chunks without embeddings
        """
        if not self._embedding_provider:
            return []

        provider_name = self._embedding_provider.name
        model_name = self._embedding_provider.model

        # Get existing embeddings from database
        try:
            # Determine table name based on embedding dimensions
            # We need to check what dimensions this provider/model uses
            if hasattr(self._embedding_provider, "get_dimensions"):
                dims = self._embedding_provider.get_dimensions()
            else:
                # Default to 1536 for most embedding models (OpenAI, etc.)
                dims = 1536

            table_name = f"embeddings_{dims}"

            existing_chunk_ids = self._db.get_existing_embeddings(
                chunk_ids=[int(cid) for cid in chunk_ids],
                provider=provider_name,
                model=model_name,
            )
        except DatabaseTemporarilyUnavailableError:
            raise
        except Exception as e:
            logger.error(f"Failed to get existing embeddings: {e}")
            existing_chunk_ids = set()

        # Filter out chunks that already have embeddings or would be empty after normalization
        filtered_chunks = []
        skipped_empty = 0
        for chunk_id, text in zip(chunk_ids, chunk_texts):
            if chunk_id not in existing_chunk_ids:
                # Text is already normalized by IndexingCoordinator
                if not text.strip():
                    skipped_empty += 1
                    logger.debug(f"Skipping chunk {chunk_id}: empty content")
                    continue
                filtered_chunks.append((chunk_id, text))

        if skipped_empty > 0:
            logger.info(
                f"Skipped {skipped_empty} chunks with empty content after normalization"
            )

        logger.debug(
            f"Filtered {len(filtered_chunks)} chunks (out of {len(chunk_ids)}) need embeddings"
        )
        return filtered_chunks

    async def _generate_embeddings_in_batches(
        self, chunk_data: list[tuple[ChunkId, str]], show_progress: bool = True
    ) -> tuple[int, int, bool]:
        """Generate embeddings for chunks in optimized batches.

        Args:
            chunk_data: List of (chunk_id, text) tuples

        Returns:
            (embeddings stored, chunks in batches that failed, whether any of
            those failures looked temporary)
        """
        if not chunk_data:
            return 0, 0, False
        failed_chunks = 0
        retryable = False

        # Create token-aware batches immediately (fast operation)
        batches = self._create_token_aware_batches(chunk_data)

        avg_batch_size = (
            sum(len(batch) for batch in batches) / len(batches) if batches else 0
        )
        logger.debug(
            f"Processing {len(batches)} token-aware batches (avg {avg_batch_size:.1f} chunks each)"
        )

        # Process batches with concurrency control
        semaphore = asyncio.Semaphore(self._max_concurrent_batches)

        async def process_batch(
            batch: list[tuple[ChunkId, str]],
            batch_num: int,
            retry_depth: int = 0,
        ) -> int:
            """Process a single batch of embeddings."""
            nonlocal failed_chunks, retryable
            async with semaphore:
                # Timing is only created for top-level calls (retry_depth == 0);
                # retries have timing=None and skip all instrumentation.
                timing: BatchTiming | None = None
                if self._metrics_collector and retry_depth == 0:
                    timing = self._metrics_collector.start_batch(batch_num, len(batch))
                try:
                    logger.debug(
                        f"Processing batch {batch_num + 1}/{len(batches)} with {len(batch)} chunks"
                    )

                    # Extract chunk IDs and texts
                    chunk_ids = [chunk_id for chunk_id, _ in batch]
                    texts = [text for _, text in batch]

                    # Generate embeddings
                    if not self._embedding_provider:
                        return 0
                    if timing:
                        timing.mark_embed_api_start()
                    embedding_results = await self._embedding_provider.embed(texts)
                    if timing:
                        timing.mark_embed_api_end()

                    if len(embedding_results) != len(chunk_ids):
                        logger.warning(
                            f"Batch {batch_num}: Expected {len(chunk_ids)} embeddings, got {len(embedding_results)}"
                        )
                        failed_chunks += len(batch)
                        return 0

                    # Prepare embedding data for database
                    embeddings_data = []
                    for chunk_id, vector in zip(chunk_ids, embedding_results):
                        embeddings_data.append(
                            {
                                "chunk_id": chunk_id,
                                "provider": self._embedding_provider.name
                                if self._embedding_provider
                                else "unknown",
                                "model": self._embedding_provider.model
                                if self._embedding_provider
                                else "unknown",
                                "dims": len(vector),
                                "embedding": vector,
                            }
                        )

                    # Store in database with configurable batch size
                    if timing:
                        timing.mark_db_insert_start()
                    stored_count = self._db.insert_embeddings_batch(
                        embeddings_data, self._db_batch_size
                    )
                    if timing:
                        timing.mark_db_insert_end()
                    logger.debug(
                        f"Batch {batch_num + 1} completed: {stored_count} embeddings stored"
                    )

                    return stored_count

                except DatabaseTemporarilyUnavailableError:
                    raise
                except Exception as e:
                    # Check if this is a token limit error that can be retried
                    error_message = str(e).lower()
                    is_token_limit_error = (
                        "max allowed tokens" in error_message
                        or "token limit" in error_message
                        or "tokens per batch" in error_message
                    )

                    if is_token_limit_error and len(batch) > 1 and retry_depth < 3:
                        # Split batch in half and retry both parts
                        logger.warning(
                            f"Token limit exceeded for batch {batch_num + 1}, splitting and retrying "
                            f"(depth {retry_depth + 1}/3)"
                        )
                        mid = len(batch) // 2
                        batch1 = batch[:mid]
                        batch2 = batch[mid:]

                        # Recursively process both halves
                        result1 = await process_batch(
                            batch1, batch_num, retry_depth + 1
                        )
                        result2 = await process_batch(
                            batch2, batch_num, retry_depth + 1
                        )
                        return result1 + result2

                    # Log batch details for non-retryable errors or max retries exceeded
                    batch_sizes = [len(text) for _, text in batch]
                    max_size = max(batch_sizes) if batch_sizes else 0
                    # Debug log to trace execution path
                    import os
                    from datetime import datetime

                    debug_file = os.getenv(
                        "CHUNKHOUND_DEBUG_FILE", "/tmp/chunkhound_debug.log"
                    )
                    timestamp = datetime.now().isoformat()
                    try:
                        with open(debug_file, "a") as f:
                            f.write(
                                f"[{timestamp}] [BATCH-PROCESS] Batch {batch_num + 1} failed (chunks: {len(batch)}, max_chars: {max_size}): {e}\n"
                            )
                            f.flush()
                    except Exception:
                        pass

                    logger.error(
                        f"[EmbSvc-BatchProcess] Batch {batch_num + 1} failed (chunks: {len(batch)}, max_chars: {max_size}): {e}"
                    )
                    failed_chunks += len(batch)
                    retryable = retryable or is_transient_provider_error(e)
                    return 0
                finally:
                    if timing and self._metrics_collector:
                        self._metrics_collector.end_batch(timing)

        # Create progress task for embedding generation if requested
        embed_task: TaskID | None = None
        if show_progress and self.progress:
            embed_task = self.progress.add_task(
                "    └─ Generating embeddings", total=len(chunk_data), speed="", info=""
            )

        # Process batches with optional progress tracking
        import threading

        update_lock = threading.Lock()
        processed_count = 0

        async def process_batch_with_optional_progress(
            batch: list[tuple[ChunkId, str]], batch_num: int
        ) -> int:
            nonlocal processed_count
            result = await process_batch(batch, batch_num)

            # Thread-safe progress update if progress tracking is enabled
            if show_progress:
                with update_lock:
                    processed_count += len(batch)
                    if embed_task is not None and self.progress:
                        self._update_progress_with_speed(
                            embed_task, len(batch), processed_count, batch_num
                        )

            return result

        # Create tasks (always process batches, with optional progress tracking)
        tasks = [
            process_batch_with_optional_progress(batch, i)
            for i, batch in enumerate(batches)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Count successful embeddings and track completed batches
        total_generated = 0
        successful_batches = 0
        for i, result in enumerate(results):
            if isinstance(result, DatabaseTemporarilyUnavailableError):
                raise result
            if isinstance(result, int):
                total_generated += result
                if result > 0:
                    successful_batches += 1
            else:
                # Find the failed batch and extract chunk details
                failed_batch = batches[i] if i < len(batches) else []
                failed_chunks += len(failed_batch)
                batch_sizes = [len(text) for _, text in failed_batch]
                max_chars = max(batch_sizes) if batch_sizes else 0
                total_chars = sum(batch_sizes)

                # Use debug_log mechanism to trace the mystery logging source
                import os
                import traceback
                from datetime import datetime

                # Write directly to debug file like the MCP debug_log mechanism
                debug_file = os.getenv(
                    "CHUNKHOUND_DEBUG_FILE", "/tmp/chunkhound_debug.log"
                )
                timestamp = datetime.now().isoformat()
                debug_msg = (
                    f"[{timestamp}] [EMBEDDING-DEBUG] Batch {i + 1} failed "
                    f"(chunks: {len(batch_sizes)}, total_chars: {total_chars:,}, max_chars: {max_chars:,}): {result}\n"
                    f"[{timestamp}] [EMBEDDING-DEBUG] Stack: {' -> '.join(traceback.format_stack()[-5:])}\n"
                )

                try:
                    with open(debug_file, "a") as f:
                        f.write(debug_msg)
                        f.flush()
                except Exception:
                    pass  # Silently fail like the original debug_log

                # Also keep the standard logging
                logger.error(
                    f"[EmbSvc-AsyncBatch] Batch {i + 1} failed "
                    f"(chunks: {len(batch_sizes)}, total_chars: {total_chars:,}, max_chars: {max_chars:,}): {result}"
                )

        return total_generated, failed_chunks, retryable

    def _create_token_aware_batches(
        self, chunk_data: list[tuple[ChunkId, str]]
    ) -> list[list[tuple[ChunkId, str]]]:
        """Create batches that respect provider token limits using provider-agnostic logic.

        Args:
            chunk_data: List of (chunk_id, text) tuples

        Returns:
            List of optimized batches that respect provider token limits
        """
        if not chunk_data:
            return []

        # Maximum chunks per batch - critical tuning for DB write performance
        #
        # Performance tradeoff:
        # - Larger batches = fewer serialized DB writes (DB is single-threaded bottleneck)
        # - Smaller batches = more concurrent embedding requests (parallelizable)
        #
        # Value of 300 chosen empirically:
        # - With 40 concurrent batches: 12,000 chunks in flight (good saturation)
        # - With 8 concurrent batches: 2,400 chunks in flight (still acceptable)
        # - DB writes complete in ~50-100ms, avoiding idle time between batch completions
        # - Not so large that a single slow batch blocks progress significantly
        #
        # Can be tuned per-provider if profiling shows different optimal values
        MAX_CHUNKS_PER_BATCH = 300

        if not self._embedding_provider:
            # No provider - use simple batching
            batch_size = 20  # Conservative default
            batches = []
            for i in range(0, len(chunk_data), batch_size):
                batch = chunk_data[i : i + batch_size]
                batches.append(batch)
            return batches

        # Get provider's token and document limits
        max_tokens = self._embedding_provider.get_max_tokens_per_batch()
        max_documents = self._embedding_provider.get_max_documents_per_batch()
        # Apply safety margin (20% for conservative batching)
        safe_limit = int(max_tokens * 0.80)

        # Provider-agnostic token-aware batching
        batches = []
        current_batch: list[tuple[ChunkId, str]] = []
        current_tokens = 0

        for chunk_id, text in chunk_data:
            # Use accurate provider-specific token estimation
            if self._embedding_provider:
                text_tokens = estimate_tokens(
                    text,
                    self._embedding_provider.name,
                    self._embedding_provider.model,
                    base_url=self._embedding_provider.base_url,
                )
            else:
                # Fallback for no provider (conservative default)
                text_tokens = max(1, int(len(text) / DEFAULT_CHARS_PER_TOKEN))

            # Check if adding this chunk would exceed token, document, or chunk limit
            if (
                (current_tokens + text_tokens > safe_limit and current_batch)
                or len(current_batch) >= max_documents
                or len(current_batch) >= MAX_CHUNKS_PER_BATCH
            ):
                # Start new batch
                batches.append(current_batch)
                current_batch = [(chunk_id, text)]
                current_tokens = text_tokens
            else:
                current_batch.append((chunk_id, text))
                current_tokens += text_tokens

        # Add remaining batch if not empty
        if current_batch:
            batches.append(current_batch)

        # Calculate effective concurrency
        effective_concurrency = min(len(batches), self._max_concurrent_batches)

        logger.info(
            f"Created {len(batches)} batches for {len(chunk_data)} chunks "
            f"(concurrency limit: {self._max_concurrent_batches}, "
            f"effective concurrency: {effective_concurrency}, "
            f"max_chunks_per_batch: {MAX_CHUNKS_PER_BATCH})"
        )

        logger.debug(
            f"Batch constraints: max_tokens={max_tokens}, max_documents={max_documents}, "
            f"safe_limit={safe_limit}, max_chunks={MAX_CHUNKS_PER_BATCH}"
        )
        return batches

    def _get_chunk_ids_without_embeddings(
        self, provider: str, model: str, exclude_patterns: list[str] | None = None
    ) -> list[ChunkId]:
        """Get just the IDs of chunks that don't have embeddings.

        The SQL path is used in production (DuckDB). The fallback path is
        kept for custom or test providers that do not support targeted
        embedding SQL queries.
        """
        if getattr(self._db, "supports_embedding_sql_queries", False):
            embedding_tables = self._get_all_embedding_tables()
            return self._get_chunk_ids_without_embeddings_sql(
                provider, model, exclude_patterns, embedding_tables
            )

        return self._get_chunk_ids_without_embeddings_fallback(
            provider, model, exclude_patterns
        )

    def _count_chunks_without_embeddings(
        self, provider: str, model: str, exclude_patterns: list[str] | None = None
    ) -> int:
        """Count the chunks _get_chunk_ids_without_embeddings would return."""
        sql_patterns, python_patterns = self._partition_exclude_patterns(
            exclude_patterns
        )
        # SQL cannot apply python_patterns, so those need the matching rows.
        if python_patterns or not getattr(
            self._db, "supports_embedding_sql_queries", False
        ):
            return len(
                self._get_chunk_ids_without_embeddings(
                    provider, model, exclude_patterns
                )
            )
        absent_clauses, embedding_params = self._build_embedding_absence_clauses(
            self._get_all_embedding_tables(), provider, model
        )
        source, params = self._build_missing_embedding_source(
            absent_clauses, embedding_params, sql_patterns, python_patterns
        )
        rows = self._db.execute_query(
            f"SELECT COUNT(*) AS missing {source}", params
        )
        return int(rows[0]["missing"])

    def _get_chunk_ids_without_embeddings_sql(
        self,
        provider: str,
        model: str,
        exclude_patterns: list[str] | None,
        embedding_tables: list[str],
    ) -> list[ChunkId]:
        """SQL anti-join path (DuckDB). Returns only chunk IDs, no text."""
        absent_clauses, embedding_params = self._build_embedding_absence_clauses(
            embedding_tables, provider, model
        )
        sql_patterns, python_patterns = self._partition_exclude_patterns(
            exclude_patterns
        )
        source, params = self._build_missing_embedding_source(
            absent_clauses, embedding_params, sql_patterns, python_patterns
        )
        columns = "c.id, f.path AS file_path" if python_patterns else "c.id"
        rows = self._db.execute_query(
            f"SELECT {columns} {source} ORDER BY c.id", params
        )
        rows = self._filter_excluded_pattern_rows(rows, python_patterns)
        return [ChunkId(row["id"]) for row in rows]

    @staticmethod
    def _build_embedding_absence_clauses(
        embedding_tables: list[str], provider: str, model: str
    ) -> tuple[list[str], list[Any]]:
        clauses = [
            f"NOT EXISTS (SELECT 1 FROM {table} e "
            "WHERE e.chunk_id = c.id AND e.provider = ? AND e.model = ?)"
            for table in embedding_tables
        ]
        return clauses, [value for _ in embedding_tables for value in (provider, model)]

    @staticmethod
    def _partition_exclude_patterns(
        exclude_patterns: list[str] | None,
    ) -> tuple[list[str], list[str]]:
        sql_patterns: list[str] = []
        python_patterns: list[str] = []
        for pattern in exclude_patterns or []:
            target = (
                python_patterns if "[" in pattern or "]" in pattern else sql_patterns
            )
            target.append(pattern)
        return sql_patterns, python_patterns

    def _build_missing_embedding_source(
        self,
        absent_clauses: list[str],
        embedding_params: list[Any],
        sql_patterns: list[str],
        python_patterns: list[str],
    ) -> tuple[str, list[Any]]:
        """FROM and WHERE of a query over the chunks without a vector."""
        where_parts = absent_clauses + [
            "f.path NOT LIKE ? ESCAPE '\\'" for _ in sql_patterns
        ]
        params = embedding_params + [self._fnmatch_to_sql_like(p) for p in sql_patterns]
        where_clause = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
        needs_files = bool(sql_patterns or python_patterns)
        files_join = "JOIN files f ON c.file_id = f.id" if needs_files else ""
        return f"FROM chunks c {files_join} {where_clause}", params

    @staticmethod
    def _filter_excluded_pattern_rows(
        rows: list[dict[str, Any]], python_patterns: list[str]
    ) -> list[dict[str, Any]]:
        if not python_patterns:
            return rows
        import fnmatch

        return [
            row
            for row in rows
            if not any(
                fnmatch.fnmatch(row.get("file_path") or "", pattern)
                for pattern in python_patterns
            )
        ]

    def _get_chunk_ids_without_embeddings_fallback(
        self,
        provider: str,
        model: str,
        exclude_patterns: list[str] | None,
    ) -> list[ChunkId]:
        """Fallback for backends without SQL support."""
        from chunkhound.core.utils.chunk_utils import get_chunk_id

        all_chunks = self._db.get_all_chunks_with_metadata()

        if exclude_patterns:
            import fnmatch

            all_chunks = [
                c for c in all_chunks
                if not any(
                    fnmatch.fnmatch(c.get("file_path", ""), p)
                    for p in exclude_patterns
                )
            ]

        all_chunk_ids = [
            int(cid)
            for c in all_chunks
            if (cid := get_chunk_id(c)) is not None
        ]
        if not all_chunk_ids:
            return []

        existing_chunk_ids = self._db.get_existing_embeddings(
            chunk_ids=all_chunk_ids, provider=provider, model=model
        )
        return [
            ChunkId(cid)
            for cid in all_chunk_ids
            if cid not in existing_chunk_ids
        ]

    @staticmethod
    def _fnmatch_to_sql_like(pattern: str) -> str:
        """Convert an fnmatch glob pattern to a SQL LIKE pattern."""
        result: list[str] = []
        for ch in pattern:
            if ch == "*":
                result.append("%")
            elif ch == "?":
                result.append("_")
            elif ch in ("%", "_", "\\"):
                result.append("\\" + ch)
            else:
                result.append(ch)
        return "".join(result)

    def _get_chunks_by_ids(self, chunk_ids: list[ChunkId]) -> list[dict[str, Any]]:
        """Get chunk data (id, code, symbol, path) for specific chunk IDs.

        The SQL path is used in production (DuckDB). The fallback path is
        kept for custom or test providers that do not support targeted
        chunk SQL queries.
        """
        if not chunk_ids:
            return []

        int_ids = [int(cid) for cid in chunk_ids]
        if getattr(self._db, "supports_embedding_sql_queries", False):
            return self._get_chunks_by_ids_sql(int_ids)
        return self._get_chunks_by_ids_fallback(int_ids)

    def _get_chunks_by_ids_sql(self, chunk_ids: list[int]) -> list[dict[str, Any]]:
        """SQL path: targeted SELECT ... WHERE c.id IN (...)."""
        batch_size = 5000
        results: list[dict[str, Any]] = []
        for start in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[start : start + batch_size]
            placeholders = ", ".join(["?"] * len(batch))
            query = (
                "SELECT c.id, c.code, c.symbol, f.path "
                "FROM chunks c JOIN files f ON c.file_id = f.id "
                f"WHERE c.id IN ({placeholders}) "
                "ORDER BY c.id"
            )
            rows = self._db.execute_query(query, batch)
            results.extend(rows)
        return results

    def _get_chunks_by_ids_fallback(
        self, chunk_ids: list[int]
    ) -> list[dict[str, Any]]:
        """Fallback for backends without SQL support."""
        from chunkhound.core.utils.chunk_utils import get_chunk_id

        chunk_id_set = set(chunk_ids)
        all_chunks_data = self._db.get_all_chunks_with_metadata()
        return [
            {
                "id": cid,
                "code": c.get("content", c.get("code", "")),
                "symbol": c.get("name", c.get("symbol", "")),
                "path": c.get("file_path", ""),
            }
            for c in all_chunks_data
            if (cid := get_chunk_id(c)) in chunk_id_set
        ]

    def _get_chunks_by_file_path(self, file_path: str) -> list[dict[str, Any]]:
        """Get all chunks for a specific file path."""
        query = """
            SELECT c.id, c.code, c.symbol, f.path
            FROM chunks c
            JOIN files f ON c.file_id = f.id
            WHERE f.path = ?
            ORDER BY c.id
        """

        return self._db.execute_query(query, [file_path])

    def _delete_embeddings_for_chunks(
        self, chunk_ids: list[ChunkId], provider: str, model: str
    ) -> None:
        """Delete existing embeddings for specific chunks and provider/model."""
        if not chunk_ids:
            return

        # Get all embedding tables and delete from each
        embedding_tables = self._get_all_embedding_tables()

        if not embedding_tables:
            logger.debug("No embedding tables found, nothing to delete")
            return

        placeholders = ",".join("?" for _ in chunk_ids)
        deleted_count = 0

        for table_name in embedding_tables:
            query = f"""
                DELETE FROM {table_name}
                WHERE chunk_id IN ({placeholders})
                AND provider = ?
                AND model = ?
            """

            params = chunk_ids + [provider, model]
            try:
                # Execute the deletion for this table
                self._db.execute_query(query, params)
                deleted_count += 1
            except Exception as e:
                logger.error(f"Failed to delete from {table_name}: {e}")

        logger.debug(
            f"Deleted existing embeddings for {len(chunk_ids)} chunks from {deleted_count} tables"
        )

    def _get_all_embedding_tables(self) -> list[str]:
        """Get list of all embedding tables (dimension-specific)."""
        tables = self._db.execute_query(f"""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'main'
              AND table_name SIMILAR TO '{EMBEDDING_TABLE_SIMILAR_PATTERN}'
        """)
        return [table["table_name"] for table in tables]
