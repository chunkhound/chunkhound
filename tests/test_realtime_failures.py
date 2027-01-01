"""Tests that expose real failures in the real-time indexing implementation.

These tests are designed to fail and show what's actually broken.
"""

import asyncio
import shutil
import tempfile
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.database_factory import create_services
from chunkhound.services.realtime.service import RealtimeIndexingService
from tests.utils.windows_compat import (
    get_fs_event_timeout,
    poll_until,
    realtime_backend_for_tests,
    stabilize_polling_monitor,
    wait_for_indexed,
)


class TestRealtimeFailures:
    """Tests that expose actual implementation failures."""

    @pytest.fixture
    async def realtime_setup(self):
        """Setup real service with temp database and project directory."""
        # Resolve immediately to handle Windows 8.3 short path names
        temp_dir = Path(tempfile.mkdtemp()).resolve()
        db_path = temp_dir / ".chunkhound" / "test.db"
        watch_dir = temp_dir / "project"
        watch_dir.mkdir(parents=True)

        # Ensure database directory exists
        db_path.parent.mkdir(parents=True, exist_ok=True)

        # Use fake args to prevent find_project_root call that fails in CI
        from types import SimpleNamespace

        fake_args = SimpleNamespace(path=temp_dir)
        config = Config(
            args=fake_args,
            database={"path": str(db_path), "provider": "duckdb"},
            indexing={
                "include": ["*.py", "*.js"],
                "exclude": ["*.log"],
                "realtime_backend": realtime_backend_for_tests(),
            },
        )

        services = create_services(db_path, config)
        services.provider.connect()

        realtime_service = RealtimeIndexingService(services, config)

        yield realtime_service, watch_dir, temp_dir, services

        # Cleanup
        try:
            await realtime_service.stop()
        except Exception:
            pass

        try:
            services.provider.disconnect()
        except Exception:
            pass

        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_threading_integration_is_broken(self, realtime_setup):
        """Test that threading integration between watchdog and asyncio works."""
        service, watch_dir, _, services = realtime_setup
        await service.start(watch_dir)

        # Wait for initial scan to complete
        await asyncio.sleep(1.0)

        # Now create file AFTER initial scan - should only be caught by real-time monitoring
        test_file = watch_dir / "realtime_test.py"
        test_file.write_text("def realtime_test(): pass")

        # Poll until the real-time service processes and commits the file.
        # The Rust consumer flushes on a 3s age trigger plus run time, so
        # the 3s filesystem-event timeout the Python debounce fit inside is
        # not enough locally.
        found = await wait_for_indexed(
            services.provider, test_file, timeout=max(15.0, get_fs_event_timeout())
        )
        assert found, "Real-time file should be processed by filesystem monitoring"

        await service.stop()

    @pytest.mark.asyncio
    async def test_indexing_coordinator_skip_embeddings_not_implemented(
        self, realtime_setup
    ):
        """Test that IndexingCoordinator.process_file doesn't support skip_embeddings parameter."""
        service, watch_dir, _, services = realtime_setup

        # Try to call process_file with skip_embeddings directly
        test_file = watch_dir / "skip_test.py"
        test_file.write_text("def skip_embeddings_test(): pass")

        # This should fail because process_file signature doesn't match usage
        try:
            result = await services.indexing_coordinator.process_file(
                test_file,
                skip_embeddings=True,  # This parameter might not exist
            )
            # If we get here, the parameter exists but might not work correctly
            assert result.get("embeddings_skipped"), (
                "skip_embeddings parameter should actually skip embeddings"
            )
        except TypeError as e:
            pytest.fail(
                f"IndexingCoordinator.process_file doesn't support skip_embeddings: {e}"
            )

    @pytest.mark.asyncio
    async def test_file_debouncing_cleans_up_state(self, realtime_setup):
        """Rapid changes to one file coalesce: final content only, no stale work.

        The debounce itself lives in the Rust core now; the observable
        contract is that the last write wins, exactly once, and the consumer
        drains to idle afterwards.
        """
        service, watch_dir, _, services = realtime_setup
        await service.start(watch_dir)

        # Wait for initial scan to complete
        await asyncio.sleep(1.0)

        # Rapid writes to the same file — should coalesce
        test_file = watch_dir / "reused_file.py"
        for i in range(20):
            test_file.write_text(f"def func_{i}(): pass")
            await asyncio.sleep(0.01)

        # Wait until the file is indexed first so this cannot pass before events arrive
        indexed = await wait_for_indexed(
            services.provider, test_file, timeout=max(15.0, get_fs_event_timeout())
        )
        assert indexed, "Rapidly written file should be processed by debouncing"

        def _has_final_write() -> bool:
            try:
                record = services.provider.get_file_by_path(str(test_file))
                if record is None:
                    return False
                chunks = services.provider.get_chunks_by_file_id(record["id"])
            except Exception:
                return False  # DB held by the batch run; not settled yet.
            return any(
                "func_19" in (chunk.get("code", "") or chunk.get("symbol", ""))
                for chunk in chunks
            )

        # The first indexed version may predate the last write; the follow-up
        # batch must land func_19 eventually.
        assert await poll_until(_has_final_write, timeout=15.0), (
            "Final rapid write should be the indexed content"
        )

        # And the consumer drains back to idle (no leftover pending work).
        drained = await poll_until(
            lambda: (
                (snapshot := service._rust_consumer_snapshot()) is not None
                and not snapshot.get("pending")
                and not snapshot.get("in_flight")
            ),
            timeout=15.0,
        )
        assert drained, "Consumer did not drain to idle after the burst"

    @pytest.mark.asyncio
    async def test_background_scan_conflicts_with_realtime(self, realtime_setup):
        """Test that background scan and real-time processing conflict."""
        service, watch_dir, _, services = realtime_setup

        # Create file before starting (will be in initial scan)
        initial_file = watch_dir / "conflict_test.py"
        initial_file.write_text("def initial(): pass")

        await service.start(watch_dir)

        # Immediately modify the same file (real-time processing)
        initial_file.write_text("def initial_modified(): pass")

        # Wait for both to potentially process
        await asyncio.sleep(1.5)

        # Check if file was processed multiple times (race condition)
        file_record = services.provider.get_file_by_path(str(initial_file))
        if file_record:
            chunks = services.provider.get_chunks_by_file_id(file_record["id"])

            # If there are duplicate chunks or processing conflicts, this will show
            chunk_contents = [chunk.get("content", "") for chunk in chunks]
            unique_contents = set(chunk_contents)

            assert len(chunk_contents) == len(unique_contents), (
                f"Duplicate processing detected: {len(chunk_contents)} "
                f"chunks, {len(unique_contents)} unique"
            )

        await service.stop()

    @pytest.mark.asyncio
    async def test_observer_not_properly_recursive(self, realtime_setup):
        """Test that filesystem observer doesn't properly watch subdirectories."""
        service, watch_dir, _, services = realtime_setup
        await service.start(watch_dir)

        await stabilize_polling_monitor()

        # Create subdirectory and file
        subdir = watch_dir / "subdir"
        subdir.mkdir()
        subdir_file = subdir / "nested.py"
        # Use platform-appropriate timeout for Windows CI polling mode
        service.reset_file_tracking(subdir_file)
        subdir_file.write_text("def nested(): pass")
        found = await service.wait_for_file_indexed(
            subdir_file, timeout=get_fs_event_timeout()
        )
        assert found, "Nested files should be detected by recursive monitoring"

        await service.stop()

    @pytest.mark.asyncio
    async def test_service_doesnt_handle_file_deletions(self, realtime_setup):
        """Test that service doesn't handle file deletions properly."""
        service, watch_dir, _, services = realtime_setup
        await service.start(watch_dir)

        # Create and process a file
        test_file = watch_dir / "delete_test.py"
        # Wait for file to be indexed
        service.reset_file_tracking(test_file)
        test_file.write_text("def to_be_deleted(): pass")
        found = await service.wait_for_file_indexed(test_file, timeout=15.0)
        assert found, "File should be processed initially"

        # Delete the file
        # Wait for deletion processing
        service.reset_file_tracking(test_file)
        test_file.unlink()
        removed = await service.wait_for_file_removed(test_file, timeout=15.0)
        assert removed, "Deleted files should be removed from database"

        await service.stop()

    @pytest.mark.asyncio
    async def test_error_in_processing_loop_kills_service(self, realtime_setup):
        """Test that an error in the processing loop kills the entire service."""
        service, watch_dir, _, _ = realtime_setup
        await service.start(watch_dir)

        # Force an error by creating a file and then deleting it before processing
        test_file = watch_dir / "error_test.py"
        test_file.write_text("def error_test(): pass")

        # Wait just enough for file to be queued but not processed
        await asyncio.sleep(0.3)

        # Delete file while it's queued for processing
        test_file.unlink()

        # Wait for processing to attempt and fail
        await asyncio.sleep(1.0)

        # Check if service is still alive after error
        stats = await service.get_stats()
        assert stats.get("observer_alive", False), (
            "Service should survive processing errors"
        )

        await service.stop()

    @pytest.mark.asyncio
    async def test_polling_monitor_cleanup_on_cancellation(self, realtime_setup):
        """Test that polling monitor cleans up resources when cancelled."""
        service, watch_dir, _, _ = realtime_setup

        service.config.indexing.realtime_backend = "polling"
        service._configured_backend = "polling"
        await service.start(watch_dir)

        # Let polling run at least one cycle.
        await asyncio.sleep(0.5)

        await service.stop()

        assert service._polling_task is None or service._polling_task.done(), (
            "Polling task should be cleaned up after stop()"
        )
