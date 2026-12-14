from __future__ import annotations

import asyncio
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from chunkhound.core.config.config import Config
from chunkhound.core.utils.path_utils import lexical_absolute_path
from chunkhound.services.realtime_path_filter import RealtimePathFilter

# The watchdog event types that can mean a file's content changed, and the type
# the consumer sees for each. This map is the only place a watchdog type is
# admitted; every other type is dropped where it arrives, before it takes an
# event-queue slot.
# On Linux, inotify reports every open and close (`opened`, `closed`,
# `closed_no_write`); a start-up scan or a type-check run reads the whole tree,
# so letting those through filled the queue, overflowed it and forced a full
# resync. The consumer never acted on `closed` (a write also yields
# `modified`, `created` or `moved`, except an mmap write, which inotify
# reports only on close). Without them two writes reach the consumer as
# `modified, modified`, so its duplicate check must neither drop a write made
# while the file is being processed nor let a dropped duplicate skip the
# debounce refresh (see `_consume_events`).
# `attrib` is a change: on Windows, watchdog reports an in-place write as
# `attrib` whenever the record's change time is ahead of its write time, which
# an ordinary append usually is, so for most writes it is the only signal. On
# Linux it is IN_ATTRIB (chmod, touch). Reads raise no `attrib` on Windows
# because the observer's notify_filter omits FILE_NOTIFY_CHANGE_LAST_ACCESS.
WATCHDOG_TO_CONSUMER_EVENT = {
    "created": "created",
    "modified": "modified",
    "attrib": "modified",
    "deleted": "deleted",
    "moved": "moved",
}


def windows_notify_filter() -> int:
    """Windows ``dwNotifyFilter`` with last-access removed.

    watchdog 7.1.1 passes this to ``ReadDirectoryChangesW`` as
    ``WindowsApiObserver(notify_filter=...)``. One observer uses one mask for
    every watch. Writes still arrive through LAST_WRITE, SIZE and ATTRIBUTES.
    """
    from watchdog.observers.winapi import (
        FILE_NOTIFY_CHANGE_LAST_ACCESS,
        WATCHDOG_FILE_NOTIFY_FLAGS,
    )

    return WATCHDOG_FILE_NOTIFY_FLAGS & ~FILE_NOTIFY_CHANGE_LAST_ACCESS


def watchdog_event_filter() -> list[type]:
    """The `event_filter` for every watchdog `schedule` call.

    On inotify it also narrows the kernel watch mask, so reads are never
    reported at all. Every schedule on one observer must pass the same filter:
    watchdog 7 shares one inotify descriptor per observer and each
    `inotify_add_watch` replaces the inode's mask, so a narrower filter on one
    watch would silently narrow an overlapping one.

    On Linux, watchdog 7.1.1's ``EventsLostEvent`` is included. The mask
    builder ignores that class, so the kernel watch is unchanged. watchdog
    drops the event unless the filter lists it. Windows buffer-overflow
    events of the same class stay out of the filter.
    """
    # Imported here so this module stays importable without watchdog.
    from watchdog.events import (
        DirCreatedEvent,
        DirDeletedEvent,
        DirMovedEvent,
        EventsLostEvent,
        FileAttribEvent,
        FileCreatedEvent,
        FileDeletedEvent,
        FileModifiedEvent,
        FileMovedEvent,
    )

    classes: list[type] = [
        FileAttribEvent,
        FileCreatedEvent,
        DirCreatedEvent,
        FileDeletedEvent,
        DirDeletedEvent,
        FileModifiedEvent,
        FileMovedEvent,
        DirMovedEvent,
    ]
    if sys.platform.startswith("linux"):
        classes.append(EventsLostEvent)
    return classes


def normalize_file_path(path: Path | str) -> str:
    """Single source of truth for path normalization across ChunkHound."""
    return str(Path(path).resolve())


QueueResultCallback = Callable[[str, Path, bool, str | None], None]
AdmissionCallback = Callable[[str, Path, bool], bool]


class _WatchmanTranslationError(RuntimeError):
    def __init__(self, message: str, *, failure_kind: str) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


def _record_realtime_queue_result(
    queue_result_callback: QueueResultCallback | None,
    event_type: str,
    file_path: Path,
    accepted: bool,
    reason: str | None,
) -> None:
    try:
        if queue_result_callback:
            queue_result_callback(event_type, file_path, accepted, reason)
    except Exception:
        pass


def _enqueue_realtime_event(
    event_queue: asyncio.Queue[tuple[str, Path]] | None,
    queue_result_callback: QueueResultCallback | None,
    event_type: str,
    file_path: Path,
) -> None:
    if event_queue is None:
        _record_realtime_queue_result(
            queue_result_callback,
            event_type,
            file_path,
            False,
            "queue_unavailable",
        )
        return

    try:
        event_queue.put_nowait((event_type, file_path))
        _record_realtime_queue_result(
            queue_result_callback,
            event_type,
            file_path,
            True,
            None,
        )
    except asyncio.QueueFull:
        if queue_result_callback is None:
            logger.warning(
                f"Realtime event queue full; dropped {event_type} for {file_path}"
            )
        _record_realtime_queue_result(
            queue_result_callback,
            event_type,
            file_path,
            False,
            "queue_full",
        )
    except Exception as error:
        logger.warning(f"Failed to queue {event_type} event for {file_path}: {error}")
        _record_realtime_queue_result(
            queue_result_callback,
            event_type,
            file_path,
            False,
            type(error).__name__,
        )


def forward_to_loop(
    loop: asyncio.AbstractEventLoop, callback: Callable[[str, Path], None]
) -> Callable[[str, Path], None]:
    """Run an observer-thread event callback on the service's event loop.

    The event loop owns the service's event counters, event-pressure state and
    status snapshots; the watchdog observer calls back from its own thread.
    call_soon_threadsafe runs callbacks in the order they were scheduled, so a
    source event is still recorded before the queueing of the same event.
    """

    def forward(event_type: str, file_path: Path) -> None:
        loop.call_soon_threadsafe(callback, event_type, file_path)

    return forward


@dataclass(frozen=True, slots=True)
class RealtimeMutation:
    """One downstream realtime pipeline operation."""

    mutation_id: int
    operation: str
    path: Path
    first_queued_at: str
    retry_count: int = 0
    source_generation: int | None = None


@dataclass(slots=True)
class HotPathPressure:
    """Bounded rolling event-pressure accounting for one logical path."""

    event_timestamps: deque[float] = field(default_factory=deque)
    coalesced_timestamps: deque[float] = field(default_factory=deque)
    last_scope: str | None = None
    last_event_type: str | None = None
    last_observed_at: str | None = None
    last_observed_monotonic: float = 0.0


class SimpleEventHandler:
    """Watchdog-compatible event handler without import-time watchdog coupling."""

    def dispatch(self, event: Any) -> None:
        self.on_any_event(event)

    def __init__(
        self,
        event_queue: asyncio.Queue[tuple[str, Path]] | None,
        config: Config | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        root_path: Path | None = None,
        queue_result_callback: QueueResultCallback | None = None,
        source_event_callback: Callable[[str, Path], None] | None = None,
        filtered_event_callback: Callable[[str, Path], None] | None = None,
        admission_callback: AdmissionCallback | None = None,
        events_lost_callback: Callable[[], None] | None = None,
    ):
        self.event_queue = event_queue
        self.config = config
        self.loop = loop
        self._queue_result_callback = queue_result_callback
        self._source_event_callback = source_event_callback
        self._filtered_event_callback = filtered_event_callback
        self._admission_callback = admission_callback
        self._events_lost_callback = events_lost_callback
        if root_path is not None:
            self._root = root_path.resolve()
        else:
            try:
                self._root = (
                    config.target_dir if config and config.target_dir else Path.cwd()
                ).resolve()
            except Exception:
                self._root = Path.cwd().resolve()
        self._path_filter = RealtimePathFilter(config=config, root_path=self._root)

    def on_any_event(self, event: Any) -> None:
        """Handle filesystem events - simple queue operation."""
        # watchdog 7.1.1 emits this after repairing watches. The path is the
        # watch, not a changed file, so it must not take a queue slot.
        if getattr(event, "event_type", None) == "events_lost":
            self._report_events_lost()
            return

        # No callbacks for a dropped read: each would cost a cross-thread call.
        event_type = WATCHDOG_TO_CONSUMER_EVENT.get(event.event_type)
        if event_type is None:
            return

        # Handle directory creation
        if event_type == "created" and event.is_directory:
            # An excluded directory is never resolved or walked. Judge it where
            # it sits in the tree: resolving first would turn a link under
            # node_modules/ into its target outside the root, which no exclude
            # rule matches.
            in_tree = lexical_absolute_path(event.src_path)
            self._record_source_event("dir_created", in_tree)
            if self._path_filter.excludes_directory(in_tree):
                self._record_filtered_event("dir_created", in_tree)
                return
            # Queue directory creation for processing
            self._queue_admitted("dir_created", in_tree)
            return

        # Handle directory deletion
        if event_type == "deleted" and event.is_directory:
            # Queue directory deletion for cleanup
            file_path = Path(normalize_file_path(event.src_path))
            self._record_source_event("dir_deleted", file_path)
            self._queue_event("dir_deleted", file_path)
            return

        # Skip other directory events (modified, moved)
        if event.is_directory:
            return

        # Handle move events for atomic writes
        if event_type == "moved" and hasattr(event, "dest_path"):
            self._handle_move_event(event.src_path, event.dest_path)
            return

        # Admission judges the file where it sits in the tree, not at the
        # resolved target of a link above it (e.g. under node_modules/), and a
        # rejected event is never resolved: a burst of excluded events must not
        # pay for path resolution.
        in_tree = lexical_absolute_path(event.src_path)
        self._record_source_event(event_type, in_tree)

        # Simple filtering for supported file types, with a shared
        # previously-indexed delete exception for cleanup correctness.
        allowed, checked_target = self._path_filter.should_index_with_target(
            in_tree, check_target=event_type != "deleted"
        )
        if not self._should_admit_event(event_type, in_tree, should_index=allowed):
            self._record_filtered_event(event_type, in_tree)
            return

        self._queue_admitted(event_type, in_tree, checked_target)

    def _should_index(self, file_path: Path) -> bool:
        """Check if file should be indexed based on config patterns.

        Uses config-based filtering if available, otherwise falls back to
        Language enum which derives all patterns from parser_factory.
        This ensures realtime indexing supports all languages without
        requiring manual updates.
        """
        return self._path_filter.should_index(file_path)

    def _handle_move_event(self, src_path: str, dest_path: str) -> None:
        """Handle atomic file moves (temp -> final file)."""
        src_file = lexical_absolute_path(src_path)
        dest_file = lexical_absolute_path(dest_path)
        src_should_index = self._should_index(src_file)
        dest_should_index, checked_target = self._path_filter.should_index_with_target(
            dest_file
        )
        src_should_admit_delete = self._should_admit_event(
            "deleted",
            src_file,
            should_index=src_should_index,
        )

        # If moving FROM temp file TO supported file -> index destination
        if not src_should_index and dest_should_index:
            logger.debug(f"Atomic write detected: {src_path} -> {dest_path}")
            self._record_source_event("created", dest_file)
            self._queue_admitted("created", dest_file, checked_target)

        # If moving FROM supported file -> handle as deletion + creation
        elif src_should_admit_delete and dest_should_index:
            logger.debug(f"File rename: {src_path} -> {dest_path}")
            self._record_source_event("deleted", src_file)
            self._queue_admitted("deleted", src_file)
            self._record_source_event("created", dest_file)
            self._queue_admitted("created", dest_file, checked_target)

        # If moving FROM supported file TO temp/unsupported -> deletion
        elif src_should_admit_delete and not dest_should_index:
            logger.debug(f"File moved to temp/unsupported: {src_path}")
            self._record_source_event("deleted", src_file)
            self._queue_admitted("deleted", src_file)

    def _report_events_lost(self) -> None:
        if self._events_lost_callback is None:
            return
        try:
            self._events_lost_callback()
        except Exception as error:
            logger.warning(f"lost filesystem events could not be reported: {error}")

    def _should_admit_event(
        self,
        event_type: str,
        file_path: Path,
        *,
        should_index: bool,
    ) -> bool:
        if self._admission_callback is None:
            return should_index
        return self._admission_callback(event_type, file_path, should_index)

    def _queue_admitted(
        self, event_type: str, in_tree: Path, checked_target: Path | None = None
    ) -> None:
        """Queue an admitted path by its resolved form, unless that leaves the root.

        A path that resolves outside the root (a linked directory whose target
        is elsewhere) cannot be stored under it, and the default startup scan,
        which does not follow directory links, never indexes it either.

        Admission judged the path where it sits; when resolving changes it, the
        work is done on the target, so the target must pass the same policy:
        a link ``alias.py -> ignored/secret.py`` must not index secret.py. A
        delete is not rechecked, so a previously indexed path is still cleaned.
        """
        file_path = Path(normalize_file_path(in_tree))
        if not file_path.is_relative_to(self._root):
            self._record_filtered_event(event_type, in_tree)
            return
        if file_path != in_tree and not self._target_admitted(
            event_type, file_path, checked_target
        ):
            self._record_filtered_event(event_type, in_tree)
            return
        self._queue_event(event_type, file_path)

    def _target_admitted(
        self, event_type: str, target: Path, checked_target: Path | None
    ) -> bool:
        """Whether the resolved target of an admitted path passes the policy."""
        if event_type == "deleted":
            return True
        if event_type == "dir_created":
            return not self._path_filter.excludes_directory(target)
        # A link can change during the callback. Reuse only the exact spelling
        # already checked, even on platforms where Path folds case.
        checked = checked_target is not None and str(target) == str(checked_target)
        return self._should_admit_event(
            event_type, target, should_index=checked or self._should_index(target)
        )

    def _queue_event(self, event_type: str, file_path: Path) -> None:
        """Queue an event for async processing."""
        if not self.loop or self.loop.is_closed() or self.event_queue is None:
            self._record_queue_result(event_type, file_path, False, "loop_unavailable")
            return

        try:
            self.loop.call_soon_threadsafe(
                _enqueue_realtime_event,
                self.event_queue,
                self._queue_result_callback,
                event_type,
                file_path,
            )
        except Exception as error:
            logger.warning(
                f"Failed to queue {event_type} event for {file_path}: {error}"
            )
            self._record_queue_result(
                event_type,
                file_path,
                False,
                type(error).__name__,
            )

    def _record_queue_result(
        self, event_type: str, file_path: Path, accepted: bool, reason: str | None
    ) -> None:
        try:
            if self._queue_result_callback:
                self._queue_result_callback(event_type, file_path, accepted, reason)
        except Exception:
            # Never let bookkeeping interfere with monitoring.
            pass

    def _record_source_event(self, event_type: str, file_path: Path) -> None:
        try:
            if self._source_event_callback:
                self._source_event_callback(event_type, file_path)
        except Exception:
            pass

    def _record_filtered_event(self, event_type: str, file_path: Path) -> None:
        try:
            if self._filtered_event_callback:
                self._filtered_event_callback(event_type, file_path)
        except Exception:
            pass
