from __future__ import annotations

import asyncio
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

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


class EventsLostCallback(Protocol):
    def __call__(self, *, dropped: bool = False) -> None: ...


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
    loop: asyncio.AbstractEventLoop, callback: Callable[..., None]
) -> Callable[..., None]:
    """Run an observer-thread event callback on the service's event loop.

    The event loop owns the service's event counters, event-pressure state and
    status snapshots; the watchdog observer calls back from its own thread.
    call_soon_threadsafe runs callbacks in the order they were scheduled, so a
    source event is still recorded before the queueing of the same event. Any
    positional or keyword arguments are forwarded unchanged, so callbacks with
    wider signatures (e.g. the queue-result bookkeeping) ride the same path.
    """

    def forward(*args: Any, **kwargs: Any) -> None:
        loop.call_soon_threadsafe(callback, *args, **kwargs)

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
        events_lost_callback: EventsLostCallback | None = None,
        submit_callback: Callable[[str, Path], tuple[bool, str | None]] | None = None,
    ):
        self.event_queue = event_queue
        self.config = config
        self.loop = loop
        self._queue_result_callback = queue_result_callback
        self._source_event_callback = source_event_callback
        self._filtered_event_callback = filtered_event_callback
        self._admission_callback = admission_callback
        self._events_lost_callback = events_lost_callback
        # With the Rust consumer opted in, events are handed to the
        # native `submit_event` directly from the observer thread, so the
        # `loop.call_soon_threadsafe` hop the asyncio queue needs disappears.
        # None (the default) keeps today's Python-queue path unchanged.
        self._submit_callback = submit_callback
        # After submit_callback the observer thread must not touch loop-owned
        # state directly: when a loop is available the queue-result bookkeeping
        # is forwarded through forward_to_loop so it runs on the owning loop.
        # The asyncio-queue path only runs when submit_callback is None, so
        # wrapping here cannot double-hop it.
        if (
            submit_callback is not None
            and loop is not None
            and queue_result_callback is not None
        ):
            self._queue_result_callback = forward_to_loop(loop, queue_result_callback)
        self._path_filter = RealtimePathFilter(config=config, root_path=root_path)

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

        if event.is_directory:
            if event_type == "created":
                self._handle_path("dir_created", event.src_path)
            elif event_type == "deleted":
                self._handle_path("dir_deleted", event.src_path)
            return

        if event_type == "moved" and hasattr(event, "dest_path"):
            self._handle_path("deleted", event.src_path)
            self._handle_path("created", event.dest_path)
            return
        self._handle_path(event_type, event.src_path)

    def _handle_path(self, event_type: str, reported: str) -> None:
        """Handle one event. An error drops and reports it; the thread goes on."""
        try:
            if event_type == "dir_deleted":
                # This resolves the full directory path, while Watchman queues
                # the logical path. #740 tracks the difference.
                path = Path(normalize_file_path(reported))
                self._record_source_event(event_type, path)
                self._queue_event(event_type, path)
            else:
                self._admit_path(event_type, lexical_absolute_path(reported))
        except Exception as error:
            logger.warning(f"Dropped {event_type} event for {reported}: {error}")
            self._report_events_lost(dropped=True)

    def _admit_path(self, event_type: str, in_tree: Path) -> None:
        """Record one event, then queue or filter it.

        1. The filter judges the name where it sits in the tree.
        2. ``watchdog_path`` resolves an admitted name to the path to queue.
        3. For files, the admission callback has the last word. It can reject
           the event, or keep the delete of an indexed file that steps 1 or 2
           rejected; that delete is queued under its name in the tree.
        """
        self._record_source_event(event_type, in_tree)
        if event_type == "dir_created":
            admitted = self._path_filter.admits_new_directory(in_tree)
        else:
            admitted = self._path_filter.should_index(in_tree, check_target=False)

        path = (
            self._path_filter.watchdog_path(in_tree, event_type) if admitted else None
        )
        # Only an indexed delete can override rejection, including a parent
        # outside the root. The database owns the logical name in that case.
        if event_type != "dir_created" and self._admission_callback is not None:
            if not self._admission_callback(event_type, in_tree, path is not None):
                path = None
            elif event_type == "deleted" and path is None:
                path = in_tree
        if path is None:
            self._record_filtered_event(event_type, in_tree)
        else:
            self._queue_event(event_type, path)

    def _should_index(self, file_path: Path) -> bool:
        """Filter one file for the Rust consumer's folder discovery."""
        return self._path_filter.should_index(file_path)

    def _report_events_lost(self, *, dropped: bool = False) -> None:
        """Report lost events; ``dropped`` means the handler failed on one."""
        if self._events_lost_callback is None:
            return
        try:
            if dropped:
                self._events_lost_callback(dropped=True)
            else:
                self._events_lost_callback()
        except Exception as error:
            logger.warning(f"lost filesystem events could not be reported: {error}")

    def _queue_event(self, event_type: str, file_path: Path) -> None:
        """Queue an event for async processing."""
        # Rust consumer opted in: hand the event straight to the native
        # `submit_event`. It is thread-safe and needs no event loop, so the
        # observer thread calls it directly — no `call_soon_threadsafe`, no
        # asyncio queue. The callback returns (accepted, reason) and records the
        # queue result itself so producer-side status counters keep working.
        if self._submit_callback is not None:
            try:
                accepted, reason = self._submit_callback(str(event_type), file_path)
            except Exception as error:
                logger.warning(
                    f"Failed to submit {event_type} event for {file_path}: {error}"
                )
                self._record_queue_result(
                    event_type, file_path, False, type(error).__name__
                )
                return
            self._record_queue_result(event_type, file_path, accepted, reason)
            return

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
