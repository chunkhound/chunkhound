"""Pipeline bridge — thin adapter wrapping existing parser and embedding code.

These callbacks are called from the Rust IndexingPipeline. They adapt the
existing Python parsing and embedding infrastructure to the contract expected
by Rust.
"""

import atexit
import contextlib
import contextvars
import functools
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from loguru import logger

from chunkhound.core import analytics as ch_analytics
from chunkhound.core.exceptions import DiskUsageLimitExceededError, RustPipelineError
from chunkhound.core.types.common import FileId
from chunkhound.core.utils.path_utils import get_relative_path_safe
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.utils.parent_watch import exit_when_parent_dies

if TYPE_CHECKING:
    import asyncio

    from chunkhound.interfaces.embedding_provider import EmbeddingProvider

# Prefix returned when a parse hits the per-file timeout. The DB skip-row
# contract (IndexingCoordinator._build_parsed_file_result maps it to
# ``error="timeout"``, and process_directory splits it out of Rust's error
# list) keys on this exact prefix, so producer and consumers share it here.
PARSE_TIMEOUT_ERROR_PREFIX = "parse timed out after"

@dataclass
class _EmbedThreadCache:
    """Per-``run_rust_pipeline()`` cache of embed providers/event loops.

    Keyed by raw OS thread id (see ``_embed_batch`` for why), one entry per
    rayon worker thread. Deliberately NOT a module-level singleton: a
    shared, process-wide cache let one ``run_rust_pipeline()`` call's
    cleanup drain and shut down whatever a *different*, concurrently
    running call's threads had cached — dict keys are bare thread ids with
    no notion of "which run" — which could tear down a live HTTP
    client/event loop while a sibling run's embed thread was still using
    it. It separately let a stale entry from a thread id recycled by the
    OS survive across runs and collide with a fresh one. Both classes of
    bug are impossible by construction once each run owns its own cache
    instance that no other run ever touches; see ``run_rust_pipeline``,
    which creates one and threads it through ``embed_batch_callback``.
    """

    providers: dict[int, "EmbeddingProvider"] = field(default_factory=dict)
    loops: dict[int, "asyncio.AbstractEventLoop"] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


_EMBED_PROVIDER_SHUTDOWN_TIMEOUT_SECS = 10.0
"""Per-provider bound on provider.shutdown() during cleanup -- a hung
close (e.g. a stuck socket) must not block the whole indexing run."""

_BROKEN_POOL_REAP_TIMEOUT_SECS = 2.0
"""Longest time _discard_broken_parse_pool() waits for the executor's manager
thread to reap a broken pool's workers, so that it can log their exit codes."""


def _shutdown_embed_thread_resources(cache: _EmbedThreadCache) -> None:
    """Close this run's per-thread embedding HTTP clients and event loops.

    ``_embed_batch`` caches one OpenAI/httpx ``AsyncClient`` and one asyncio
    loop per rayon worker OS thread, in ``cache``. Those clients must be
    closed on the *same* loop they were bound to, via
    ``loop.run_until_complete`` -- which requires this thread to have no
    running loop of its own. The sole caller, ``run_rust_pipeline()``,
    guarantees that by invoking this via ``asyncio.to_thread()``, which
    always runs on a fresh worker thread.

    Each provider's shutdown is individually bounded by
    ``_EMBED_PROVIDER_SHUTDOWN_TIMEOUT_SECS`` -- a hung close (e.g. a
    stuck socket) must not block the whole indexing run.
    """
    import asyncio

    with cache.lock:
        providers = dict(cache.providers)
        loops = dict(cache.loops)
        cache.providers.clear()
        cache.loops.clear()

    for tid, provider in providers.items():
        loop = loops.pop(tid, None)
        if loop is None or loop.is_closed():
            continue
        try:
            loop.run_until_complete(
                asyncio.wait_for(
                    provider.shutdown(),
                    timeout=_EMBED_PROVIDER_SHUTDOWN_TIMEOUT_SECS,
                )
            )
        except TimeoutError:
            logger.debug(
                "Embedding provider shutdown timed out after {}s for "
                "thread {}, abandoning it",
                _EMBED_PROVIDER_SHUTDOWN_TIMEOUT_SECS,
                tid,
            )
        except Exception as e:
            logger.debug(
                "Embedding provider shutdown failed for thread {}: {}", tid, e
            )
        if not loop.is_closed():
            loop.close()

    for loop in loops.values():
        if not loop.is_closed():
            loop.close()


_parse_pool: ProcessPoolExecutor | None = None
_parse_pool_lock = threading.Lock()

# The parse pool is only used by bulk parsing (start-up scans, resyncs, `index`);
# a long-lived MCP server otherwise holds max_workers idle processes for its whole
# session. Once no parse batch has been in flight for this long, the pool is shut
# down; the next batch creates a new one. The four variables below (not the
# constant) are guarded by _parse_pool_lock.
_PARSE_POOL_IDLE_SECONDS = 60.0
_parse_pool_leases = 0
_parse_pool_idle_timer: threading.Timer | None = None
# Identifies the one idle timer allowed to shut the pool down. Cleared whenever a
# lease starts, so a timer whose callback is already running when a batch arrives
# finds a stale token and leaves the pool alone.
_parse_pool_idle_token: object | None = None
_parse_pool_atexit_registered = False


def _default_parse_pool_workers() -> int:
    """Single source of truth for the parse pool's default worker count.

    Used both by _ParsePoolConfig's own default (below) and by
    run_rust_pipeline() when it builds the "parse_thread_pool_size" entry
    Rust reads — keeping both call sites pointed at one formula instead of
    two copies that could silently drift apart.
    """
    return min(os.cpu_count() or 4, 16)


@dataclass(frozen=True)
class _ParsePoolConfig:
    """Plain, picklable mirror of chunkhound_native.ParseCallConfig.

    ProcessPoolExecutor.map() pickles every argument to send it to a worker
    process, and a Rust #[pyclass] instance (what parse_batch_callback()
    actually receives) has no pickle support — so parse_batch_callback()
    copies the fields it needs out of whatever parse_config it's given
    (real or absent) into one of these before it ever reaches _leased_parse_pool()
    or _parse_one_file(). Also doubles as the default used when
    parse_batch_callback()/_parse_one_file() are called directly (tests, or
    any caller that bypasses the Rust pipeline) without a parse_config.

    per_file_timeout_secs defaults to 0.0 (disabled) here rather than
    matching Rust's own default, so direct/test callers don't unexpectedly
    start paying subprocess-spawn overhead for large fixture files.
    """

    detect_embedded_sql: bool = True
    per_file_timeout_secs: float = 0.0
    per_file_timeout_min_size_kb: int = 128
    config_file_size_threshold_kb: int = 20
    parse_thread_pool_size: int = field(default_factory=_default_parse_pool_workers)
    index_unknown_files: bool = False

    @classmethod
    def from_any(
        cls, parse_config: Any, *, index_unknown_files: bool = False
    ) -> _ParsePoolConfig:
        """Build a picklable config from whatever parse_batch_callback()
        received — the real Rust ParseCallConfig, a duck-typed stand-in
        (e.g. in tests), or None."""
        if parse_config is None:
            if not index_unknown_files:
                return _DEFAULT_PARSE_CONFIG
            return cls(index_unknown_files=True)
        return cls(
            detect_embedded_sql=parse_config.detect_embedded_sql,
            per_file_timeout_secs=parse_config.per_file_timeout_secs,
            per_file_timeout_min_size_kb=parse_config.per_file_timeout_min_size_kb,
            config_file_size_threshold_kb=parse_config.config_file_size_threshold_kb,
            parse_thread_pool_size=parse_config.parse_thread_pool_size,
            index_unknown_files=index_unknown_files,
        )


_DEFAULT_PARSE_CONFIG = _ParsePoolConfig()


def parse_pool_config_from_config(config: Any) -> _ParsePoolConfig:
    """Single reader of the indexing knobs shared by both parse call sites.

    ``run_rust_pipeline`` and the realtime single-file writer must agree on
    these values or the two paths drift apart. An explicit ``0`` for either
    timeout setting is honoured (it disables the gate, rather than falling
    back to a default).
    """
    indexing_cfg = getattr(config, "indexing", None) if config else None
    parse_concurrent = _cfg_or(indexing_cfg, "max_concurrent", 0, int)
    return _ParsePoolConfig(
        detect_embedded_sql=bool(getattr(indexing_cfg, "detect_embedded_sql", True)),
        per_file_timeout_secs=_cfg_or(
            indexing_cfg, "per_file_timeout_seconds", 0.0, float
        ),
        per_file_timeout_min_size_kb=_cfg_or(
            indexing_cfg, "per_file_timeout_min_size_kb", 128, int
        ),
        config_file_size_threshold_kb=max(
            0, _cfg_or(indexing_cfg, "config_file_size_threshold_kb", 20, int)
        ),
        parse_thread_pool_size=(
            parse_concurrent if parse_concurrent > 0 else _default_parse_pool_workers()
        ),
        index_unknown_files=bool(getattr(indexing_cfg, "index_unknown_files", False)),
    )


def _new_parse_pool_locked(max_workers: int) -> ProcessPoolExecutor:
    """Create the parse pool. Caller holds _parse_pool_lock."""
    global _parse_pool_atexit_registered
    if not _parse_pool_atexit_registered:
        atexit.register(_shut_down_parse_pool_at_exit)
        _parse_pool_atexit_registered = True
    # 'spawn' explicitly, not the platform default: on Linux that is 'fork',
    # and this pool is created from a process that already runs threads (an
    # MCP server's stdio reader holds sys.stdin's lock). A forked worker
    # inherits that lock held and deadlocks in multiprocessing's
    # _close_stdin() before running any task, so a start-up scan never
    # finishes. The global start method set by
    # indexing_coordinator._ensure_mp_start_method() does not cover this
    # pool: the realtime/MCP path can create it first. Same choice as the
    # per-file timeout worker below.
    return ProcessPoolExecutor(
        max_workers=max(1, max_workers),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=exit_when_parent_dies,
    )


@contextlib.contextmanager
def _leased_parse_pool(max_workers: int) -> Iterator[ProcessPoolExecutor]:
    """Use the shared parse pool for one batch, keeping it alive meanwhile.

    The only way to reach the pool. It is created lazily and reused across
    every parse_batch_callback() call — every batch within one
    IndexingPipeline.run(), and runs that start before it has sat idle for
    _PARSE_POOL_IDLE_SECONDS — instead of being spawned and torn down per
    batch. Sizing is fixed when the pool is created, by whichever lease
    creates it; later max_workers values are ignored while it exists. The
    lock matters for creation too: concurrent IndexingPipeline.run() calls
    (e.g. two indexing operations in one long-lived MCP process) each run
    their own parse thread, so a first-use race across threads is real.

    There is deliberately no unleased accessor: a caller that submits work
    without a lease could have the pool shut down under it by the idle timer.

    While any lease is held the pool cannot be shut down: the lease count and
    the idle timer change only under _parse_pool_lock, and the timer callback
    re-checks both under that lock. Overlapping callers (a start-up scan and a
    resync in one process) each hold their own lease, so the pool outlives the
    last of them. When the last lease ends, an idle timer starts; a lease that
    begins before it fires cancels it and clears its token.
    """
    global _parse_pool, _parse_pool_leases, _parse_pool_idle_timer
    global _parse_pool_idle_token
    with _parse_pool_lock:
        if _parse_pool_idle_timer is not None:
            _parse_pool_idle_timer.cancel()
            _parse_pool_idle_timer = None
        _parse_pool_idle_token = None
        if _parse_pool is None:
            _parse_pool = _new_parse_pool_locked(max_workers)
        pool = _parse_pool
        _parse_pool_leases += 1
    try:
        yield pool
    finally:
        with _parse_pool_lock:
            _parse_pool_leases -= 1
            if _parse_pool_leases == 0 and _parse_pool is pool:
                token = object()
                timer = threading.Timer(
                    _PARSE_POOL_IDLE_SECONDS, _shut_down_idle_parse_pool, args=(token,)
                )
                timer.daemon = True
                _parse_pool_idle_token = token
                _parse_pool_idle_timer = timer
                timer.start()


def _shut_down_idle_parse_pool(token: object) -> None:
    """Idle-timer callback: shut the pool down if nothing has used it since."""
    global _parse_pool, _parse_pool_idle_timer, _parse_pool_idle_token
    with _parse_pool_lock:
        if token is not _parse_pool_idle_token or _parse_pool_leases:
            return
        pool = _parse_pool
        _parse_pool = None
        _parse_pool_idle_timer = None
        _parse_pool_idle_token = None
    if pool is not None:
        # No lease is held, so no batch is using this pool; wait=True still
        # waits for any task a failed batch left running.
        pool.shutdown(wait=True)


def _shut_down_parse_pool_at_exit() -> None:
    """Shut the parse pool down at interpreter exit, cancelling queued tasks.

    Waits for running tasks. Also cancels any pending idle timer and clears its
    token, leaving no pool and no timer; tests call it to reset that state.
    """
    global _parse_pool, _parse_pool_idle_timer, _parse_pool_idle_token
    with _parse_pool_lock:
        if _parse_pool_idle_timer is not None:
            _parse_pool_idle_timer.cancel()
        pool = _parse_pool
        _parse_pool = None
        _parse_pool_idle_timer = None
        _parse_pool_idle_token = None
    if pool is not None:
        pool.shutdown(cancel_futures=True)


def _discard_broken_parse_pool(
    pool: ProcessPoolExecutor, file_paths: list[str]
) -> None:
    """Stop sharing a pool whose worker died, so the next batch gets new workers.

    A broken executor fails every later submit, so keeping it as the shared
    pool would fail every later parse in this process. Called inside the
    batch's lease; because _parse_pool no longer names this pool, that lease
    starts no idle timer for it when it ends. Logs each worker's pid
    and exit code and the batch that was in flight; the worker list is read
    before shutdown(), which drops it. Exit codes are read once the executor
    has reaped the workers, or logged as unknown if it has not within
    _BROKEN_POOL_REAP_TIMEOUT_SECS. A shutdown error is logged, never raised,
    so it cannot replace the BrokenProcessPool.
    """
    global _parse_pool
    with _parse_pool_lock:
        if _parse_pool is pool:
            _parse_pool = None
    # _processes and _executor_manager_thread are CPython's private executor
    # state; no public API exposes the workers' pids and exit codes. The map is
    # read without the executor's lock, while its manager thread may still
    # change it; dict() takes a copy.
    workers = dict(getattr(pool, "_processes", None) or {})
    # The manager thread fails the batch first, then terminates and joins the
    # workers while holding the executor's shutdown lock. Until it has joined
    # them an exit code reads None, and a second reaper could read a wrong one
    # (forkserver hands each exit status to one reader only). So wait for the
    # manager, up to a deadline, and read the codes only once it is done.
    manager = getattr(pool, "_executor_manager_thread", None)
    if manager is not None:
        manager.join(_BROKEN_POOL_REAP_TIMEOUT_SECS)
    reaped = manager is None or not manager.is_alive()
    worker_states = ", ".join(
        f"pid={pid} exitcode={process.exitcode if reaped else 'unknown'}"
        for pid, process in workers.items()
    )
    shown = ", ".join(file_paths[:3])
    more = f" (+{len(file_paths) - 3} more)" if len(file_paths) > 3 else ""
    logger.error(
        "Parse pool broke: a worker process died. Workers: {}. Batch in flight: "
        "{} files: {}{}. Discarding the pool; the next batch starts new workers.",
        worker_states or "none recorded",
        len(file_paths),
        shown,
        more,
    )
    if not reaped:
        # shutdown() takes the lock the manager still holds, so it would wait
        # for the manager too. The manager finishes the cleanup on its own.
        return
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception as error:
        logger.warning("Shutting down the broken parse pool failed: {}", error)


def _admit_file(
    file_path: str,
    *,
    config_file_size_threshold_kb: int,
    index_unknown_files: bool,
) -> tuple[str, str | None]:
    """Cheaply decide whether *file_path* should be parsed at all.

    Returns ``(language_value, skip_reason)``. ``skip_reason`` is a skip token
    (``Unknown file type`` / ``binary_file`` / ``large_config_file``) when an
    admission gate rejects the file, else None and ``language_value`` is the
    language to parse as.

    Split out of :func:`parse_file_callback` so the gates run *before* any
    per-file timeout is armed: a tiny wall-clock budget must not turn a gate's
    skip token into ``timeout`` (the retired batch path ran the gates first).
    """
    from chunkhound.core.detection import detect_language
    from chunkhound.core.types.common import Language

    lang = detect_language(Path(file_path))

    # NUL check only for unrecognized extensions opted in as text. A known
    # language such as PDF is parsed as that language.
    if lang is None or lang == Language.UNKNOWN:
        if not index_unknown_files:
            return ("", "Unknown file type")
        with open(file_path, "rb") as fh:
            sample = fh.read(8192)
        if b"\x00" in sample:
            return ("", "binary_file")
        lang = Language.TEXT

    # Config file size gate
    if lang.is_structured_config_language:
        size_kb = Path(file_path).stat().st_size / 1024
        if (
            config_file_size_threshold_kb > 0
            and size_kb > config_file_size_threshold_kb
        ):
            return (lang.value, "large_config_file")

    return (lang.value, None)


def _parse_admitted_file(
    file_path: str,
    language_value: str,
    detect_embedded_sql: bool,
) -> list[dict]:
    """Parse a file already admitted by :func:`_admit_file`."""
    from chunkhound.core.types.common import Language

    parser = create_parser_for_language(
        Language(language_value), detect_embedded_sql=detect_embedded_sql
    )
    file_id = FileId(0)  # Rust assigns the real ID
    chunks = parser.parse_file(Path(file_path), file_id)
    return [c.to_dict() for c in chunks]


def parse_file_callback(
    file_path: str,
    detect_embedded_sql: bool = True,
    config_file_size_threshold_kb: int = 20,
    index_unknown_files: bool = False,
) -> tuple[str, list[dict], str | None]:
    """Adapter: path → (language, chunks, skip_reason).

    Called from the Rust parse thread for each file (directly for small/
    typical files, or via _parse_with_timeout()'s child process for large
    ones — see _parse_one_file()). Handles:
    - Language detection (40+ mappings in Python)
    - Tree-sitter parsing
    - Config file size threshold
    - Embedded SQL detection

    Args:
        config_file_size_threshold_kb: Structured config files (JSON, YAML,
            etc.) larger than this are skipped entirely. <= 0 disables the
            gate.

    Returns:
        (language_value, chunks, skip_reason). skip_reason is None on a
        successful parse. Skip tokens are ``Unknown file
        type``, ``binary_file``, ``large_config_file``. Empty language plus
        empty chunks without a skip token is not used — OSError on read/stat
        is raised so ``_parse_one_file`` records it as a parse error.
    """
    language_value, skip = _admit_file(
        file_path,
        config_file_size_threshold_kb=config_file_size_threshold_kb,
        index_unknown_files=index_unknown_files,
    )
    if skip is not None:
        return (language_value, [], skip)
    chunks = _parse_admitted_file(file_path, language_value, detect_embedded_sql)
    return (language_value, chunks, None)


def embed_batch_callback(
    texts: list[str],
    *,
    embedding_cfg: Any = None,
    cache: _EmbedThreadCache | None = None,
    analytics: tuple[Any, int, bool] | None = None,
) -> list[list[float]]:
    """Parallel batch embed (called from Rust rayon threads with GIL held).

    Signature matches what ``embed_batch_parallel`` expects:
    ``callback.call1((texts,)) → List[List[float]]``.

    ``embedding_cfg``, ``cache``, and ``analytics`` are all bound by
    ``run_rust_pipeline`` via ``functools.partial`` so each rayon call
    still looks like ``callback(texts)``. ``embedding_cfg`` must be the
    coordinator's embedding config for this run — not whatever happens to
    sit on the process-wide registry. ``cache`` must be *this run's own*
    ``_EmbedThreadCache`` — see its docstring for why it can't be a shared
    module-level cache. ``analytics`` is the (recorder, handle,
    save_sensitive_data) resolved from the *calling* thread's context
    before this run started -- this
    rayon thread's own `contextvars` context is otherwise empty (rayon
    threads don't inherit it the way asyncio Tasks do), which is exactly
    the gap this explicit binding closes. Only used for the Python-callback
    fallback path (providers without a native Rust adapter); the native
    OpenAI/VoyageAI path records analytics directly in Rust instead, via
    `IndexingPipeline.run()`'s own `analytics_recorder`/`analytics_handle`
    params.

    Used when ``embed_thread_pool_size > 1`` — each rayon thread
    processes one batch at a time, so the provider sees N concurrent
    API requests.
    """
    return _embed_batch(texts, embedding_cfg, cache, analytics)


def _embed_batch(
    texts: list[str],
    embedding_cfg: Any = None,
    cache: _EmbedThreadCache | None = None,
    analytics: tuple[Any, int, bool] | None = None,
) -> list[list[float]]:
    """Shared embed helper — run the async provider.embed() synchronously.

    Uses a provider AND an event loop cached per OS thread (keyed by
    ``threading.get_ident()``) in ``cache``, both created once per thread
    and reused for the thread's lifetime -- scoped to the current pipeline
    run: a thread id is only stable *within* one run (Rust rebuilds its
    embed thread pool from scratch on every run, so ids can otherwise be
    recycled and collide with a stale entry left by an earlier, unrelated
    run). ``cache`` itself is scoped to one ``run_rust_pipeline()`` call
    (see ``_EmbedThreadCache``), so ``run_rust_pipeline()`` drains and
    explicitly shuts down *its own* cache in its ``finally``
    (``_shutdown_embed_thread_resources``) once that run's pipeline.run()
    call returns, rather than leaving
    entries to be silently reused or dropped for GC -- a provider holds a
    live HTTP client and the loop is a real OS-level event loop, both of
    which need an explicit close to avoid leaking a socket/fd every run.

    NOTE: this used to use ``threading.local()``, which turned out not to
    persist across separate ``Python::with_gil()`` calls from the same
    Rust-native rayon thread — each call got a fresh ``threading.local()``
    namespace (visible as CPython auto-naming the attaching thread
    "Dummy-N" every time), silently defeating the cache and creating a new
    provider + event loop on *every single batch* instead of once per
    thread. Keying an explicit module-level dict by the raw OS thread id
    (which — unlike the ``threading.local()`` namespace — really is stable
    across calls) fixes this; see git history for the diagnostic that
    confirmed only ``embed_thread_pool_size`` distinct thread ids exist but
    hundreds of provider/loop instances were being created.

    The Rust embed thread's rayon pool is built once per pipeline run and
    reused across every streamed batch, so its worker OS threads are
    long-lived — the same thread makes many calls to this function over the
    life of a run. httpx's AsyncClient binds internal locks/transports to
    whichever event loop is running when it's first used; calling
    ``asyncio.run()`` here would create and tear down a *new* loop on every
    call while still reusing the same cached client, and running that
    client under a succession of different loops hangs (the client's locks
    stay attached to the loop they were created under, which is already
    closed). Reusing one loop per thread via ``run_until_complete`` keeps
    the client bound to a single, stable loop for as long as the thread
    lives.
    """
    import asyncio

    if cache is None:
        raise RuntimeError("No embed thread cache available")

    tid = threading.get_ident()
    if tid not in cache.providers:
        from chunkhound.core.config.embedding_factory import EmbeddingProviderFactory

        if embedding_cfg is None:
            raise RuntimeError("No embedding configuration available")
        # Each embed thread gets its own provider instance here, and each
        # instance is only ever used by this one thread, one batch at a
        # time (rayon dedicates a worker thread per unit of
        # embed_thread_pool_size). Override max_concurrent_batches to 1 for
        # this instance's own connection-pool sizing: passing the global
        # value through would make every one of the N threads size its
        # pool as if it alone handled all N-way concurrency (see
        # OpenAIEmbeddingProvider._ensure_client's pool-sizing comment),
        # ballooning total pool capacity to ~N² across N threads instead of
        # the true 1-request-per-thread usage pattern.
        per_thread_embedding_cfg = embedding_cfg.model_copy(
            update={"max_concurrent_batches": 1}
        )
        provider = EmbeddingProviderFactory.create_provider(per_thread_embedding_cfg)
        with cache.lock:
            cache.providers.setdefault(tid, provider)

    emb_provider = cache.providers[tid]

    async def _embed() -> list[list[float]]:
        # Bound here, not once at the top of `_embed_batch`, so it lands on
        # whichever thread actually runs this coroutine to completion --
        # covers both the rayon-thread branch below and the ThreadPoolExecutor
        # fallback branch further down, which really does hand this coroutine
        # to a distinct new OS thread. `contextvars` don't cross an OS thread
        # boundary on their own (unlike an asyncio Task boundary), which is
        # exactly the gap `bind_current` closes explicitly.
        if analytics is not None:
            ch_analytics.bind_current(*analytics)
        return await emb_provider.embed(texts)

    # Rayon threads are NOT the main thread and have no event loop of their
    # own — give each thread a persistent loop, created once and reused for
    # every call made from that thread.
    if threading.current_thread() is not threading.main_thread():
        if tid not in cache.loops:
            loop = asyncio.new_event_loop()
            with cache.lock:
                cache.loops.setdefault(tid, loop)
        loop = cache.loops[tid]
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(_embed())

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, _embed())
                return future.result()
        return asyncio.run(_embed())
    except RuntimeError:
        return asyncio.run(_embed())


def _parse_file_worker_for_timeout(
    file_path: str,
    detect_embedded_sql: bool,
    language_value: str,
    conn: Any,
) -> None:
    """Child-process entry point for _parse_with_timeout().

    Runs in a dedicated spawned process so the parent can enforce a strict
    wall-clock timeout by terminating this process outright — a hung
    ProcessPoolExecutor task can't be selectively cancelled in place, only
    the process running it can be killed. The parent has already run the
    admission gates (``_admit_file``), so this only parses: a tiny timeout
    can no longer turn a gate's skip token into ``timeout``.
    """
    exit_when_parent_dies()
    try:
        chunks = _parse_admitted_file(file_path, language_value, detect_embedded_sql)
        conn.send(("ok", (language_value, chunks, None)))
    except Exception as e:
        try:
            conn.send(("error", str(e)))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _parse_with_timeout(
    file_path: str, cfg: _ParsePoolConfig, language_value: str
) -> tuple[str, list[dict], str | None, str | None]:
    """Parse one file in a dedicated child process with a wall-clock timeout.

    Only used for files at or above cfg.per_file_timeout_min_size_kb (see
    _parse_one_file) — the extra process-spawn cost isn't worth paying for
    every small file, only the large ones that could plausibly hang a
    parser (e.g. pathological minified/generated files).

    ``language_value`` is the pre-admitted language; it is carried into the
    returned tuple on both timeout and child error so a skip/error row keeps
    the detected language instead of UNKNOWN.
    """
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    p = ctx.Process(
        target=_parse_file_worker_for_timeout,
        args=(
            file_path,
            cfg.detect_embedded_sql,
            language_value,
            child_conn,
        ),
        daemon=True,
    )
    p.start()
    try:
        child_conn.close()
    except Exception:
        pass

    try:
        if parent_conn.poll(cfg.per_file_timeout_secs):
            status, payload = parent_conn.recv()
            p.join(timeout=0.5)
            if p.is_alive():
                p.terminate()
                p.join(timeout=0.5)
            if status == "ok":
                lang, chunks, skip = payload
                return (lang, chunks, None, skip)
            return (language_value, [], str(payload), None)
        # Timed out — terminate the child process cleanly.
        p.terminate()
        p.join(timeout=0.5)
        return (
            language_value,
            [],
            f"{PARSE_TIMEOUT_ERROR_PREFIX} {cfg.per_file_timeout_secs}s",
            None,
        )
    finally:
        try:
            parent_conn.close()
        except Exception:
            pass


def _parse_one_file(
    args: tuple[str, _ParsePoolConfig],
) -> tuple[str, list[dict], str | None, str | None]:
    """Parse a single file — module-level so ProcessPoolExecutor can pickle it.

    Catches any exception so one bad file can't abort the whole batch —
    ProcessPoolExecutor.map() would otherwise re-raise it for the whole
    parse_batch_callback() call, aborting the entire pipeline run.

    Files at or above cfg.per_file_timeout_min_size_kb are parsed via
    _parse_with_timeout() instead of the direct fast path, so a hung parse
    on one large file can be killed rather than stalling this pool worker
    (and every batch queued behind it) indefinitely.

    Admission gates run first, before the timeout is armed, so a tiny
    wall-clock budget cannot turn a gate's skip token into ``timeout``.
    """
    file_path, cfg = args
    try:
        language_value, skip = _admit_file(
            file_path,
            config_file_size_threshold_kb=cfg.config_file_size_threshold_kb,
            index_unknown_files=cfg.index_unknown_files,
        )
        if skip is not None:
            return (language_value, [], None, skip)

        if cfg.per_file_timeout_secs > 0:
            try:
                size_kb = os.path.getsize(file_path) / 1024
            except OSError as e:
                return ("", [], str(e), None)
            if size_kb >= cfg.per_file_timeout_min_size_kb:
                return _parse_with_timeout(file_path, cfg, language_value)

        chunks = _parse_admitted_file(
            file_path, language_value, cfg.detect_embedded_sql
        )
        return (language_value, chunks, None, None)
    except Exception as e:
        # No file_path prefix here — the Rust caller already knows which
        # path this tuple corresponds to and prepends it when aggregating
        # into PipelineReport.errors.
        return ("", [], str(e), None)


def parse_batch_callback(
    file_paths: list[str],
    parse_config: Any = None,
    *,
    index_unknown_files: bool = False,
    on_pool_broken: Callable[[BrokenProcessPool], None] | None = None,
) -> list[tuple[str, list[dict], str | None, str | None]]:
    """Adapter: batch-parse files in parallel (called from Rust parse thread).

    Callback contract is batch-shaped, not per-file: Rust's parse thread
    hands over one whole batch per call (one call per parse_batch_size chunk
    of files) and this function fans it out across subprocesses for true CPU
    parallelism (tree-sitter holds the GIL, so Python threads wouldn't help).
    The worker pool (see _leased_parse_pool()) is a process-wide singleton,
    reused for every call within one IndexingPipeline.run() and across runs,
    until it has had no batch in flight for _PARSE_POOL_IDLE_SECONDS; the
    next call then creates a new one (see _leased_parse_pool()).

    Args:
        parse_config: The chunkhound_native.ParseCallConfig Rust constructs
            once per IndexingPipeline.run() and passes to every call for
            that run. Direct callers that omit it (tests bypassing Rust) get
            _DEFAULT_PARSE_CONFIG instead.
        index_unknown_files: Passed through to _ParsePoolConfig — Rust's own
            ParseCallConfig has no such field, so run_rust_pipeline() binds
            this from the resolved indexing config via functools.partial
            rather than it flowing through parse_config.
        on_pool_broken: Called with the BrokenProcessPool when a worker
            died during this batch, before the error propagates. Rust turns
            the error into a plain string, so run_rust_pipeline() binds this
            to learn that its run failed because of a dead worker.

    Raises:
        BrokenProcessPool: A pool worker died. The pool has been discarded,
            so the next call starts new workers.

    Returns:
        List of (language, chunks, error, skip_reason) tuples — same order as
        file_paths. ``error`` is None on success or skip; a message if that
        file's parse raised or timed out. ``skip_reason`` is a skip token
        (binary/unknown/large config) or None.
    """
    cfg = _ParsePoolConfig.from_any(
        parse_config, index_unknown_files=index_unknown_files
    )
    args_list = [(p, cfg) for p in file_paths]
    with _leased_parse_pool(cfg.parse_thread_pool_size) as pool:
        try:
            return list(pool.map(_parse_one_file, args_list))
        except BrokenProcessPool as error:
            if on_pool_broken is not None:
                on_pool_broken(error)
            _discard_broken_parse_pool(pool, file_paths)
            raise


def _detect_embed_concurrency(embedding_cfg: Any) -> int:
    """Auto-detect embed concurrency from the provider, matching
    ``EmbeddingService.__init__``'s behavior —
    without this, the Rust pipeline's embed thread pool silently defaults
    to a single thread (serial embedding) whenever ``max_concurrent_batches``
    isn't explicitly set in config.
    """
    from chunkhound.core.config.embedding_factory import EmbeddingProviderFactory

    if embedding_cfg is None:
        return 8

    try:
        provider = EmbeddingProviderFactory.create_provider(embedding_cfg)
    except (ValueError, ImportError):
        return 8

    get_concurrency = getattr(provider, "get_recommended_concurrency", None)
    if get_concurrency is None:
        return 8
    return int(get_concurrency())


def _embedding_native_capabilities(
    embedding_cfg: Any, provider: str, model: str
) -> tuple[int, bool, bool]:
    """Return the token envelope, Matryoshka flag, and known-model flag.

    These values mirror the actual ``embed_batch`` implementations. In
    particular, OpenAI reserves 100 tokens below the model limit; the older
    ``embedding_service`` batching constants are unrelated to this callback
    path and must not be copied here.

    ``model_known`` mirrors ``model in self._model_config`` in
    ``openai_provider._build_embedding_request_kwargs`` — it feeds the Rust
    ``dimensions`` gate (``openai.rs::should_send_dimensions``), which must
    trust an unknown model the same way it trusts a custom endpoint. It is
    unused outside the openai provider, where the gate doesn't exist.
    """
    if provider == "openai":
        from chunkhound.providers.embeddings.openai_provider import OPENAI_MODEL_CONFIG

        model_config = OPENAI_MODEL_CONFIG.get(model)
        if model_config is None:
            return 8191 - 100, False, False
        return (
            max(1, int(model_config["max_tokens"]) - 100),
            bool(model_config.get("matryoshka", False)),
            True,
        )
    if provider == "voyageai":
        from chunkhound.providers.embeddings.voyageai_provider import (
            DEFAULT_UNKNOWN_MODEL_CONFIG,
            VOYAGE_MODEL_CONFIG,
        )

        voyage_config = VOYAGE_MODEL_CONFIG.get(model, DEFAULT_UNKNOWN_MODEL_CONFIG)
        return int(voyage_config["max_tokens_per_batch"]), False, True
    return 8191, False, True


def _resolved_embedding_model(embedding_cfg: Any) -> str:
    """Return the configured model, else the provider's canonical default."""
    get_default_model = getattr(embedding_cfg, "get_default_model", None)
    if callable(get_default_model):
        return str(get_default_model())
    return _cfg_or(embedding_cfg, "model", "", str)



_T = TypeVar("_T")
_MISSING = object()


def _cfg_or(obj: Any, attr: str, default: _T, cast: Callable[[Any], _T]) -> _T:
    """Read obj.attr, cast it, falling back to default only if missing or None.

    Unlike a naive ``getattr(obj, attr, default) or default``, this honors
    explicit falsy values (e.g. ``0`` to disable a size gate, ``0.0`` for an
    exact mtime match) instead of silently overriding them.
    """
    value = getattr(obj, attr, _MISSING)
    if value is _MISSING or value is None:
        return default
    return cast(value)


def rust_mtime_epsilon(config: Any) -> float:
    """Return the mtime tolerance, in seconds, the Rust differ uses for *config*.

    The single reader of ``indexing.mtime_epsilon_seconds`` for the Rust
    pipeline and for anything that must agree with its diff (the incremental
    precheck in chunkhound/services/rust_incremental_precheck.py). An explicit
    ``0.0`` is honoured as an exact match; only a missing or None value falls
    back to 0.01.
    """
    indexing_cfg = getattr(config, "indexing", None) if config else None
    return _cfg_or(indexing_cfg, "mtime_epsilon_seconds", 0.01, float)


async def run_rust_pipeline(
    files_to_process: list[tuple[Path, str | None]],
    *,
    db_path: Path,
    project_root: Path,
    cleanup_scope: str | None,
    force_reindex: bool = False,
    skip_embeddings: bool = False,
    do_cleanup: bool = True,
    chunk_diff: bool = False,
    config: Any = None,
    progress_callback: Any = None,
    cancellation_token: Any = None,
) -> dict[str, Any]:
    """Run the Rust indexing pipeline and return coordinator-compatible stats.

    Called from IndexingCoordinator.process_directory() Phase 3. Resolves the
    analytics contextvar on the caller's own thread — contextvars cross asyncio
    Task boundaries but not OS thread boundaries — then offloads the blocking
    core to a worker thread so the event loop stays responsive.

    Cancelling the caller cannot stop that thread, so a cancelled call still
    returns only once the run has ended: the caller holds the database for
    Rust and takes it back as soon as this returns.

    The opt-in realtime Rust consumer (Milestone 2) calls
    :func:`run_rust_pipeline_sync` directly from its worker thread instead, so
    bulk indexing and realtime batches share one code path. ``chunk_diff`` is
    the realtime-only Milestone 3 mode; bulk indexing leaves it off.
    """
    import asyncio

    analytics_current = ch_analytics.get_current()
    run_sync = functools.partial(
        contextvars.copy_context().run,
        run_rust_pipeline_sync,
        files_to_process,
        db_path=db_path,
        project_root=project_root,
        cleanup_scope=cleanup_scope,
        force_reindex=force_reindex,
        skip_embeddings=skip_embeddings,
        do_cleanup=do_cleanup,
        chunk_diff=chunk_diff,
        config=config,
        progress_callback=progress_callback,
        cancellation_token=cancellation_token,
        analytics_current=analytics_current,
    )
    run = asyncio.get_running_loop().run_in_executor(None, run_sync)
    try:
        return await asyncio.shield(run)
    except asyncio.CancelledError:
        while not run.done():
            try:
                await asyncio.wait({run})
            except asyncio.CancelledError:
                continue
        run.exception()  # Retrieved, so asyncio does not log it as lost.
        raise


def run_rust_pipeline_sync(
    files_to_process: list[tuple[Path, str | None]],
    *,
    db_path: Path,
    project_root: Path,
    cleanup_scope: str | None,
    force_reindex: bool = False,
    skip_embeddings: bool = False,
    do_cleanup: bool = True,
    chunk_diff: bool = False,
    config: Any = None,
    progress_callback: Any = None,
    cancellation_token: Any = None,
    analytics_current: Any = None,
) -> dict[str, Any]:
    """Blocking Rust pipeline run. See :func:`run_rust_pipeline` for the model.

    Args:
        files_to_process: List of (path, content_hash) tuples from change detection.
        db_path: The database file the pipeline writes, whatever its name
            (e.g. ``.../chunks.db`` or an explicit ``--db foo.duckdb``).
        project_root: Root directory being indexed (used as the DB key
            namespace).
        cleanup_scope: POSIX-relative subdirectory under ``project_root``
            whose rows this run may delete; ``None`` means the whole index.
            Required: callers must compute it (see
            ``core/utils/path_utils.cleanup_scope_for``) so a missing scope is
            a wiring error, not silent whole-index deletion.
        force_reindex: Skip incremental diff — re-index every file.
        skip_embeddings: Skip embedding generation (e.g. --no-embeddings).
        config: Coordinator config object (for extracting indexing/embedding settings).
        progress_callback: Optional callable(phase: str, current: int, total: int)
            for streaming progress updates to the coordinator's Rich bars.
        cancellation_token: Optional native ``PipelineCancellationToken``. When
            given, the run aborts (``PipelineCancelledError``) if it is cancelled
            mid-flight; the realtime consumer uses this to end an in-flight
            batch on daemon shutdown. Bulk callers pass ``None``.
        chunk_diff: Realtime Milestone 3 mode. When true the Rust pipeline
            diffs each parsed file's chunks against the stored chunks and only
            deletes/re-inserts/embeds the changed ones, keeping unchanged rows
            and their embeddings. Only the realtime consumer sets it; bulk
            ``chunkhound index`` keeps the replace-all behavior.
        analytics_current: The analytics contextvar resolved on the caller's
            thread (see :func:`run_rust_pipeline`).

    Returns:
        Coordinator-compatible stats dict:
        ``{"total_files": int, "total_chunks": int, "embeddings_generated": int,
           "elapsed_secs": float, "files_removed": int, "cleanup_secs": float,
           "errors": list[dict]}``
    """
    from chunkhound_native import IndexingPipeline

    # ── Config mapping ──────────────────────────────────────
    indexing_cfg = getattr(config, "indexing", None) if config else None
    embedding_cfg = getattr(config, "embedding", None) if config else None
    database_cfg = getattr(config, "database", None) if config else None

    parse_cfg = parse_pool_config_from_config(config)
    mtime_eps = rust_mtime_epsilon(config)
    # Rust's config_file_size_threshold_kb is a u32 — a negative value (the
    # documented "<=0 disables the gate" convention)
    # would overflow PyO3's u64 extraction and crash pipeline construction.
    # parse_pool_config_from_config() clamps it to 0 (which disables the gate
    # the same way) before it crosses.
    db_batch_size = _cfg_or(indexing_cfg, "db_batch_size", 100, int)

    # fragmentation_threshold_pct is a percentage (30.0 = 30%); Rust's
    # compaction_threshold expects a ratio (0.30) — same setting the Python
    # indexing path already honors via --fragmentation-threshold-pct.
    # An explicit None means "never auto-compact" (see DatabaseConfig's
    # docstring and duckdb_provider.py's _fragmentation_exceeds_threshold) —
    # unlike _cfg_or's other uses, that None must survive to Rust as None,
    # not get coerced to the 30.0 default.
    _fragmentation_pct = getattr(database_cfg, "fragmentation_threshold_pct", 30.0)
    compaction_threshold = (
        None if _fragmentation_pct is None else _fragmentation_pct / 100.0
    )

    embedding_provider = _cfg_or(embedding_cfg, "provider", "", str)
    embedding_model = _resolved_embedding_model(embedding_cfg)
    (
        embed_max_tokens_per_batch,
        embedding_matryoshka,
        embedding_model_known,
    ) = _embedding_native_capabilities(
        embedding_cfg, embedding_provider, embedding_model
    )
    embedding_api_key = getattr(embedding_cfg, "api_key", None)
    if embedding_api_key is not None and hasattr(
        embedding_api_key, "get_secret_value"
    ):
        embedding_api_key = embedding_api_key.get_secret_value()
    embedding_base_url = getattr(embedding_cfg, "base_url", None)
    embedding_azure_endpoint = getattr(embedding_cfg, "azure_endpoint", None)

    embed_batch_size = _cfg_or(embedding_cfg, "batch_size", 200, int)
    max_concurrent = _cfg_or(embedding_cfg, "max_concurrent_batches", 0, int)
    if max_concurrent <= 0 and not skip_embeddings:
        max_concurrent = _detect_embed_concurrency(embedding_cfg)
    max_concurrent = max_concurrent or 1
    disk_usage_limit_mb = getattr(database_cfg, "max_disk_usage_mb", None)

    config_dict = {
        "db_path": str(db_path.resolve()),
        "db_batch_size": db_batch_size,
        "compaction_threshold": compaction_threshold,
        "compaction_min_size_mb": 50,
        "parse_batch_size": 200,
        "parse_thread_pool_size": parse_cfg.parse_thread_pool_size,
        "embed_thread_pool_size": max_concurrent,
        "embed_batch_size": embed_batch_size,
        "mtime_epsilon_seconds": mtime_eps,
        "do_cleanup": do_cleanup,
        "cleanup_scope": cleanup_scope,
        "skip_embeddings": skip_embeddings,
        "chunk_diff": chunk_diff,
        "per_file_timeout_secs": parse_cfg.per_file_timeout_secs,
        "per_file_timeout_min_size_kb": parse_cfg.per_file_timeout_min_size_kb,
        "detect_embedded_sql": parse_cfg.detect_embedded_sql,
        "config_file_size_threshold_kb": parse_cfg.config_file_size_threshold_kb,
        "embedding_provider": embedding_provider,
        "embedding_model": embedding_model,
        "embedding_api_key": embedding_api_key,
        "embedding_base_url": embedding_base_url,
        "embedding_output_dims": getattr(embedding_cfg, "output_dims", None),
        "embedding_matryoshka": embedding_matryoshka,
        "embedding_model_known": embedding_model_known,
        "embedding_client_side_truncation": bool(
            getattr(embedding_cfg, "client_side_truncation", False)
        ),
        "embedding_api_version": getattr(embedding_cfg, "api_version", None),
        # ssl_verify is scoped to custom endpoints, mirroring
        # EmbeddingConfig.get_provider_config() and openai_provider's
        # verify_tls: the official endpoint (and Azure, which must leave
        # base_url unset) always gets real TLS verification, even when the
        # caller disabled it for some other URL such as a self-hosted
        # reranker. Forwarding it unconditionally would let that unrelated
        # setting turn off certificate checking on requests that carry the
        # API key to api.openai.com.
        "embedding_ssl_verify": (
            bool(getattr(embedding_cfg, "ssl_verify", True))
            if embedding_base_url
            else True
        ),
        "embedding_is_azure": bool(embedding_azure_endpoint),
        "embedding_azure_endpoint": embedding_azure_endpoint,
        "embedding_azure_deployment": getattr(
            embedding_cfg, "azure_deployment", None
        ),
        "embed_max_tokens_per_batch": embed_max_tokens_per_batch,
        "disk_usage_limit_mb": disk_usage_limit_mb,
    }

    # Build (absolute_path, relative_key) pairs from (path, hash) tuples.
    # relative_key is computed once here via get_relative_path_safe() — the
    # single symlink-aware source of truth already used by the Python
    # real-time/DB-write path (path_utils.py) — instead of letting Rust
    # re-derive it from a resolved absolute path via a naive strip_prefix,
    # which silently diverges for symlinked files/directories (see
    # differ.rs's `to_relative_key` removal).
    file_entries: list[tuple[str, str]] = []
    skipped_entries: list[dict[str, str | None]] = []
    for p, _ in files_to_process:
        try:
            rel_key = get_relative_path_safe(p, project_root).as_posix()
        except ValueError:
            # Genuinely outside project_root even by its own logical path —
            # should be rare (files reach here via a walk rooted at
            # project_root). Skip rather than crash the whole batch.
            skipped_entries.append({"file": str(p), "error": "not under project root"})
            continue
        # Symlinks: read through the logical path — opening it already
        # follows the link transparently, and resolving here would defeat
        # get_relative_path_safe's whole purpose. Regular files: resolve for
        # I/O, matching prior behavior (Windows 8.3 short names, macOS
        # /var -> /private/var).
        io_path = p if p.is_symlink() else p.resolve()
        file_entries.append((str(io_path), rel_key))

    # Own cache for this run's embed provider/loop-per-thread state — never
    # shared with any other concurrent or past run_rust_pipeline() call. See
    # _EmbedThreadCache's docstring for why that isolation matters.
    embed_cache = _EmbedThreadCache()
    # Filled by parse_batch_callback on Rust's parse thread when a pool worker
    # dies; read after pipeline.run() has returned or raised. Per run, so a
    # concurrent run's broken pool does not mark this one.
    pool_breaks: list[BrokenProcessPool] = []

    # The opt-in realtime consumer hands in a single-use cancellation token so a
    # daemon `stop()` can abort this run mid-flight (Milestone 2 shutdown). Bulk
    # callers pass None, and the keyword is then omitted entirely so the native
    # `run` call shape — and any test double standing in for it — is unchanged.
    run_kwargs: dict[str, Any] = {}
    if cancellation_token is not None:
        run_kwargs["cancellation_token"] = cancellation_token

    # Both the pipeline construction and pipeline.run() raise a plain PyO3
    # PyRuntimeError on failure (see src/pipeline/pipeline.rs), indistinguishable
    # from any other exception IndexingCoordinator.process_directory() can hit.
    # Re-raise as RustPipelineError so callers can tell "the native pipeline
    # itself failed" apart from surrounding Python glue-code errors.
    try:
        pipeline = IndexingPipeline(config_dict)

        # Run the pipeline in-process (the caller is already off the event
        # loop — bulk via run_rust_pipeline, realtime from its worker thread).
        report = pipeline.run(
            **run_kwargs,
            files=file_entries,
            parse_batch_callback=functools.partial(
                parse_batch_callback,
                index_unknown_files=parse_cfg.index_unknown_files,
                on_pool_broken=pool_breaks.append,
            ),
            embed_batch_callback=(
                functools.partial(
                    embed_batch_callback,
                    embedding_cfg=embedding_cfg,
                    cache=embed_cache,
                    analytics=analytics_current,
                )
                if not skip_embeddings
                else None
            ),
            progress_callback=progress_callback,
            incremental=not force_reindex,
            # Native OpenAI/VoyageAI embed calls record analytics directly
            # in Rust (see src/embed/{openai,voyageai}.rs) -- this is the
            # Arc<Inner>-extraction handoff for that path; the
            # functools.partial binding above covers the Python-callback
            # fallback path for every other provider.
            analytics_recorder=(
                analytics_current[0] if analytics_current is not None else None
            ),
            analytics_handle=(
                analytics_current[1] if analytics_current is not None else 0
            ),
        )
    except Exception as e:
        # A cancelled run is a clean shutdown signal, not a pipeline failure:
        # re-raise it verbatim so the realtime consumer can map it to its
        # "cancelled" outcome instead of recording the batch as failed. Matched
        # by name so this module never needs the native exception object imported
        # (tests substitute a fake `chunkhound_native` without it).
        if type(e).__name__ == "PipelineCancelledError":
            raise
        raise RustPipelineError(reason=str(e), transient=bool(pool_breaks)) from e
    finally:
        # Close this run's own per-thread httpx clients before the process
        # event loop is torn down. Must not call loop.run_until_complete on
        # this thread (the CLI loop is still running). See
        # _shutdown_embed_thread_resources. Passing embed_cache (rather than
        # a shared/global cache) ensures this can never close a
        # concurrently-running sibling run's providers/loops.
        _shutdown_embed_thread_resources(embed_cache)

    # Map PipelineReport → coordinator stats dict.
    # `report.errors` entries are Rust-formatted as "{path}: {message}"
    # (see src/pipeline/pipeline.rs's parse_errors accumulator) — split back
    # into (file, error) so callers like IndexingCoordinator can log the
    # actual failing path instead of "Failed to process None: ...".
    def _split_rust_error(err: str) -> dict[str, str | None]:
        file, sep, message = err.partition(": ")
        if not sep:
            return {"file": None, "error": err}
        return {"file": file, "error": message}

    errors: list[dict[str, Any]] = [
        _split_rust_error(err) for err in (list(report.errors) if report.errors else [])
    ]
    errors.extend(skipped_entries)

    # Mid-run disk-usage check (mirrors _check_disk_usage_limit's contract) —
    # reported as structured data on the report (a single Option<(f64, f64)>
    # on the Rust side, so "tripped" and its two numbers can't desync), not a
    # raised exception. Reuses DiskUsageLimitExceededError.to_error_dict() --
    # the same single source of truth IndexingCoordinator._store_parsed_results
    # uses for the realtime path -- so IndexingCoordinator.process_directory()'s
    # generic disk-limit scan picks this up with no pipeline-specific handling
    # and no second copy of the message format.
    disk_limit = getattr(report, "disk_limit", None)
    if disk_limit is not None:
        current_mb, limit_mb = disk_limit
        errors.append(
            DiskUsageLimitExceededError(
                current_size_mb=current_mb, limit_mb=limit_mb
            ).to_error_dict()
        )

    return {
        "total_files": report.files_processed,
        "total_chunks": report.chunks_written,
        "embeddings_generated": report.embeddings_generated,
        "elapsed_secs": report.elapsed_secs,
        "files_skipped_unchanged": report.files_skipped,
        "skipped_paths": list(getattr(report, "skipped_paths", None) or []),
        "files_removed": int(getattr(report, "files_removed", 0) or 0),
        "cleanup_secs": float(getattr(report, "cleanup_secs", 0.0) or 0.0),
        "errors": errors,
    }
