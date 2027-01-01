"""Contract test: the parse pool is released once idle, and never while in use.

The pool is a process-wide singleton used only by bulk parsing (start-up scans,
resyncs, `index`). Kept alive forever, a long-lived MCP server holds
max_workers idle worker processes for its whole session. After
_PARSE_POOL_IDLE_SECONDS with no batch in flight it is shut down and the next
batch creates a new one.
"""

import os
from types import SimpleNamespace

import chunkhound.pipeline_bridge as pb

_CFG = SimpleNamespace(
    detect_embedded_sql=False,
    per_file_timeout_secs=0.0,
    per_file_timeout_min_size_kb=128,
    config_file_size_threshold_kb=20,
    parse_thread_pool_size=1,
)


def _reset_pool() -> None:
    pb._shut_down_parse_pool_at_exit()


def test_idle_parse_pool_is_shut_down_and_recreated(monkeypatch, tmp_path):
    _reset_pool()
    src = tmp_path / "a.py"
    src.write_text("def f():\n    return 1\n", encoding="utf-8")
    try:
        # An hour of idle time, so the unleased reads below cannot race it.
        monkeypatch.setattr(pb, "_PARSE_POOL_IDLE_SECONDS", 3600.0)
        first = pb.parse_batch_callback([str(src)], _CFG)
        pool = pb._parse_pool
        assert pool is not None  # the batch went through the shared pool
        workers = list(pool._processes.values())
        assert workers

        # A lease restarts the idle timer, now at 2 s.
        monkeypatch.setattr(pb, "_PARSE_POOL_IDLE_SECONDS", 2.0)
        with pb._leased_parse_pool(1) as leased:
            assert leased is pool

        # The timer clears _parse_pool before shutdown finishes joining workers.
        timer = pb._parse_pool_idle_timer
        assert timer is not None
        timer.join(30)
        assert not timer.is_alive(), "idle parse pool shutdown did not finish"
        assert pb._parse_pool is None, "idle parse pool was never shut down"
        for worker in workers:
            assert not worker.is_alive()

        assert pb.parse_batch_callback([str(src)], _CFG) == first
        with pb._leased_parse_pool(1) as recreated:
            assert recreated is not pool
    finally:
        _reset_pool()


def test_parse_pool_is_never_shut_down_while_leased():
    """Overlapping batches (a scan and a resync) share one pool, an idle-timer
    callback that runs while a newer batch holds a lease, or after it (the
    timer firing as a batch arrives), leaves the pool alone, and only the
    current timer shuts it down. Timer callbacks are invoked directly, so no
    real timer decides the outcome (the default 60 s idle time never elapses
    during the test)."""
    _reset_pool()
    current_timer = None
    try:
        with pb._leased_parse_pool(1) as pool:
            with pb._leased_parse_pool(1) as resync_pool:
                assert resync_pool is pool
                pid = resync_pool.submit(os.getpid).result()
            assert pb._parse_pool_idle_token is None  # a lease is still held
            assert pool.submit(os.getpid).result() == pid

        stale = pb._parse_pool_idle_token  # the timer started by that release
        assert stale is not None
        with pb._leased_parse_pool(1):
            pb._shut_down_idle_parse_pool(stale)  # fires while a batch runs
            assert pb._parse_pool is pool
        # The direct calls below stand in for the real timer that release
        # started; it is cancelled at the end so it does not outlive the test.
        current_timer = pb._parse_pool_idle_timer
        pb._shut_down_idle_parse_pool(stale)  # as if that timer fired late
        assert pb._parse_pool is pool

        pb._shut_down_idle_parse_pool(pb._parse_pool_idle_token)
        assert pb._parse_pool is None
    finally:
        if current_timer is not None:
            current_timer.cancel()
        _reset_pool()
