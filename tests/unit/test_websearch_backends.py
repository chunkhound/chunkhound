"""Multi-engine websearch orchestration contracts.

Covers engine ordering (priority / random_healthy / half-open probe),
strike-based cooldown escalation, failover on refusal / empty / drift /
transient, per-engine budget partitioning, partial-results-on-mid-search-
refusal, and the distinct blocked-vs-empty error surface.
"""

from __future__ import annotations

import asyncio
import random
import time
import urllib.error

import pytest

from chunkhound.core.config.websearch_config import WebSearchConfig
from chunkhound.utils import websearch_backends as b
from chunkhound.utils.websearch_verdict import EngineResponse, EngineRun, Verdict


def _served(*urls: str) -> EngineResponse:
    rows = tuple((f"T{i}", url, "d") for i, url in enumerate(urls))
    return EngineResponse(rows, Verdict.SERVED, 200)


def _empty() -> EngineResponse:
    return EngineResponse((), Verdict.EMPTY, 200, "no results sentinel")


def _refused(status: int = 202) -> EngineResponse:
    return EngineResponse((), Verdict.REFUSED, status, f"refused status {status}")


class _FakeBackend:
    """Sync engine stub recording calls and delegating to a serp callable."""

    def __init__(self, name: str, serp) -> None:
        self.name = name
        self.serp = serp
        self.calls: list[tuple[str, int]] = []

    def search(
        self,
        query,
        limit=30,
        progress_callback=None,
        *,
        cancel_event=None,
        failure_callback=None,
    ):
        self.calls.append((query, limit))
        if progress_callback is not None:
            progress_callback("ok")
        val = self.serp(query)
        if isinstance(val, Exception):
            raise val
        return val


def _unused_backend(name: str) -> _FakeBackend:
    return _FakeBackend(name, lambda q: (_ for _ in ()).throw(AssertionError("unused")))


def _install_backends(monkeypatch, ddg=None, bing=None) -> None:
    if ddg is not None:
        monkeypatch.setitem(b.ALL_BACKENDS, "duckduckgo", ddg)
    if bing is not None:
        monkeypatch.setitem(b.ALL_BACKENDS, "bing", bing)


async def _run(
    queries, limit=10, *, config=None, progress=None, registry=None, timeout_s=None
):
    return await b.run_engine_search(
        queries,
        limit,
        progress_callback=progress.append if progress is not None else None,
        websearch_config=config or WebSearchConfig(),
        registry=registry or b.EngineRegistry(),
        timeout_s=timeout_s,
    )


def test_priority_uses_first_healthy_engine(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _served("https://a/"))
    bing = _unused_backend("bing")
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    out = asyncio.run(_run(["q"], config=WebSearchConfig()))

    assert [u for _, u, _ in out] == ["https://a/"]
    assert ddg.calls == [("q", 10)]
    assert bing.calls == []


def test_failover_when_first_engine_refused(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _refused(202))
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)
    progress: list[str] = []

    out = asyncio.run(_run(["q"], progress=progress))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert bing.calls == [("q", 10)]
    assert any(
        "Blocked by duckduckgo (refused status 202)" in m and "trying bing" in m
        for m in progress
    )


def test_all_engines_refused_raises_with_names_and_evidence(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _refused(202))
    bing = _FakeBackend("bing", lambda q: _refused(429))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    with pytest.raises(b.AllEnginesBlockedError) as exc:
        asyncio.run(_run(["q"]))
    assert exc.value.engines == ["duckduckgo", "bing"]
    message = str(exc.value)
    assert message.startswith("Blocked by duckduckgo, bing")
    assert "(duckduckgo: refused status 202; bing: refused status 429)" in message


def test_all_engines_empty_returns_no_results(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _empty())
    bing = _FakeBackend("bing", lambda q: _empty())
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    out = asyncio.run(_run(["q"]))

    assert out == []


def test_mixed_empty_and_refused_raises_blocked(monkeypatch) -> None:
    # A refusal on any engine must surface as blocked, never as a false
    # no-results outcome.
    ddg = _FakeBackend("duckduckgo", lambda q: _empty())
    bing = _FakeBackend("bing", lambda q: _refused(429))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    with pytest.raises(b.AllEnginesBlockedError) as exc:
        asyncio.run(_run(["q"]))
    assert exc.value.engines == ["duckduckgo", "bing"]


def test_mixed_empty_and_transient_raises_unavailable(monkeypatch) -> None:
    # An outage on any engine must surface as unavailable, never as a false
    # no-results outcome.
    ddg = _FakeBackend("duckduckgo", lambda q: _empty())
    bing = _FakeBackend(
        "bing",
        lambda q: EngineResponse((), Verdict.TRANSIENT, 503, "connection reset"),
    )
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    with pytest.raises(b.AllEnginesUnavailableError) as exc:
        asyncio.run(_run(["q"]))
    assert exc.value.engines == ["duckduckgo", "bing"]


def test_mixed_refuse_and_transient_raises_unavailable(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _refused(202))
    bing = _FakeBackend(
        "bing",
        lambda q: EngineResponse((), Verdict.TRANSIENT, 503, "connection reset"),
    )
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    with pytest.raises(b.AllEnginesUnavailableError) as exc:
        asyncio.run(_run(["q"]))
    assert exc.value.engines == ["duckduckgo", "bing"]


def test_single_engine_mixed_refusal_and_transient_raises_unavailable(
    monkeypatch,
) -> None:
    def serp(q):
        if q == "q1":
            return _refused(429)
        return EngineResponse((), Verdict.TRANSIENT, 503, "overloaded status 503")

    _install_backends(monkeypatch, ddg=_FakeBackend("duckduckgo", serp))
    registry = b.EngineRegistry()
    cfg = WebSearchConfig(backends=["duckduckgo"])
    with pytest.raises(b.AllEnginesUnavailableError) as exc:
        asyncio.run(_run(["q1", "q2"], config=cfg, registry=registry))
    assert exc.value.reasons == [
        ("duckduckgo", "refused status 429; overloaded status 503")
    ]
    assert registry.strikes("duckduckgo") == 1


def test_partial_url_failure_is_transient_not_genuine_empty(monkeypatch) -> None:
    def ddg_serp(q):
        if q == "q1":
            raise urllib.error.URLError("connection reset")
        return _empty()

    _install_backends(monkeypatch, ddg=_FakeBackend("duckduckgo", ddg_serp))
    with pytest.raises(b.AllEnginesUnavailableError):
        asyncio.run(_run(["q1", "q2"], config=WebSearchConfig(backends=["duckduckgo"])))


def test_empty_from_first_engine_falls_through_to_second(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _empty())
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)
    progress: list[str] = []

    out = asyncio.run(_run(["q"], progress=progress))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert any("duckduckgo returned no results; trying bing" in m for m in progress)


def test_mid_search_refusal_keeps_partial_rows_and_clears_strike(
    monkeypatch,
) -> None:
    def serp(q):
        return _refused(202) if q == "blocked" else _served("https://a/")

    ddg = _FakeBackend("duckduckgo", serp)
    bing = _unused_backend("bing")
    _install_backends(monkeypatch, ddg=ddg, bing=bing)
    registry = b.EngineRegistry()

    out = asyncio.run(_run(["ok", "blocked"], registry=registry))

    assert [u for _, u, _ in out] == ["https://a/"]
    assert bing.calls == []
    # A served run clears even a same-run refusal strike.
    assert registry.strikes("duckduckgo") == 0


def test_urlerror_all_fail_falls_back_to_next_engine(monkeypatch) -> None:
    first = urllib.error.URLError("boom")
    ddg = _FakeBackend("duckduckgo", lambda q: first)
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    out = asyncio.run(_run(["q1", "q2"]))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert bing.calls == [("q1", 10), ("q2", 10)]


def test_all_engines_urlerror_raises_unavailable(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: urllib.error.URLError("boom"))
    bing = _FakeBackend("bing", lambda q: urllib.error.URLError("bang"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    with pytest.raises(b.AllEnginesUnavailableError):
        asyncio.run(_run(["q1", "q2"]))


def test_search_multi_defaults_to_duckduckgo_first(monkeypatch) -> None:
    from chunkhound.utils.websearch_core import search_multi

    ddg = _FakeBackend("duckduckgo", lambda q: _served("https://a/"))
    bing = _unused_backend("bing")
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    out = asyncio.run(search_multi(["q"], limit=3))

    assert [u for _, u, _ in out] == ["https://a/"]
    assert ddg.calls == [("q", 3)]


def test_search_multi_config_pins_bing_only(monkeypatch) -> None:
    from chunkhound.utils.websearch_core import search_multi

    ddg = _unused_backend("duckduckgo")
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)
    cfg = WebSearchConfig(backends=["bing"])

    out = asyncio.run(search_multi(["q"], limit=3, websearch_config=cfg))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert bing.calls == [("q", 3)]


def test_backend_name_lists_never_diverge() -> None:
    from chunkhound.core.config.websearch_config import BACKEND_NAMES

    # Config validates against BACKEND_NAMES, the runtime dispatches via
    # ALL_BACKENDS; a name added to only one list fails at runtime with a
    # bare KeyError, so pin the two sources together.
    assert set(BACKEND_NAMES) == set(b.ALL_BACKENDS)
    for key, backend in b.ALL_BACKENDS.items():
        assert backend.name == key


# ---------------------------------------------------------------------------
# Selection and health
# ---------------------------------------------------------------------------


def test_resolve_priority_skips_cooling_engine() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    registry.mark_blocked("duckduckgo")
    order = b.resolve_engine_order(WebSearchConfig(), registry)
    assert order == ["bing"]


def test_all_cooling_resolves_to_single_soonest_probe() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    registry.mark_blocked("duckduckgo", cooldown_seconds=100)
    registry.mark_blocked("bing", cooldown_seconds=10)
    order = b.resolve_engine_order(WebSearchConfig(), registry)
    assert order == ["bing"]
    assert registry.recover_at("bing") < registry.recover_at("duckduckgo")


def test_resolve_random_healthy_shuffles_only_healthy(monkeypatch) -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    seen: dict[str, list[str]] = {}

    def record_shuffle(seq):
        seen.setdefault("shuffled", list(seq))

    monkeypatch.setattr(random, "shuffle", record_shuffle)
    order = b.resolve_engine_order(
        WebSearchConfig(selection="random_healthy"), registry
    )
    assert sorted(order) == ["bing", "duckduckgo"]
    assert "shuffled" in seen
    assert sorted(seen["shuffled"]) == ["bing", "duckduckgo"]


def test_single_empty_run_does_not_cool_engine() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    registry.record("bing", EngineRun([], Verdict.EMPTY, "sentinel"))

    assert registry.is_healthy("bing")
    assert registry.strikes("bing") == 0


def test_two_consecutive_refusals_cool_engine() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    registry.record(
        "bing", EngineRun([], Verdict.REFUSED, "refused status 403", strike=True)
    )
    assert registry.is_healthy("bing")  # one strike is not enough

    registry.record(
        "bing", EngineRun([], Verdict.REFUSED, "refused status 403", strike=True)
    )

    assert not registry.is_healthy("bing")


def test_served_run_clears_strikes() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    registry.record(
        "bing", EngineRun([], Verdict.REFUSED, "refused status 403", strike=True)
    )
    registry.record("bing", EngineRun([("T", "https://a/", "d")], Verdict.SERVED))
    registry.record(
        "bing", EngineRun([], Verdict.REFUSED, "refused status 403", strike=True)
    )

    assert registry.is_healthy("bing")
    assert registry.strikes("bing") == 1


def test_registry_cooldown_blocks_then_expires() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    assert registry.is_healthy("bing")
    registry.mark_blocked("bing")
    assert not registry.is_healthy("bing")
    registry.mark_blocked("bing", cooldown_seconds=0)
    assert registry.is_healthy("bing")


def test_multi_query_progress_prefixes_match_iteration(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _served("https://a/"))
    _install_backends(monkeypatch, ddg=ddg)
    progress: list[str] = []

    asyncio.run(_run(["one", "two", "three"], progress=progress))

    assert progress == ["[1/3] ok", "[2/3] ok", "[3/3] ok"]


def test_per_call_cooldown_does_not_mutate_registry(monkeypatch) -> None:
    ddg = _FakeBackend("duckduckgo", lambda q: _refused(202))
    _install_backends(monkeypatch, ddg=ddg)
    registry = b.EngineRegistry(cooldown_seconds=3600)
    cfg = WebSearchConfig(backends=["duckduckgo"], cooldown_seconds=60)

    # One refusal is a strike, not a block: ambiguous evidence must not
    # remove an engine from rotation.
    with pytest.raises(b.AllEnginesBlockedError):
        asyncio.run(_run(["q"], config=cfg, registry=registry))
    assert registry.strikes("duckduckgo") == 1
    assert registry.is_healthy("duckduckgo")

    # A second consecutive refusal blocks for the *config* cooldown (±20%
    # jitter), not the registry's own 3600s default.
    with pytest.raises(b.AllEnginesBlockedError):
        asyncio.run(_run(["q"], config=cfg, registry=registry))

    assert registry.cooldown_seconds == 3600
    elapsed = registry.recover_at("duckduckgo") - time.monotonic()
    assert 60 * 0.8 - 1 <= elapsed <= 60 * 1.2


class _HangingBackend:
    """Engine that blocks until the orchestrator's cancel_event fires."""

    name = "duckduckgo"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(
        self,
        query,
        limit=30,
        progress_callback=None,
        *,
        cancel_event=None,
        failure_callback=None,
    ):
        self.calls.append((query, limit))
        if cancel_event is not None:
            # Released by _run_engine when the per-engine budget expires.
            cancel_event.wait(timeout=5)
        return _served("https://never/")


def test_hanging_primary_times_out_and_fallback_serves(monkeypatch) -> None:
    ddg = _HangingBackend()
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)
    monkeypatch.setattr(b, "_MIN_ENGINE_BUDGET_S", 0.05)
    progress: list[str] = []

    out = asyncio.run(_run(["q"], progress=progress, timeout_s=0.5))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert ddg.calls == [("q", 10)]
    assert any("transient" in m for m in progress)


def test_budget_floor_never_extends_deadline(monkeypatch) -> None:
    # Regression: the 5s per-engine floor must not push an engine past the
    # caller's deadline when almost no time remains.
    captured: dict[str, float] = {}

    async def spy_run_engine(*args, **kwargs):
        captured["deadline"] = kwargs["deadline"]
        captured["now"] = asyncio.get_running_loop().time()
        return EngineRun([("T", "https://a/", "d")], Verdict.SERVED, "ok")

    monkeypatch.setattr(b, "_run_engine", spy_run_engine)
    asyncio.run(_run(["q"], timeout_s=0.2))

    budget = captured["deadline"] - captured["now"]
    assert 0 < budget <= 0.2 + 0.01


def _bing_serp_html(count: int) -> bytes:
    rows = "".join(
        f'<li class="b_algo"><h2><a href="https://example.com/r{i}">'
        f'Title {i}</a></h2><p class="b_lineclamp1">snippet {i}</p></li>'
        for i in range(count)
    )
    return f'<div id="b_results">{rows}</div>'.encode()


def test_served_run_clears_cooldown_block() -> None:
    registry = b.EngineRegistry(cooldown_seconds=3600)
    registry.record(
        "bing", EngineRun([], Verdict.REFUSED, "refused status 403", strike=True)
    )
    registry.record(
        "bing", EngineRun([], Verdict.REFUSED, "refused status 429", strike=True)
    )
    assert not registry.is_healthy("bing")

    registry.record(
        "bing", EngineRun([("T", "https://a/", "d")], Verdict.SERVED, strike=True)
    )

    assert registry.is_healthy("bing")
    assert registry.strikes("bing") == 0


def test_jittered_cooldown_capped_at_3600(monkeypatch) -> None:
    # F3: the 1.2 jitter multiplier on a base 3600s cooldown must not push
    # the installed value past the hard cap.
    registry = b.EngineRegistry(cooldown_seconds=3600)
    monkeypatch.setattr(random, "uniform", lambda lo, hi: 1.2)
    registry.record("bing", EngineRun([], Verdict.REFUSED, "r", strike=True))
    registry.record("bing", EngineRun([], Verdict.REFUSED, "r", strike=True))

    now = time.monotonic()
    elapsed = registry.recover_at("bing") - now
    assert elapsed <= 3600
    assert registry.strikes("bing") == 2


def test_hanging_primary_times_out_and_fallback_serves_at_default_floor(
    monkeypatch,
) -> None:
    # F13: the 5s default budget floor reserves a share for the fallback, so
    # a hanging primary already fails over without monkeypatching the floor.
    ddg = _HangingBackend()
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    out = asyncio.run(_run(["q"], timeout_s=3.0))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert ddg.calls == [("q", 10)]
    assert bing.calls == [("q", 10)]


def test_backend_valueerror_fails_over_to_next_engine(monkeypatch) -> None:
    # F16: an arbitrary engine exception must fail over, not escape.
    def bad(q):
        raise ValueError("Response exceeds maximum page size of 20971520 bytes")

    ddg = _FakeBackend("duckduckgo", bad)
    bing = _FakeBackend("bing", lambda q: _served("https://b/"))
    _install_backends(monkeypatch, ddg=ddg, bing=bing)

    out = asyncio.run(_run(["q1", "q2"]))

    assert [u for _, u, _ in out] == ["https://b/"]
    assert bing.calls == [("q1", 10), ("q2", 10)]


def test_cooldown_seconds_zero_blocks_nothing() -> None:
    registry = b.EngineRegistry(cooldown_seconds=0)
    run = EngineRun([], Verdict.REFUSED, "refused status 403", strike=True)
    registry.record("bing", run)
    registry.record("bing", run)

    assert registry.is_healthy("bing")


def test_timeout_nonpositive_raises_timeout() -> None:
    with pytest.raises(TimeoutError):
        asyncio.run(
            b.run_engine_search(
                ["q"],
                10,
                websearch_config=WebSearchConfig(),
                timeout_s=0,
            )
        )


def test_bing_failure_callback_fires_on_transport_error(monkeypatch) -> None:
    recorded: list[tuple[str, object]] = []

    def boom(
        method,
        url,
        *,
        params=None,
        data=None,
        headers=None,
        timeout=30.0,
        cancel_event=None,
    ):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(b, "_http_request", boom)

    def cb(q, e):
        recorded.append((q, e))

    b.BingBackend().search("q", 10, failure_callback=cb)

    assert len(recorded) == 1
    assert recorded[0][0] == "q"
    assert isinstance(recorded[0][1], urllib.error.URLError)
