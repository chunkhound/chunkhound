"""Protocol-neutral websearch helpers shared by the CLI and MCP entry points.

Both ``chunkhound/api/cli/commands/websearch.py`` (CLI) and
``chunkhound/mcp_server/tools.py`` (``websearch_impl``) consume these helpers.
Keeping them here breaks the prior MCP→CLI import direction so both call
sites depend on this neutral module instead of each other.
"""

from __future__ import annotations

import asyncio
import base64
import html
import html.parser
import math
import os
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import psutil
from loguru import logger

if TYPE_CHECKING:
    from http.client import HTTPMessage

    import zendriver as zd
    from zendriver import cdp

from chunkhound.utils.ssrf import validate_url, validate_url_sync
from chunkhound.utils.websearch_verdict import (
    EngineResponse,
    Verdict,
    status_evidence,
    verdict_from_status,
)

_MAX_FETCH_CONCURRENCY = 5

WEBSEARCH_LIMIT_MAX = 100


def _resolve_ca_bundle() -> str | None:
    """Return a system CA bundle honoring standard env overrides, else None.

    curl_cffi defaults to its bundled certifi bundle; corporate TLS-inspecting
    proxies need the OS trust store. CURL_CA_BUNDLE / SSL_CERT_FILE are the
    documented overrides, so honor them before falling back to the default.
    """
    for var in ("CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        path = os.environ.get(var)
        if path:
            return path
    return None


def _http_request(
    method: str,
    url: str,
    *,
    params: dict[str, str] | None = None,
    data: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes]:
    """Issue one engine request via curl_cffi and return (status, body).

    curl_cffi wraps libcurl, whose TLS fingerprint passes DDG's bot filter
    (urllib's native TLS is the guaranteed-bot fingerprint). No impersonate
    profile is used: the probe showed the default profile is what returns a
    real 200 SERP.

    ``allow_redirects=False`` keeps 3xx statuses visible so the caller's
    transient-3xx classification can run (curl_cffi follows redirects by
    default, which would collapse a 302 into the final 200).

    ``cancel_event`` aborts an in-flight body read: ``_read_bounded_curl``
    raises URLError on the next chunk once it is set, and the ``finally``
    below still closes the response.
    """
    from curl_cffi import requests as creq
    from curl_cffi.requests.exceptions import RequestException

    resp = None
    try:
        opt: dict[str, object] = {}
        ca_bundle = _resolve_ca_bundle()
        if ca_bundle is not None:
            opt["verify"] = ca_bundle
        resp = getattr(creq, method.lower())(
            url,
            params=params,
            data=data,
            headers=headers,
            timeout=timeout,
            stream=True,
            allow_redirects=False,
            **opt,
        )
        return resp.status_code, _read_bounded_curl(resp, cancel_event=cancel_event)
    except RequestException as e:
        # Surface curl_cffi network failures (timeout, DNS, connection reset,
        # SSL) as URLError so _run_engine's per-query recovery applies.
        cert = getattr(creq.exceptions, "CertificateVerifyError", ())
        hint = ""
        if isinstance(e, cert):
            hint = (
                " (certificate verify failed; set CURL_CA_BUNDLE or "
                "SSL_CERT_FILE)"
            )
        raise urllib.error.URLError(f"{e}{hint}") from e
    finally:
        # Always close the response; swallow teardown errors so they never
        # mask the in-flight URLError/ValueError (mid-stream reset risk).
        if resp is not None:
            with suppress(Exception):
                resp.close()


def _read_bounded_curl(
    resp: Any,
    max_bytes: int | None = None,
    *,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Stream a curl_cffi response body up to ``max_bytes``.

    Mirror of ``_read_bounded`` for materialized urllib responses: iterates
    in bounded chunks so an oversized response is caught before it is
    fully buffered. ``max_bytes`` resolves at call time so this helper can
    live above the ``_MAX_PAGE_BYTES`` constant definition.

    ``cancel_event`` is checked once per chunk; when set it aborts with
    URLError (the caller's ``finally`` still closes the response).
    """
    cap = _MAX_PAGE_BYTES if max_bytes is None else max_bytes
    chunks: list[bytes] = []
    total = 0
    # iter_content has no chunk-size control in curl_cffi (chunk_size is
    # ignored); our bounded-total check below enforces the cap.
    for chunk in resp.iter_content():
        if cancel_event is not None and cancel_event.is_set():
            raise urllib.error.URLError("cancelled")
        total += len(chunk)
        if total > cap:
            raise ValueError(f"Response exceeds maximum page size of {cap} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


# Cap on a single fetched page's body size. A target URL can be anything --
# a mis-served multi-GB file, an infinite stream -- and there's no way to
# know its size in advance. Generous enough for any legitimate markdown/PDF
# page; _fetch_content already catches and skips-with-a-warning any single
# page that fails, so exceeding this cap degrades gracefully rather than
# letting one oversized page balloon memory for the whole websearch call.
_MAX_PAGE_BYTES = 20 * 1024 * 1024

__all__ = [
    "WEBSEARCH_LIMIT_MAX",
    "clamp_limit",
    "websearch_timeout",
    "fetch_pages",
    "fetch_url_to_content",
    "search_multi",
]

# Probe these paths before zendriver's auto-discovery. zendriver picks the
# shortest-named binary from [google-chrome, chromium, chromium-browser,
# chrome, google-chrome-stable], so `chromium` wins over `google-chrome`
# when both are installed — masking the "Chrome not installed" failure that
# the urllib fallback is designed to catch. Mirror Playwright's
# channel="chrome" preference by checking known Chrome paths first.
_CHROME_PATHS = [
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/opt/google/chrome/chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


_late_completion_guard_installed = False


def _install_late_completion_guard() -> None:
    """Patch zendriver's Transaction.__call__ to drop late completions.

    TODO: remove once zendriver fixes Connection.send to pop cancelled
    transactions from connection.mapper (or guards Transaction.__call__
    upstream). Revisit on every zendriver bump — the version-mismatch
    warning below is the in-process signal that this may be stale.

    zendriver 0.15.3's Connection.send (connection.py:561-572) does not pop the
    Transaction from connection.mapper when its awaiter is cancelled — e.g. when
    we wrap tab.send(cdp.page.navigate(...)) in asyncio.wait_for(..., timeout=30)
    at _fetch_page. The Transaction Future transitions to CANCELLED but stays
    registered. When Chrome later delivers the response, Listener.listener_loop
    (connection.py:780) pops the orphan and calls tx(**message), which calls
    set_result() on the cancelled Future and raises InvalidStateError. That
    exception is uncaught in listener_loop and kills the listener task — the
    asyncio "Task exception was never retrieved" log is the visible symptom; the
    real damage is that the websocket recv stops draining and the browser
    session becomes unusable.

    Guarding __call__ with a Future.done() check makes the late completion a
    no-op, mirroring the local ``on_response`` idempotency guard inside
    ``_fetch_page``. Discarding the late result is correct: the only consumer
    was the awaiter inside Connection.send, which already received
    CancelledError.

    Idempotent via module-level flag — safe to call from every fetch_pages.
    """
    global _late_completion_guard_installed
    if _late_completion_guard_installed:
        return
    import warnings

    import zendriver
    from zendriver.core.connection import Transaction

    if zendriver.__version__ != "0.15.3":
        warnings.warn(
            f"zendriver {zendriver.__version__} != pinned 0.15.3; "
            "late-completion guard may now be redundant or broken — revisit "
            "whether upstream fixed Connection.send or Transaction.__call__",
            RuntimeWarning,
            stacklevel=2,
        )

    _orig_call = Transaction.__call__

    def _safe_call(self: Transaction, **response: Any) -> None:
        if self.done():
            return
        _orig_call(self, **response)

    Transaction.__call__ = _safe_call  # type: ignore[method-assign]
    _late_completion_guard_installed = True


def _check_chrome_version(chrome_path: str) -> None:
    """Raise ``RuntimeError`` if Chrome at ``chrome_path`` is unverifiable or <124.

    zendriver 0.15.3's CDP binding declares ``Network.Response.charset`` as a
    required str field. Chrome only began emitting ``charset`` on
    ``Network.responseReceived`` around v124. On older Chrome every event
    silently fails to parse in zendriver's listener loop (logged at INFO,
    no handler fires) — navigations time out with no informative error.
    """
    try:
        out = subprocess.check_output(
            [chrome_path, "--version"], text=True, timeout=5
        ).strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        raise RuntimeError(
            f"--version probe at {chrome_path!r} failed: {type(e).__name__}: {e}"
        ) from e
    major = next(
        (int(tok.split(".")[0]) for tok in out.split() if tok.split(".")[0].isdigit()),
        None,
    )
    if major is None:
        raise RuntimeError(
            f"unparseable --version output from {chrome_path!r}: {out!r}"
        )
    if major < 124:
        raise RuntimeError(
            f"Chrome at {chrome_path!r} is v{major} (from {out!r}); "
            f"need >=124 for zendriver 0.15.3 to emit Response.charset "
            f"on Network.responseReceived"
        )


def _resolve_chrome_path(
    warning_callback: Callable[[str], None] | None = None,
) -> str | None:
    """Locate a Chrome binary >=124; collapse every failure mode to ``None``.

    Probes ``_CHROME_PATHS`` first; falls back to zendriver's auto-discovery
    if no listed path verifies. Per-candidate failures (version <124,
    unparseable output, hung/failing --version probe) are deferred and only
    emitted via ``warning_callback`` when no usable Chrome is ultimately
    found — a later candidate succeeding silences earlier failures.
    """
    deferred: dict[str, RuntimeError] = {}

    for p in _CHROME_PATHS:
        if os.path.exists(p):
            try:
                _check_chrome_version(p)
                return p
            except RuntimeError as e:
                deferred[p] = e
    try:
        from zendriver.core.config import find_executable

        resolved = find_executable("auto")
    except Exception:
        # Broad catch: zendriver's launch-failure surface is documented as
        # generic exceptions, and the spike observed platform-dependent
        # OSError variants when no Chrome/Chromium binary exists. A broader
        # catch keeps the urllib fallback reachable when find_executable
        # raises anything unexpected.
        resolved = None
    if resolved:
        auto_path = str(resolved)
        if auto_path not in deferred:
            try:
                _check_chrome_version(auto_path)
                return auto_path
            except RuntimeError as e:
                deferred[auto_path] = e

    if warning_callback:
        if deferred:
            bullets = "\n  - " + "\n  - ".join(str(e) for e in deferred.values())
            warning_callback(
                f"Chrome verification failed; falling back to urllib:{bullets}"
                "\n(Upgrade Google Chrome to >=124 to enable rich page fetches.)"
            )
        else:
            warning_callback(
                "No Chrome binary found. Falling back to urllib."
                " (Install Google Chrome to enable rich page fetches.)"
            )
    return None


# Cap the time we wait for Chrome to expose its DevTools endpoint.
# zendriver's default (0.25 s × 10 tries ≈ 2.5 s) is too tight for a cold
# first launch on CI runners; 0.5 s × 30 tries gives ~15 s.
_BROWSER_CONNECT_TIMEOUT_S = 0.5
_BROWSER_CONNECT_MAX_TRIES = 30
# start() and the failed-start CDP close are bounded separately so a broken
# launch cannot block the urllib fallback indefinitely.
_BROWSER_START_TIMEOUT_S = 20.0
_BROWSER_CLEANUP_CLOSE_TIMEOUT_S = 2.0
_BROWSER_STOP_TIMEOUT_S = 10.0


def _launch_timeout() -> TimeoutError:
    return TimeoutError(f"Chrome start exceeded {_BROWSER_START_TIMEOUT_S:g}s")


def _new_chrome(chrome_path: str) -> zd.Browser:
    """Own the browser before startup can spawn a process or be cancelled."""
    import zendriver as zd

    # Must run before any tab.send() creates a Transaction.
    _install_late_completion_guard()
    return zd.Browser(
        zd.Config(
            headless=True,
            browser_args=[
                # --headless=new is required for the PDF path: legacy --headless
                # hands PDFs to Chrome's internal viewer and never exposes the
                # response to _fetch_page. Pass both headless=True and the
                # explicit flag; zendriver's Config relationship is undocumented.
                "--headless=new",
                # Containers default /dev/shm to 64MB; 5-way navigation of
                # JS-heavy SPAs exhausts it and kills every in-flight CDP tab.
                "--disable-dev-shm-usage",
                # Drops the unused GPU process to free RAM.
                "--disable-gpu",
            ],
            browser_executable_path=chrome_path,
            browser_connection_timeout=_BROWSER_CONNECT_TIMEOUT_S,
            browser_connection_max_tries=_BROWSER_CONNECT_MAX_TRIES,
        )
    )


def _close_process_pipes(process: subprocess.Popen[bytes]) -> None:
    """Close pipe fds without taking the buffered reader's lock.

    A reader thread blocked on the pipe holds the BufferedReader lock, so a
    buffered close() waits for that lock. Chrome stdin is never written, so
    skipping the buffered flush is safe.
    """
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is None:
            continue
        raw = getattr(pipe, "raw", None)
        if raw is None:
            logger.debug("Chrome pipe has no raw stream; leaving it open")
            continue
        try:
            raw.close()
        except (OSError, ValueError) as exc:
            logger.debug("Chrome pipe close failed: {!r}", exc)


def _kill_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Kill Chrome and every descendant so no child keeps a pipe open.

    Chrome's descendants inherit the stderr pipe. Killing the tree lets the
    abandoned stderr reader reach EOF instead of blocking teardown forever.
    """
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        children = []
    try:
        process.kill()
    except ProcessLookupError:
        pass
    for child in children:
        try:
            child.kill()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(children, timeout=1.0)
    if alive:
        logger.warning(
            "Chrome descendants survived cleanup: {}",
            ", ".join(str(child.pid) for child in alive),
        )


def _reap_chrome_process(browser: zd.Browser) -> None:
    """Kill and reap only the owned process; leave unrelated instances alone."""
    process = browser._process
    if process is None:
        return
    if process.poll() is None:
        _kill_process_tree(process)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("Owned Chrome child did not exit within 5 s")
    # Close pipes even when the child exited on its own; otherwise the fds stay
    # open for the browser's lifetime.
    _close_process_pipes(process)
    browser._process = None
    browser._process_pid = None


def _remove_chrome_profile(browser: zd.Browser) -> None:
    """Remove zendriver's temporary profile; preserve a user-supplied one."""
    if browser.config.uses_custom_data_dir:
        return
    try:
        shutil.rmtree(browser.config.user_data_dir)
    except FileNotFoundError:
        pass
    except OSError as exc:
        # Windows can keep the profile locked briefly after process exit.
        # A stale temp profile on failure is acceptable; do not retry.
        logger.debug("Chrome profile removal failed: {!r}", exc)


def _unregister_chrome(browser: zd.Browser) -> None:
    from zendriver.core.util import get_registered_instances

    get_registered_instances().discard(browser)


def _cleanup_browser_sync(browser: zd.Browser) -> None:
    """Synchronous cleanup of the owned process, profile, and registration."""
    _reap_chrome_process(browser)
    _remove_chrome_profile(browser)
    _unregister_chrome(browser)


async def _cleanup_browser_async(browser: zd.Browser) -> None:
    await asyncio.to_thread(_cleanup_browser_sync, browser)
    if browser.connection is not None:
        try:
            await asyncio.wait_for(
                browser.connection.aclose(),
                timeout=_BROWSER_CLEANUP_CLOSE_TIMEOUT_S,
            )
        except Exception as exc:
            logger.warning("Chrome CDP close failed during cleanup: {!r}", exc)


async def _cleanup_browser(browser: zd.Browser) -> None:
    """Finish cleanup even if the caller cancels again during teardown."""
    task = asyncio.create_task(_cleanup_browser_async(browser))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception as exc:
            logger.warning("Chrome cleanup failed: {!r}", exc)
            break
    if cancelled:
        raise asyncio.CancelledError


async def _start_chrome(browser: zd.Browser) -> zd.Browser:
    """Start the owned browser under a hard wall-clock timeout."""
    try:
        await asyncio.wait_for(browser.start(), timeout=_BROWSER_START_TIMEOUT_S)
        return browser
    except TimeoutError as exc:
        await _cleanup_browser(browser)
        raise _launch_timeout() from exc
    except BaseException:
        await _cleanup_browser(browser)
        raise


async def _shutdown_browser(browser: zd.Browser) -> None:
    """Best-effort stop, then guaranteed cleanup of the owned browser."""
    cancelled = False
    try:
        await asyncio.wait_for(browser.stop(), timeout=_BROWSER_STOP_TIMEOUT_S)
    except TimeoutError:
        logger.warning("Chrome stop exceeded {:g}s", _BROWSER_STOP_TIMEOUT_S)
    except asyncio.CancelledError:
        cancelled = True
    except Exception as exc:
        logger.warning("Chrome stop failed: {!r}", exc)
    else:
        _unregister_chrome(browser)
        return
    # stop() can abort before killing the child (CDP close runs first) or be
    # interrupted by a timeout/cancel; finish ownership cleanup here.
    try:
        await _cleanup_browser(browser)
    except asyncio.CancelledError:
        cancelled = True
    except Exception as exc:
        logger.warning("Chrome cleanup after failed stop failed: {!r}", exc)
    if cancelled:
        raise asyncio.CancelledError


@asynccontextmanager
async def _managed_browser(
    warning_callback: Callable[[str], None] | None = None,
) -> AsyncIterator[zd.Browser | None]:
    """Yield a running Chrome browser, or None if none can be launched.

    Shared by every zendriver-consuming caller (websearch's ``fetch_pages``
    and fetchurl's ``_fetch_with_retry``). Callers must
    tolerate ``None`` — ``fetch_url_to_content`` and ``_fetch_page`` already
    dispatch to the urllib fallback when ``browser is None``.
    """
    # _resolve_chrome_path returns None for every "no usable Chrome >=124"
    # case (not installed, too old, --version probe failed) and emits its
    # own warning describing the cause. urllib is the unified fallback —
    # we never hand a bad binary to zendriver, so the silent
    # Response.charset parse-failure loop is never reached.
    chrome_path = _resolve_chrome_path(warning_callback)
    browser: zd.Browser | None = None
    if chrome_path is not None:
        # Launch flags, connect budget, and ownership live in _new_chrome.
        try:
            browser = await _start_chrome(_new_chrome(chrome_path))
        except Exception as e:
            if warning_callback:
                warning_callback(
                    f"Browser launch failed: {e}. Falling back to urllib. "
                    "(Verify Google Chrome >=124 is installed and working.)"
                )
            browser = None

    try:
        yield browser
    finally:
        if browser is not None:
            await _shutdown_browser(browser)


def clamp_limit(limit: int) -> int:
    """Silently clamp result-count limit to [1, WEBSEARCH_LIMIT_MAX].

    Used by MCP (LLM-supplied values); CLI validates via argparse instead.
    """
    return max(1, min(limit, WEBSEARCH_LIMIT_MAX))


def websearch_timeout() -> float:
    """Response deadline (seconds) for one websearch request.

    Covers query expansion, DuckDuckGo, fetch, and in-process research.
    Discovery is internally capped so DDG cannot consume the research
    remainder. Cancellation cleanup may outlive the deadline; in particular,
    a one-shot CLI process can wait for that cleanup during event-loop
    shutdown. Reads CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS; falls back to
    600.0 on unset or malformed values.
    """
    raw = os.environ.get("CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS")
    if raw is None:
        return 600.0
    try:
        value = float(raw)
    except ValueError:
        return 600.0
    # Reject 0/negative (instant timeout) and nan/inf (no effective budget).
    return value if math.isfinite(value) and value > 0 else 600.0


class _NextFormParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._form: list[dict[str, str | None]] | None = None
        self._forms: list[list[dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d: dict[str, str | None] = dict(attrs)
        if tag == "form":
            self._form = []
        elif tag == "input" and self._form is not None:
            self._form.append(d)

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self._form is not None:
            self._forms.append(self._form)
            self._form = None

    def next_params(self) -> dict[str, str] | None:
        for form in self._forms:
            if any(
                a.get("type") == "submit" and a.get("value") == "Next" for a in form
            ):
                return {
                    name: a.get("value") or ""
                    for a in form
                    if a.get("type") == "hidden" and (name := a.get("name")) is not None
                }
        return None


class _ResultParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[tuple[str, str, str]] = []
        self._capture: str | None = None
        self._title = ""
        self._url = ""
        self._desc = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d: dict[str, str | None] = dict(attrs)
        cls = d.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._url = d.get("href") or ""
            self._title = ""
            self._capture = "title"
        elif tag == "a" and "result__snippet" in cls:
            self._desc = ""
            self._capture = "desc"

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture == "title":
            self._capture = None
        elif tag == "a" and self._capture == "desc":
            self._capture = None
            if self._title and self._url:
                self.results.append(
                    (
                        html.unescape(self._title),
                        self._url,
                        html.unescape(self._desc),
                    )
                )
            self._title = self._url = self._desc = ""

    def handle_data(self, data: str) -> None:
        if self._capture == "title":
            self._title += data
        elif self._capture == "desc":
            self._desc += data


def _read_bounded(resp: IO[bytes], max_bytes: int = _MAX_PAGE_BYTES) -> bytes:
    """Read *resp* up to `max_bytes`, raising `ValueError` if it's exceeded.

    Reads in fixed-size chunks rather than one `resp.read()` call so an
    oversized response is caught before it's fully buffered.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(65536)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Response exceeds maximum page size of {max_bytes} bytes")
        chunks.append(chunk)


def _check_page_size(body: bytes, max_bytes: int = _MAX_PAGE_BYTES) -> bytes:
    """Reject an already-materialized body that exceeds `max_bytes`."""
    if len(body) > max_bytes:
        raise ValueError(f"Response exceeds maximum page size of {max_bytes} bytes")
    return body


def _declared_page_size(headers: dict[str, Any]) -> int | None:
    """Return a valid non-negative Content-Length from CDP headers, if present."""
    raw = next(
        (value for key, value in headers.items() if key.casefold() == "content-length"),
        None,
    )
    if raw is None:
        return None
    try:
        size = int(raw)
    except (TypeError, ValueError):
        return None
    return size if size >= 0 else None


def _raise_if_page_too_large(size: int) -> None:
    if size > _MAX_PAGE_BYTES:
        raise ValueError(
            f"Response exceeds maximum page size of {_MAX_PAGE_BYTES} bytes"
        )


async def _await_with_page_limit[T](
    awaitable: Awaitable[T], oversized: asyncio.Event
) -> T:
    """Abort a CDP operation as soon as streamed response bytes exceed the cap."""
    operation = asyncio.ensure_future(awaitable)
    limit = asyncio.create_task(oversized.wait())
    try:
        done, _ = await asyncio.wait(
            {operation, limit}, return_when=asyncio.FIRST_COMPLETED
        )
        if limit in done and oversized.is_set():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
            _raise_if_page_too_large(_MAX_PAGE_BYTES + 1)
        return await operation
    except BaseException:
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        raise
    finally:
        limit.cancel()
        await asyncio.gather(limit, return_exceptions=True)


def _fetch(
    params: dict[str, str], *, cancel_event: threading.Event | None = None
) -> tuple[int, str]:
    """POST one query page to the DDG HTML endpoint; return (status, body).

    Non-200 statuses pass through untouched: classification is the caller's
    job (see ``search``), not the transport's.
    """
    status, body = _http_request(
        "post",
        "https://html.duckduckgo.com/html/",
        data=params,
        headers={"User-Agent": "Mozilla/5.0"},
        cancel_event=cancel_event,
    )
    return status, body.decode()


def _html_to_markdown(html_text: str) -> str:
    # Lazy import: defers loading markdownify + deps (beautifulsoup4, soupsieve, six)
    from markdownify import MarkdownConverter

    class _Converter(MarkdownConverter):
        # strip=... only drops the wrapper tag, not its children, so raw
        # JS/CSS/SVG source still leaks. Override to discard the body.
        def convert_script(self, el, text, parent_tags):
            return ""

        def convert_style(self, el, text, parent_tags):
            return ""

        def convert_svg(self, el, text, parent_tags):
            return ""

    return _Converter(
        strip=[
            "head",
            "nav",
            "footer",
            "header",
            "aside",
            "form",
            "button",
            "iframe",
            "noscript",
        ],
        heading_style="ATX",
    ).convert(html_text)


_HTML_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _extract_html_title(html_text: str) -> str | None:
    """Return the first <title> element's inner text, or None.

    Runs on the raw HTML *before* markdownify's strip=["head", ...] removes it
    in `_html_to_markdown`. HTML entities (``&amp;``, ``&#x27;``, ...) are
    decoded here — they are part of extracting the title text, not fetchurl
    policy. Whitespace-normalization and length-capping happen downstream in
    fetchurl-specific code.
    """
    m = _HTML_TITLE_RE.search(html_text)
    return html.unescape(m.group(1)) if m else None


def _normalize_ct(raw: str | None) -> str:
    """Parse the bare MIME type out of a Content-Type header.

    Returns ``"text/html"`` when the header is missing. ``urllib``'s
    ``get_content_type()`` synthesizes ``"text/plain"`` for header-less
    responses, which would reject real HTML served by misconfigured
    servers; defaulting to ``text/html`` here matches the browser path,
    which has always rendered header-less responses as HTML.
    """
    if not raw:
        return "text/html"
    return raw.split(";", 1)[0].strip().lower()


def _decode_pdf_or_fallback_html(body: bytes, charset: str) -> tuple[str, str | bytes]:
    """Handle a body whose Content-Type claimed application/pdf.

    Some endpoints (paywalls, error pages, auth walls) return HTML under an
    application/pdf Content-Type. Trust the magic bytes, not the header.
    """
    if body.startswith(b"%PDF-"):
        return ".pdf", body
    return ".md", _html_to_markdown(body.decode(charset, errors="replace"))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Fail-loud redirect blocker for the cookie-bearing urllib refetch.

    Chrome already resolved redirects before we re-fetched. Any redirect
    here would cause urllib to forward our Cookie header to a domain
    other than the one we extracted cookies for — silently leaking
    credentials. Raise instead.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Redirect to {newurl} blocked on cookie-bearing fetch",
            headers,
            fp,
        )


class _RedirectTargetError(Exception):
    """Internal signal carrying a redirect destination (see ``_CaptureRedirect``)."""

    def __init__(self, url: str) -> None:
        super().__init__(url)
        self.url = url


class _CaptureRedirect(urllib.request.HTTPRedirectHandler):
    """Redirect handler that reports instead of following.

    Raising ``_RedirectTargetError`` lets ``_fetch_url`` validate each redirect
    destination before fetching it, instead of urllib silently following
    a public-to-private redirect.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        # Close the response before signalling: raising without closing
        # would leave the socket open until GC.
        try:
            fp.close()
        except Exception:
            pass
        raise _RedirectTargetError(newurl)


_MAX_FETCH_REDIRECTS = 10


# Validation is ``chunkhound.utils.ssrf.validate_url_sync`` /
# ``validate_url`` called directly (raising ``SsrfBlockedError``), and
# openers are ``urllib.request.build_opener`` called directly. The proxy
# caveat lives on ``_fetch_url`` below, where the opener is actually used.


def _open_and_read(
    opener: urllib.request.OpenerDirector, req: urllib.request.Request
) -> tuple[str, bytes, str]:
    """Open one request and return (content-type, body, charset)."""
    with opener.open(req, timeout=30) as resp:
        ct = _normalize_ct(resp.headers.get("Content-Type"))
        return ct, _read_bounded(resp), resp.headers.get_content_charset() or "utf-8"


def _origin(url: str) -> tuple[str, str, int | None]:
    """Origin triple used to drop Cookie headers on cross-origin hops."""
    parsed = urllib.parse.urlparse(url)
    try:
        port = parsed.port
    except ValueError:
        port = None
    return (
        parsed.scheme.lower(),
        (parsed.hostname or "").lower(),
        port,
    )


def _fetch_url(
    url: str,
    extra_headers: dict[str, str] | None = None,
    follow_redirects: bool = True,
    *,
    validate_ssrf: bool = True,
) -> tuple[str, bytes, str]:
    # Header values are passed verbatim. http.client blocks CRLF, but
    # nothing else is validated — never pass attacker-influenced values.
    headers = {"User-Agent": "Mozilla/5.0"}
    if extra_headers:
        headers.update(extra_headers)

    # Note on proxies: ``urllib.request.build_opener()`` includes a
    # ProxyHandler honouring the environment, so when HTTP(S)_PROXY is
    # set the proxy — not this process — resolves the target hostname.
    # The SSRF check below still blocks private hostnames before any
    # request is made, but for a DNS hostname it cannot guarantee what
    # the proxy resolves it to. No guard is added: rejecting every
    # proxied fetch would break legitimate corporate-proxy users, and
    # the check remains the correct fail-closed behaviour for direct
    # (unproxied) fetches.
    if not validate_ssrf:
        req = urllib.request.Request(url, headers=headers)
        opener = (
            urllib.request.build_opener()
            if follow_redirects
            else urllib.request.build_opener(_NoRedirect)
        )
        return _open_and_read(opener, req)

    # SSRF-validated path: validate the initial URL and every redirect
    # destination before fetching it. Redirects are followed manually
    # (one hop at a time) so no hop is fetched unvalidated.
    if not follow_redirects:
        validate_url_sync(url)
        req = urllib.request.Request(url, headers=headers)
        return _open_and_read(urllib.request.build_opener(_NoRedirect), req)

    current = url
    hop = 0
    while True:
        validate_url_sync(current)
        req = urllib.request.Request(current, headers=headers)
        try:
            return _open_and_read(urllib.request.build_opener(_CaptureRedirect), req)
        except _RedirectTargetError as redir:
            if hop >= _MAX_FETCH_REDIRECTS:
                raise ValueError(f"Too many redirects fetching {url!r}") from redir
            nxt = urllib.parse.urljoin(current, redir.url)
            # Never forward a Cookie header to a different origin — the
            # same credential-leak reason ``_NoRedirect`` exists for.
            if _origin(current) != _origin(nxt):
                headers.pop("Cookie", None)
            current = nxt
            hop += 1


async def _close_tab_quietly(tab: zd.Tab) -> None:
    """Close a tab with a bounded wait.

    tab.close() can hang on the PDF viewer's 10s ack timeout and has been
    observed to take >3s even on the HTML path. Cap at 5s and rely on
    ``browser.stop()`` to reap anything left behind.
    """
    try:
        await asyncio.wait_for(tab.close(), timeout=5)
    except TimeoutError:
        pass


@dataclass
class _RequestGuard:
    """Track Fetch initialization and refusals for active top-level frames."""

    frames: dict[cdp.page.FrameId, Exception | None] = field(default_factory=dict)
    enable_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    enabled: bool = False


_request_guards: WeakKeyDictionary[zd.Browser, _RequestGuard] = WeakKeyDictionary()


async def _block_private_requests(
    browser: zd.Browser,
) -> _RequestGuard:
    """Hold intercepted Chrome requests until the URL passes ``validate_url``.

    Returns the guard for the browser. Keeping the guard
    on the browser connection covers related targets and lets it stay in
    place for the browser's lifetime.
    """
    from zendriver import cdp

    connection = browser.connection
    if connection is None:
        raise RuntimeError("Browser has no connection to intercept requests on")

    guard = _request_guards.get(browser)
    if guard is None:
        # No await between finding the guard and registering its handler.
        guard = _RequestGuard()
        _request_guards[browser] = guard
        frames = guard.frames

        # ``async def`` for the reason given in ``_fetch_page``. An event that
        # zendriver drops leaves its request held, so it is never sent.
        async def on_request_paused(event: cdp.fetch.RequestPaused) -> None:
            try:
                await validate_url(event.request.url)
            except Exception as exc:
                if (
                    event.resource_type is cdp.network.ResourceType.DOCUMENT
                    and event.frame_id in frames
                ):
                    frames[event.frame_id] = exc
                answer = cdp.fetch.fail_request(
                    event.request_id, cdp.network.ErrorReason.BLOCKED_BY_CLIENT
                )
            else:
                answer = cdp.fetch.continue_request(event.request_id)
            try:
                await connection.send(answer)
            except Exception as exc:
                # Usually the tab closed first and the request is gone.
                logger.debug("Paused request not answered: {!r}", exc)

        connection.add_handler(cdp.fetch.RequestPaused, on_request_paused)

    async with guard.enable_lock:
        if not guard.enabled:
            # zendriver also enables the domain for the handler but hides failures.
            await asyncio.wait_for(connection.send(cdp.fetch.enable()), timeout=10)
            guard.enabled = True
    return guard


async def _fetch_page(
    browser: zd.Browser, url: str, *, validate_ssrf: bool = True
) -> tuple[str, bytes, str]:
    """Fetch a single URL via raw CDP.

    Replicates Playwright's ``wait_until="commit"`` semantics by subscribing
    to ``Network.responseReceived`` for the main frame and branching on the
    content-type before Chrome's PDF viewer engages or HTML rendering starts.
    PDFs are re-fetched via urllib because headless Chrome cannot reliably
    expose PDF bytes through the DOM.

    With ``validate_ssrf=True``, the initial URL is validated before
    navigation, and each request Chrome reports (navigation, redirect hop,
    subresource) is held until its URL is validated, so requests to
    private hosts are refused before they are sent. The final URL is still
    validated before any content is returned. Setting ``validate_ssrf=False``
    skips per-fetch validation but leaves a previously installed browser guard active.

    This check relies on Chrome's Fetch interception and does not replace
    a network egress policy or bind Chrome's connections to the validated
    DNS results.
    """
    from zendriver import cdp

    if validate_ssrf:
        guard = await _block_private_requests(browser)
    else:
        guard = _request_guards.get(browser)

    # ``new_tab=True`` is mandatory. Plain ``browser.get("about:blank")``
    # reuses the active tab, so concurrent fetches under the 5-way semaphore
    # would clobber each other's handlers and navigation state.
    tab = await browser.get("about:blank", new_tab=True)
    tab_closed = False
    guarded_frame = None
    frames = guard.frames if guard else {}
    try:
        # Buffer full ``ResponseReceived`` events (not ``event.response``):
        # ``loader_id`` lives on the event, not on ``Response``. We need it
        # to match buffered events against the navigation once its loader_id
        # is known.
        nav_loader_id: cdp.network.LoaderId | None = None
        candidates: list[cdp.network.ResponseReceived] = []
        main_response: asyncio.Future[cdp.network.ResponseReceived] = (
            asyncio.get_running_loop().create_future()
        )
        main_request_id: cdp.network.RequestId | None = None
        received_by_request: dict[cdp.network.RequestId, int] = {}
        oversized = asyncio.Event()

        # Handler MUST be ``async def``. zendriver 0.15.3's sync-dispatch
        # path reassigns ``event`` in the listener scope before the
        # thread-pool callback runs — sync handlers see stale events. The
        # idempotency guard is load-bearing: zendriver occasionally routes
        # async handlers through the sync branch and discards the returned
        # coroutine, so the body must tolerate dropped invocations.
        async def on_response(event: cdp.network.ResponseReceived) -> None:
            if main_response.done():
                return
            if nav_loader_id is None:
                candidates.append(event)
                return
            if event.loader_id == nav_loader_id:
                main_response.set_result(event)

        async def on_data(event: cdp.network.DataReceived) -> None:
            if main_request_id is not None and event.request_id != main_request_id:
                return
            received = received_by_request.get(event.request_id, 0) + max(
                event.data_length, event.encoded_data_length
            )
            received_by_request[event.request_id] = received
            if event.request_id == main_request_id and received > _MAX_PAGE_BYTES:
                oversized.set()

        # Register the handler BEFORE Network.enable. Events that fire
        # during the enable round-trip would otherwise land before the
        # handler exists and be silently dropped.
        tab.add_handler(cdp.network.ResponseReceived, on_response)
        tab.add_handler(cdp.network.DataReceived, on_data)
        await tab.send(cdp.network.enable())

        if validate_ssrf:
            # Reject direct private URLs before Chrome navigates anywhere.
            await validate_url(url)
        if guard is not None:
            frame_tree = await asyncio.wait_for(
                tab.send(cdp.page.get_frame_tree()), timeout=10
            )
            guarded_frame = frame_tree.frame.id_
            frames[guarded_frame] = None

        # Non-blocking navigate — does NOT wait for load. Bound the send
        # itself so a stalled websocket cannot hang here indefinitely.
        nav_result = await asyncio.wait_for(
            tab.send(cdp.page.navigate(url=url)), timeout=30
        )
        # cdp.page.navigate returns (frameId, loaderId, errorText). Chrome
        # populates errorText for network-stack failures it can classify
        # synchronously (e.g. net::ERR_CONNECTION_CLOSED, ERR_NAME_NOT_RESOLVED
        # on some platforms); other failure modes leave it None and fall
        # through to the response-wait timeout below. This branch is the
        # only failure surface for the former class — do not remove.
        frame_id = nav_result[0]
        if nav_result[2]:
            if blocked := frames.get(frame_id):
                raise blocked
            raise ValueError(f"Navigation failed: {nav_result[2]}")
        nav_loader_id = nav_result[1]
        # Drain anything that arrived before nav_loader_id was set. Match
        # on the buffered event's loader_id (Response does not carry
        # loader_id; the ResponseReceived event does).
        for ev in candidates:
            if ev.loader_id == nav_loader_id and not main_response.done():
                main_response.set_result(ev)
                break

        response_event = await asyncio.wait_for(main_response, timeout=30)
        response = response_event.response
        main_request_id = response_event.request_id
        main_received = received_by_request.get(main_request_id, 0)
        received_by_request.clear()
        received_by_request[main_request_id] = main_received
        if main_received > _MAX_PAGE_BYTES:
            oversized.set()
            _raise_if_page_too_large(main_received)
        declared_size = _declared_page_size(response.headers)
        if declared_size is not None:
            _raise_if_page_too_large(declared_size)
        if validate_ssrf:
            # Every hop was validated before it was sent; this also keeps
            # out content whose host resolves to a private address by now.
            await validate_url(response.url or url)
        ct = _normalize_ct(
            response.headers.get("content-type") or response.headers.get("Content-Type")
        )

        if ct == "application/pdf":
            # Forward Chrome's cookies to the urllib refetch so cookie-
            # gated PDFs (signed-URL CDNs, session-token-protected docs)
            # still resolve. Two defenses keep urllib's static Cookie
            # header from leaking credentials to a different origin:
            #   1. Scope to response.url (Chrome's final URL after
            #      redirects), so get_cookies returns only cookies
            #      applicable to that domain.
            #   2. Block redirects in the refetch (follow_redirects=False)
            #      — Chrome already resolved them, and any redirect now
            #      would re-send our Cookie header to a new origin.
            pdf_url = response.url or url
            # 10s cap matches the other bounded CDP sends in this function.
            # On timeout, fall back to a no-cookie refetch (still
            # redirect-blocked) rather than failing the whole fetch — the
            # request may still succeed for non-cookie-gated PDFs.
            try:
                cookies = await asyncio.wait_for(
                    tab.send(cdp.network.get_cookies(urls=[pdf_url])),
                    timeout=10,
                )
                cookie_header = "; ".join(f"{c.name}={c.value}" for c in cookies)
            except TimeoutError:
                cookie_header = ""
            # Close the tab *before* urllib so Chrome stops holding the
            # in-flight PDF download. _close_tab_quietly only swallows
            # TimeoutError; any other failure (e.g. dead-connection error
            # mid-close) still propagates, so set tab_closed in a finally
            # to keep the outer finally from double-closing.
            try:
                await _close_tab_quietly(tab)
            finally:
                tab_closed = True
            # Force "application/pdf" so downstream routes via the PDF
            # branch even if urllib's Content-Type differs (redirect / CDN
            # strips the header). Hard-code "utf-8" to match the original's
            # behavior: the charset is only consulted by
            # _decode_pdf_or_fallback_html when the body is NOT a real PDF
            # (e.g. paywall HTML served under application/pdf); preserving
            # the literal avoids a silent decode-behavior change there.
            extra = {"Cookie": cookie_header} if cookie_header else None
            _, body, _ = await asyncio.to_thread(
                _fetch_url,
                pdf_url,
                extra,
                False,  # follow_redirects=False
                validate_ssrf=validate_ssrf,
            )
            return "application/pdf", body, "utf-8"

        if ct in {"text/plain", "text/markdown"}:
            await asyncio.wait_for(
                _await_with_page_limit(tab.wait(), oversized), timeout=30
            )
            body_text, base64_encoded = await asyncio.wait_for(
                _await_with_page_limit(
                    tab.send(
                        cdp.network.get_response_body(
                            request_id=response_event.request_id
                        )
                    ),
                    oversized,
                ),
                timeout=30,
            )
            body_bytes = (
                base64.b64decode(body_text)
                if base64_encoded
                else body_text.encode("utf-8")
            )
            return ct, _check_page_size(body_bytes), "utf-8"

        if ct != "text/html":
            raise ValueError(f"Unsupported content-type: {ct!r}")

        # Bound both network transfer and DOM growth before get_content copies
        # the rendered HTML into Python. Content-Length catches declared large
        # bodies; DataReceived catches chunked/lying servers; the UTF-8 length
        # check catches JavaScript-expanded DOMs.
        await asyncio.wait_for(
            _await_with_page_limit(tab.wait(), oversized), timeout=30
        )
        # Bounded because a synchronous XHR that is held blocks the page's
        # scripts until it is answered.
        try:
            snapshot = await asyncio.wait_for(
                tab.evaluate(
                    f"""(() => {{
                const html = document.documentElement.outerHTML;
                const size = new TextEncoder().encode(html).length;
                return size > {_MAX_PAGE_BYTES} ? {{oversized: true}} : {{html}};
            }})()"""
                ),
                timeout=30,
            )
        except Exception as exc:
            if blocked := frames.get(frame_id):
                raise blocked from exc
            raise
        if blocked := frames.get(frame_id):
            # The page navigated itself to a private host; its document is
            # gone or replaced by Chrome's error page.
            raise blocked
        if not isinstance(snapshot, dict):
            raise ValueError("Unable to snapshot rendered page")
        if snapshot.get("oversized") is True:
            _raise_if_page_too_large(_MAX_PAGE_BYTES + 1)
        html_str = snapshot.get("html")
        if not isinstance(html_str, str):
            raise ValueError("Unable to snapshot rendered page")
        return ct, _check_page_size(html_str.encode("utf-8")), "utf-8"
    finally:
        if guarded_frame is not None:
            frames.pop(guarded_frame, None)
        if not tab_closed:
            await _close_tab_quietly(tab)


async def fetch_url_to_content(
    url: str, browser: zd.Browser | None, *, validate_ssrf: bool = True
) -> tuple[str, str | bytes, dict[str, str | None]]:
    """Fetch one URL and return (kind, payload, source_metadata).

    kind ∈ {".pdf", ".md"}. source_metadata carries out-of-band signals
    lifted from the raw response before content-type normalization —
    currently just the HTML <title> element, which markdownify's
    strip=["head", ...] in `_html_to_markdown` would otherwise discard.
    PDF and non-HTML paths return {"title": None}.

    Shared between fetch_pages (websearch, which discards
    source_metadata) and `_fetch_with_retry` in `chunkhound.utils.fetchurl`
    (which threads it into `_derive_page_title`, §4.1a).

    With ``validate_ssrf=False``, this call skips its own URL validation.
    A guard already installed on the supplied Chrome instance remains active.

    Raises ValueError on unsupported Content-Type or empty rendered body.
    """
    if browser is not None:
        ct, body, charset = await _fetch_page(browser, url, validate_ssrf=validate_ssrf)
    else:
        ct, body, charset = await asyncio.to_thread(
            _fetch_url, url, None, True, validate_ssrf=validate_ssrf
        )
    source_metadata: dict[str, str | None] = {"title": None}
    if ct == "application/pdf":
        kind, content = _decode_pdf_or_fallback_html(body, charset)
        # On the HTML fallback path (paywall/auth wall served with an
        # application/pdf Content-Type but no %PDF- magic), capture <title>
        # from the same bytes the fallback markdown was derived from.
        #
        # Known limitation: on the Chrome branch, `_fetch_page` hardcodes
        # charset="utf-8" regardless of the actual response encoding — see the
        # inline comment there explaining why the literal is preserved. Any
        # non-UTF-8 paywall HTML served under application/pdf via Chrome will
        # therefore be decoded as UTF-8 here, potentially mojibaking the
        # <title>. `errors="replace"` prevents a crash. This is accepted for v1;
        # a v2 refinement could plumb Chrome's Response.charset through
        # _fetch_page instead of hardcoding utf-8.
        if kind == ".md":
            source_metadata["title"] = _extract_html_title(
                body.decode(charset, errors="replace")
            )
    elif ct in {"text/html", "text/plain", "text/markdown"}:
        html_text = body.decode(charset, errors="replace")
        if ct == "text/html":
            source_metadata["title"] = _extract_html_title(html_text)
            content = _html_to_markdown(html_text)
        else:
            content = html_text
        kind = ".md"
    else:
        raise ValueError(f"Unsupported content-type: {ct!r}")
    # Auth walls and error pages often render to whitespace-only markdown —
    # surface as a fetch failure rather than passing empty content downstream.
    # bytes.strip() and str.strip() are both valid; the unconditional .strip()
    # covers PDFs and HTML alike (an all-whitespace-bytes PDF payload still
    # raises).
    if not content.strip():
        raise ValueError(f"{ct!r} body rendered empty ({len(body)} bytes)")
    return kind, content, source_metadata


async def _fetch_content(
    url: str,
    browser: zd.Browser | None,
    progress_callback: Callable[[str], None] | None,
    warning_callback: Callable[[str], None] | None,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, str | bytes] | None:
    async with semaphore:
        if progress_callback:
            progress_callback(f"Fetching {url}...")
        try:
            ext, content, _source_metadata = await fetch_url_to_content(url, browser)
            return url, ext, content
        except Exception as e:
            if warning_callback:
                warning_callback(f"Failed to fetch {url}: {type(e).__name__}: {e}")
            return None


async def fetch_pages(
    urls: list[str],
    progress_callback: Callable[[str], None] | None = None,
    warning_callback: Callable[[str], None] | None = None,
) -> AsyncGenerator[tuple[str, str, str | bytes]]:
    """Yield completed bodies with a bounded, downstream-driven task window.

    At most _MAX_FETCH_CONCURRENCY requests/results exist ahead of the
    consumer. A replacement starts only when the consumer asks for another
    page, and delivered tasks are discarded instead of retaining their bodies.
    """
    semaphore = asyncio.Semaphore(_MAX_FETCH_CONCURRENCY)
    remaining = iter(urls)
    async with _managed_browser(warning_callback) as browser:
        tasks: set[asyncio.Task[tuple[str, str, str | bytes] | None]] = set()

        def schedule_one() -> None:
            url = next(remaining, None)
            if url is not None:
                tasks.add(
                    asyncio.create_task(
                        _fetch_content(
                            url, browser, progress_callback, warning_callback, semaphore
                        )
                    )
                )

        for _ in range(_MAX_FETCH_CONCURRENCY):
            schedule_one()
        try:
            while tasks:
                done, _pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                completed = done.pop()
                tasks.remove(completed)
                fetched = completed.result()
                # No secondary task containers may retain delivered payloads.
                del completed, done, _pending
                if fetched is not None:
                    yield fetched
                del fetched
                schedule_one()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            tasks.clear()


# DDG's HTML endpoint emits a no-results sentinel on an empty SERP; its
# presence on a 0-row page 1 distinguishes a genuine empty result page from
# a layout drift.
_DDG_EMPTY_SENTINEL = 'class="no-results'


def search(
    query: str,
    limit: int = 30,
    progress_callback: Callable[[str], None] | None = None,
    *,
    cancel_event: threading.Event | None = None,
) -> EngineResponse:
    """Run one query against DDG HTML and classify the response.

    Verdict rules: parsed rows -> SERVED; non-200 -> ``verdict_from_status``;
    page 1 with 0 rows and the no-results sentinel -> EMPTY; page 1 with 0
    rows and no sentinel -> DRIFT. An empty page after page 1 is the normal
    end of pagination, not a signal.
    """
    results: list[tuple[str, str, str]] = []
    params: dict[str, str] = {"q": query, "b": ""}  # b = submit button name
    page_num = 0
    status = 200
    cancelled = False
    while cancel_event is None or not cancel_event.is_set():
        page_num += 1
        if progress_callback:
            progress_callback(f"Fetching page {page_num}...")
        try:
            status, page = _fetch(params, cancel_event=cancel_event)
            rp = _ResultParser()
            rp.feed(page)
        except Exception:
            # A later-page fetch/parse failure must not discard rows already
            # collected from earlier pages. With no rows yet, re-raise so the
            # orchestrator's generic handler classifies the failure.
            if results:
                return EngineResponse(
                    tuple(results[:limit]),
                    Verdict.TRANSIENT,
                    status,
                    "fetch/parse error mid-scan",
                )
            raise
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if not rp.results:
            if status != 200:
                return _status_response(results, status)
            if page_num > 1:
                break  # empty later page = end of pagination
            if _DDG_EMPTY_SENTINEL in page:
                return EngineResponse(
                    (),
                    Verdict.EMPTY,
                    status,
                    "no-results sentinel present, 0 rows",
                )
            return EngineResponse(
                (), Verdict.DRIFT, status, "missing no-results sentinel; layout drift"
            )
        results.extend(rp.results)
        if len(results) >= limit:
            break
        nfp = _NextFormParser()
        nfp.feed(page)
        next_params = nfp.next_params()
        if not next_params:
            break
        params = next_params
    if cancelled or (cancel_event is not None and cancel_event.is_set()):
        return EngineResponse(
            tuple(results[:limit]),
            Verdict.TRANSIENT,
            status,
            "cancelled",
        )
    return EngineResponse(tuple(results[:limit]), Verdict.SERVED, status)


def _status_response(rows: list[tuple[str, str, str]], status: int) -> EngineResponse:
    """Build a non-200 EngineResponse for the rows collected so far."""
    return EngineResponse(
        tuple(rows), verdict_from_status(status), status, status_evidence(status)
    )


def _normalize_url(raw: str) -> str:
    """Dedupe key: lowercase netloc, strip trailing '/' from path, drop fragment.

    Used only as a `dict` key inside `search_multi` — original URLs remain
    unchanged in the returned tuples.
    """
    p = urllib.parse.urlparse(raw)
    path = p.path.rstrip("/") or "/"
    return p._replace(netloc=p.netloc.lower(), path=path, fragment="").geturl()


async def search_multi(
    queries: list[str],
    limit: int,
    progress_callback: Callable[[str], None] | None = None,
    failure_callback: Callable[[str, urllib.error.URLError], None] | None = None,
    *,
    websearch_config: Any = None,
    timeout_s: float | None = None,
) -> list[tuple[str, str, str]]:
    """Run expanded queries across the configured search engines.

    Sequential per engine (not parallel) because engine HTML endpoints
    rate-limit aggressively. Each variant is capped at the full ``limit``
    (not ``limit / n``) so that heavy cross-variant overlap — common when
    the LLM produces near-synonym expansions — cannot leave the caller
    with fewer than ``limit`` distinct URLs. Every query runs unless the
    engine refuses twice (early break: a third attempt is wasted budget) or
    its time budget expires, so diversity from later variants is not lost
    when an earlier variant alone could saturate ``limit``.

    Ordering is rank-major: every variant's rank-1 hit comes before any
    variant's rank-2 hit, etc. — so no single query dominates the head of
    the list, and when the same URL appears in multiple batches its
    stored ``(title, snippet)`` comes from the query where it ranked
    highest. Dedupe (first-occurrence-wins by ``_normalize_url``) and
    truncation to ``limit`` happen once, after every query has run.

    This is the stable facade over the multi-engine orchestrator in
    ``websearch_backends`` (engine order, cooldown, failover). When
    ``websearch_config`` is None the default engine list is used.

    On per-query URLError, invoke ``failure_callback`` when provided (or
    ``logger.warning`` otherwise) and continue with the remaining queries.
    Terminal outcomes: rows when an engine served; ``AllEnginesBlockedError``
    when an engine refused; ``AllEnginesUnavailableError`` when an engine was
    unavailable (transient/drift); ``[]`` only when every engine reported a
    genuine empty.
    """
    if not queries:
        return []
    from chunkhound.utils.websearch_backends import run_engine_search

    if websearch_config is None:
        from chunkhound.core.config.websearch_config import WebSearchConfig

        websearch_config = WebSearchConfig()
    return await run_engine_search(
        queries,
        limit,
        progress_callback=progress_callback,
        failure_callback=failure_callback,
        websearch_config=websearch_config,
        timeout_s=timeout_s,
    )
