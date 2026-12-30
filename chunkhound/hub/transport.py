"""HTTP transport for the hub: fetching the manifest and downloading an archive.

Destination policy (decision D1 of the hub client epic):

- The manifest and the archive are fetched over https. Plain http is allowed
  only to a loopback host (127.0.0.1, ::1, localhost), for local tests.
- Every URL, and every redirect hop, must resolve only to globally routable
  addresses, checked with ``chunkhound.utils.ssrf``. A loopback host skips that
  check. So does the configured hub origin when ``hub.allow_insecure_http`` is
  set; the opt-in covers that one origin only, and is logged once per run.
- A redirect never goes from https to http. Manifest redirects stay on the
  manifest's origin; archive redirects may go to any https origin that passes
  the check. A chain of more than ``MAX_REDIRECTS`` redirects is refused.

Like ``ssrf.py``, this does not defend against DNS rebinding: a name is
resolved when it is checked and again when it is connected to. The manifest's
sha256 still protects the archive's contents.

Failures raise ``HubUnavailable``. Messages name at most a URL's origin, never
its credentials, path or query string.
"""

import asyncio
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import SplitResult, urljoin, urlsplit

import httpx
from loguru import logger

from chunkhound.core.config.hub_config import HubConfig
from chunkhound.hub.errors import HubUnavailable, hub_origin
from chunkhound.utils.ssrf import SsrfBlockedError, validate_url

MANIFEST_LIMIT = 4 * 1024 * 1024
CHUNK = 1024 * 1024
RESERVE = 16 * 1024 * 1024
MAX_REDIRECTS = 5

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
# Origins the opt-in has already let through in this process.
_insecure_origins_logged: set[tuple[str, str, int]] = set()


def _parse(url: str) -> SplitResult:
    """Split an absolute http(s) URL, refusing credentials and bad ports."""
    try:
        parts = urlsplit(url)
        valid = (
            parts.scheme in _DEFAULT_PORTS
            and bool(parts.hostname)
            and parts.username is None
            and parts.password is None
        )
        _ = parts.port  # raises ValueError for a port that is not a number
    except ValueError:
        valid = False
    if not valid:
        raise HubUnavailable(
            "Hub URL must be an absolute http(s) URL without credentials"
        )
    return parts


def _label(url: str) -> str:
    """The URL's origin for messages, or "hub" when it cannot be parsed."""
    try:
        return hub_origin(url)
    except ValueError:
        return "hub"


def _origin(parts: SplitResult) -> tuple[str, str, int]:
    port = parts.port if parts.port is not None else _DEFAULT_PORTS[parts.scheme]
    return parts.scheme, (parts.hostname or "").lower(), port


async def check_destination(
    url: str,
    *,
    config: HubConfig,
    previous: str | None = None,
    manifest_origin: str | None = None,
) -> None:
    """Refuse a hub URL that the destination policy does not allow.

    ``previous`` is the URL that redirected here, if any. ``manifest_origin``
    is the URL of the manifest being fetched: the destination must share its
    origin. Raises ``HubUnavailable`` when the URL is refused.
    """
    parts = _parse(url)
    label = hub_origin(url)
    if previous is not None and urlsplit(previous).scheme == "https":
        if parts.scheme == "http":
            raise HubUnavailable(f"Hub redirect from https to http refused ({label})")
    if manifest_origin is not None:
        if _origin(parts) != _origin(_parse(manifest_origin)):
            raise HubUnavailable(
                f"Hub manifest redirect to another origin refused ({label})"
            )
    if (parts.hostname or "").lower() in _LOOPBACK_HOSTS:
        return
    if config.allow_insecure_http and config.url:
        if _origin(parts) == _origin(_parse(config.url)):
            if _origin(parts) not in _insecure_origins_logged:
                _insecure_origins_logged.add(_origin(parts))
                logger.warning(
                    "hub.allow_insecure_http is set: {} is used without the https "
                    "and public-address checks",
                    label,
                )
            return
    if parts.scheme != "https":
        raise HubUnavailable(f"Hub URL must use https ({label})")
    try:
        await validate_url(url)
    except SsrfBlockedError:
        raise HubUnavailable(
            f"Hub URL does not resolve only to public addresses ({label})"
        ) from None


@asynccontextmanager
async def _response(
    client: httpx.AsyncClient, url: str, *, config: HubConfig, manifest: bool
) -> AsyncIterator[httpx.Response]:
    """Open a streamed GET, following only redirects the policy allows."""
    manifest_origin = url if manifest else None
    await check_destination(url, config=config, manifest_origin=manifest_origin)
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        request = client.build_request(
            "GET", current, headers={"Accept-Encoding": "identity"}
        )
        response = await client.send(request, stream=True)
        if response.status_code not in _REDIRECT_STATUSES:
            try:
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise HubUnavailable(
                        "Hub response uses an unsupported content encoding "
                        f"({hub_origin(current)})"
                    )
                yield response
            finally:
                await response.aclose()
            return
        location = response.headers.get("location")
        await response.aclose()
        if not location:
            raise HubUnavailable(
                f"Hub redirect has no location ({hub_origin(current)})"
            )
        target = urljoin(current, location)
        await check_destination(
            target, config=config, previous=current, manifest_origin=manifest_origin
        )
        current = target
    raise HubUnavailable(f"Hub redirect chain is longer than {MAX_REDIRECTS} hops")


def require_space(directory: Path, needed: int) -> None:
    """Refuse unless ``directory`` has room for ``needed`` bytes plus a reserve."""
    if shutil.disk_usage(directory).free < needed + RESERVE:
        raise HubUnavailable("Not enough free disk space for the hub archive")


async def fetch_manifest(
    url: str, *, config: HubConfig, timeout: float = 30.0
) -> bytes:
    """Return the manifest's bytes, refusing a body over ``MANIFEST_LIMIT``."""
    label = _label(url)

    async def fetch() -> bytes:
        async with httpx.AsyncClient(
            timeout=timeout, follow_redirects=False, trust_env=False
        ) as client:
            async with _response(client, url, config=config, manifest=True) as response:
                if response.status_code != 200:
                    raise HubUnavailable(
                        f"Hub manifest request failed with HTTP "
                        f"{response.status_code} ({label})"
                    )
                body = bytearray()
                async for block in response.aiter_raw(CHUNK):
                    body.extend(block)
                    if len(body) > MANIFEST_LIMIT:
                        raise HubUnavailable(
                            f"Hub manifest is larger than {MANIFEST_LIMIT} bytes "
                            f"({label})"
                        )
                return bytes(body)

    try:
        return await asyncio.wait_for(fetch(), timeout=timeout)
    except HubUnavailable:
        raise
    except (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError):
        raise HubUnavailable(f"Hub manifest request failed ({label})") from None


async def download(
    url: str,
    dest: Path,
    *,
    expected_size: int,
    deadline: float,
    config: HubConfig,
) -> None:
    """Stream the archive at ``url`` into ``dest``.

    ``expected_size`` comes from the manifest; a body of any other size is
    refused. ``deadline`` is the seconds the whole download may take
    (``hub.download_timeout_seconds``). Free space for the archive plus
    ``RESERVE`` is checked before and during the transfer. On failure,
    ``dest`` may hold a partial file; the caller owns its cleanup.
    """
    label = _label(url)
    require_space(dest.parent, expected_size)

    async def transfer() -> None:
        async with httpx.AsyncClient(
            timeout=60, follow_redirects=False, trust_env=False
        ) as client:
            async with _response(
                client, url, config=config, manifest=False
            ) as response:
                if response.status_code != 200:
                    raise HubUnavailable(
                        f"Hub archive request failed with HTTP "
                        f"{response.status_code} ({label})"
                    )
                written = 0
                with dest.open("wb") as output:
                    async for block in response.aiter_raw(CHUNK):
                        written += len(block)
                        if written > expected_size:
                            raise HubUnavailable(
                                "Hub archive is larger than the manifest says "
                                f"({label})"
                            )
                        require_space(dest.parent, len(block))
                        output.write(block)
                if written != expected_size:
                    raise HubUnavailable(
                        f"Hub archive is smaller than the manifest says ({label})"
                    )

    try:
        await asyncio.wait_for(transfer(), timeout=deadline)
    except HubUnavailable:
        raise
    except TimeoutError:
        raise HubUnavailable(
            f"Hub archive download exceeded {deadline:g} seconds; increase "
            "hub.download_timeout_seconds or CHUNKHOUND_HUB__DOWNLOAD_TIMEOUT_SECONDS"
        ) from None
    except (httpx.HTTPError, httpx.InvalidURL, OSError):
        raise HubUnavailable(f"Hub archive download failed ({label})") from None
