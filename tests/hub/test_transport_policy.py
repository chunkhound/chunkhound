"""Contract: the hub transport's destination policy and transfer limits.

Policy cases call ``check_destination`` directly: a loopback server cannot serve
real https on several public origins, and IP-literal URLs are checked without
DNS. Transfer cases use a real loopback HTTP server (``hub_server``).
"""

import shutil
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import NamedTuple

import pytest

from chunkhound.core.config.hub_config import HubConfig
from chunkhound.hub import transport
from chunkhound.hub.errors import HubUnavailable
from chunkhound.hub.transport import check_destination, download, fetch_manifest

PUBLIC = "93.184.215.14"  # a globally routable address, checked without DNS


async def test_manifest_over_cleartext_http_to_a_non_loopback_host_is_refused() -> None:
    url = f"http://{PUBLIC}/manifest.json"

    with pytest.raises(HubUnavailable, match="must use https"):
        await check_destination(url, config=HubConfig(url=url), manifest_origin=url)


async def test_manifest_over_http_to_loopback_is_allowed(hub_server) -> None:
    hub_server.serve("/manifest.json", b'{"manifest_version": 2}')
    url = hub_server.url("/manifest.json")

    body = await fetch_manifest(url, config=HubConfig(url=url))

    assert body == b'{"manifest_version": 2}'


async def test_manifest_redirect_to_another_origin_is_refused(hub_server) -> None:
    # localhost and 127.0.0.1 are both loopback, but they are different origins
    hub_server.serve("/manifest.json", b"{}")
    hub_server.redirect("/moved", hub_server.url("/manifest.json", host="localhost"))
    url = hub_server.url("/moved")

    with pytest.raises(HubUnavailable, match="another origin"):
        await fetch_manifest(url, config=HubConfig(url=url))


async def test_https_to_http_redirect_is_refused() -> None:
    with pytest.raises(HubUnavailable, match="https to http"):
        await check_destination(
            "http://127.0.0.1/archive.tar.gz",
            config=HubConfig(),
            previous="https://127.0.0.1/archive.tar.gz",
        )


async def test_artifact_on_another_https_origin_is_allowed() -> None:
    await check_destination(
        f"https://{PUBLIC}/bases/archive.tar.gz",
        config=HubConfig(url="https://hub.example.com/manifest.json"),
    )


async def test_artifact_url_resolving_to_a_private_address_is_refused(
    hub_server, tmp_path: Path
) -> None:
    with pytest.raises(HubUnavailable, match="public addresses"):
        await check_destination("https://10.0.0.1/archive.tar.gz", config=HubConfig())

    hub_server.redirect("/archive.tar.gz", "https://10.0.0.1/archive.tar.gz")
    url = hub_server.url("/archive.tar.gz")
    with pytest.raises(HubUnavailable, match="public addresses"):
        await download(
            url,
            tmp_path / "archive.tar.gz",
            expected_size=1,
            deadline=10,
            config=HubConfig(),
        )


async def test_artifact_over_http_to_a_non_loopback_host_is_refused() -> None:
    with pytest.raises(HubUnavailable, match="must use https"):
        await check_destination(
            f"http://{PUBLIC}/archive.tar.gz",
            config=HubConfig(url="https://hub.example.com/manifest.json"),
        )


async def test_manifest_over_the_size_limit_is_refused(hub_server) -> None:
    hub_server.serve("/manifest.json", b" " * (transport.MANIFEST_LIMIT + 1))
    url = hub_server.url("/manifest.json")

    with pytest.raises(HubUnavailable, match="larger than"):
        await fetch_manifest(url, config=HubConfig(url=url))


async def test_download_writes_an_archive_of_the_expected_size(
    hub_server, tmp_path: Path
) -> None:
    hub_server.serve("/archive.tar.gz", b"archive bytes")
    dest = tmp_path / "archive.tar.gz"

    await download(
        hub_server.url("/archive.tar.gz"),
        dest,
        expected_size=13,
        deadline=10,
        config=HubConfig(),
    )

    assert dest.read_bytes() == b"archive bytes"


@pytest.mark.parametrize("expected_size", [12, 14])
async def test_archive_of_another_size_than_the_manifest_is_refused(
    hub_server, tmp_path: Path, expected_size: int
) -> None:
    hub_server.serve("/archive.tar.gz", b"archive bytes")

    with pytest.raises(HubUnavailable, match="than the manifest says"):
        await download(
            hub_server.url("/archive.tar.gz"),
            tmp_path / "archive.tar.gz",
            expected_size=expected_size,
            deadline=10,
            config=HubConfig(),
        )


async def test_download_stops_at_the_deadline(hub_server, tmp_path: Path) -> None:
    def stall(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        handler.wfile.write(b"x")
        handler.wfile.flush()
        time.sleep(3)

    hub_server.routes["/archive.tar.gz"] = stall
    started = time.monotonic()

    with pytest.raises(HubUnavailable, match="exceeded 0.5 seconds"):
        await download(
            hub_server.url("/archive.tar.gz"),
            tmp_path / "archive.tar.gz",
            expected_size=1000,
            deadline=0.5,
            config=HubConfig(),
        )
    assert time.monotonic() - started < 2.5


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


async def test_download_refuses_when_disk_space_is_insufficient(
    hub_server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub_server.serve("/archive.tar.gz", b"archive bytes")
    free = transport.RESERVE + 12  # one byte short of the archive plus the reserve
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(free, 0, free))
    dest = tmp_path / "archive.tar.gz"

    with pytest.raises(HubUnavailable, match="disk space"):
        await download(
            hub_server.url("/archive.tar.gz"),
            dest,
            expected_size=13,
            deadline=10,
            config=HubConfig(),
        )
    assert not dest.exists()


async def test_internal_http_hub_works_only_with_the_opt_in() -> None:
    url = "http://10.1.2.3:8080/manifest.json"

    with pytest.raises(HubUnavailable, match="must use https"):
        await check_destination(url, config=HubConfig(url=url), manifest_origin=url)

    opted_in = HubConfig(url=url, allow_insecure_http=True)
    await check_destination(url, config=opted_in, manifest_origin=url)
    await check_destination("http://10.1.2.3:8080/archive.tar.gz", config=opted_in)


@pytest.mark.parametrize(
    "other",
    [
        "http://10.1.2.4:8080/archive.tar.gz",  # another host
        "http://10.1.2.3:9090/archive.tar.gz",  # another port
        "https://10.1.2.3:8080/archive.tar.gz",  # another scheme
    ],
)
async def test_opt_in_does_not_extend_to_other_origins(other: str) -> None:
    config = HubConfig(
        url="http://10.1.2.3:8080/manifest.json", allow_insecure_http=True
    )

    with pytest.raises(HubUnavailable):
        await check_destination(other, config=config)


@pytest.mark.parametrize(("hops", "allowed"), [(5, True), (6, False)])
async def test_redirect_chain_longer_than_the_cap_is_refused(
    hub_server, hops: int, allowed: bool
) -> None:
    hub_server.serve("/hop/0", b"{}")
    for hop in range(1, hops + 1):
        hub_server.redirect(f"/hop/{hop}", f"/hop/{hop - 1}")
    url = hub_server.url(f"/hop/{hops}")

    if allowed:
        assert await fetch_manifest(url, config=HubConfig(url=url)) == b"{}"
    else:
        with pytest.raises(HubUnavailable, match="longer than 5 hops"):
            await fetch_manifest(url, config=HubConfig(url=url))
