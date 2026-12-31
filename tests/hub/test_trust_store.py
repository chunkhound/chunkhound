"""Contract: the per-user hub trust store (#765)."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from chunkhound.hub.trust import (
    HubTrustError,
    forget_checkout_trust,
    grant_trust,
    is_trusted,
    trust_store_path,
)

URL = "https://hub.example.com/manifest.json"
POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows relies on the user profile's ACL"
)


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Path.home() reads HOME on POSIX and USERPROFILE on Windows; subprocesses
    # inherit both.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    path = tmp_path / "secret-project-checkout"
    path.mkdir()
    return path


def test_trust_is_scoped_to_the_checkout_and_the_exact_manifest_url(
    tmp_path: Path, checkout: Path
) -> None:
    other = tmp_path / "other-checkout"
    other.mkdir()

    assert not is_trusted(checkout, URL)
    assert not trust_store_path().exists()  # asking never writes

    grant_trust(checkout, URL)

    assert is_trusted(checkout, URL)
    assert is_trusted(checkout / ".", URL)  # the same checkout, resolved
    assert not is_trusted(other, URL)
    assert not is_trusted(checkout, URL.replace("hub.example", "Hub.example"))
    assert not is_trusted(checkout, URL + "?v=2")


def test_forget_removes_all_grants_for_the_checkout_and_reports_whether_any_existed(
    tmp_path: Path, checkout: Path
) -> None:
    other = tmp_path / "other-checkout"
    other.mkdir()
    grant_trust(checkout, URL)
    grant_trust(checkout, "https://mirror.example.com/manifest.json")
    grant_trust(other, URL)

    assert forget_checkout_trust(checkout) is True

    assert not is_trusted(checkout, URL)
    assert not is_trusted(checkout, "https://mirror.example.com/manifest.json")
    assert is_trusted(other, URL)
    assert forget_checkout_trust(checkout) is False


def test_store_contains_no_paths_or_urls(checkout: Path) -> None:
    grant_trust(checkout, "https://hub.example.com/manifest.json?token=s3cr3t-token")

    text = trust_store_path().read_text(encoding="utf-8")
    for leaked in ("s3cr3t", "hub.example.com", "secret-project-checkout", "https"):
        assert leaked not in text
    assert set(json.loads(text)) == {"version", "grants"}


@pytest.mark.parametrize(
    "content",
    [
        b"{ not json",
        b'{"version": 2, "grants": {}}',
        b'{"version": 1, "grants": {"not-a-digest": []}}',
        b'{"version": 1, "grants": []}',
    ],
    ids=["corrupt", "unknown-version", "bad-key", "bad-grants"],
)
def test_corrupt_or_unknown_version_store_raises_and_is_left_untouched(
    checkout: Path, content: bytes
) -> None:
    store = trust_store_path()
    store.parent.mkdir(parents=True)
    store.write_bytes(content)
    if sys.platform != "win32":
        store.chmod(0o600)

    with pytest.raises(HubTrustError):
        is_trusted(checkout, URL)
    with pytest.raises(HubTrustError):
        grant_trust(checkout, URL)
    with pytest.raises(HubTrustError):
        forget_checkout_trust(checkout)
    assert store.read_bytes() == content


@POSIX_ONLY
def test_store_writable_by_others_is_refused(checkout: Path) -> None:
    grant_trust(checkout, URL)
    store = trust_store_path()
    store.chmod(0o666)
    before = store.read_bytes()

    with pytest.raises(HubTrustError):
        is_trusted(checkout, URL)
    with pytest.raises(HubTrustError):
        grant_trust(checkout, "https://mirror.example.com/manifest.json")
    assert store.read_bytes() == before


@POSIX_ONLY
def test_store_files_are_private_and_an_existing_folder_keeps_its_mode(
    home: Path, checkout: Path
) -> None:
    grant_trust(checkout, URL)
    store = trust_store_path()
    assert stat.S_IMODE(store.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.with_name("hub-trust.lock").stat().st_mode) == 0o600
    assert stat.S_IMODE(store.parent.stat().st_mode) == 0o700 & ~_umask()

    store.parent.chmod(0o755)  # the user's own choice for their config folder
    grant_trust(checkout, "https://mirror.example.com/manifest.json")
    assert stat.S_IMODE(store.parent.stat().st_mode) == 0o755


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


_GRANT_MANY = """
import sys
from pathlib import Path
from chunkhound.hub.trust import grant_trust
for i in range(int(sys.argv[3])):
    grant_trust(Path(sys.argv[1]), f"https://{sys.argv[2]}.example.com/{i}.json")
"""


def test_concurrent_grants_from_two_processes_are_both_kept(checkout: Path) -> None:
    grants = 25
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _GRANT_MANY, str(checkout), name, str(grants)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        for name in ("first", "second")
    ]
    for process in processes:
        assert process.wait(timeout=120) == 0

    for name in ("first", "second"):
        for i in range(grants):
            assert is_trusted(checkout, f"https://{name}.example.com/{i}.json")
