"""The user's grants for downloading from the hub a checkout declares.

A configured ``hub.url`` is a declaration, not permission: nothing is
downloaded automatically until the user trusts that manifest URL for that
checkout. The grants live in ``~/.config/chunkhound/hub-trust.json``, outside
every repository, so a cloned repository can never trust itself.

- A grant is keyed by the exact checkout and the exact manifest URL string.
  URLs are not normalized: ``https://Hub.example/m.json`` and
  ``https://hub.example/m.json`` are different grants, so a changed URL asks
  again instead of carrying trust over.
- The file stores only sha256 digests, never paths or URLs, so credentials
  in a URL never reach the disk.
- On POSIX, the store and its lock are ``0600``, and a store not owned by the
  user or open to group or others is refused. On Windows, the user profile's
  ACL protects the folder.
- A store that is corrupt, has an unknown version or fails the permission
  check raises ``HubTrustError`` and is never reset or overwritten.

``is_trusted`` never writes. ``grant_trust`` is meant for the end of a
successful pull, after the manifest is validated and a variant selected.
"""

import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from chunkhound.utils.atomic_write import write_json_atomically
from chunkhound.utils.file_lock import acquire_file_lock, release_file_lock

_STORE_VERSION = 1
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_READ_ERROR = "Hub trust store cannot be read safely"
_UPDATE_ERROR = "Hub trust store cannot be updated safely"

_Grants = dict[str, list[str]]


class HubTrustError(RuntimeError):
    """The user's hub trust store could not be used safely."""


def trust_store_path() -> Path:
    """The trust store file, in the user's ChunkHound config folder."""
    return Path.home() / ".config" / "chunkhound" / "hub-trust.json"


def checkout_digest(checkout: Path) -> str:
    """The sha256 of the checkout's resolved path, so the path is not stored."""
    resolved = os.path.normcase(str(checkout.expanduser().resolve()))
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()


def manifest_url_digest(manifest_url: str) -> str:
    """The sha256 of the exact URL, so credentials in it are not stored."""
    return hashlib.sha256(manifest_url.encode("utf-8")).hexdigest()


def _validated(value: object) -> _Grants:
    if not isinstance(value, dict) or set(value) != {"version", "grants"}:
        raise ValueError("trust store must be an object with version and grants")
    if type(value["version"]) is not int or value["version"] != _STORE_VERSION:
        raise ValueError("unsupported trust store version")
    grants = value["grants"]
    if not isinstance(grants, dict):
        raise ValueError("trust store grants must be an object")
    for checkout, digests in grants.items():
        if _DIGEST_PATTERN.fullmatch(checkout) is None or not isinstance(digests, list):
            raise ValueError("invalid trust store grant")
        for digest in digests:
            if not isinstance(digest, str) or _DIGEST_PATTERN.fullmatch(digest) is None:
                raise ValueError("invalid trust store digest")
    return cast(_Grants, grants)


def _read_grants() -> _Grants:
    """The stored grants; none if the store does not exist yet."""
    try:
        with trust_store_path().open(encoding="utf-8") as handle:
            if sys.platform != "win32":
                status = os.fstat(handle.fileno())
                if status.st_uid != os.getuid() or status.st_mode & 0o077:
                    raise HubTrustError(_READ_ERROR)
            return _validated(json.load(handle))
    except FileNotFoundError:
        return {}
    except HubTrustError:
        raise
    except Exception as exc:
        raise HubTrustError(_READ_ERROR) from exc


@contextmanager
def _locked_store() -> Iterator[None]:
    """Hold the inter-process lock that serializes updates to the store."""
    path = trust_store_path()
    try:
        # The user's shared config folder: created private if missing, but
        # the mode of an existing one is left alone.
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path.with_name("hub-trust.lock"), flags, 0o600)
        handle = os.fdopen(descriptor, "a+b")
    except OSError as exc:
        raise HubTrustError(_UPDATE_ERROR) from exc
    with handle:
        try:
            if sys.platform != "win32":
                os.fchmod(handle.fileno(), 0o600)
            acquire_file_lock(handle)
        except OSError as exc:
            raise HubTrustError(_UPDATE_ERROR) from exc
        try:
            yield
        finally:
            release_file_lock(handle)


def _write_grants(grants: _Grants) -> None:
    try:
        write_json_atomically(
            trust_store_path(),
            {"version": _STORE_VERSION, "grants": grants},
            private=True,
            indent=2,
            sort_keys=True,
            trailing_newline=True,
        )
    except OSError as exc:
        raise HubTrustError(_UPDATE_ERROR) from exc


def is_trusted(checkout: Path, manifest_url: str) -> bool:
    """Whether the user trusts this exact manifest URL for this checkout.

    Never writes. Raises ``HubTrustError`` if the store cannot be read safely.
    """
    digests = _read_grants().get(checkout_digest(checkout), [])
    return manifest_url_digest(manifest_url) in digests


def grant_trust(checkout: Path, manifest_url: str) -> None:
    """Record that the user trusts this exact manifest URL for this checkout."""
    with _locked_store():
        grants = _read_grants()
        key = checkout_digest(checkout)
        grants[key] = sorted({*grants.get(key, []), manifest_url_digest(manifest_url)})
        _write_grants(grants)


def forget_checkout_trust(checkout: Path) -> bool:
    """Forget every grant for this checkout; return whether there was one."""
    with _locked_store():
        grants = _read_grants()
        if grants.pop(checkout_digest(checkout), None) is None:
            return False
        _write_grants(grants)
        return True
