"""The ``chunkhound auth`` command group: OAuth login management for the CLI.

``login`` drives a provider's device-authorization flow, ``status`` reports the
stored credential without any network call, and ``logout`` removes it. This is
the interactive surface the runtime deliberately lacks: ``index`` and ``mcp``
refresh silently or fail with a login hint, and never prompt.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

from loguru import logger

from chunkhound.auth import (
    AuthConfigurationError,
    AuthProvider,
    AuthRequiredError,
    DeviceFlowProvider,
    TokenStore,
    UnknownAuthProviderError,
    build_oauth_provider,
    oauth_provider_for_gateway,
    token_store_path,
)
from chunkhound.auth.truefoundry import (
    ControlPlaneUnreachableError,
    UnsafeVerificationUrlError,
)
from chunkhound.core.config.config import Config
from chunkhound.core.config.llm_config import parse_oauth_option_args

__all__ = ["auth_command"]


def _fail(message: str) -> NoReturn:
    """Report ``message`` on stderr and exit non-zero."""
    print(message, file=sys.stderr)
    sys.exit(1)


@contextmanager
def _fail_on(*exceptions: type[BaseException]) -> Iterator[None]:
    """Map any of ``exceptions`` raised inside the block to a clean CLI exit.

    Every command turns a caught error into ``_fail(str(exc))``: a message on
    stderr and exit 1, never a traceback. Centralising it keeps the identical
    ``except ...: _fail(str(exc))`` pairs (in ``_login`` and ``_build_provider``)
    from drifting apart.
    """
    try:
        yield
    except exceptions as exc:
        _fail(str(exc))


def _open_store(provider: str) -> TokenStore:
    """Return a :class:`TokenStore` for ``provider``'s credential file.

    ``token_store_path`` rejects a name that would escape the auth directory, so
    a bad positional is mapped to the same clean CLI error as an unknown
    provider rather than a traceback.
    """
    with _fail_on(ValueError):
        path = token_store_path(provider)
    return TokenStore(path)


async def auth_command(args: argparse.Namespace, config: Config) -> None:
    """Dispatch ``chunkhound auth login|status|logout``.

    Args:
        args: Parsed command-line arguments.
        config: Pre-validated configuration instance (``config.llm`` may be
            ``None`` when the project has no llm section).
    """
    action = getattr(args, "auth_action", None)
    if action == "login":
        await _login(args, config)
    elif action == "status":
        _status(args, config)
    elif action == "logout":
        _logout(args, config)
    else:
        # No subcommand: argparse cannot print help from inside the dispatch, so
        # point the user at it and fail.
        print(
            "Specify a command: `chunkhound auth login|status|logout`.",
            file=sys.stderr,
        )
        print("Run `chunkhound auth --help` for details.", file=sys.stderr)
        sys.exit(1)


# --- login ------------------------------------------------------------------


async def _login(args: argparse.Namespace, config: Config) -> None:
    name = _provider_name(args, config)
    provider = _build_provider(args, config, name)

    if not isinstance(provider, DeviceFlowProvider):
        _fail(
            f"Provider {name!r} does not support interactive login; it has no "
            "device-authorization flow."
        )

    with _fail_on(
        ControlPlaneUnreachableError, UnsafeVerificationUrlError, AuthRequiredError
    ):
        device = await provider.request_device_code()
        _announce(provider, device)
        payload = await provider.complete_device_login(device)

    provider.save_login(payload)
    record: dict[str, Any] = provider.store.load() or {}
    expiry = _format_expiry(record.get("expires_at"))
    suffix = f" Token expires at {expiry}." if expiry else ""
    print(f"Signed in to {name}.{suffix}")


def _announce(provider: DeviceFlowProvider, device: Any) -> None:
    """Print the verification URL and user code, then open the browser.

    ``provider`` is a :class:`DeviceFlowProvider`, so ``open_verification_url`` is
    guaranteed present -- no capability probe is needed. The URL itself still
    comes from the network, so the method validates it (https only, allow-listed
    host) before opening. Opening a browser is best-effort and never fatal.
    """
    url = ""
    if isinstance(device, Mapping):
        url = str(
            device.get("verification_uri_complete")
            or device.get("verification_uri")
            or ""
        )
    code = device.get("user_code") if isinstance(device, Mapping) else None

    if code:
        print(f"To sign in, enter the code {code} at {url}")
    elif url:
        print(f"To sign in, open {url}")

    if url:
        # Validates first; raises UnsafeVerificationUrlError if the URL is bad.
        provider.open_verification_url(url)


# --- status -----------------------------------------------------------------


def _status(args: argparse.Namespace, config: Config) -> None:
    name = _provider_name(args, config)
    store = _open_store(name)

    record = store.load()
    access = record.get("access_token") if record else None
    if not record or not access:
        print(
            f"Not signed in to {name}. Run `chunkhound auth login {name}` to sign in."
        )
        sys.exit(1)

    print(f"Provider:        {name}")
    print(f"Credential file: {store.path}")
    print(f"Signed in as:    {_identity(access) or '(unknown)'}")
    print(_expiry_line(record.get("expires_at")))

    # Exit contract: 0 only for a credential that is signed in *and* known to be
    # unexpired. An unreadable or missing expiry cannot be shown to be valid, so
    # it is not a success either -- a script must not read "signed in" from a
    # credential whose lifetime is unknown.
    if not _is_unexpired(record.get("expires_at")):
        sys.exit(1)


# --- logout -----------------------------------------------------------------


def _logout(args: argparse.Namespace, config: Config) -> None:
    name = _provider_name(args, config)
    store = _open_store(name)
    with store.lock():
        removed = _unlink(store.path)
    # Best-effort: drop the now-idle lock file. Done after releasing the lock so
    # a concurrent logout cannot remove the file out from under the holder.
    _unlink(Path(f"{store.path}.lock"))
    if removed:
        print(f"Signed out of {name}. Removed {store.path}.")
    else:
        print(f"Not signed in to {name}. Nothing to remove.")


# --- helpers ----------------------------------------------------------------


def _provider_name(args: argparse.Namespace, config: Config) -> str:
    """The provider named on the command line, else the configured gateway's."""
    name: str | None = getattr(args, "auth_provider", None)
    if name:
        return name
    usage = f"`chunkhound auth {args.auth_action} <provider>`"
    try:
        name = _configured_provider(config)
    except AuthConfigurationError as exc:
        _fail(f"{exc} To name a provider directly, run {usage}.")
    if name is None:
        _fail(f"No llm section configured. Pass a provider name: {usage}.")
    return name


def _configured_provider(config: Config) -> str | None:
    """The provider the ``llm`` gateway takes tokens from; ``None`` without one.

    Raises :class:`AuthConfigurationError` when the gateway has no provider or
    more than one.
    """
    llm = getattr(config, "llm", None)
    return None if llm is None else oauth_provider_for_gateway(llm.provider)


def _build_provider(
    args: argparse.Namespace, config: Config, name: str
) -> AuthProvider:
    """Construct the provider ``name`` from config and CLI options.

    Provider options come from the ``llm`` section's ``oauth_options`` when its
    gateway takes tokens from the same provider; otherwise from repeated
    ``--llm-oauth-option KEY=VALUE`` flags. Flags always win, so a one-off value
    can override the file. Returns the base :class:`AuthProvider`; the caller
    narrows it to a device-flow provider when it needs the interactive surface.
    """
    options: dict[str, Any] = {}
    llm = getattr(config, "llm", None)
    ssl_verify = getattr(llm, "ssl_verify", None) if llm is not None else None
    with suppress(AuthConfigurationError):
        if _configured_provider(config) == name:
            options.update(getattr(llm, "oauth_options", None) or {})

    raw = getattr(args, "auth_oauth_option", None)
    if raw:
        with _fail_on(ValueError):
            options.update(parse_oauth_option_args(raw))

    with _fail_on(UnknownAuthProviderError, AuthConfigurationError):
        return build_oauth_provider(name, options, section="llm", ssl_verify=ssl_verify)


def _identity(access_token: Any) -> str | None:
    """Read ``sub``/``email`` from an access-token JWT, unverified, or ``None``.

    Display-only: the token's signature belongs to the identity provider and is
    never checked here. A malformed token simply yields ``None``.
    """
    parts = str(access_token).split(".")
    if len(parts) != 3:
        return None
    payload = parts[1]
    padding = "=" * (-len(payload) % 4)
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload + padding))
    except (ValueError, TypeError):
        return None
    if not isinstance(claims, Mapping):
        return None
    for key in ("email", "preferred_username", "sub"):
        value = claims.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _as_timestamp(value: Any) -> float | None:
    """Return ``value`` as a float epoch second, or ``None`` when it is not one.

    A bool is rejected even though it is an ``int`` subclass: ``True`` in a
    token record is a corrupt expiry, not the epoch second 1.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return float(value)


def _is_unexpired(expires_at: Any) -> bool:
    """Whether ``expires_at`` is a real timestamp still in the future.

    A missing or malformed value is *not* unexpired: the credential's lifetime
    is unknown, and ``status`` only exits 0 for a credential it can show is
    still valid.
    """
    timestamp = _as_timestamp(expires_at)
    if timestamp is None:
        return False
    return datetime.now().timestamp() < timestamp


def _format_expiry(expires_at: Any) -> str | None:
    """ISO local time for ``expires_at``, or ``None`` when it is not a number."""
    timestamp = _as_timestamp(expires_at)
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")


def _expiry_line(expires_at: Any) -> str:
    """Human expiry summary: absolute time plus minutes remaining/elapsed."""
    timestamp = _as_timestamp(expires_at)
    if timestamp is None:
        return "Expiry:           unknown (no expiry recorded)"
    minutes = (timestamp - datetime.now().timestamp()) / 60.0
    when = _format_expiry(timestamp)
    if minutes >= 0:
        return f"Expiry:           {when} (valid for {int(minutes)}m)"
    return f"Expiry:           {when} (expired {abs(int(minutes))}m ago)"


def _unlink(path: Path) -> bool:
    """Remove ``path``; return whether a file was removed. Missing is not an error."""
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.debug("Could not remove {}: {}", path, exc)
        return False
    return True
