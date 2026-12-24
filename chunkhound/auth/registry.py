"""Auth provider registry.

Maps a configuration name (for example ``"truefoundry"`` or a test double's
name) to the :class:`~chunkhound.auth.base.AuthProvider` subclass that implements
it. Third-party packages can advertise their provider through the
``chunkhound.auth_providers`` entry-point group and have it discovered at
runtime.
"""

from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import Any

from chunkhound.auth.base import AuthProvider

__all__ = [
    "ENTRY_POINT_GROUP",
    "UnknownAuthProviderError",
    "discover_entry_point_providers",
    "get_auth_provider",
    "register_auth_provider",
    "registered_auth_providers",
]

#: Entry-point group third-party packages declare to ship a provider.
ENTRY_POINT_GROUP = "chunkhound.auth_providers"

_REGISTRY: dict[str, type[AuthProvider]] = {}


class UnknownAuthProviderError(LookupError):
    """Raised when a name has no registered provider; lists the known names."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.registered = registered_auth_providers()
        known = ", ".join(self.registered) if self.registered else "(none)"
        super().__init__(
            f"Unknown auth provider {name!r}. Registered providers: {known}."
        )


def register_auth_provider(name: str, provider_cls: type[AuthProvider]) -> None:
    """Register ``provider_cls`` under ``name``.

    Re-registering a name replaces the previous class, which lets tests install
    a double and third-party discovery fill in a provider after import.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Auth provider name must be a non-empty string.")
    if not isinstance(provider_cls, type) or not issubclass(provider_cls, AuthProvider):
        raise TypeError(
            f"Auth provider {name!r} must be an AuthProvider subclass, "
            f"got {provider_cls!r}."
        )
    _REGISTRY[name] = provider_cls


def get_auth_provider(name: str) -> type[AuthProvider]:
    """Return the provider class registered under ``name``.

    Raises :class:`UnknownAuthProviderError`, whose message lists every
    registered name, when there is no match.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownAuthProviderError(name) from None


def registered_auth_providers() -> tuple[str, ...]:
    """Names currently registered, sorted for stable error messages."""
    return tuple(sorted(_REGISTRY))


def discover_entry_point_providers() -> tuple[str, ...]:
    """Register providers advertised through installed entry points.

    Each entry point in the :data:`ENTRY_POINT_GROUP` group must load an
    :class:`AuthProvider` subclass; it is registered under the entry point's
    name. Returns the names that were discovered, so a caller can log them.

    Failure is fail-fast: a broken entry point (one that cannot be loaded, or
    that loads something other than an ``AuthProvider`` subclass) propagates its
    error and stops discovery. Entry points processed before it stay
    registered, so a recovery attempt after fixing the offending package simply
    re-registers them. Nothing else in ChunkHound ships a provider here; the
    group exists for third-party packages, which declare it in their own
    ``pyproject.toml``.
    """
    discovered: list[str] = []
    for point in _iter_entry_points():
        provider_cls: Any = point.load()
        register_auth_provider(point.name, provider_cls)
        discovered.append(point.name)
    return tuple(discovered)


def _iter_entry_points() -> tuple[EntryPoint, ...]:
    """Entry points in the auth group, isolated for easy testing."""
    return tuple(entry_points(group=ENTRY_POINT_GROUP))
