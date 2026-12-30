"""Provider-agnostic authentication interface for ChunkHound.

Consumers depend on :class:`AuthProvider` rather than any concrete class, and
call :meth:`AuthProvider.get_token` per request to obtain the current bearer
token. The static ``api_key`` mode is one implementation
(:class:`chunkhound.auth.static.ApiKeyAuth`); interactive OAuth 2.0 providers
subclass :class:`chunkhound.auth.oauth.DeviceFlowOAuthProvider`.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Protocol, runtime_checkable

__all__ = [
    "AuthRequiredError",
    "AuthProvider",
    "DeviceFlowProvider",
    "login_hint",
]

#: Provider name used when a hint is rendered for an unknown provider.
_PLACEHOLDER_PROVIDER = "<provider>"


def login_hint(provider: str | None = None) -> str:
    """Return the canonical "how to authenticate" instruction.

    Every :class:`AuthRequiredError` message ends with this hint so the user is
    always told which command to run.
    """
    target = provider or _PLACEHOLDER_PROVIDER
    return f"Run `chunkhound auth login {target}` to sign in."


class AuthRequiredError(Exception):
    """A valid credential is needed, but only an interactive login can provide it.

    Raised instead of prompting whenever a token is missing, expired without a
    usable refresh token, or the refresh token has been rejected. The message
    always names the login command (``chunkhound auth login <provider>``) so the
    caller can surface actionable guidance.
    """

    def __init__(self, reason: str, *, provider: str | None = None) -> None:
        self.reason = reason
        self.provider = provider
        super().__init__(f"{reason} {login_hint(provider)}")


class AuthProvider(ABC):
    """Source of the current bearer token for an LLM/rerank consumer.

    Implementations may refresh silently when they hold a usable refresh token,
    but must never prompt: an interactive login is a separate, explicit step.
    """

    #: The ``llm.provider`` value whose gateway accepts this provider's tokens.
    #: A provider that is not built in declares it so that ``auth_method:
    #: "oauth"`` can find the provider from the configured gateway. A gateway
    #: with a built-in binding keeps that binding.
    gateway: ClassVar[str | None] = None

    @abstractmethod
    async def get_token(self) -> str:
        """Return the current bearer token as a string.

        May refresh silently; must not prompt. Raises
        :class:`AuthRequiredError` when only an interactive login can help.
        """


@runtime_checkable
class DeviceFlowProvider(Protocol):
    """The surface the ``chunkhound auth login`` command drives.

    A structural type rather than a base class: :func:`build_oauth_provider`
    is typed as returning :class:`AuthProvider`, and only a provider that
    actually implements a device flow can be logged in interactively. A
    ``runtime_checkable`` Protocol lets the CLI narrow the returned provider with
    ``isinstance`` and then call these members without a ``getattr`` probe that
    ``mypy`` cannot see through. Every :class:`AuthProvider` that supports
    interactive login already implements it.
    """

    store: Any

    async def request_device_code(self) -> Any:
        """Start the device flow and return the value passed to the poll step."""

    async def complete_device_login(self, device: Any) -> Any:
        """Poll until the user approves, then return the token payload."""

    def open_verification_url(self, url: str) -> bool:
        """Open an allow-listed verification URL in the default browser."""

    def save_login(self, payload: Any) -> None:
        """Persist the token payload the interactive login produced."""
