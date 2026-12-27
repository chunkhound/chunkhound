"""Provider-agnostic authentication interface for ChunkHound.

Consumers depend on :class:`AuthProvider` rather than any concrete class, and
call :meth:`AuthProvider.get_token` per request to obtain the current bearer
token. The static ``api_key`` mode is one implementation
(:class:`chunkhound.auth.static.ApiKeyAuth`); interactive OAuth 2.0 providers
subclass :class:`chunkhound.auth.oauth.DeviceFlowOAuthProvider`.
"""

from abc import ABC, abstractmethod

__all__ = ["AuthRequiredError", "AuthProvider", "login_hint"]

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

    @abstractmethod
    async def get_token(self) -> str:
        """Return the current bearer token as a string.

        May refresh silently; must not prompt. Raises
        :class:`AuthRequiredError` when only an interactive login can help.
        """
