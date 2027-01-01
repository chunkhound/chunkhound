"""Turn a config section's auth settings into a concrete :class:`AuthProvider`.

One helper, :func:`validate_auth_settings`, decides whether a section's
``auth_method`` / ``api_key`` / ``oauth_options`` / ``provider`` agree,
and one helper, :func:`resolve_auth`, builds the provider a consumer should use.
Both run the same validation, so a config assembled outside the normal loader
(where the pydantic ``model_validator`` never fired) still cannot bypass it.
The identity provider is never configured: :func:`oauth_provider_for_gateway`
derives it from the section's ``provider``.

The provider contract is uniform and small: a provider class is constructed as
``provider_cls(store, **oauth_options)``, where ``store`` is a
:class:`~chunkhound.auth.token_store.TokenStore` for that provider's credential
file. A provider that needs a different constructor shape is free to accept and
interpret its own options, but it must accept the store positionally.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import SecretStr

from chunkhound.auth.base import AuthProvider
from chunkhound.auth.registry import (
    discover_entry_point_providers,
    get_auth_provider,
    registered_auth_providers,
)
from chunkhound.auth.static import ApiKeyAuth
from chunkhound.auth.token_store import TokenStore

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from chunkhound.core.config.llm_config import LLMConfig

__all__ = [
    "API_KEY_METHOD",
    "AUTH_METHODS",
    "OAUTH_METHOD",
    "AuthConfigurationError",
    "api_key_env_var",
    "build_oauth_provider",
    "oauth_provider_for_gateway",
    "resolve_auth",
    "token_store_path",
    "validate_auth_settings",
]

logger = logging.getLogger(__name__)

API_KEY_METHOD = "api_key"
OAUTH_METHOD = "oauth"
AUTH_METHODS = (API_KEY_METHOD, OAUTH_METHOD)

#: A registry provider name must be a conservative identifier: it becomes a
#: file name under ``~/.chunkhound/auth``.
_PROVIDER_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")

#: Entry-point discovery runs once per process, lazily, the first time a
#: provider name is looked up. Re-running it on every lookup would re-import
#: every installed plugin for no benefit.
_entry_points_loaded = False


class AuthConfigurationError(ValueError):
    """Contradictory or incomplete authentication settings in a config section."""


def api_key_env_var(section: str) -> str:
    """Environment variable that would carry the section's ``api_key``."""
    return f"CHUNKHOUND_{section.upper()}_API_KEY"


def token_store_path(provider: str) -> Path:
    """Default on-disk credential file for ``provider``.

    The name comes from the registry (and therefore from a plugin), so it is
    restricted to a conservative character set: a name like ``../x`` must never
    escape the auth directory.
    """
    if not _PROVIDER_NAME_RE.fullmatch(provider):
        raise ValueError(
            f"Invalid OAuth provider name {provider!r}: expected a short "
            "lower-case identifier (letters, digits, '.', '_', '-')."
        )
    return Path.home() / ".chunkhound" / "auth" / f"{provider}.json"


def _secret_value(api_key: Any) -> str | None:
    """Return the plaintext of a ``SecretStr``/``str`` api_key, else ``None``."""
    if api_key is None:
        return None
    if isinstance(api_key, SecretStr):
        return api_key.get_secret_value() or None
    text = str(api_key)
    return text or None


def _ensure_providers_discovered() -> None:
    """Register entry-point providers once, so a plugin name resolves.

    A broken third-party package must never break the built-in path, so a
    discovery failure is logged and swallowed. The explicit
    :func:`chunkhound.auth.registry.discover_entry_point_providers` stays
    fail-fast for callers that want the error.
    """
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    try:
        discover_entry_point_providers()
    except Exception as exc:  # noqa: BLE001 - a bad plugin must not break built-ins
        logger.warning("Auth provider entry-point discovery failed: %s", exc)


def _accepts_keyword(provider_cls: Any, name: str) -> bool:
    """Whether ``provider_cls`` accepts a ``name`` keyword argument."""
    try:
        parameters = inspect.signature(provider_cls).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return False
    if name in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _oauth_bindings() -> dict[str, list[str]]:
    """Map each OAuth-capable gateway to the identity providers that serve it.

    A gateway is bound either by its own :class:`OpenAICompatibleSpec` or by a
    registered provider class that declares it as ``gateway``. The spec wins, so
    an installed plugin cannot take over a built-in binding. Only
    OpenAI-compatible gateways count: no other client can carry a per-request
    bearer token.
    """
    from chunkhound.core.config.llm_config import OPENAI_COMPATIBLE_LLM_PROVIDERS
    from chunkhound.core.config.provider_registry import OPENAI_COMPATIBLE_PROVIDERS

    _ensure_providers_discovered()
    bindings: dict[str, list[str]] = {}
    for name in registered_auth_providers():
        gateway = get_auth_provider(name).gateway
        if gateway in OPENAI_COMPATIBLE_LLM_PROVIDERS:
            bindings.setdefault(gateway, []).append(name)
    for gateway, spec in OPENAI_COMPATIBLE_PROVIDERS.items():
        if spec.oauth_provider is not None:
            bindings[gateway] = [spec.oauth_provider]
    return bindings


def oauth_provider_for_gateway(gateway: str | None) -> str:
    """Return the identity provider whose OAuth tokens ``gateway`` accepts.

    Raises :class:`AuthConfigurationError` when the gateway has no binding,
    naming the gateways that do, or when several registered providers claim it.
    """
    bindings = _oauth_bindings()
    names = bindings.get(gateway, []) if gateway is not None else []
    if not names:
        raise AuthConfigurationError(
            f"auth_method 'oauth' is not supported for provider {gateway!r}. "
            f"Providers that support it: {', '.join(sorted(bindings))}. Use one "
            "of them, or set auth_method to 'api_key'."
        )
    if len(names) > 1:
        raise AuthConfigurationError(
            f"More than one registered OAuth provider serves provider "
            f"{gateway!r}: {', '.join(names)}. ChunkHound cannot choose between "
            "them, so keep only one of them installed in this environment."
        )
    return names[0]


def validate_auth_settings(
    *,
    section: str,
    auth_method: str | None,
    api_key: Any = None,
    oauth_options: Any = None,
    api_key_source: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
) -> None:
    """Raise :class:`AuthConfigurationError` on contradictory auth settings.

    The message names the fields, the source when known, and the fix; it never
    prints a key value. In OAuth mode ``provider`` must be a gateway bound to an
    identity provider: an OAuth token is only ever sent to a gateway that
    accepts it.
    """
    method = (auth_method or API_KEY_METHOD).strip().lower()
    if method not in AUTH_METHODS:
        allowed = ", ".join(AUTH_METHODS)
        raise AuthConfigurationError(
            f'Invalid authentication settings for {section}: auth_method is '
            f"{method!r}; use one of {allowed}."
        )

    if method == OAUTH_METHOD:
        if _secret_value(api_key) is not None:
            source = f" (from {api_key_source})" if api_key_source else ""
            raise AuthConfigurationError(
                f'Conflicting authentication settings for {section}: auth_method '
                f'is "oauth" but an api_key is also set{source}. Use one: remove '
                f'the api_key, or set auth_method to "api_key".'
            )
        _validate_oauth_endpoint(
            section=section,
            provider=provider,
            oauth_provider=oauth_provider_for_gateway(provider),
            base_url=base_url,
        )
        return

    # api_key mode (the default): OAuth settings here are contradictory.
    if oauth_options:
        raise AuthConfigurationError(
            f'Conflicting authentication settings for {section}: auth_method is '
            f'"api_key" but oauth_options is set. Use one: set auth_method to '
            f'"oauth", or remove the OAuth settings.'
        )


def _validate_oauth_endpoint(
    *,
    section: str,
    provider: str | None,
    oauth_provider: str,
    base_url: str | None,
) -> None:
    """Refuse to send a custom provider's token to a vendor's default endpoint.

    A custom provider issues tokens for a private gateway that is reached
    through a public ``provider`` value such as ``"openai"``. Without an explicit
    ``base_url`` the token would go to that vendor instead, whichever it is.
    Naming the vendor's own URL is the same mistake, so it is refused too.
    """
    from chunkhound.core.config.provider_registry import OPENAI_COMPATIBLE_PROVIDERS
    from chunkhound.core.utils.openai_utils import is_official_openai_endpoint

    spec = OPENAI_COMPATIBLE_PROVIDERS.get(provider or "")
    if spec is not None and spec.oauth_provider is not None:
        return
    vendor_url = spec.default_base_url.rstrip("/") if spec is not None else ""
    if (
        is_official_openai_endpoint(base_url)
        or (base_url or "").rstrip("/") == vendor_url
    ):
        raise AuthConfigurationError(
            f"Missing authentication settings for {section}: OAuth provider "
            f"{oauth_provider!r} needs base_url set to the gateway that accepts "
            f"its tokens; without it they would be sent to {provider!r}'s own "
            "endpoint."
        )


def resolve_auth(config: "LLMConfig", *, section: str = "llm") -> AuthProvider:
    """Return the :class:`AuthProvider` the config selects.

    Reads ``auth_method``, ``api_key``, ``oauth_options``, ``provider`` and
    ``base_url`` off ``config`` (duck-typed, so no import cycle) and repeats the
    mutual-exclusion check before building anything.
    """
    auth_method = getattr(config, "auth_method", API_KEY_METHOD) or API_KEY_METHOD
    api_key = getattr(config, "api_key", None)
    oauth_options = getattr(config, "oauth_options", None) or {}
    provider = getattr(config, "provider", None)

    validate_auth_settings(
        section=section,
        auth_method=auth_method,
        api_key=api_key,
        oauth_options=oauth_options,
        api_key_source=(
            api_key_env_var(section) if os.getenv(api_key_env_var(section)) else None
        ),
        provider=provider,
        base_url=getattr(config, "base_url", None),
    )

    if (auth_method or API_KEY_METHOD).strip().lower() != OAUTH_METHOD:
        key = _secret_value(api_key)
        if key is None:
            raise AuthConfigurationError(
                f"Missing authentication settings for {section}: auth_method is "
                f'"api_key" but no api_key is set.'
            )
        return ApiKeyAuth(key)

    return build_oauth_provider(
        oauth_provider_for_gateway(provider),
        oauth_options,
        section=section,
        ssl_verify=getattr(config, "ssl_verify", None),
    )


def build_oauth_provider(
    name: str,
    options: Mapping[str, Any] | None = None,
    *,
    section: str = "llm",
    ssl_verify: bool | None = None,
) -> AuthProvider:
    """Construct the registered OAuth provider ``name`` from ``options``.

    The single construction path shared by :func:`resolve_auth` and the
    ``chunkhound auth`` CLI, so both resolve the credential file, thread the
    section's TLS setting and map constructor failures to the same error the
    same way. Entry-point providers are discovered first so a plugin name
    resolves.

    Raises :class:`~chunkhound.auth.registry.UnknownAuthProviderError` when the
    name is not registered, and :class:`AuthConfigurationError` when the
    provider rejects the options or does not build an :class:`AuthProvider`.
    """
    # Idempotent: the first call (validate_auth_settings or the CLI's own
    # build path) sets a module flag, so a later call is a no-op.
    _ensure_providers_discovered()
    provider_cls: Any = get_auth_provider(str(name))
    store = TokenStore(token_store_path(str(name)))
    merged = dict(options or {})
    # Thread the section's TLS setting into the provider's HTTP client when the
    # provider accepts it, so a self-signed or corporate-CA control plane can be
    # reached with the same llm.ssl_verify the rest of the config uses.
    if (
        ssl_verify is not None
        and "ssl_verify" not in merged
        and _accepts_keyword(provider_cls, "ssl_verify")
    ):
        merged["ssl_verify"] = ssl_verify
    try:
        provider_obj = provider_cls(store, **merged)
    except (TypeError, ValueError) as exc:
        raise AuthConfigurationError(
            f"Could not configure OAuth provider {name!r} for {section} from "
            f"oauth_options {sorted(merged)!r}: {exc}"
        ) from exc
    if not isinstance(provider_obj, AuthProvider):
        raise AuthConfigurationError(
            f"OAuth provider {name!r} did not build an AuthProvider instance."
        )
    return provider_obj
