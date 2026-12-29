"""Provider-agnostic authentication foundation for ChunkHound.

Public surface:

- ``AuthProvider`` / ``AuthRequiredError`` (:mod:`chunkhound.auth.base`)
- ``ApiKeyAuth`` (:mod:`chunkhound.auth.static`)
- ``TokenStore`` (:mod:`chunkhound.auth.token_store`)
- ``DeviceFlowOAuthProvider`` / ``RefreshTokenRejectedError``
  (:mod:`chunkhound.auth.oauth`)
- ``register_auth_provider`` / ``get_auth_provider``
  (:mod:`chunkhound.auth.registry`)
"""

from chunkhound.auth.base import AuthProvider, AuthRequiredError, DeviceFlowProvider
from chunkhound.auth.oauth import DeviceFlowOAuthProvider, RefreshTokenRejectedError
from chunkhound.auth.registry import (
    UnknownAuthProviderError,
    discover_entry_point_providers,
    get_auth_provider,
    register_auth_provider,
    registered_auth_providers,
)
from chunkhound.auth.resolve import (
    API_KEY_METHOD,
    AUTH_METHODS,
    OAUTH_METHOD,
    AuthConfigurationError,
    build_oauth_provider,
    oauth_provider_for_gateway,
    resolve_auth,
    token_store_path,
    validate_auth_settings,
)
from chunkhound.auth.static import ApiKeyAuth
from chunkhound.auth.token_store import TokenRecord, TokenStore, TokenStoreTimeoutError
from chunkhound.auth.truefoundry import (
    ControlPlaneUnreachableError,
    DeviceAuthorizationPendingError,
    TrueFoundryAuth,
    UnsafeVerificationUrlError,
)

# The built-in TrueFoundry provider is registered in code, so it resolves from
# config without any entry point being installed. Third-party providers still
# register themselves through the ``chunkhound.auth_providers`` entry-point group.
register_auth_provider(TrueFoundryAuth.name, TrueFoundryAuth)

__all__ = [
    "API_KEY_METHOD",
    "AUTH_METHODS",
    "OAUTH_METHOD",
    "ApiKeyAuth",
    "AuthConfigurationError",
    "AuthProvider",
    "AuthRequiredError",
    "ControlPlaneUnreachableError",
    "DeviceAuthorizationPendingError",
    "DeviceFlowOAuthProvider",
    "DeviceFlowProvider",
    "RefreshTokenRejectedError",
    "TokenRecord",
    "TokenStore",
    "TokenStoreTimeoutError",
    "TrueFoundryAuth",
    "UnknownAuthProviderError",
    "UnsafeVerificationUrlError",
    "build_oauth_provider",
    "discover_entry_point_providers",
    "get_auth_provider",
    "oauth_provider_for_gateway",
    "register_auth_provider",
    "registered_auth_providers",
    "resolve_auth",
    "token_store_path",
    "validate_auth_settings",
]
