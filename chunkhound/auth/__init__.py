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

from chunkhound.auth.base import AuthProvider, AuthRequiredError
from chunkhound.auth.oauth import DeviceFlowOAuthProvider, RefreshTokenRejectedError
from chunkhound.auth.registry import (
    UnknownAuthProviderError,
    discover_entry_point_providers,
    get_auth_provider,
    register_auth_provider,
    registered_auth_providers,
)
from chunkhound.auth.static import ApiKeyAuth
from chunkhound.auth.token_store import TokenRecord, TokenStore, TokenStoreTimeoutError

__all__ = [
    "ApiKeyAuth",
    "AuthProvider",
    "AuthRequiredError",
    "DeviceFlowOAuthProvider",
    "RefreshTokenRejectedError",
    "TokenRecord",
    "TokenStore",
    "TokenStoreTimeoutError",
    "UnknownAuthProviderError",
    "discover_entry_point_providers",
    "get_auth_provider",
    "register_auth_provider",
    "registered_auth_providers",
]
