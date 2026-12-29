---
layout: ../../layouts/DocsLayout.astro
title: "Authentication"
---

# Authentication

Most LLM providers authenticate with a static API key that you paste into configuration. A gateway behind enterprise single sign-on is different: it issues short-lived access tokens and a refresh token that rotates on every use, so a pasted key cannot work. ChunkHound supports that with an OAuth 2.0 device flow.

Authentication currently covers the **`llm` section only**. Embedding and rerank providers keep using an API key; they can adopt OAuth later as a configuration change.

## Overview

- OAuth is turned on with `llm.auth_method: "oauth"`. The identity provider follows from `llm.provider`: each gateway that supports OAuth has exactly one.
- You sign in **once, explicitly**, with `chunkhound auth login`.
- After that, `index` and `mcp` refresh the token **silently** in the background. They never prompt: a non-interactive run either uses the token, refreshes it, or stops with a clear message telling you to run the login command.
- The default is unchanged. `auth_method` defaults to `"api_key"`, so existing configurations behave exactly as before.

This separation is deliberate: the MCP server speaks over stdio and must never block on a prompt, so an interactive login is always a separate, human-initiated step.

## Quick start

Set the `llm` section to OAuth. Everything an identity provider needs is deployment-specific, so it lives in `oauth_options`, never in code:

```json
{
  "llm": {
    "provider": "truefoundry",
    "base_url": "https://gateway.example.com/api/llm",
    "model": "<virtual-account>/<model>",
    "auth_method": "oauth",
    "oauth_options": {
      "control_plane_url": "https://sso.example.com",
      "tenant": "<tenant>"
    }
  }
}
```

Sign in:

```bash
chunkhound auth login
```

The command prints a verification URL and a short user code, opens your browser, and stores the tokens it receives under `~/.chunkhound/auth/truefoundry.json` (mode `0600`). Check the result with:

```bash
chunkhound auth status
```

From then on, `chunkhound index` and the MCP server use the stored credential. To sign out and remove it:

```bash
chunkhound auth logout
```

## How it works

Two kinds of token, one file:

- **Access token** — a bearer token carried on every LLM request. It is short-lived (a week, on the reference gateway).
- **Refresh token** — a long-lived token used to obtain a new access token. On a **rotating** provider the refresh token is single-use: each refresh returns a *new* access token and a *new* refresh token, and the old refresh token is immediately invalid.

ChunkHound refreshes **five minutes before** the access token expires. Because a rotating refresh token is single-use, two processes refreshing at once would race and one would spend a token the other still holds. Two locks prevent that:

- an in-process lock, so concurrent requests inside one process refresh once;
- a cross-process file lock (`<credential file>.lock`), re-read under the lock, so two ChunkHound processes never refresh the same stored token.

The token file is written atomically (temp file + rename + fsync) at mode `0600`, so a crash never truncates a still-valid credential and no other user can read it.

If the refresh token is expired or revoked, the runtime stops with a message ending in ``Run `chunkhound auth login <provider>` to sign in.`` — it never prompts.

## CLI

```bash
chunkhound auth login [provider]     # start the device flow, store tokens, open the browser
chunkhound auth status [provider]    # show the credential file, identity, and expiry (no network)
chunkhound auth logout [provider]    # delete the stored credential
```

The provider defaults to the one the configured `llm.provider` gateway uses, so a project with an OAuth `llm` section never needs to name it.

- `login` exits `0` on success and `1` on failure or when the device authorization times out (five minutes).
- `status` exits `0` when a signed-in, unexpired credential is present, and `1` when it is missing, expired, or carries no readable expiry — a credential whose lifetime is unknown is not reported as valid. It reads only the file, so it never triggers a refresh.
- `logout` exits `0` whether or not there was a credential to remove. Removal is **local only**: the tokens are not revoked at the provider.

`status` reports the signed-in identity by reading the unverified `sub`/`email` claim of the access token; it is display-only and shows `(unknown)` when the token carries neither.

Provider options come from the `llm` section's `oauth_options`. To sign in without a configured gateway, name the provider and pass its options on the command line:

```bash
chunkhound auth login truefoundry \
  --llm-oauth-option control_plane_url=https://sso.example.com \
  --llm-oauth-option tenant=<tenant>
```

## Reference

| Field | Meaning |
|---|---|
| `llm.auth_method` | `"api_key"` (default) or `"oauth"`. Applies to the whole `llm` section. `"oauth"` needs an `llm.provider` that supports it: `truefoundry`, or the gateway of a [custom provider](#writing-your-own-provider). |
| `llm.oauth_options` | Provider-specific mapping. `truefoundry` needs `control_plane_url` and `tenant`; `verification_hosts` (optional) allow-lists the hosts a login may open. |

Environment variables follow the same pattern: `CHUNKHOUND_LLM_AUTH_METHOD` and `CHUNKHOUND_LLM_OAUTH_OPTIONS__<KEY>`.

Contradictory settings are rejected before any network call, and the message names the field and the fix (never a key value):

- `auth_method: "oauth"` together with an `api_key` (from the file, `CHUNKHOUND_LLM_API_KEY`, or `--llm-api-key`) is an error.
- `auth_method: "api_key"` (the default) together with `oauth_options` is an error.
- `auth_method: "oauth"` on a gateway without an identity provider is an error that lists the gateways that support OAuth.
- A custom provider without an `llm.base_url` of its own is an error, because its token would go to the public vendor endpoint.

## Writing your own provider

A provider is a subclass of `DeviceFlowOAuthProvider`. The base class owns token storage, freshness, the five-minute buffer, the cross-process lock and rotation handling; a provider supplies three asynchronous hooks and the interactive surface `chunkhound auth login` calls.

The complete, runnable example lives at [`examples/auth/acme_provider.py`](https://github.com/chunkhound/chunkhound/blob/main/examples/auth/acme_provider.py). Its three hooks:

```python
class AcmeSSO(DeviceFlowOAuthProvider):
    name = "acme"
    gateway = "openai"

    async def request_device_code(self) -> dict[str, Any]:
        # start the flow; return whatever poll_token needs
        response = await self._post(DEVICE_AUTHORIZE_PATH, {"tenantName": self._tenant})
        response.raise_for_status()
        raw = response.json()
        return {
            "device_code": raw["deviceCode"],
            "user_code": raw["userCode"],
            "verification_uri_complete": raw["verificationURIComplete"],
            "interval": raw.get("interval", 5),
        }

    async def poll_token(self, device: Any) -> dict[str, Any]:
        # exchange the device code; raise DeviceAuthorizationPendingError while
        # the user has not approved yet
        response = await self._post(
            TOKEN_PATH,
            {"grantType": "device_code", "deviceCode": device["device_code"]},
        )
        if response.status_code == 202:
            raise DeviceAuthorizationPendingError()
        response.raise_for_status()
        return self._normalise(response.json())

    async def refresh(self, refresh_token: SecretStr) -> dict[str, Any]:
        # renew with a one-time-use refresh token; raise
        # RefreshTokenRejectedError if the server refuses it
        response = await self._post(
            TOKEN_PATH,
            {"grantType": "refresh_token", "refreshToken": refresh_token.get_secret_value()},
        )
        if response.status_code in (400, 401, 403):
            raise RefreshTokenRejectedError()
        response.raise_for_status()
        return self._normalise(response.json())
```

`gateway` is the `llm.provider` value whose gateway accepts the tokens. A private gateway that speaks the OpenAI protocol uses `"openai"`, with its address in `llm.base_url`. It must be an OpenAI-compatible provider, and a gateway with a built-in identity provider (`truefoundry`) keeps it.

Only one installed provider may claim a gateway. If two installed packages both declare `gateway = "openai"`, a configuration with `provider: "openai"` and `auth_method: "oauth"` is refused with an error that names both, because no setting chooses between them. Keep one per Python environment. Configurations that use an API key or another gateway are not affected.

Register the provider so configuration can select it — **Route A**, at import time:

```python
from chunkhound.auth import register_auth_provider

register_auth_provider(AcmeSSO.name, AcmeSSO)
```

Or **Route B**, as an installed package's entry point, discovered automatically:

```toml
[project.entry-points."chunkhound.auth_providers"]
acme = "my_package:AcmeSSO"
```

Then point an `llm` section at that gateway and sign in:

```json
{
  "llm": {
    "provider": "openai",
    "base_url": "https://llm.example.com/v1",
    "model": "<model>",
    "auth_method": "oauth",
    "oauth_options": {
      "control_plane_url": "https://sso.example.com",
      "tenant": "<tenant>"
    }
  }
}
```

```bash
chunkhound auth login
chunkhound auth status
```

A provider checklist:

- Set a non-empty, lower-case `name` — it is the registry key and the credential file name.
- Set `gateway` to the `llm.provider` value the tokens are for.
- Return tokens under `access_token` / `refresh_token` (or let the base class normalise your response object).
- Record `expires_at`, or `expires_in`, or read the access token's JWT `exp` — otherwise the base class treats the token as stale and refreshes on every request.
- Raise `DeviceAuthorizationPendingError` while approval is pending and `RefreshTokenRejectedError` when the refresh token is spent.
- Validate the verification URL (https only, allow-listed host) before opening it.

The example is exercised in the test suite: a fixture loads the module by path and runs `chunkhound auth login` against a fake control plane, so it cannot rot.

## Troubleshooting

**`Not signed in` / expired login.** Run `chunkhound auth login <provider>`. A rejected refresh (expired or revoked refresh token) always ends with this hint; it never prompts.

**Certificate errors during login.** The provider uses the platform trust store, so a corporate CA installed via `SSL_CERT_FILE` is honoured. For a self-signed control plane, set `llm.ssl_verify: false` or install the CA.

**Login times out.** The device-authorization poll is bounded at five minutes. Re-run `chunkhound auth login` and approve the request promptly.

**Refresh rejected after a two-process race.** A rotating refresh token is single-use; ChunkHound serializes refreshes with the file lock so this should not happen. If it does, sign in again.

**`auth_method is "oauth" but an api_key is also set`.** Two credentials are configured for one section. Remove the `api_key` (often a stray `CHUNKHOUND_LLM_API_KEY` in your environment) or set `auth_method` back to `"api_key"`.

**Verification URL refused.** Only https URLs on an allow-listed host are opened. Add the host to `oauth_options.verification_hosts`, or open the printed URL by hand.

## Security notes

- The credential file is `0600` and written atomically; on Windows it relies on the account's directory ACLs.
- Refresh is serialized across processes, and the token is re-read under the lock, so a rotating refresh token is spent exactly once.
- The verification URL is re-validated (https only, allow-listed host, no embedded whitespace) immediately before the browser is opened; `webbrowser` launches it without a shell.
- Tokens are held as `SecretStr`-like values and never appear in logs or `repr` output. `chunkhound auth status` prints expiry and identity, never a token.
- `logout` removes the local credential; it does not revoke the token at the provider.
