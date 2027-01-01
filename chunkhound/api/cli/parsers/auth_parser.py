"""Argument parser for the ``auth`` CLI command group.

``chunkhound auth`` manages the interactive OAuth 2.0 logins the ``llm`` config
section can use: ``login`` (device flow, stores tokens), ``status`` (read-only
view of the stored credential) and ``logout`` (remove it). Each takes an
optional registered provider name and falls back to the one the configured
``llm.provider`` gateway uses.
"""

import argparse
from typing import Any, cast

from .common_arguments import add_common_arguments
from .doc_metadata import set_command_docs


def add_auth_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the ``auth`` command group on the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser.

    Returns:
        The configured ``auth`` subparser.
    """
    auth_parser = subparsers.add_parser(
        "auth",
        help="Manage OAuth 2 logins for LLM providers",
        description=(
            "Sign in to an OAuth 2 provider, inspect the stored credential, or "
            "sign out. OAuth currently covers the llm config section only."
        ),
    )
    set_command_docs(
        auth_parser,
        examples=(
            "chunkhound auth login",
            "chunkhound auth status",
            "chunkhound auth logout",
        ),
    )
    # Shared flags live on the group parser too, so `chunkhound auth --verbose
    # login ...` works and the CLI reference sees them on the command.
    add_common_arguments(auth_parser)

    auth_subparsers = auth_parser.add_subparsers(
        dest="auth_action",
        metavar="<command>",
    )

    login_parser = auth_subparsers.add_parser(
        "login",
        help="Sign in to a provider and store its tokens",
        description=(
            "Start the provider's device-authorization flow, open the "
            "verification URL, and store the issued tokens."
        ),
    )
    set_command_docs(
        login_parser,
        examples=(
            "chunkhound auth login",
            "chunkhound auth login truefoundry "
            "--llm-oauth-option control_plane_url=https://ctrl.example.com "
            "--llm-oauth-option tenant=acme",
        ),
        notes=(
            "The provider defaults to the one the configured `llm.provider` "
            "gateway uses. Its options come from the llm section's "
            "`oauth_options`. To sign in without a configured gateway, name the "
            "provider and pass options with `--llm-oauth-option KEY=VALUE`.",
        ),
    )
    login_parser.add_argument(
        "auth_provider",
        metavar="provider",
        nargs="?",
        default=None,
        help=(
            "Registered provider name, for example truefoundry (default: the "
            "one the configured llm.provider uses)"
        ),
    )
    login_parser.add_argument(
        "--llm-oauth-option",
        dest="auth_oauth_option",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Provider-specific OAuth option, repeatable (for example "
            "control_plane_url=https://ctrl.example.com)"
        ),
    )
    add_common_arguments(login_parser)

    status_parser = auth_subparsers.add_parser(
        "status",
        help="Show the stored credential and its expiry",
        description=(
            "Read the stored credential without any network call: the provider, "
            "the credential file, the identity and the expiry."
        ),
    )
    set_command_docs(
        status_parser,
        examples=(
            "chunkhound auth status",
            "chunkhound auth status truefoundry",
        ),
        notes=(
            "Reads only the credential file, so it never triggers a refresh. "
            "The provider defaults to the one the configured `llm.provider` "
            "gateway uses.",
        ),
    )
    status_parser.add_argument(
        "auth_provider",
        metavar="provider",
        nargs="?",
        default=None,
        help=(
            "Registered provider name, for example truefoundry (default: the "
            "one the configured llm.provider uses)"
        ),
    )
    add_common_arguments(status_parser)

    logout_parser = auth_subparsers.add_parser(
        "logout",
        help="Remove a stored provider credential",
        description=(
            "Delete the stored credential for a provider. Removing it locally "
            "does not revoke the token server-side."
        ),
    )
    set_command_docs(
        logout_parser,
        examples=(
            "chunkhound auth logout",
            "chunkhound auth logout truefoundry",
        ),
        notes=(
            "The provider defaults to the one the configured `llm.provider` "
            "gateway uses.",
            "Removal is local only: the access and refresh tokens are not "
            "revoked at the provider. A second logout is harmless.",
        ),
    )
    logout_parser.add_argument(
        "auth_provider",
        metavar="provider",
        nargs="?",
        default=None,
        help=(
            "Registered provider name, for example truefoundry (default: the "
            "one the configured llm.provider uses)"
        ),
    )
    add_common_arguments(logout_parser)

    return cast(argparse.ArgumentParser, auth_parser)


__all__: list[str] = ["add_auth_subparser"]
