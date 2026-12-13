"""Doc-only metadata for CLI arguments and commands.

Examples live next to the flag or command they document, the same way config
fields carry their doc notes. argparse rejects unknown keyword arguments, so
these helpers strip the doc fields before calling argparse. Terminal help is
unchanged by these fields.

The CLI reference generator (scripts/generate_cli_reference_docs.py) reads
them back and checks every example against the real parser.
"""

import argparse
from collections.abc import Sequence
from typing import Any


def add_documented_argument(
    parser: argparse.ArgumentParser,
    *flags: str,
    examples: Sequence[str] = (),
    **kwargs: Any,
) -> argparse.Action:
    """Add an argument and attach flag examples.

    Each example is an argument fragment, e.g. ``"--page-size 5"``. It is
    checked by appending it to a probe query and parsing with the real parser.
    """
    action = parser.add_argument(*flags, **kwargs)
    setattr(action, "doc_examples", tuple(examples))
    return action


def set_command_docs(
    parser: argparse.ArgumentParser,
    *,
    examples: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> None:
    """Attach full-invocation examples and prose notes to a command.

    Each example is a complete command line, e.g.
    ``'chunkhound search "auth flow" --regex'``.
    """
    setattr(parser, "doc_examples", tuple(examples))
    setattr(parser, "doc_notes", tuple(notes))


def get_argument_examples(action: argparse.Action) -> tuple[str, ...]:
    return tuple(getattr(action, "doc_examples", ()))


def get_command_examples(parser: argparse.ArgumentParser) -> tuple[str, ...]:
    return tuple(getattr(parser, "doc_examples", ()))


def get_command_notes(parser: argparse.ArgumentParser) -> tuple[str, ...]:
    return tuple(getattr(parser, "doc_notes", ()))


__all__ = [
    "add_documented_argument",
    "get_argument_examples",
    "get_command_examples",
    "get_command_notes",
    "set_command_docs",
]
