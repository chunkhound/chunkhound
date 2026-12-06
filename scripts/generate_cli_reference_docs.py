"""Render the CLI reference page from the argparse parser.

WHY: flags, help text, and defaults already live in the parser code. Hand-copying
them into the docs let the two drift. The hand-written prose stays in
``site/src/content-src/cli-reference.template.md``; this script fills its
``{{CLI_COMMAND:<name>}}`` slots from the parser and writes the gitignored
``site/src/pages/docs/cli-reference.md``.

Rules, all enforced here:
- Every visible argument must have help text.
- Flag examples and command examples are stored next to the code they document
  (see ``chunkhound/api/cli/parsers/doc_metadata.py``).
- Every example must parse through the real parser. A renamed flag fails the build.
- Hidden commands are never documented.

    uv run python scripts/generate_cli_reference_docs.py
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shlex
import sys

from chunkhound.api.cli.parsers import create_parser
from chunkhound.api.cli.parsers.common_arguments import CONFIG_SECTION_FLAG
from chunkhound.api.cli.parsers.doc_metadata import (
    get_argument_examples,
    get_command_examples,
    get_command_notes,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "site" / "src" / "content-src" / "cli-reference.template.md"
OUTPUT_PATH = REPO_ROOT / "site" / "src" / "pages" / "docs" / "cli-reference.md"

SLOT = re.compile(r"\{\{CLI_COMMAND:(\w+)\}\}")
GLOBAL_SLOT = "{{CLI_GLOBAL_OPTIONS}}"
CONFIG_FLAGS_SLOT = "{{CLI_CONFIG_FLAGS}}"

# Flags shared by every command. They are documented once in the shared section
# and left out of each command table. Each must be present on every documented
# command, or the build fails.
SHARED_FLAGS = (
    "--config",
    "--verbose",
    "--debug",
    "--remote-config-url",
    "--remote-config-auth-header",
)

# Commands documented on the page. Every other visible command is an error,
# so a new command cannot appear undocumented silently.
DOCUMENTED_COMMANDS = (
    "index",
    "search",
    "websearch",
    "fetchurl",
    "research",
    "mcp",
    "map",
    "autodoc",
    "calibrate",
)

# Placeholder values used to build a minimal valid invocation for a command, so
# an argument example can be parsed on its own. Required positionals get
# "probe"; required options get "probe" as well.
PROBE_VALUE = "probe"


def _escape(text: str) -> str:
    """Pipes split Markdown table cells, so they must be escaped."""
    return text.replace("|", "\\|")


def _subparsers_action(parser: argparse.ArgumentParser) -> argparse._SubParsersAction:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    raise SystemExit("Main parser has no subcommands")


def _command_parsers(
    parser: argparse.ArgumentParser,
) -> dict[str, argparse.ArgumentParser]:
    return dict(_subparsers_action(parser).choices)


def _visible_commands(parser: argparse.ArgumentParser) -> set[str]:
    """Commands shown in --help. A hidden command has help=SUPPRESS, and argparse
    still lists it in _choices_actions, so those entries are skipped here."""
    action = _subparsers_action(parser)
    return {
        choice.dest
        for choice in action._choices_actions
        if choice.help != argparse.SUPPRESS
    }


def _spellings(action: argparse.Action) -> list[str]:
    """Every spelling the parser accepts, in the order argparse stores them.

    Boolean on/off pairs (--combined, --no-combined) show as one "a / b" entry,
    the way the reference always wrote them.
    """
    options = list(action.option_strings)
    negated = [o for o in options if o.startswith("--no-")]
    if isinstance(action, argparse.BooleanOptionalAction) and negated:
        positive = [o for o in options if o not in negated]
        return [
            f"{positive[0]} / {negated[0]}",
            *options[len(negated) + len(positive) :],
        ]
    return options


def _flag_label(action: argparse.Action) -> str:
    """All spellings of a flag, with its value shown once, e.g. `-v`, `--verbose`."""
    if not action.option_strings:
        return f"`{action.dest}`"
    return f"`{_option_syntax(action, ', '.join(_spellings(action)))}`"


def _option_syntax(action: argparse.Action, names: str) -> str:
    if action.nargs == 0:
        return names
    if action.choices:
        metavar = "{" + ",".join(str(c) for c in action.choices) + "}"
    else:
        metavar = _placeholder(action)
    if action.nargs == "+":
        metavar = f"{metavar} [{metavar} ...]"
    return f"{names} {metavar}"


def _placeholder(action: argparse.Action) -> str:
    """The value name a reader types, not the internal dest name.

    An explicit metavar set on the parser wins. Otherwise the placeholder is the
    flag's own name in upper case with the words kept (--out-dir -> OUT_DIR), and
    numeric values use N, as the reference always did (--page-size N).
    """
    if action.metavar:
        return str(action.metavar)
    if action.type in (int, float):
        return "N"
    long_names = [o for o in action.option_strings if o.startswith("--")]
    source = long_names[0] if long_names else action.option_strings[0]
    return source.lstrip("-").upper().replace("-", "_")


def _help_text(action: argparse.Action, where: str) -> str:
    if action.help is None or action.help == argparse.SUPPRESS:
        raise SystemExit(
            f"{where}: '{action.dest}' has no help text. Add help=... to the argument."
        )
    # argparse treats help as a %-format string, so "%%" is written for "%".
    return _escape(action.help.replace("%%", "%"))


def _iter_visible_args(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [
        a
        for a in parser._actions
        if not isinstance(a, (argparse._HelpAction, argparse._SubParsersAction))
        and a.help != argparse.SUPPRESS
    ]


def _is_shared(action: argparse.Action) -> bool:
    return any(flag in SHARED_FLAGS for flag in action.option_strings)


def _is_config_section(action: argparse.Action) -> bool:
    """Config-model flags are documented on the configuration page, not here."""
    return bool(getattr(action, CONFIG_SECTION_FLAG, False))


def _render_global_options(root: argparse.ArgumentParser) -> str:
    """Separate shared command flags from top-level flags.

    The shared table takes each flag's text from the first documented command.
    A flag missing from any documented command fails the build, so the shared section
    cannot look complete while one command has dropped the flag.
    """
    first: dict[str, argparse.Action] = {}
    for command in DOCUMENTED_COMMANDS:
        sub = _command_parsers(root)[command]
        present = {
            a.option_strings[0]: a for a in _iter_visible_args(sub) if _is_shared(a)
        }
        missing = [f for f in SHARED_FLAGS if f not in present]
        if missing:
            raise SystemExit(f"Shared flag(s) missing from '{command}': {missing}")
        for flag in SHARED_FLAGS:
            first.setdefault(flag, present[flag])

    lines = [
        "## Shared command options",
        "",
        "These flags are accepted by every documented command:",
        "",
        "| Flag | Description |",
        "|---|---|",
    ]
    for flag in SHARED_FLAGS:
        a = first[flag]
        text = _help_text(a, "global")
        if flag in SHARED_FLAG_LINKS:
            text += (
                f" See [{SHARED_FLAG_LINKS[flag][0]}]({SHARED_FLAG_LINKS[flag][1]})."
            )
        lines.append(f"| {_flag_label(a)} | {text} |")
    lines += [
        "",
        "## Top-level options",
        "",
        "Use these without a command. `--version` is only accepted at the top level:",
        "",
        "```bash",
        "chunkhound --version",
        "chunkhound --help",
        "```",
        "",
        "For a command's options, use `chunkhound <command> --help` "
        "(for example, `chunkhound index --help`).",
        "",
        "| Flag | Description |",
        "|---|---|",
    ]
    for a in _top_level_flags(root):
        lines.append(f"| {_flag_label(a)} | {_help_text(a, 'top level')} |")
    return "\n".join(lines)


def _top_level_flags(root: argparse.ArgumentParser) -> list[argparse.Action]:
    """Flags on the top-level parser itself (--version, --help), not on a command.

    Each must exist on the parser, so the page cannot advertise a flag that is gone.
    """
    wanted = ("--version", "--help")
    found = []
    for name in wanted:
        match = [a for a in root._actions if name in a.option_strings]
        if not match:
            raise SystemExit(f"Top-level flag {name} is missing from the parser")
        found.append(match[0])
    return found


def _render_arguments(parser: argparse.ArgumentParser, name: str) -> str:
    # Check help on every visible argument first, including config-section ones
    # that are left out of this table. A config flag with no help must still fail.
    for a in _iter_visible_args(parser):
        _help_text(a, name)
    positionals = [a for a in _iter_visible_args(parser) if not a.option_strings]
    options = [
        a
        for a in _iter_visible_args(parser)
        if a.option_strings and not _is_shared(a) and not _is_config_section(a)
    ]

    lines: list[str] = []
    if positionals:
        lines += ["| Argument | Description |", "|---|---|"]
        for a in positionals:
            lines.append(f"| {_flag_label(a)} | {_help_text(a, name)} |")
        lines.append("")
    lines += ["**Options:**", "", "| Flag | Description | Example |", "|---|---|---|"]
    for a in options:
        example = " ".join(f"`{f}`" for f in get_argument_examples(a))
        lines.append(f"| {_flag_label(a)} | {_help_text(a, name)} | {example} |")
    return "\n".join(lines)


def _minimal_invocation(sub: argparse.ArgumentParser) -> list[str]:
    """Tokens for the command's required arguments, so one example parses alone."""
    tokens: list[str] = []
    for action in sub._actions:
        if isinstance(action, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        if action.option_strings and action.required:
            tokens += [action.option_strings[0], PROBE_VALUE]
        elif not action.option_strings and action.nargs in (None, 1):
            tokens.append(PROBE_VALUE)
    return tokens


def _check_examples(root: argparse.ArgumentParser, command: str) -> None:
    """Every example must parse through the real parser, or the build fails."""
    sub = _command_parsers(root)[command]

    for example in get_command_examples(sub):
        tokens = shlex.split(example)
        if tokens[:2] != ["chunkhound", command]:
            raise SystemExit(
                f"{command}: example must start with 'chunkhound {command}': {example}"
            )
        try:
            root.parse_args(tokens[1:])
        except SystemExit as exc:
            raise SystemExit(f"{command}: example does not parse: {example}") from exc

    for action in _iter_visible_args(sub):
        for fragment in get_argument_examples(action):
            tokens = [command, *_minimal_invocation(sub), *shlex.split(fragment)]
            try:
                root.parse_args(tokens)
            except SystemExit as exc:
                raise SystemExit(
                    f"{command}: example '{fragment}' for "
                    f"'{action.dest}' does not parse"
                ) from exc


def _render_examples(sub: argparse.ArgumentParser) -> str:
    lines = ["**Examples:**", "", "```bash"]
    lines += list(get_command_examples(sub))
    lines += ["```"]
    return "\n".join(lines)


CONFIG_PAGE = "/docs/configuration/#configuration-precedence"
CONFIG_FLAGS_ANCHOR = "#configuration-flags"

# Human titles for config sections, in the order the section table is shown.
CONFIG_SECTION_TITLES: dict[str, str] = {
    "database": "Database",
    "embedding": "Embedding",
    "indexing": "Indexing",
    "llm": "LLM providers",
    "fetchurl": "Fetch URL",
    "research": "Research",
    "websearch": "Web Search",
}

# Docs-only links added to a shared flag's row. The help text stays plain.
REMOTE_CONFIG_LINK = (
    "Remote Configuration",
    "/docs/configuration/#remote-configuration",
)
SHARED_FLAG_LINKS: dict[str, tuple[str, str]] = {
    "--remote-config-url": REMOTE_CONFIG_LINK,
    "--remote-config-auth-header": REMOTE_CONFIG_LINK,
}


def _describe(action: argparse.Action) -> tuple[object, ...]:
    """Everything a reader sees for a flag. Two commands must agree on all of it."""
    return (
        _help_text(action, action.dest),
        tuple(action.choices) if action.choices else None,
        action.metavar,
        action.nargs,
    )


def _config_flags_by_section(
    root: argparse.ArgumentParser,
) -> dict[str, dict[str, tuple[argparse.Action, list[str]]]]:
    """Map section -> flag -> (action, commands that take it), in first-seen order.

    Every documented command is scanned. The same flag must have the same help
    text everywhere, or the build fails; drift would otherwise go unnoticed.
    """
    sections: dict[str, dict[str, tuple[argparse.Action, list[str]]]] = {}
    for command in DOCUMENTED_COMMANDS:
        sub = _command_parsers(root)[command]
        for a in _iter_visible_args(sub):
            section = getattr(a, CONFIG_SECTION_FLAG, None)
            if not section or not a.option_strings:
                continue
            flag = a.option_strings[0]
            flags = sections.setdefault(section, {})
            if flag in flags:
                first, users = flags[flag]
                if _describe(first) != _describe(a):
                    raise SystemExit(
                        f"{flag}: help, choices, or metavar differs between commands. "
                        "Config flags must read the same everywhere."
                    )
                users.append(command)
            else:
                flags[flag] = (a, [command])
    return sections


def _render_config_flags(root: argparse.ArgumentParser) -> str:
    """One table per config section. Every config flag appears exactly once."""
    by_section = _config_flags_by_section(root)
    known = set(CONFIG_SECTION_TITLES)
    unknown = sorted(set(by_section) - known)
    if unknown:
        raise SystemExit(
            f"Config section(s) without a title in CONFIG_SECTION_TITLES: {unknown}"
        )

    lines = [
        "These flags set the configuration values described on the "
        f"[Configuration page]({CONFIG_PAGE}). They are not repeated in the command "
        "tables above. The **Used by** column shows which commands take each flag.",
        "",
    ]
    for section, title in CONFIG_SECTION_TITLES.items():
        flags = by_section.get(section)
        if not flags:
            continue
        lines += [
            f"### {title}",
            "",
            "| Flag | Description | Used by |",
            "|---|---|---|",
        ]
        for flag, (action, users) in flags.items():
            lines.append(
                f"| {_flag_label(action)} | {_help_text(action, flag)} | "
                f"{', '.join(f'`{c}`' for c in users)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def _config_sections(sub: argparse.ArgumentParser) -> list[str]:
    """Config sections the command takes, in the order they were added."""
    names: list[str] = []
    for a in _iter_visible_args(sub):
        section = getattr(a, CONFIG_SECTION_FLAG, None)
        if section and section not in names:
            names.append(section)
    return names


def _join_names(sections: list[str]) -> str:
    """'embedding' -> 'embedding settings'; 'a, b, c' -> 'a, b, and c settings'."""
    if len(sections) == 1:
        return f"{sections[0]} settings"
    if len(sections) == 2:
        return f"{sections[0]} and {sections[1]} settings"
    head, last = ", ".join(sections[:-1]), sections[-1]
    return f"{head}, and {last} settings"


def _usage(sub: argparse.ArgumentParser, command: str) -> str:
    """Show positionals and required options explicitly in the synopsis."""
    parts = [f"chunkhound {command}"]
    for a in _iter_visible_args(sub):
        if a.option_strings:
            if a.required:
                parts.append(_option_syntax(a, a.option_strings[0]))
            continue
        name = a.metavar or a.dest
        if a.nargs == "?":
            parts.append(f"[{name}]")
        else:
            parts.append(f"<{name}>")
    parts.append("[options]")
    return " ".join(parts)


def _render_command(root: argparse.ArgumentParser, command: str) -> str:
    sub = _command_parsers(root)[command]
    usage_line = _usage(sub, command)
    parts = [
        f"## `chunkhound {command}`",
        "",
        sub.description or "",
        "",
        "```bash",
        usage_line,
        "```",
        "",
        _render_arguments(sub, command),
    ]
    sections = _config_sections(sub)
    if sections:
        names = _join_names(sections)
        parts += [
            "",
            f"> **Config options:** {names} can also be set with the flags in "
            f"[Configuration flags]({CONFIG_FLAGS_ANCHOR}).",
        ]
    for note in get_command_notes(sub):
        parts += ["", f"> **Note:** {note}"]
    parts += ["", _render_examples(sub)]
    return "\n".join(parts) + "\n"


def render_page(template: str, root: argparse.ArgumentParser) -> str:
    """Replace every slot. Unknown or unused slots are errors."""
    used = SLOT.findall(template)
    unknown = sorted(set(used) - set(DOCUMENTED_COMMANDS))
    if unknown:
        raise SystemExit(f"Unknown CLI slot(s): {unknown}")
    missing = sorted(set(DOCUMENTED_COMMANDS) - set(used))
    if missing:
        raise SystemExit(f"Template is missing slot(s): {missing}")

    visible = _visible_commands(root)
    for command in DOCUMENTED_COMMANDS:
        if command not in visible:
            raise SystemExit(f"Documented command '{command}' is not a visible command")
        _check_examples(root, command)
    undocumented = sorted(visible - set(DOCUMENTED_COMMANDS))
    if undocumented:
        raise SystemExit(
            f"Visible command(s) not documented on the CLI page: {undocumented}. "
            "Add them to DOCUMENTED_COMMANDS and the template, or hide them."
        )

    for slot in (GLOBAL_SLOT, CONFIG_FLAGS_SLOT):
        if template.count(slot) != 1:
            raise SystemExit(f"Template must contain {slot} exactly once")
    page = template.replace(GLOBAL_SLOT, _render_global_options(root))
    page = page.replace(CONFIG_FLAGS_SLOT, _render_config_flags(root))
    return SLOT.sub(lambda m: _render_command(root, m.group(1)), page)


def main() -> int:
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    root = create_parser()
    OUTPUT_PATH.write_text(render_page(template, root), encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
