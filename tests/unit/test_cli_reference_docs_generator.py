"""Contract tests for the CLI reference docs generator.

These protect what a reader of the CLI reference sees: every documented example
really parses, a new flag without help text fails the build, and the generated
page keeps the command sections the rest of the site links to.
"""

import importlib.util
import pathlib
import sys

import pytest

from chunkhound.api.cli.parsers import create_parser

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "generate_cli_reference_docs", ROOT / "scripts" / "generate_cli_reference_docs.py"
)
assert _spec and _spec.loader
gen = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gen
_spec.loader.exec_module(gen)

TEMPLATE = (
    ROOT / "site" / "src" / "content-src" / "cli-reference.template.md"
).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def parser():
    return create_parser()


def test_generated_search_section_is_complete(parser):
    page = gen.render_page(TEMPLATE, parser)
    assert "## `chunkhound search`" in page
    assert "{{CLI_COMMAND:" not in page
    assert "`--page-size 5`" in page
    assert "**Examples:**" in page


def test_documented_examples_parse_with_the_real_parser(parser):
    # render_page runs the example check; a stale example raises SystemExit.
    gen.render_page(TEMPLATE, parser)


def test_stale_command_example_fails_the_build(parser, monkeypatch):
    sub = gen._command_parsers(parser)["search"]
    monkeypatch.setattr(
        gen,
        "get_command_examples",
        lambda p: ('chunkhound search "x" --no-such-flag',) if p is sub else (),
    )
    with pytest.raises(SystemExit, match="does not parse"):
        gen.render_page(TEMPLATE, parser)


def test_argument_without_help_fails_the_build(parser):
    sub = gen._command_parsers(parser)["search"]
    action = sub.add_argument("--undocumented-for-test", action="store_true")
    try:
        with pytest.raises(SystemExit, match="has no help text"):
            gen.render_page(TEMPLATE, parser)
    finally:
        sub._actions.remove(action)
        sub._option_string_actions.pop("--undocumented-for-test", None)


def test_hidden_command_is_never_documented_and_not_counted_as_visible(parser):
    # The hidden internal command exists in the parser, so the check must
    # recognise it and keep it out of the visible set.
    assert "_daemon" in {
        a.dest for a in gen._subparsers_action(parser)._choices_actions
    }
    assert "_daemon" not in gen._visible_commands(parser)
    page = gen.render_page(TEMPLATE, parser)
    assert "_daemon" not in page


def test_undocumented_visible_command_fails_the_build():
    fresh = create_parser()
    gen._subparsers_action(fresh).add_parser(
        "newthing", help="A new command nobody documented"
    )
    with pytest.raises(SystemExit, match="not documented on the CLI page"):
        gen.render_page(TEMPLATE, fresh)


def test_shared_flag_missing_from_a_later_command_fails_the_build():
    fresh = create_parser()
    sub = gen._command_parsers(fresh)["websearch"]
    sub._actions = [a for a in sub._actions if "--verbose" not in a.option_strings]
    with pytest.raises(SystemExit, match="missing from 'websearch'"):
        gen.render_page(TEMPLATE, fresh)


def test_config_flag_without_help_fails_at_the_command_level():
    # A config flag is left out of the command table, so its help must still be
    # checked on the command itself, not only in the Configuration flags section.
    fresh = create_parser()
    sub = gen._command_parsers(fresh)["search"]
    action = next(a for a in sub._actions if "--provider" in a.option_strings)
    action.help = None
    with pytest.raises(SystemExit, match="has no help text"):
        gen._render_arguments(sub, "search")


def test_shared_flags_are_not_repeated_in_generated_command_tables(parser):
    page = gen.render_page(TEMPLATE, parser)
    search = page.split("## `chunkhound search`", 1)[1].split("\n## ", 1)[0]
    for flag in gen.SHARED_FLAGS:
        assert f"`{flag}" not in search, flag


def test_mcp_transport_flags_are_documented_on_the_mcp_command(parser):
    page = gen.render_page(TEMPLATE, parser)
    mcp = page.split("## `chunkhound mcp`", 1)[1].split("\n## ", 1)[0]
    for flag in ("`--transport", "`--host", "`--port", "`--auth-token", "`--cors"):
        assert flag in mcp, flag


def test_config_model_flags_are_not_repeated_in_command_tables(parser):
    page = gen.render_page(TEMPLATE, parser)
    mcp = page.split("## `chunkhound mcp`", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in mcp.splitlines() if line.startswith("| `--")]
    assert not any(row.startswith("| `--llm-") for row in rows)
    assert not any(row.startswith("| `--db") for row in rows)


def test_usage_shows_required_output_options(parser):
    lines = gen.render_page(TEMPLATE, parser).splitlines()
    assert "chunkhound map [path] --out OUT [options]" in lines
    assert "chunkhound autodoc [map-in] --out-dir OUT_DIR [options]" in lines


def test_calibrate_batch_size_flags_show_one_or_more_values(parser):
    page = gen.render_page(TEMPLATE, parser)
    assert "| `--embedding-batch-sizes N [N ...]` |" in page
    assert "| `--reranking-batch-sizes N [N ...]` |" in page


def test_choice_flags_list_their_values(parser):
    page = gen.render_page(TEMPLATE, parser)
    assert "`--sort {path,size,size_desc}`" in page


def test_config_note_names_only_the_sections_a_command_takes(parser):
    page = gen.render_page(TEMPLATE, parser)
    calibrate = page.split("## `chunkhound calibrate`", 1)[1]
    assert "**Config options:** embedding settings" in calibrate
    assert (
        "database"
        not in calibrate.split("\n## ", 1)[0].split("**Config options:**")[1][:40]
    )


def test_generated_cli_reference_page_is_not_tracked():
    # The page is built from the parser at build time, so it must not be committed.
    # Outside a git checkout there is nothing to check, so skip rather than pass.
    import subprocess

    probe = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        pytest.skip("not inside a git work tree")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "site/src/pages/docs/cli-reference.md"],
        cwd=ROOT,
        capture_output=True,
    )
    assert tracked.returncode != 0


def test_every_config_flag_appears_once_in_the_configuration_flags_section(parser):
    page = gen.render_page(TEMPLATE, parser)
    section = page.split("## Configuration flags", 1)[1]
    rows = [line for line in section.splitlines() if line.startswith("| `--")]
    # A row lists every spelling ("`--db, --database-path DB`"); compare on the first.
    flags = [row.split("`")[1].split(",")[0].split(" ")[0] for row in rows]
    tagged = {
        a.option_strings[0]
        for command in gen.DOCUMENTED_COMMANDS
        for a in gen._iter_visible_args(gen._command_parsers(parser)[command])
        if getattr(a, gen.CONFIG_SECTION_FLAG, None) and a.option_strings
    }
    assert tagged, "no config flags were found; the test would pass vacuously"
    assert sorted(flags) == sorted(set(flags)), "a config flag is listed twice"
    assert set(flags) == tagged


def test_config_flag_with_different_help_per_command_fails_the_build():
    # Uses its own parser: this test edits help text, which must not leak.
    fresh = create_parser()
    sub = gen._command_parsers(fresh)["search"]
    action = next(a for a in sub._actions if "--provider" in a.option_strings)
    action.help = "A different description"
    with pytest.raises(SystemExit, match="differs between commands"):
        gen.render_page(TEMPLATE, fresh)


def test_config_note_link_points_at_a_real_heading_id(parser):
    # Mirrors how the site builds heading ids: lowercase, spaces become hyphens.
    import re

    page = gen.render_page(TEMPLATE, parser)
    headings = re.findall(r"^#+ (.+)$", page, flags=re.MULTILINE)
    ids = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in headings}
    assert "configuration-flags" in ids
    assert page.count("(#configuration-flags)") == page.count("**Config options:**")


def test_config_flag_with_different_choices_per_command_fails_the_build():
    # The table shows the first command's choices, so a narrower list on a later
    # command would be hidden. The build must reject it.
    fresh = create_parser()
    sub = gen._command_parsers(fresh)["search"]
    action = next(a for a in sub._actions if "--database-provider" in a.option_strings)
    action.choices = ["duckdb"]
    with pytest.raises(SystemExit, match="differs between commands"):
        gen.render_page(TEMPLATE, fresh)


def test_flag_aliases_are_all_listed(parser):
    # Users type the short or long spelling they learned from the old reference.
    page = gen.render_page(TEMPLATE, parser)
    assert "`--verbose, -v`" in page
    assert "`-j, --jobs JOBS`" in page
    assert "`--db, --database-path DB`" in page
    assert "`--combined / --no-combined`" in page


def test_top_level_options_are_separate_from_shared_command_options(parser):
    page = gen.render_page(TEMPLATE, parser)
    shared = page.split("## Shared command options", 1)[1].split("\n## ", 1)[0]
    top_level = page.split("## Top-level options", 1)[1].split("\n## ", 1)[0]
    for flag in gen.SHARED_FLAGS:
        assert f"`{flag}" in shared, flag
    assert "--version" not in shared
    assert "`--version`" in top_level
    assert "`-h, --help`" in top_level
    assert "chunkhound --version" in top_level
    assert "chunkhound --help" in top_level
    assert "`chunkhound <command> --help`" in top_level
    assert "`chunkhound index --help`" in top_level
    assert "only accepted at the top level" in top_level


def test_default_values_are_stated_in_help_for_the_documented_flags(parser):
    # argparse keeps the default on the action; the reference must show it too.
    page = gen.render_page(TEMPLATE, parser)
    assert "(default: 4096)" in page
    assert "(default: 32 64 128 256 512)" in page
    assert "(default: text)" in page


def test_old_index_exclude_name_stays_absent(parser):
    # --indexing-exclude was never a real flag; the reference must not invent it.
    page = gen.render_page(TEMPLATE, parser)
    assert "--indexing-exclude" not in page


def test_websearch_and_fetchurl_notes_link_to_their_setup_sections(parser):
    page = gen.render_page(TEMPLATE, parser)
    assert "(/docs/configuration/#web-search)" in page
    assert "(/docs/configuration/#fetch-url)" in page


def test_autodoc_does_not_claim_scripts_can_run_map_automatically(parser):
    # Non-interactive autodoc fails when there is no index. The page must not
    # promise that --map-out-dir makes a script run map on its own.
    page = gen.render_page(TEMPLATE, parser)
    autodoc = page.split("## `chunkhound autodoc`", 1)[1].split("\n## ", 1)[0]
    assert "In scripts, run `chunkhound map` first" in autodoc
    assert "In scripts, pass a `map-in` folder" not in autodoc


def test_cors_help_says_it_needs_http_transport_and_a_token(parser):
    sub = gen._command_parsers(parser)["mcp"]
    cors = next(a for a in sub._actions if "--cors" in a.option_strings)
    assert "--transport http" in cors.help
    assert "--auth-token" in cors.help


def test_simulate_note_describes_parent_directory_database_behavior(parser):
    page = gen.render_page(TEMPLATE, parser)
    assert "in-memory database" in page
    assert "parent of the configured database path does not exist" in page
    assert "initialize the database on disk" in page


def test_autodoc_force_only_required_for_noninteractive_replacement(parser):
    page = gen.render_page(TEMPLATE, parser)
    autodoc = page.split("## `chunkhound autodoc`", 1)[1].split("\n## ", 1)[0]
    assert "If src/pages/topics exists" in autodoc
    assert "not needed for initial generation" in autodoc


def test_database_flag_describes_directory_default(parser):
    page = gen.render_page(TEMPLATE, parser)
    assert "Database directory path" in page
    assert "project-local `.chunkhound/db`" in page
    assert "DuckDB stores `chunks.db` inside it" in page


def test_calibrate_output_file_describes_json_only_behavior(parser):
    sub = gen._command_parsers(parser)["calibrate"]
    out = next(a for a in sub._actions if "--output-file" in a.option_strings)
    assert "JSON results" in out.help
    assert "Only used with --output-format json" in out.help
    assert "configuration" not in out.help.lower()


def test_every_command_help_renders_without_a_format_error():
    # argparse treats help text as a format string. A bare "%" followed by a
    # format code (for example "100% done") makes --help raise, so every
    # command's real help output must render.
    parser = create_parser()
    subparsers = gen._subparsers_action(parser)
    for name, sub in subparsers.choices.items():
        if name.startswith("_"):
            continue
        sub.format_help()


def test_placeholders_are_the_names_a_reader_types(parser):
    page = gen.render_page(TEMPLATE, parser)
    # Numeric values read N; other values use the flag's own words.
    assert "`--last-n N`" in page
    assert "`--out-dir OUT_DIR`" in page
    # The internal dest name must not leak into the placeholder.
    assert "LAST_N_COMMITS" not in page
    assert "INDEX_PATTERNS" not in page
