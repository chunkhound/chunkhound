"""
Tests for site/scripts/generate-llms-txt.mjs (llms.txt + llms-full.txt).

The script derives the agent-facing summary from the canonical
site/src/lib/positioning.json and concatenates the docs Markdown into
llms-full.txt. CHUNKHOUND_ROOT redirects it at a fake repo for hermetic runs.
"""

import json
import pathlib
import re
import shutil
import subprocess
import tempfile

import pytest

from tests.site.process_runner import run_text_process
from tests.site.tsx_runner import NODE, ROOT, isolated_subprocess_env

GENERATE_SCRIPT = ROOT / "site" / "scripts" / "generate-llms-txt.mjs"

POSITIONING = {
    "description": "Canonical description used as the llms.txt summary.",
    "subheadline": "Canonical subheadline rendered as the llms.txt intro paragraph.",
}
LEGACY_SENTENCE = "Local-first semantic and regex code search"
DOCS = {
    "configuration.md": ("Configuration", "Config body line."),
    "enterprise.md": ("Enterprise Setup", "Enterprise body line."),
    "cli-reference.md": ("CLI Reference", "CLI body line."),
    "changelog.md": ("Changelog", "Changelog body line."),
}


def _write_fake_repo(repo_root: pathlib.Path, positioning: dict | None = None) -> None:
    """Create a fake repo with positioning.json, docs pages, and site/public."""
    lib_dir = repo_root / "site" / "src" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "positioning.json").write_text(
        json.dumps(positioning if positioning is not None else POSITIONING, indent=2),
        encoding="utf-8",
    )
    docs_dir = repo_root / "site" / "src" / "pages" / "docs"
    docs_dir.mkdir(parents=True)
    for name, (title, body) in DOCS.items():
        (docs_dir / name).write_text(
            f"---\ntitle: {title}\n---\n\n{body}\n", encoding="utf-8"
        )
    (repo_root / "site" / "public").mkdir(parents=True)


def _run_generate(repo_root: pathlib.Path, *extra: str) -> subprocess.CompletedProcess:
    """Run generate-llms-txt.mjs against a fake repo directory."""
    with isolated_subprocess_env(CHUNKHOUND_ROOT=str(repo_root)) as env:
        return run_text_process(
            [NODE, str(GENERATE_SCRIPT), *extra],
            cwd=ROOT,
            env=env,
        )


def _output(repo_root: pathlib.Path, name: str) -> str:
    return (repo_root / "site" / "public" / name).read_text(encoding="utf-8")


def _strip_frontmatter(text: str) -> str:
    """Body after the closing frontmatter fence — the slice llms-full.txt keeps."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return text
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[index + 1 :])
    return text


def _substantive_lines(body: str) -> list[str]:
    """Lines whose text must reach agents: prose, headings, list items, table
    rows, and blockquotes. Presentation HTML blocks start with `<`; they are
    flattened on purpose, so they are not asserted."""
    return [
        stripped
        for line in body.splitlines()
        if (stripped := line.strip())
        and not stripped.startswith(("<", "```"))
        and len(stripped) >= 40
    ]


# Inline code span: a backtick run closed by a run of the same length.
INLINE_CODE = re.compile(r"(`+)(?:(?!\1)[^\n])*?\1")


def _inline_code_spans(markdown: str) -> set[str]:
    """Verbatim inline code spans outside fenced blocks."""
    prose = re.sub(r"```[\s\S]*?```|~~~[\s\S]*?~~~", "", markdown)
    return {match.group(0) for match in INLINE_CODE.finditer(prose)}


def _build_generated_config_docs() -> None:
    """configuration.md is generated (gitignored); build it the way prepare:site
    does, so no test depends on another test (or a prior build) having made it."""
    subprocess.run(
        ["uv", "run", "python", "scripts/generate_config_docs.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )


def _generate_over_real_docs() -> tuple[dict[pathlib.Path, str], str]:
    """Run the real generator over the real docs; return bodies and output."""
    _build_generated_config_docs()
    docs_dir = ROOT / "site" / "src" / "pages" / "docs"
    bodies = {
        path.relative_to(docs_dir): path.read_text(encoding="utf-8")
        for path in docs_dir.rglob("*.md")
    }
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        for relative, body in bodies.items():
            staged = repo_root / "site" / "src" / "pages" / "docs" / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(body, encoding="utf-8")
        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr
        return bodies, _output(repo_root, "llms-full.txt")


def test_every_markdown_docs_page_reaches_llms_full() -> None:
    """A new .md docs page must fail here, not silently vanish from
    llms-full.txt. Run the real generator over the real docs and require each
    page's heading and substantive lines to reach the output, so the check is
    on what agents read, not on the generator's internals."""
    bodies, full = _generate_over_real_docs()
    for relative, body in bodies.items():
        text = _strip_frontmatter(body)
        heading = next(line for line in text.splitlines() if line.startswith("# "))
        assert heading in full, f"{relative} heading is missing from llms-full.txt"
        for line in _substantive_lines(text):
            assert line in full, f"{relative} line is missing: {line[:60]!r}"


def test_inline_code_placeholders_survive_verbatim() -> None:
    """`<pid>` inside inline code is a placeholder, not presentation HTML:
    agents must receive every inline code span byte-for-byte."""
    bodies, full = _generate_over_real_docs()
    spans = set().union(
        *(_inline_code_spans(_strip_frontmatter(body)) for body in bodies.values())
    )
    placeholders = {span for span in spans if "<" in span}
    assert placeholders, "extractor found no placeholders; the test is blind"
    missing = sorted(span for span in placeholders if span not in full)
    assert not missing, f"inline code spans lost from llms-full.txt: {missing}"


STRUCTURE_PAGE = """# Structure Page

## Kept heading

- list item that carries `--last-n <N>` and keeps its bullet
> blockquote line with `--commit-range <A..B>` intact
| Command | Placeholder |
| --- | --- |
| `search` | `<query>` |
"""


def test_headings_lists_blockquotes_and_tables_reach_the_output() -> None:
    """Markdown structure is not presentation markup: headings, list items,
    blockquotes, and table rows must survive flattening."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "pages" / "docs" / "enterprise.md").write_text(
            f"---\ntitle: Enterprise Setup\n---\n\n{STRUCTURE_PAGE}", encoding="utf-8"
        )

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr
        full = _output(repo_root, "llms-full.txt")

    for line in (
        "# Structure Page",
        "## Kept heading",
        "- list item that carries `--last-n <N>` and keeps its bullet",
        "> blockquote line with `--commit-range <A..B>` intact",
        "| `search` | `<query>` |",
    ):
        assert line in full, f"structure line is missing: {line!r}"


FIGURE_PAGE = """# Fleet Setup

Visible intro prose that agents must keep.

<figure class="d-figure" role="group" aria-label="Fleet diagram">
  <figcaption>One bucket in the middle: config down, analytics up</figcaption>
  <span class="sr-only">Screen-reader duplicate of the diagram story.</span>
  <svg class="d-row-icon" viewBox="0 0 20 20"><path d="M2 2h16" /></svg>
  <div class="d-node"><code>config/&lt;repo&gt;/prod/envelope.json</code></div>
</figure>

<aside class="docs-callout">
  <p class="docs-callout-title"><svg viewBox="0 0 20 20"><path d="M1 1" /></svg>
    Least privilege</p>
  <div class="docs-callout-body"><p>Write-only: <code>PutObject</code> only.</p></div>
</aside>

<!-- editor note -->
"""
FENCED_HTML = '```html\n<figure class="d-figure"><svg></svg></figure>\n```'


def test_presentation_html_is_flattened_but_fenced_code_is_byte_identical() -> None:
    """Agents get the visible prose, never the site's presentation markup, and
    an HTML example inside a fence survives untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "pages" / "docs" / "enterprise.md").write_text(
            f"---\ntitle: Enterprise Setup\n---\n\n{FIGURE_PAGE}\n{FENCED_HTML}\n",
            encoding="utf-8",
        )

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr
        full = _output(repo_root, "llms-full.txt")

    section = full.split("# Fleet Setup", 1)[1].split("\n---\n", 1)[0]
    prose = re.sub(r"```[\s\S]*?```", "", section)
    assert "Visible intro prose that agents must keep." in prose
    assert "One bucket in the middle: config down, analytics up" in prose
    assert "Least privilege" in prose
    assert "PutObject" in prose
    assert "config/<repo>/prod/envelope.json" in prose
    assert "Screen-reader duplicate" not in prose
    assert "editor note" not in prose
    for markup in ("class=", "<figure", "<svg", "sr-only", "d-figure", "d-node"):
        assert markup not in prose
    assert FENCED_HTML in section


def test_mcp_anchor_linked_by_llms_txt_exists_in_getting_started() -> None:
    """llms.txt hardcodes the MCP anchor; a heading rename must not ship a dead
    anchor to agents."""
    source = GENERATE_SCRIPT.read_text(encoding="utf-8")
    anchors = re.findall(r"/docs/getting-started/#([\w-]+)", source)
    assert anchors, "llms.txt no longer links the getting-started MCP anchor"
    page = (ROOT / "site/src/pages/docs/getting-started.astro").read_text(
        encoding="utf-8"
    )
    for anchor in anchors:
        assert f'id="{anchor}"' in page, (
            f'getting-started has no id="{anchor}" for the llms.txt link'
        )


def test_llms_txt_uses_positioning_copy_and_drops_legacy_sentence() -> None:
    """llms.txt carries both canonical paragraphs; the old hardcoded line is gone."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr

        llms = _output(repo_root, "llms.txt")
        assert llms.startswith("# ChunkHound\n")
        assert f"> {POSITIONING['description']}" in llms
        assert POSITIONING["subheadline"] in llms
        assert LEGACY_SENTENCE not in llms


def test_llms_full_strips_frontmatter_and_concatenates_docs() -> None:
    """llms-full.txt is docs Markdown in curated order with frontmatter stripped."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr

        full = _output(repo_root, "llms-full.txt")
        assert f"> {POSITIONING['description']}" in full
        for title, body in DOCS.values():
            assert body in full
            assert f"title: {title}" not in full
        assert (
            full.index("Config body line.")
            < full.index("CLI body line.")
            < full.index("Changelog body line.")
        )


def test_check_mode_detects_drift_without_writing() -> None:
    """--check is non-zero before generating and after tampering, zero when in sync."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)

        assert _run_generate(repo_root, "--check").returncode != 0

        assert _run_generate(repo_root).returncode == 0
        assert _run_generate(repo_root, "--check").returncode == 0

        (repo_root / "site" / "public" / "llms.txt").write_text(
            "tampered", encoding="utf-8"
        )
        tampered = _run_generate(repo_root, "--check")
        assert tampered.returncode != 0
        assert "Drifted" in tampered.stderr
        # Check mode must not repair the drifted file.
        assert _output(repo_root, "llms.txt") == "tampered"


@pytest.mark.parametrize("field", ["description", "subheadline"])
@pytest.mark.parametrize("value", [None, "   "])
def test_missing_or_blank_positioning_field_fails_loudly(
    field: str, value: str | None
) -> None:
    """positioning.json is the single source; absent or blank fields abort the run."""
    positioning = dict(POSITIONING)
    if value is None:
        positioning.pop(field)
    else:
        positioning[field] = value

    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root, positioning)

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert field in result.stderr


def test_real_repo_inputs_generate_cleanly() -> None:
    """The generator succeeds on the real positioning.json and real docs pages,
    not just synthetic fixtures (changelog.md is build-generated → synthetic)."""
    real_positioning = ROOT / "site" / "src" / "lib" / "positioning.json"
    real_docs = ROOT / "site" / "src" / "pages" / "docs"
    canonical = json.loads(real_positioning.read_text(encoding="utf-8"))
    # These docs pages are generated (gitignored); build them the same way
    # prepare:site does, so the test never reads stale or missing copies.
    for script in (
        "scripts/generate_config_docs.py",
        "scripts/generate_cli_reference_docs.py",
    ):
        subprocess.run(
            ["uv", "run", "python", script],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )

    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "lib" / "positioning.json").write_text(
            real_positioning.read_text(encoding="utf-8"), encoding="utf-8"
        )
        for name in ("configuration.md", "cli-reference.md"):
            (repo_root / "site" / "src" / "pages" / "docs" / name).write_text(
                (real_docs / name).read_text(encoding="utf-8"), encoding="utf-8"
            )

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr
        assert canonical["description"] in _output(repo_root, "llms.txt")


def test_missing_positioning_file_fails_loudly() -> None:
    """repo-context.mjs is the single source; a missing file aborts naming it."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "lib" / "positioning.json").unlink()

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert "positioning.json" in result.stderr


def test_missing_docs_dir_fails_loudly() -> None:
    """A missing docs tree aborts naming the absent docs page (not silently)."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        shutil.rmtree(repo_root / "site" / "src" / "pages" / "docs")

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert "Docs page not found" in result.stderr


def test_frontmatter_without_trailing_newline_does_not_leak() -> None:
    """A page whose closing fence has no trailing newline is frontmatter-only:
    emit nothing, never fall back to slicing from index 0 and leaking YAML."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "pages" / "docs" / "configuration.md").write_text(
            "---\ntitle: Configuration\n---", encoding="utf-8"
        )

        result = _run_generate(repo_root)
        assert result.returncode == 0, result.stderr
        full = _output(repo_root, "llms-full.txt")
        assert "title: Configuration" not in full


def test_unterminated_frontmatter_fails_loudly() -> None:
    """A page opening with `---` but never closing it aborts with a clear error
    instead of emitting raw YAML into the agent-facing corpus."""
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = pathlib.Path(tmp)
        _write_fake_repo(repo_root)
        (repo_root / "site" / "src" / "pages" / "docs" / "configuration.md").write_text(
            "---\ntitle: Configuration\n\nbody without a closing fence",
            encoding="utf-8",
        )

        result = _run_generate(repo_root)
        assert result.returncode != 0
        assert "rontmatter" in result.stderr
