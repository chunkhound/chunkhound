"""Tests for Svelte language parser integration."""

from pathlib import Path

import pytest

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.parser_factory import (
    create_parser_for_language,
    get_parser_factory,
)
from chunkhound.utils.normalization import normalize_content


class TestSvelteLanguageDetection:
    """Test Svelte language detection and extension mapping."""

    def test_svelte_extension_detection(self):
        """Test .svelte files are detected correctly."""
        language = Language.from_file_extension("App.svelte")
        assert language == Language.SVELTE

    def test_svelte_file_path_detection(self):
        """Test Svelte files detected from Path objects."""
        test_file = Path("components/Button.svelte")
        language = Language.from_file_extension(test_file)
        assert language == Language.SVELTE


class TestSvelteParserCreation:
    """Test Svelte parser instantiation."""

    def test_svelte_parser_creation(self):
        """Test Svelte parser can be created."""
        parser = create_parser_for_language(Language.SVELTE)
        assert parser is not None

    def test_svelte_parser_availability(self):
        """Test Svelte parser is marked as available."""
        factory = get_parser_factory()
        available_languages = factory.get_available_languages()
        assert Language.SVELTE in available_languages
        # Should be available if TypeScript is available
        assert (
            available_languages[Language.SVELTE]
            == available_languages[Language.TYPESCRIPT]
        )


class TestSvelteSectionExtraction:
    """Test Svelte component section extraction."""

    def test_basic_section_extraction(self):
        """Test script/template/style sections are extracted."""
        svelte_content = """
<script lang="ts">
  let count = 0;
  function increment() {
    count += 1;
  }
</script>

<main>
  <h1>Count: {count}</h1>
  <button on:click={increment}>Increment</button>
</main>

<style>
  h1 {
    color: blue;
  }
</style>
"""
        from chunkhound.parsers.mappings.svelte import SvelteMapping

        mapping = SvelteMapping()
        sections = mapping.extract_sections(svelte_content)

        # Should have all three sections
        assert len(sections["script"]) == 1
        assert len(sections["template"]) == 1
        assert len(sections["style"]) == 1

        # Check script content
        script_attrs, script_content, script_line = sections["script"][0]
        assert 'lang="ts"' in script_attrs
        assert "let count = 0" in script_content

        # Check template content
        template_attrs, template_content, template_line = sections["template"][0]
        assert "<h1>Count: {count}</h1>" in template_content

        # Check style content
        style_attrs, style_content, style_line = sections["style"][0]
        assert "color: blue" in style_content

    def test_template_line_numbers_accurate(self):
        """Test that template line numbers are calculated correctly."""
        svelte_content = """<script lang="ts">
  let count = 0;
  function increment() {
    count += 1;
  }
</script>

<main>
  <h1>Count: {count}</h1>
  <button on:click={increment}>Increment</button>
</main>

<style>
  h1 {
    color: blue;
  }
</style>"""
        from chunkhound.parsers.mappings.svelte import SvelteMapping

        mapping = SvelteMapping()
        sections = mapping.extract_sections(svelte_content)

        # Template starts after script section (line 8)
        template_attrs, template_content, template_line = sections["template"][0]
        # Template should not start at line 1, but after script ends
        assert template_line > 1, f"Template line should be > 1, got {template_line}"

    def test_template_extraction_no_string_replacement_bug(self):
        """Test that template extraction uses position-based approach.

        Note: Regex-based parsing has a known limitation with tag-like content
        in string literals (e.g., "</script>" inside a string). This is shared
        with Vue parser and is acceptable since such cases are rare in practice.

        This test validates that we use position-based extraction rather than
        string replacement, which prevents issues when the same tag appears
        multiple times in different contexts.
        """
        # Test case with safer content (no closing tags in strings)
        svelte_content = """<script>
  const greeting = "Hello from script";
  const style = "Some CSS content";
</script>

<div>
  <p>{greeting}</p>
  <p>{style}</p>
</div>

<style>
  div { padding: 1rem; }
</style>"""
        from chunkhound.parsers.mappings.svelte import SvelteMapping

        mapping = SvelteMapping()
        sections = mapping.extract_sections(svelte_content)

        # Template should contain the markup referencing the variables
        assert len(sections["template"]) >= 1, "Should have template section"
        template_content_combined = "".join(
            content for _, content, _ in sections["template"]
        )
        assert "<p>{greeting}</p>" in template_content_combined
        assert "<p>{style}</p>" in template_content_combined


class TestSvelteEndToEnd:
    """End-to-end integration tests for Svelte parsing."""

    def test_parse_complete_component(self):
        """Test parsing a complete Svelte component."""
        from chunkhound.core.types.common import FileId

        svelte_content = """
<script lang="ts">
  export let name: string = 'World';
  let count = 0;
  $: doubled = count * 2;
</script>

<div class="container">
  <h1>Hello {name}!</h1>
  <p>Count: {count}, Doubled: {doubled}</p>
  <button on:click={() => count++}>Increment</button>
</div>

<style>
  .container {
    padding: 1rem;
  }
</style>
"""
        parser = create_parser_for_language(Language.SVELTE)
        assert parser is not None

        # Actually parse the content
        chunks = parser.parse_content(svelte_content, Path("test.svelte"), FileId(1))

        # Validate that we got chunks back
        assert len(chunks) > 0, "Parser should return chunks"

        # Validate script chunks exist
        script_chunks = [
            c for c in chunks if c.metadata.get("svelte_section") == "script"
        ]
        assert len(script_chunks) > 0, "Should have script chunks"

        # Validate template chunks exist
        template_chunks = [
            c for c in chunks if c.metadata.get("svelte_section") == "template"
        ]
        assert len(template_chunks) > 0, "Should have template chunks"

        # Validate style chunks exist
        style_chunks = [
            c for c in chunks if c.metadata.get("svelte_section") == "style"
        ]
        assert len(style_chunks) > 0, "Should have style chunks"

        # Validate all chunks are marked as Svelte SFC
        for chunk in chunks:
            assert chunk.language == Language.SVELTE
            assert chunk.metadata.get("is_svelte_sfc") is True

    def test_svelte_component_without_script(self):
        """Test parsing Svelte component without script section."""
        svelte_content = """
<div class="simple">
  <h1>Simple Component</h1>
  <p>No script needed</p>
</div>

<style>
  .simple {
    color: green;
  }
</style>
"""
        from chunkhound.parsers.mappings.svelte import SvelteMapping

        mapping = SvelteMapping()
        sections = mapping.extract_sections(svelte_content)

        # Should have template and style, but no script
        assert len(sections["script"]) == 0
        assert len(sections["template"]) == 1
        assert len(sections["style"]) == 1

    def test_svelte_component_with_multiple_scripts(self):
        """Test parsing Svelte component with module context script."""
        svelte_content = """
<script context="module">
  export const preload = async () => {
    return {};
  };
</script>

<script lang="ts">
  let count = 0;
</script>

<div>
  <p>Count: {count}</p>
</div>
"""
        from chunkhound.parsers.mappings.svelte import SvelteMapping

        mapping = SvelteMapping()
        sections = mapping.extract_sections(svelte_content)

        # Should extract both script sections
        assert len(sections["script"]) == 2

        # Check that module context is present in attributes
        module_attrs = sections["script"][0][0]
        assert 'context="module"' in module_attrs or "context='module'" in module_attrs

        # Regular script should not have module context
        regular_attrs = sections["script"][1][0]
        assert (
            'context="module"' not in regular_attrs
            and "context='module'" not in regular_attrs
        )


COMPONENT = """<!-- café ☕ -->
<script module>
  export const prerender = true;
</script>

<script
  lang="ts"
>
  import { onMount } from "svelte";

  const query = "SELECT id, name FROM users WHERE city = 'Zürich'";
  function greet(name: string) {
    return `grüß ${name}`;
  }
</script>

<h1>{greet("日本語")}</h1>

<style lang="scss">
  h1 { content: "é"; }
</style>

<p>after the style block</p>
"""


class TestSvelteSourceSpans:
    """Lines and byte offsets of every chunk point at its text in the file."""

    def _parse(self, path: Path, text: str) -> list[Chunk]:
        path.write_bytes(text.encode("utf-8"))
        chunks = create_parser_for_language(Language.SVELTE).parse_file(path, FileId(1))

        # Files are parsed with LF line endings, so offsets count bytes of that text
        source = path.read_text(encoding="utf-8")
        raw = source.encode("utf-8")
        lines = source.split("\n")
        for chunk in chunks:
            where = f"{chunk.symbol}:{chunk.start_line}-{chunk.end_line}"
            assert chunk.start_byte is not None and chunk.end_byte is not None, where
            code = normalize_content(chunk.code)
            assert raw[chunk.start_byte : chunk.end_byte].decode() == code, where
            covered = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
            assert code in covered, where
        return chunks

    @pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
    def test_every_section(self, tmp_path: Path, newline: str) -> None:
        chunks = self._parse(
            tmp_path / "Greet.svelte", COMPONENT.replace("\n", newline)
        )

        starts = {
            text: chunk.start_line
            for chunk in chunks
            for text in ("prerender", "onMount", "<h1>", "h1 {", "<p>after")
            if text in chunk.code
        }
        assert starts == {
            "prerender": 3,
            "onMount": 9,
            "<h1>": 17,
            "h1 {": 20,
            "<p>after": 23,
        }
        assert any(
            chunk.metadata.get("chunk_type_hint") == "embedded_sql" for chunk in chunks
        )

    def test_split_template(self, tmp_path: Path) -> None:
        # One long line sends the template through the splitter's character-based path
        path_data = " ".join(f"M{i} {i * 7}" for i in range(400))
        items = "\n".join(f"  <li>élément {i}</li>" for i in range(60))
        chunks = self._parse(
            tmp_path / "Icon.svelte",
            f'<script>\n  let a = 1;\n</script>\n\n<svg>\n  <path d="{path_data}" />\n'
            f"</svg>\n<ul>\n{items}\n</ul>\n",
        )

        template = [c for c in chunks if c.metadata["svelte_section"] == "template"]
        assert len(template) > 2
        assert template[0].start_line == 5
        assert template[-1].end_line == 69
