"""Tests for Vue template directive parsing."""

from pathlib import Path

import pytest

from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.mappings.vue_template import VueTemplateMapping
from chunkhound.parsers.universal_engine import UniversalConcept
from chunkhound.parsers.vue_parser import VueParser


class TestVueTemplateMapping:
    """Test VueTemplateMapping directive query and extraction."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mapping = VueTemplateMapping()

    def test_initialization(self):
        """Test VueTemplateMapping initialization."""
        assert self.mapping.language == Language.VUE

    def test_get_query_for_concept_definition(self):
        """Test getting query for DEFINITION concept."""
        query = self.mapping.get_query_for_concept(UniversalConcept.DEFINITION)
        assert query is not None
        assert "directive_attribute" in query
        assert "interpolation" in query
        # Note: Specific directive types are now handled in extraction logic,
        # not in the query itself, due to tree-sitter grammar changes

    def test_get_query_for_concept_block(self):
        """Test getting query for BLOCK concept."""
        query = self.mapping.get_query_for_concept(UniversalConcept.BLOCK)
        assert query is not None
        assert "element" in query

    def test_get_query_for_concept_comment(self):
        """Test getting query for COMMENT concept."""
        query = self.mapping.get_query_for_concept(UniversalConcept.COMMENT)
        assert query is not None
        assert "comment" in query

    def test_get_query_for_concept_structure(self):
        """Test getting query for STRUCTURE concept."""
        query = self.mapping.get_query_for_concept(UniversalConcept.STRUCTURE)
        # Components are handled in DEFINITION query, so STRUCTURE may be empty
        assert query is not None
        # STRUCTURE query is now empty since components moved to DEFINITION
        assert query == ""


class TestVueParserTemplateDirectives:
    """Test VueParser with template directive extraction."""

    def setup_method(self):
        """Set up test fixtures."""
        self.parser = VueParser()
        self.fixture_path = (
            Path(__file__).parent / "fixtures" / "vue" / "template_directives.vue"
        )

    def test_fixture_exists(self):
        """Test that the fixture file exists."""
        assert self.fixture_path.exists(), f"Fixture not found: {self.fixture_path}"

    def test_parse_vue_with_directives(self):
        """Test parsing Vue file with template directives."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Both script and template sections contribute chunks
        sections = {c.metadata.get("vue_section") for c in chunks}
        assert {"script", "template"} <= sections

        script_chunks = [c for c in chunks if c.metadata.get("vue_section") == "script"]
        assert "increment" in {c.symbol for c in script_chunks}

        template_chunks = [
            c for c in chunks if c.metadata.get("vue_section") == "template"
        ]
        directive_types = {c.metadata.get("directive_type") for c in template_chunks}
        assert {"v-if", "v-for", "event_handler", "component_usage"} <= directive_types

    def test_parse_v_if_directive(self):
        """Test extraction of v-if directives."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find v-if directive chunks
        vif_chunks = [
            c
            for c in chunks
            if c.metadata.get("directive_type") == "v-if"
            or c.metadata.get("directive_type") == "v-else-if"
        ]

        # Both v-if conditions from the fixture are extracted verbatim
        conditions = {c.metadata.get("condition") for c in vif_chunks}
        assert conditions == {
            "isLoggedIn",
            "user.isAdmin && user.permissions.includes('write')",
        }

    def test_parse_v_for_directive(self):
        """Test extraction of v-for directives."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find v-for directive chunks
        vfor_chunks = [c for c in chunks if c.metadata.get("directive_type") == "v-for"]

        # Both loop expressions from the fixture are extracted verbatim
        loop_expressions = {c.metadata.get("loop_expression") for c in vfor_chunks}
        assert loop_expressions == {"item in items", "(item, index) in products"}

    def test_parse_event_handlers(self):
        """Test extraction of event handlers (@click, @submit, etc.)."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find event handler chunks
        event_chunks = [
            c for c in chunks if c.metadata.get("directive_type") == "event_handler"
        ]

        # The fixture's @click handlers are extracted with their event name
        event_names = [c.metadata.get("event_name") for c in event_chunks]
        assert event_names == ["click", "click"]

    def test_parse_property_bindings(self):
        """Test extraction of property bindings (:prop, v-bind)."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find property binding chunks
        bind_chunks = [
            c for c in chunks if c.metadata.get("directive_type") == "property_binding"
        ]

        # Bound property names from the fixture are extracted
        property_names = {c.metadata.get("property_name") for c in bind_chunks}
        assert property_names == {"user", "src", "alt", "key"}

    def test_parse_v_model(self):
        """Test extraction of v-model (two-way binding) including modifiers."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find v-model chunks
        vmodel_chunks = [
            c for c in chunks if c.metadata.get("directive_type") == "v-model"
        ]

        assert [c.metadata.get("model_binding") for c in vmodel_chunks] == ["message"]

        # Check plain v-model="message" (present in fixture)
        plain_vmodel = [
            c for c in vmodel_chunks if c.metadata.get("model_binding") == "message"
        ]
        assert len(plain_vmodel) == 1
        assert plain_vmodel[0].metadata.get("modifiers") == []
        assert "script_references" in plain_vmodel[0].metadata
        assert "message" in plain_vmodel[0].metadata["script_references"]

    def test_parse_component_usage(self):
        """Test extraction of component usage (PascalCase tags)."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find component usage chunks
        component_chunks = [
            c for c in chunks if c.metadata.get("directive_type") == "component_usage"
        ]

        # All three PascalCase components in the fixture are extracted
        component_names = {c.metadata.get("component_name") for c in component_chunks}
        assert component_names == {"UserProfile", "BaseButton", "Modal"}

    def test_parse_interpolations(self):
        """Test extraction of interpolations ({{ variable }})."""
        if not self.fixture_path.exists():
            pytest.skip("Fixture file not found")

        chunks = self.parser.parse_file(self.fixture_path, FileId(1))

        # Find interpolation chunks
        interp_chunks = [
            c for c in chunks if c.metadata.get("directive_type") == "interpolation"
        ]

        # Interpolation expressions from the fixture are extracted verbatim, also
        # when two of them share a line
        expressions = {
            c.metadata.get("interpolation_expression") for c in interp_chunks
        }
        assert expressions == {
            "userName",
            "item.name",
            "item.price",
            "count",
            "item.title",
        }

    def test_parse_simple_template(self):
        """Test parsing a simple template with basic directives."""
        simple_vue = """<template>
  <div v-if="show">
    <p>{{ message }}</p>
    <button @click="handleClick">Click me</button>
  </div>
</template>

<script setup>
const show = ref(true)
const message = ref('Hello')
const handleClick = () => console.log('clicked')
</script>"""

        chunks = self.parser.parse_content(simple_vue)

        # Both sections are present, with the named script symbol and
        # the v-if condition / interpolation from the template
        sections = {c.metadata.get("vue_section") for c in chunks}
        assert sections == {"script", "template"}
        assert "handleClick" in {c.symbol for c in chunks}
        conditions = {
            c.metadata.get("condition")
            for c in chunks
            if c.metadata.get("directive_type") == "v-if"
        }
        assert conditions == {"show"}
        expressions = {
            c.metadata.get("interpolation_expression")
            for c in chunks
            if c.metadata.get("directive_type") == "interpolation"
        }
        assert expressions == {"message"}

    def test_fallback_to_text_block(self):
        """Test fallback to simple text block if tree-sitter parsing fails."""
        # Create a parser without template parser (simulating failure)
        parser = VueParser()
        # Force template parser to None to test fallback
        parser.template_parser = None

        simple_vue = """<template>
  <div>{{ message }}</div>
</template>

<script setup>
const message = ref('Hello')
</script>"""

        chunks = parser.parse_content(simple_vue)

        # Fallback yields one template text block carrying the raw markup
        template_chunks = [
            c for c in chunks if c.metadata.get("vue_section") == "template"
        ]
        assert [c.symbol for c in template_chunks] == ["vue_template"]
        assert "{{ message }}" in template_chunks[0].code
        assert [c.symbol for c in chunks] == ["message", "vue_template"]


class TestVueTemplateMetadata:
    """Test metadata extraction for Vue template directives."""

    def setup_method(self):
        """Set up test fixtures."""
        self.parser = VueParser()

    def test_conditional_directive_metadata(self):
        """Test metadata extraction for conditional directives."""
        vue_content = """<template>
  <div v-if="isActive">Active</div>
  <div v-else-if="isLoading">Loading</div>
</template>

<script setup>
const isActive = ref(true)
const isLoading = ref(false)
</script>"""

        chunks = self.parser.parse_content(vue_content)
        template_chunks = [
            c for c in chunks if c.metadata.get("vue_section") == "template"
        ]

        # Check that conditional directives are properly extracted
        assert any(
            chunk.metadata.get("directive_type") in ["v-if", "v-else-if"]
            for chunk in template_chunks
        )

    def test_loop_directive_metadata(self):
        """Test metadata extraction for loop directives."""
        vue_content = """<template>
  <ul>
    <li v-for="item in items" :key="item.id">{{ item.name }}</li>
  </ul>
</template>

<script setup>
const items = ref([{ id: 1, name: 'Item 1' }])
</script>"""

        chunks = self.parser.parse_content(vue_content)
        template_chunks = [
            c for c in chunks if c.metadata.get("vue_section") == "template"
        ]

        # Check that v-for directive is properly extracted
        assert any(
            chunk.metadata.get("directive_type") == "v-for" for chunk in template_chunks
        )
        # Check that loop metadata is extracted
        vfor_chunks = [
            chunk
            for chunk in template_chunks
            if chunk.metadata.get("directive_type") == "v-for"
        ]
        for chunk in vfor_chunks:
            assert "loop_expression" in chunk.metadata
            assert "items" in chunk.metadata["loop_expression"]

    def test_all_chunks_have_vue_metadata(self):
        """Test that all template chunks have vue-specific metadata."""
        vue_content = """<template>
  <div>
    <p>{{ message }}</p>
  </div>
</template>

<script setup>
const message = ref('Hello')
</script>"""

        chunks = self.parser.parse_content(vue_content)

        # All chunks should have is_vue_sfc metadata
        for chunk in chunks:
            assert chunk.metadata.get("is_vue_sfc") is True
            assert chunk.metadata.get("vue_section") in ["script", "template", None]

    def test_v_else_directive_metadata(self):
        """Test metadata extraction for bare v-else directives."""
        vue_content = """<template>
  <div v-if="condition">Content</div>
  <div v-else>Else content</div>
</template>

<script setup>
const condition = ref(true)
</script>"""

        chunks = self.parser.parse_content(vue_content)
        template_chunks = [
            c for c in chunks if c.metadata.get("vue_section") == "template"
        ]

        # Check that v-else directive is properly extracted
        assert any(
            chunk.metadata.get("directive_type") == "v-else"
            for chunk in template_chunks
        )
        # Check that v-else chunk has deterministic name (not "unnamed")
        v_else_chunks = [
            chunk
            for chunk in template_chunks
            if chunk.metadata.get("directive_type") == "v-else"
        ]
        for chunk in v_else_chunks:
            assert chunk.symbol != "unnamed"
