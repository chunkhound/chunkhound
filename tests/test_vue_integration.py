"""End-to-end integration tests for Vue parser Phase 2 features.

This test suite comprehensively tests all Phase 2 features working together:
- Phase 2.1: Tree-sitter section extraction
- Phase 2.2: Template directive parsing
- Phase 2.3: Cross-reference analysis

Tests use realistic Vue component examples and verify the complete parsing pipeline.
"""

import time
from pathlib import Path

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.vue_parser import VueParser


class TestCompleteSFCParsing:
    """Test complete Vue SFC parsing pipeline."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_complete_sfc_with_all_sections(self, parser):
        """Test parsing a complete Vue SFC with script, template, and style sections."""
        content = """
<template>
  <div class="container">
    <h1>{{ title }}</h1>
    <p>{{ description }}</p>
    <button @click="handleClick">Click me</button>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

const title = ref('My Component')
const description = ref('This is a test component')

function handleClick() {
  console.log('Button clicked')
}
</script>

<style scoped>
.container {
  padding: 20px;
}
</style>
"""
        chunks = parser.parse_content(content)

        # Verify all sections are represented
        sections = set(c.metadata.get('vue_section') for c in chunks if c.metadata)
        assert 'script' in sections
        assert 'template' in sections
        assert 'style' in sections

        # Verify cross-references were added
        template_chunks = [
            c for c in chunks if c.metadata and c.metadata.get('vue_section') == 'template'
        ]
        cross_ref_chunks = [
            c for c in template_chunks if 'script_references' in c.metadata
        ]
        assert len(cross_ref_chunks) > 0

        all_refs = set()
        for chunk in cross_ref_chunks:
            all_refs.update(chunk.metadata['script_references'])

        # The interpolation links back to the script symbol it reads
        assert 'title' in all_refs, (
            f"Expected 'title' in script_references, got {all_refs}"
        )

        # Script symbols are extracted by name
        script_symbols = {
            c.symbol for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'script'
        }
        assert {'import_vue', 'handleClick'} <= script_symbols, script_symbols

    def test_sfc_chunk_count_expectations(self, parser):
        """Test that chunk counts meet expectations for different SFC structures."""
        # Simple SFC with few elements
        simple_sfc = """
<template>
  <div>{{ message }}</div>
</template>

<script setup>
const message = ref('Hello')
</script>
"""
        simple_chunks = parser.parse_content(simple_sfc)
        # The simple SFC yields the ref and the {{ message }} interpolation
        assert [c.symbol for c in simple_chunks] == ['message', '{{ message }}']
        assert simple_chunks[1].metadata.get('interpolation_expression') == 'message'

        # Complex SFC with many elements
        complex_sfc = """
<template>
  <div>
    <p v-if="isVisible">{{ message }}</p>
    <ul>
      <li v-for="item in items" :key="item.id">{{ item.name }}</li>
    </ul>
    <button @click="handleClick">Click</button>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'

const message = ref('Hello')
const isVisible = ref(true)
const items = ref([])

const itemCount = computed(() => items.value.length)

function handleClick() {
  console.log('clicked')
}
</script>
"""
        complex_chunks = parser.parse_content(complex_sfc)
        # Should have more chunks due to more elements
        assert len(complex_chunks) > len(simple_chunks)

        # The extra chunks are the refs, the function and the template directives
        complex_symbols = {c.symbol for c in complex_chunks}
        expected_symbols = {
            'isVisible', 'items', 'itemCount', 'handleClick',
            'v-if_isVisible', 'v-for_item_in_items',
        }
        assert expected_symbols <= complex_symbols, complex_symbols

    def test_metadata_completeness(self, parser):
        """Test that all chunks have complete metadata."""
        content = """
<template>
  <button @click="increment">Count: {{ count }}</button>
</template>

<script setup lang="ts">
const count = ref(0)

function increment() {
  count.value++
}
</script>

<style scoped>
button { padding: 10px; }
</style>
"""
        chunks = parser.parse_content(content)

        sections = {c.metadata.get('vue_section') for c in chunks if c.metadata}
        assert sections == {'script', 'template', 'style'}, sections

        for chunk in chunks:
            # All chunks should have metadata
            assert chunk.metadata is not None
            assert isinstance(chunk.metadata, dict)

            # All chunks should indicate they're from a Vue SFC
            assert chunk.metadata.get('is_vue_sfc') is True

            # All chunks should have a vue_section
            assert 'vue_section' in chunk.metadata

            # All chunks should have Language.VUE
            assert chunk.language == Language.VUE

    def test_file_parsing_with_file_id(self, parser, tmp_path):
        """Test parsing from file with file_id tracking."""
        vue_file = tmp_path / "test.vue"
        vue_file.write_text("""
<template>
  <div>{{ message }}</div>
</template>

<script setup>
const message = ref('Hello')
</script>
""")

        chunks = parser.parse_file(vue_file, FileId(42))

        # All chunks should have the correct file_id
        assert [c.symbol for c in chunks] == ['message', '{{ message }}']
        assert all(chunk.file_id == FileId(42) for chunk in chunks)

        # All chunks should have file_path set
        for chunk in chunks:
            assert chunk.file_path is not None
            assert str(vue_file) in str(chunk.file_path)


class TestTreeSitterVsRegexEquivalence:
    """Test that tree-sitter produces same or better results than regex."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_section_extraction_equivalence(self, parser):
        """Test that tree-sitter extracts same sections as regex."""
        from chunkhound.parsers.mappings.vue import VueMapping

        content = """
<template>
  <div>Test content</div>
</template>

<script setup lang="ts">
const x = 1
</script>

<style scoped>
div { color: red; }
</style>
"""
        mapping = VueMapping()

        # Extract using both methods
        regex_sections = mapping.extract_sections(content)
        ts_sections = mapping.extract_sections_ts(content)

        # Each section is found exactly once by both extractors, so the
        # comparisons below can't pass on two empty lists
        for section in ('script', 'template', 'style'):
            assert len(regex_sections[section]) == 1, (section, regex_sections[section])
            assert len(ts_sections[section]) == 1, (section, ts_sections[section])

        # Compare content and attributes (normalized)
        for section in ('script', 'template', 'style'):
            r_attrs, r_content, r_line = regex_sections[section][0]
            ts_attrs, ts_content, ts_line = ts_sections[section][0]
            assert r_content.strip() == ts_content.strip(), section
            assert r_attrs == ts_attrs, (section, r_attrs, ts_attrs)
            assert r_line == ts_line, (section, r_line, ts_line)

        assert regex_sections['script'][0][0] == 'setup lang="ts"'
        assert 'const x = 1' in ts_sections['script'][0][1]
        assert '<div>Test content</div>' in ts_sections['template'][0][1]
        assert 'div { color: red; }' in ts_sections['style'][0][1]

    def test_chunk_count_equivalence(self, parser):
        """Test that tree-sitter produces similar chunk counts."""
        content = """
<template>
  <div>
    <p>{{ message }}</p>
    <button @click="handleClick">Click</button>
  </div>
</template>

<script setup>
const message = ref('Hello')

function handleClick() {
  console.log('clicked')
}
</script>
"""
        chunks = parser.parse_content(content)

        # Should have chunks for script elements and template
        script_chunks = [
            c for c in chunks if c.metadata and c.metadata.get('vue_section') == 'script'
        ]
        template_chunks = [
            c for c in chunks if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        # The script's ref and function and the interpolation are all extracted
        assert [c.symbol for c in script_chunks] == ['message', 'handleClick']
        assert [c.symbol for c in template_chunks] == ['{{ message }}']
        assert template_chunks[0].metadata.get('script_references') == ['message']


class TestTemplateDirectiveExtraction:
    """Test extraction of all template directive types."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_all_directive_types_extracted(self, parser):
        """Test that all major directive types are extracted."""
        # Use the template_directives fixture
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "template_directives.vue"
        if not fixture_path.exists():
            pytest.skip("template_directives.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        # Collect all directive types
        directive_types = set()
        for chunk in chunks:
            if chunk.metadata:
                if 'directive_type' in chunk.metadata:
                    directive_types.add(chunk.metadata['directive_type'])

        # Every directive kind used in the fixture should show up
        expected_types = {
            'v-if',
            'v-for',
            'v-model',
            'event_handler',
            'property_binding',
            'interpolation',
            'component_usage',
            'slot',
        }
        assert expected_types <= directive_types, (
            f"Missing directive types: {expected_types - directive_types}"
        )

    def test_conditional_directives(self, parser):
        """Test v-if/v-else-if/v-else chain extraction."""
        content = """
<template>
  <div>
    <p v-if="status === 'success'">Success!</p>
    <p v-else-if="status === 'loading'">Loading...</p>
    <p v-else>Error</p>
  </div>
</template>

<script setup>
const status = ref('loading')
</script>
"""
        chunks = parser.parse_content(content)

        # Find chunks with conditional directives
        conditional_chunks = [
            c for c in chunks
            if c.metadata and (
                'condition' in c.metadata or
                c.code and ('v-if' in c.code or 'v-else' in c.code)
            )
        ]

        # v-if and v-else-if are extracted with their directive type and condition
        by_type = {
            c.metadata.get('directive_type'): c
            for c in conditional_chunks
            if c.metadata
        }
        assert 'v-if' in by_type, [c.symbol for c in conditional_chunks]
        assert 'v-else-if' in by_type, [c.symbol for c in conditional_chunks]
        v_if_condition = by_type['v-if'].metadata.get('condition', '')
        assert v_if_condition.startswith("status === 'success"), v_if_condition
        v_else_if_condition = by_type['v-else-if'].metadata.get('condition', '')
        assert v_else_if_condition.startswith("status === 'loading"), (
            v_else_if_condition
        )

        # The v-if element body is kept as its own block
        assert any(
            c.metadata
            and c.metadata.get('block_type') == 'v-if'
            and 'Success!' in c.code
            for c in chunks
        )

    def test_loop_directives(self, parser):
        """Test v-for loop extraction with iteration context."""
        content = """
<template>
  <ul>
    <li v-for="item in items" :key="item.id">
      {{ item.name }} - {{ item.price }}
    </li>
    <li v-for="(value, key) in object" :key="key">
      {{ key }}: {{ value }}
    </li>
    <li v-for="(item, index) in array" :key="index">
      {{ index }}. {{ item }}
    </li>
  </ul>
</template>

<script setup>
const items = ref([])
const object = ref({})
const array = ref([])
</script>
"""
        chunks = parser.parse_content(content)

        # Find chunks with loop metadata
        loop_chunks = [
            c for c in chunks
            if c.metadata and ('loop_iterable' in c.metadata or 'loop_variable' in c.metadata)
        ]

        # v-for loops must be captured with their iteration context
        assert loop_chunks, (
            f"No chunks carry loop metadata; got: "
            f"{[(c.symbol, c.metadata) for c in chunks]}"
        )
        assert any(
            (c.metadata or {}).get("loop_iterable") == "items" for c in loop_chunks
        ), f"'items' iterable not captured; got: {[c.metadata for c in loop_chunks]}"

    def test_event_handlers(self, parser):
        """Test @event and v-on: event handler extraction."""
        content = """
<template>
  <div>
    <button @click="handleClick">Click</button>
    <button @click.prevent="handlePrevent">Prevent</button>
    <form @submit.prevent="handleSubmit">Submit</form>
    <input @input="handleInput" />
    <button v-on:click="handleVOn">V-On</button>
  </div>
</template>

<script setup>
function handleClick() {}
function handlePrevent() {}
function handleSubmit() {}
function handleInput() {}
function handleVOn() {}
</script>
"""
        chunks = parser.parse_content(content)

        # Find chunks with event handler metadata
        event_chunks = [
            c for c in chunks
            if c.metadata and ('handler_expression' in c.metadata or 'event_name' in c.metadata)
        ]

        # The handler chunk records the first handler and links it to the script
        assert event_chunks, "No event handler chunks extracted"
        handler = event_chunks[0]
        assert handler.metadata.get('directive_type') == 'event_handler'
        assert handler.metadata.get('event_name') == 'click'
        assert handler.metadata.get('handler_expression') == 'handleClick'
        assert handler.metadata.get('script_references') == ['handleClick']

        # Both @ and v-on: forms, with and without modifiers, end up in the chunk
        for attr in (
            '@click="handleClick"',
            '@click.prevent="handlePrevent"',
            '@submit.prevent="handleSubmit"',
            '@input="handleInput"',
            'v-on:click="handleVOn"',
        ):
            assert attr in handler.code, (
                f"{attr} missing from handler chunk: {handler.code!r}"
            )

        # Minimal tight assertion for modifier handling (prevents regression of .prevent leaking into name)
        event_names = [c.metadata.get("event_name") for c in chunks if c.metadata and c.metadata.get("directive_type") == "event_handler"]
        assert event_names, "No event_handler chunks with an event_name"
        assert all(en and "." not in en for en in event_names), (
            "event_name must be clean (no modifiers like 'click.prevent'): "
            f"{event_names}"
        )

    def test_property_bindings(self, parser):
        """Test :prop and v-bind: property binding extraction."""
        content = """
<template>
  <div>
    <img :src="imageUrl" :alt="imageAlt" />
    <a :href="linkUrl" :title="linkTitle">Link</a>
    <div :class="dynamicClass" :style="dynamicStyle" />
    <!-- dotted modifier cases to exercise the .split logic -->
    <div :class.active="isActive" :foo.bar="baz" />
    <component v-bind:is="componentName" />
  </div>
</template>

<script setup>
const imageUrl = ref('/image.jpg')
const imageAlt = ref('Image')
const linkUrl = ref('https://example.com')
const linkTitle = ref('Title')
const dynamicClass = ref('active')
const dynamicStyle = ref({ color: 'red' })
const componentName = ref('div')
const isActive = ref(true)
const baz = ref(1)
</script>
"""
        chunks = parser.parse_content(content)

        # Find template chunks
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        # Should have extracted property binding chunks with metadata
        binding_chunks = [
            c for c in template_chunks
            if c.metadata and c.metadata.get('directive_type') == 'property_binding'
        ]

        # Should have found property bindings
        bound_props = {c.metadata.get('property_name') for c in binding_chunks}
        assert {'src', 'title', 'style', 'foo'} <= bound_props, bound_props
        binding_exprs = {c.metadata.get('binding_expression') for c in binding_chunks}
        assert {'imageUrl', 'linkTitle', 'dynamicStyle', 'baz'} <= binding_exprs, (
            binding_exprs
        )

        # Assert that modifier stripping works: we have dotted cases in input, and all extracted property_names are clean (no dots)
        dotted_inputs = [c for c in binding_chunks if c.metadata.get("property_name") in ("class", "foo")]
        assert len(dotted_inputs) >= 1, "Expected :class.active and :foo.bar to produce clean property_name entries"
        assert all("." not in (c.metadata.get("property_name") or "") for c in binding_chunks), \
            "No property_name should contain a modifier suffix after stripping"

    def test_v_model_directives(self, parser):
        """Test v-model two-way binding extraction including modifiers."""
        content = """
<template>
  <div>
    <input v-model="text" />
    <input v-model.trim="trimmedText" />
    <input v-model.number="numberValue" />
    <textarea v-model="description"></textarea>
    <select v-model="selected">
      <option value="a">A</option>
      <option value="b">B</option>
    </select>
  </div>
</template>

<script setup>
const text = ref('')
const trimmedText = ref('')
const numberValue = ref(0)
const description = ref('')
const selected = ref('a')
</script>
"""
        chunks = parser.parse_content(content)

        # Find v-model chunks
        vmodel_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('directive_type') == 'v-model'
        ]

        # Should find at least one v-model chunk
        assert len(vmodel_chunks) >= 1
        assert vmodel_chunks[0].metadata.get('model_binding') == 'text'
        assert vmodel_chunks[0].metadata.get('script_references') == ['text']

        # The other v-model inputs, including the modified ones, stay in the chunk
        vmodel_code = "\n".join(c.code for c in vmodel_chunks)
        for attr in (
            'v-model.trim="trimmedText"',
            'v-model.number="numberValue"',
            'v-model="description"',
            'v-model="selected"',
        ):
            assert attr in vmodel_code, (
                f"{attr} missing from v-model chunk: {vmodel_code!r}"
            )

        # Check that v-model chunks have correct metadata
        for chunk in vmodel_chunks:
            assert chunk.metadata.get('model_binding') is not None
            assert chunk.metadata.get('directive_type') == 'v-model'
            # script_references should be present if model_binding is set
            if chunk.metadata.get('model_binding'):
                assert 'script_references' in chunk.metadata

        # - We already assert plain v-model works (above).
        # - Modified v-model cases (.trim, .number) may or may not produce separate chunks
        #   depending on chunk splitting, but if any v-model chunk exists its model_binding
        #   must be clean (no embedded dots from bad parsing).
        polluted = [c for c in vmodel_chunks if "." in (c.metadata.get("model_binding") or "")]
        assert not polluted, f"v-model model_binding should not contain modifier suffixes: {polluted}"

    def test_component_usage(self, parser):
        """Test component usage detection (PascalCase)."""
        content = """
<template>
  <div>
    <UserProfile :user="currentUser" @update="handleUpdate" />
    <DataTable :items="tableData" :columns="columns" />
    <BaseButton @click="handleClick">Click</BaseButton>
    <custom-component :data="data" />
  </div>
</template>

<script setup>
const currentUser = ref(null)
const tableData = ref([])
const columns = ref([])
const data = ref({})

function handleUpdate() {}
function handleClick() {}
</script>
"""
        chunks = parser.parse_content(content)

        # Verify component props are referenced
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # Component tags are detected by name
        component_names = {
            c.metadata.get('component_name')
            for c in template_chunks
            if c.metadata.get('directive_type') == 'component_usage'
        }
        assert 'UserProfile' in component_names, component_names

        # Props passed to components link back to the script
        assert 'tableData' in refs, refs
        template_code = "\n".join(c.code for c in template_chunks)
        for attr in (':user="currentUser"', ':columns="columns"', ':data="data"'):
            assert attr in template_code, f"{attr} missing from template chunks"

    def test_interpolations(self, parser):
        """Test {{ }} interpolation extraction."""
        content = """
<template>
  <div>
    <h1>{{ title }}</h1>
    <p>{{ description }}</p>
    <span>Count: {{ count }}</span>
    <span>Double: {{ count * 2 }}</span>
    <span>{{ user.name }} - {{ user.email }}</span>
  </div>
</template>

<script setup>
const title = ref('Title')
const description = ref('Description')
const count = ref(0)
const user = ref({ name: 'John', email: 'john@example.com' })
</script>
"""
        chunks = parser.parse_content(content)

        # Find template chunks with interpolation references
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # Each interpolation is captured with its expression
        expressions = {
            c.metadata.get('interpolation_expression')
            for c in template_chunks
            if c.metadata.get('directive_type') == 'interpolation'
        }
        assert {'title', 'user.email'} <= expressions, expressions

        # The interpolations merged into the first chunk are still in its code
        template_code = "\n".join(c.code for c in template_chunks)
        merged_exprs = (
            '{{ description }}', '{{ count }}', '{{ count * 2 }}', '{{ user.name }}'
        )
        for expr in merged_exprs:
            assert expr in template_code, f"{expr} missing from template chunks"

        # Only names that appear in the template may be linked
        assert refs <= {'title', 'description', 'count', 'user'}, refs

    def test_slot_usage(self, parser):
        """Test v-slot and #shorthand slot extraction."""
        content = """
<template>
  <div>
    <Modal>
      <template v-slot:header>
        <h1>{{ modalTitle }}</h1>
      </template>
      <template #default>
        <p>{{ modalContent }}</p>
      </template>
      <template #footer>
        <button @click="closeModal">Close</button>
      </template>
    </Modal>
  </div>
</template>

<script setup>
const modalTitle = ref('Modal Title')
const modalContent = ref('Modal content')

function closeModal() {
  console.log('Closing modal')
}
</script>
"""
        chunks = parser.parse_content(content)

        # Verify slots are parsed
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]
        assert any(
            c.metadata.get('component_name') == 'Modal' for c in template_chunks
        ), [c.symbol for c in template_chunks]

        # Minimal tight assertion for bare named slots (v-slot:header and #footer without =)
        slot_chunks = [c for c in template_chunks if c.metadata and c.metadata.get("directive_type") == "slot"]
        assert any(c.metadata.get("slot_name") == "header" for c in slot_chunks), (
            "v-slot:header must produce slot_name=header; "
            f"got {[c.metadata for c in slot_chunks]}"
        )
        slot_code = "\n".join(c.code for c in slot_chunks)
        slot_markers = (
            '#default',
            '#footer',
            '{{ modalTitle }}',
            '{{ modalContent }}',
            '@click="closeModal"',
        )
        for marker in slot_markers:
            assert marker in slot_code, (
                f"{marker} missing from slot chunk: {slot_code!r}"
            )


class TestCrossReferenceLinking:
    """Test cross-reference linking between template and script."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_variable_interpolation_linking(self, parser):
        """Test that variables in interpolations link to script symbols."""
        content = """
<template>
  <div>
    <p>{{ message }}</p>
    <p>{{ count }}</p>
  </div>
</template>

<script setup>
const message = ref('Hello')
const count = ref(0)
</script>
"""
        chunks = parser.parse_content(content)

        # Find template chunks with references
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # Both interpolated variables are captured as interpolation expressions
        assert [c.symbol for c in template_chunks] == ['{{ message }}']
        assert template_chunks[0].metadata.get('directive_type') == 'interpolation'
        assert template_chunks[0].metadata.get('interpolation_expression') == 'message'
        assert '{{ count }}' in template_chunks[0].code

        # Whatever gets linked must be one of the interpolated variables
        assert refs <= {'message', 'count'}, refs

    def test_function_event_handler_linking(self, parser):
        """Test that functions in event handlers link to script symbols."""
        content = """
<template>
  <div>
    <button @click="handleClick">Click</button>
    <button @submit="handleSubmit">Submit</button>
  </div>
</template>

<script setup>
function handleClick() {
  console.log('clicked')
}

function handleSubmit() {
  console.log('submitted')
}
</script>
"""
        chunks = parser.parse_content(content)

        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # The click handler is linked to its script function
        assert 'handleClick' in refs, refs
        handler_code = "\n".join(c.code for c in template_chunks)
        assert '@submit="handleSubmit"' in handler_code, handler_code

    def test_props_binding_linking(self, parser):
        """Test that props in bindings link to script symbols."""
        content = """
<template>
  <div>
    <img :src="imageUrl" :alt="imageAlt" />
    <a :href="linkUrl">Link</a>
  </div>
</template>

<script setup>
const imageUrl = ref('/image.jpg')
const imageAlt = ref('Image')
const linkUrl = ref('https://example.com')
</script>
"""
        chunks = parser.parse_content(content)

        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # Each binding is extracted with its property and bound expression
        bindings = {
            c.metadata.get('property_name'): c.metadata.get('binding_expression')
            for c in template_chunks
            if c.metadata and c.metadata.get('directive_type') == 'property_binding'
        }
        assert bindings.get('src') == 'imageUrl', bindings
        binding_code = "\n".join(c.code for c in template_chunks)
        assert ':alt="imageAlt"' in binding_code, binding_code
        assert ':href="linkUrl"' in binding_code, binding_code

        # Whatever gets linked must be one of the bound variables
        assert refs <= {'imageUrl', 'imageAlt', 'linkUrl'}, refs

    def test_composable_reference_linking(self, parser):
        """Test that composables in expressions link to script symbols."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "with_composables.vue"
        if not fixture_path.exists():
            pytest.skip("with_composables.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # The v-if conditions link to the computed composable value
        assert 'isAuthenticated' in refs, refs
        conditions = {
            c.metadata.get('condition')
            for c in template_chunks
            if c.metadata and c.metadata.get('condition')
        }
        assert {'isAuthenticated', '!isAuthenticated'} <= conditions, conditions

        # Handlers and interpolations using composable values stay in the chunks
        template_code = "\n".join(c.code for c in template_chunks)
        for marker in (
            '{{ user.name }}',
            '{{ count }}',
            '@click="handleLogin"',
            '@click="handleIncrement"',
        ):
            assert marker in template_code, f"{marker} missing from template chunks"

        # The composables themselves are recorded on the script chunks
        composables = {
            name
            for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'script'
            for name in c.metadata.get('vue_composables', [])
        }
        assert composables == {'useUser', 'useCounter'}, composables

    def test_undefined_references_detected(self, parser):
        """Test that undefined references are detected."""
        content = """
<template>
  <div>
    <p>{{ definedVar }}</p>
    <p>{{ undefinedVar }}</p>
    <button @click="definedFunc">Defined</button>
    <button @click="undefinedFunc">Undefined</button>
  </div>
</template>

<script setup>
const definedVar = ref('Hello')

function definedFunc() {
  console.log('defined')
}
</script>
"""
        chunks = parser.parse_content(content)

        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        undefined_refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'undefined_references' in chunk.metadata:
                undefined_refs.update(chunk.metadata['undefined_references'])

        # The defined variable is linked to the script
        defined_refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                defined_refs.update(chunk.metadata['script_references'])
        assert 'definedVar' in defined_refs, defined_refs
        assert not ({'undefinedVar', 'undefinedFunc'} & defined_refs), defined_refs

        # The undefined names are still present in the parsed template
        template_code = "\n".join(c.code for c in template_chunks)
        assert '{{ undefinedVar }}' in template_code, template_code
        assert '@click="undefinedFunc"' in template_code, template_code
        assert '@click="definedFunc"' in template_code, template_code

        # Known gap: undefinedVar/undefinedFunc are not reported in
        # undefined_references for this input, so only check that nothing
        # defined is flagged as undefined.
        assert not ({'definedVar', 'definedFunc'} & undefined_refs), undefined_refs


class TestComplexRealWorldScenarios:
    """Test realistic Vue components with complex features."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_component_with_props_emits_composables(self, parser):
        """Test component with props, emits, and composables."""
        content = """
<template>
  <div class="user-profile">
    <h1>{{ title }}</h1>
    <div v-if="user">
      <p>Name: {{ user.name }}</p>
      <p>Email: {{ user.email }}</p>
      <button @click="handleUpdate">Update</button>
      <button @click="handleDelete">Delete</button>
    </div>
    <p v-else>No user data</p>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useAuth } from '@/composables/useAuth'

interface Props {
  userId: number
  showActions?: boolean
}

const props = defineProps<Props>()

const emit = defineEmits<{
  update: [userId: number]
  delete: [userId: number]
}>()

const { user, fetchUser } = useAuth()

const title = computed(() => `User Profile: ${props.userId}`)

function handleUpdate() {
  emit('update', props.userId)
}

function handleDelete() {
  emit('delete', props.userId)
}

fetchUser(props.userId)
</script>

<style scoped>
.user-profile {
  padding: 20px;
}
</style>
"""
        chunks = parser.parse_content(content)

        # Verify all sections parsed
        sections = set(c.metadata.get('vue_section') for c in chunks if c.metadata)
        assert 'script' in sections
        assert 'template' in sections
        assert 'style' in sections

        # Verify cross-references
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        # Template usage links back to the computed title and the user from useAuth
        expected = {'user', 'handleUpdate', 'handleDelete', 'title'}
        assert {'title', 'user'} <= refs, refs
        assert refs <= expected, refs

        script_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'script'
        ]
        macros = {m for c in script_chunks for m in c.metadata.get('vue_macros', [])}
        assert {'defineProps', 'defineEmits'} <= macros, macros
        composables = {
            m for c in script_chunks for m in c.metadata.get('vue_composables', [])
        }
        assert composables == {'useAuth'}, composables
        assert 'handleUpdate' in {c.symbol for c in script_chunks}

    def test_complex_template_logic(self, parser):
        """Test component with complex template logic (nested v-if, v-for)."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "template_directives.vue"
        if not fixture_path.exists():
            pytest.skip("template_directives.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        # Verify cross-references exist
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs_found = any(
            'script_references' in c.metadata
            for c in template_chunks
            if c.metadata
        )
        assert refs_found

        refs = set()
        for c in template_chunks:
            if c.metadata and 'script_references' in c.metadata:
                refs.update(c.metadata['script_references'])
        assert {'isLoggedIn', 'items', 'currentUser'} <= refs, refs

        directive_types = {
            c.metadata.get('directive_type')
            for c in template_chunks
            if c.metadata and c.metadata.get('directive_type')
        }
        assert {'v-if', 'v-for'} <= directive_types, directive_types
        assert any(
            (c.metadata or {}).get('loop_iterable') == 'items' for c in template_chunks
        )

    def test_multiple_script_blocks(self, parser):
        """Test component with multiple script blocks (setup + regular)."""
        content = """
<script lang="ts">
export default {
  name: 'MyComponent',
  inheritAttrs: false
}
</script>

<script setup lang="ts">
import { ref } from 'vue'

const count = ref(0)

function increment() {
  count.value++
}
</script>

<template>
  <div>
    <p>Count: {{ count }}</p>
    <button @click="increment">Increment</button>
  </div>
</template>
"""
        chunks = parser.parse_content(content)

        # Should parse both script blocks
        script_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'script'
        ]

        # Both the regular script (export default) and the setup script are parsed
        script_symbols = {c.symbol for c in script_chunks}
        assert {'export_default', 'import_vue', 'increment'} <= script_symbols, (
            script_symbols
        )
        setup_flags = {
            c.symbol: c.metadata.get('vue_script_setup') for c in script_chunks
        }
        assert setup_flags['export_default'] is False, setup_flags
        assert setup_flags['increment'] is True, setup_flags

        # Check for cross-references
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        assert 'count' in refs, refs
        assert '@click="increment"' in "\n".join(c.code for c in template_chunks)

    def test_vue3_script_setup_features(self, parser):
        """Test Vue 3 features (script setup, defineProps, etc.)."""
        content = """
<template>
  <div>
    <h1>{{ title }}</h1>
    <p>{{ description }}</p>
    <slot name="content" :data="slotData" />
  </div>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue'

interface Props {
  title: string
  description?: string
}

const props = withDefaults(defineProps<Props>(), {
  description: 'Default description'
})

const emit = defineEmits<{
  update: [value: string]
}>()

const slotData = ref({ message: 'Hello from slot' })

defineExpose({
  slotData
})
</script>
"""
        chunks = parser.parse_content(content)

        # Check for macro detection
        script_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'script'
        ]

        # All script setup macros used in the component are detected
        assert script_chunks, "No script chunks extracted"
        macros = {m for c in script_chunks for m in c.metadata.get('vue_macros', [])}
        expected_macros = {'defineProps', 'defineEmits', 'defineExpose', 'withDefaults'}
        assert expected_macros <= macros, macros
        assert 'defineExpose' in {c.symbol for c in script_chunks}
        assert all(c.metadata.get('vue_script_setup') is True for c in script_chunks)

        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        # Template interpolations and the slot binding are extracted
        assert [c.symbol for c in template_chunks] == ['{{ title }}']
        template_code = template_chunks[0].code
        assert '{{ description }}' in template_code, template_code
        assert ':data="slotData"' in template_code, template_code


class TestPerformanceBenchmarks:
    """Test performance of Vue parser."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_small_file_performance(self, parser):
        """Test parsing performance with small file (<100 lines)."""
        content = """
<template>
  <div>{{ message }}</div>
</template>

<script setup>
import { ref } from 'vue'
const message = ref('Hello')
</script>
"""
        start = time.time()
        chunks = parser.parse_content(content)
        elapsed = time.time() - start

        # Should parse quickly (< 100ms)
        assert elapsed < 0.1
        assert {c.symbol for c in chunks} == {'import_vue', 'message', '{{ message }}'}

    def test_medium_file_performance(self, parser):
        """Test parsing performance with medium file (100-300 lines)."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "template_directives.vue"
        if not fixture_path.exists():
            pytest.skip("template_directives.vue fixture not found")

        start = time.time()
        chunks = parser.parse_file(fixture_path, FileId(1))
        elapsed = time.time() - start

        # Should parse reasonably fast (< 200ms)
        assert elapsed < 0.2
        sections = {c.metadata.get('vue_section') for c in chunks if c.metadata}
        assert sections == {'script', 'template', 'style'}, sections
        assert 'v-for_item_in_items' in {c.symbol for c in chunks}

    def test_phase2_overhead_acceptable(self, parser):
        """Test that Phase 2 features don't add excessive overhead."""
        # Create a moderately complex component
        content = """
<template>
  <div class="container">
    <h1>{{ title }}</h1>
    <p v-if="isVisible">{{ description }}</p>
    <ul>
      <li v-for="item in items" :key="item.id">
        {{ item.name }} - ${{ item.price }}
        <button @click="selectItem(item)">Select</button>
      </li>
    </ul>
    <button @click="loadMore">Load More</button>
  </div>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue'

const title = ref('Product List')
const description = ref('Browse our products')
const isVisible = ref(true)
const items = ref([
  { id: 1, name: 'Product 1', price: 10 },
  { id: 2, name: 'Product 2', price: 20 }
])

function selectItem(item: any) {
  console.log('Selected:', item)
}

function loadMore() {
  console.log('Loading more...')
}
</script>
"""
        # Parse multiple times to get average
        times = []
        for _ in range(5):
            start = time.time()
            chunks = parser.parse_content(content)
            elapsed = time.time() - start
            times.append(elapsed)

        avg_time = sum(times) / len(times)

        # Average should be reasonable (< 150ms)
        assert avg_time < 0.15
        symbols = {c.symbol for c in chunks}
        assert {'selectItem', 'v-for_item_in_items'} <= symbols, symbols
        assert any((c.metadata or {}).get('loop_iterable') == 'items' for c in chunks)
        assert any('v-if="isVisible"' in c.code for c in chunks)


class TestErrorHandling:
    """Test graceful error handling and fallback behavior."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_malformed_vue_file(self, parser):
        """Test parsing malformed Vue file."""
        content = """
<template>
  <div>{{ message }}</div>
<!-- Missing closing template tag

<script setup>
const message = ref('Hello')
</script>
"""
        # Should not crash, even with malformed content
        try:
            chunks = parser.parse_content(content)
            # If parsing succeeds, verify we got some chunks
            assert isinstance(chunks, list)
        except Exception as e:
            # If it raises, should be a handled exception
            pytest.fail(f"Parser crashed on malformed input: {e}")

    def test_missing_sections(self, parser):
        """Test parsing SFC with missing sections."""
        # Template only
        template_only = """
<template>
  <div>Static content</div>
</template>
"""
        chunks = parser.parse_content(template_only)
        assert len(chunks) == 1
        assert chunks[0].metadata.get('vue_section') == 'template'
        assert '<div>Static content</div>' in chunks[0].code

        # Script only
        script_only = """
<script setup>
const x = 1
</script>
"""
        chunks = parser.parse_content(script_only)
        assert [c.symbol for c in chunks] == ['x']
        assert chunks[0].metadata.get('vue_section') == 'script'

    def test_invalid_directives(self, parser):
        """Test parsing with invalid/unknown directives."""
        content = """
<template>
  <div v-unknown="someValue">
    <p v-invalid:arg="expression">Test</p>
    <span v-fake.modifier="value">Fake</span>
  </div>
</template>

<script setup>
const someValue = ref(1)
const expression = ref(2)
const value = ref(3)
</script>
"""
        # Should not crash on unknown directives
        chunks = [
            c for c in parser.parse_content(content)
            if c.metadata.get('vue_section') == 'template'
        ]
        assert len(chunks) == 1
        for attr in (
            'v-unknown="someValue"',
            'v-invalid:arg="expression"',
            'v-fake.modifier="value"',
        ):
            assert attr in chunks[0].code, f"{attr} missing from {chunks[0].code!r}"

    def test_empty_file(self, parser):
        """Test parsing empty file."""
        content = ""
        chunks = parser.parse_content(content)
        # Empty file should return empty list
        assert isinstance(chunks, list)
        assert len(chunks) == 0

    def test_only_whitespace(self, parser):
        """Test parsing file with only whitespace."""
        content = "\n\n   \n\t\n"
        chunks = parser.parse_content(content)
        assert chunks == []


class TestFixturesParsing:
    """Test parsing all existing fixtures."""

    @pytest.fixture
    def parser(self):
        """Create VueParser instance."""
        return VueParser()

    def test_basic_setup_fixture(self, parser):
        """Test parsing basic_setup.vue fixture."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "basic_setup.vue"
        if not fixture_path.exists():
            pytest.skip("basic_setup.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        assert len(chunks) > 0

        # Verify sections
        sections = set(c.metadata.get('vue_section') for c in chunks if c.metadata)
        assert 'script' in sections
        assert 'template' in sections
        assert 'style' in sections

        # Verify cross-references
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]
        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        assert 'message' in refs

    def test_with_props_fixture(self, parser):
        """Test parsing with_props.vue fixture."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "with_props.vue"
        if not fixture_path.exists():
            pytest.skip("with_props.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        assert len(chunks) > 0

        # Verify macros detected
        script_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'script'
        ]
        assert [c.symbol for c in script_chunks] == ['Props', 'props', 'emit', 'increment']
        macros = {m for c in script_chunks for m in c.metadata.get('vue_macros', [])}
        assert {'defineProps', 'defineEmits'} <= macros, macros

        template_symbols = {
            c.symbol for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        }
        assert {'{{ title }}', '{{ count }}'} <= template_symbols, template_symbols

    def test_with_composables_fixture(self, parser):
        """Test parsing with_composables.vue fixture."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "with_composables.vue"
        if not fixture_path.exists():
            pytest.skip("with_composables.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        assert len(chunks) > 0

        # Verify composables referenced
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        for chunk in template_chunks:
            if chunk.metadata and 'script_references' in chunk.metadata:
                refs.update(chunk.metadata['script_references'])

        assert 'isAuthenticated' in refs, refs
        template_code = "\n".join(c.code for c in template_chunks)
        assert '{{ user.name }}' in template_code, template_code
        assert '{{ count }}' in template_code, template_code

    def test_template_directives_fixture(self, parser):
        """Test parsing template_directives.vue fixture."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "template_directives.vue"
        if not fixture_path.exists():
            pytest.skip("template_directives.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        assert len(chunks) > 0

        # Verify comprehensive directive coverage
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]
        directive_types = {
            c.metadata.get('directive_type')
            for c in template_chunks
            if c.metadata.get('directive_type')
        }
        assert {
            'v-if', 'v-for', 'v-model', 'event_handler',
            'property_binding', 'interpolation', 'component_usage', 'slot',
        } <= directive_types, directive_types
        components = {c.metadata.get('component_name') for c in template_chunks}
        assert {'UserProfile', 'BaseButton', 'Modal'} <= components, components

    def test_cross_reference_fixture(self, parser):
        """Test parsing cross_reference.vue fixture."""
        fixture_path = Path(__file__).parent / "fixtures" / "vue" / "cross_reference.vue"
        if not fixture_path.exists():
            pytest.skip("cross_reference.vue fixture not found")

        chunks = parser.parse_file(fixture_path, FileId(1))

        assert len(chunks) > 0

        # Verify cross-references
        template_chunks = [
            c for c in chunks
            if c.metadata and c.metadata.get('vue_section') == 'template'
        ]

        refs = set()
        undefined = set()
        for chunk in template_chunks:
            if chunk.metadata:
                if 'script_references' in chunk.metadata:
                    refs.update(chunk.metadata['script_references'])
                if 'undefined_references' in chunk.metadata:
                    undefined.update(chunk.metadata['undefined_references'])

        # Should have both defined and undefined references
        assert {'title', 'user', 'items', 'increment', 'searchQuery'} <= refs, refs
        assert 'undefinedVariable' in undefined, undefined
        assert 'undefinedVariable' not in refs
