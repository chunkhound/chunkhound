"""
Parser validation tests.

Tests that all parsers can parse minimal valid code samples.
"""

import pytest
from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.mappings.sql import _DEFINITIONS
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.universal_engine import SetupError

# Minimal valid code snippets for each language
LANGUAGE_SAMPLES = {
    Language.PYTHON: "def hello(): pass",
    Language.JAVA: "class Test { }",
    Language.CSHARP: "class Test { }",
    Language.TYPESCRIPT: "const x = 1;",
    Language.JAVASCRIPT: "const x = 1;",
    Language.TSX: "const x = <div>hello</div>;",
    Language.JSX: "const x = <div>hello</div>;",
    Language.GROOVY: "def hello() { }",
    Language.KOTLIN: "fun hello() { }",
    Language.GO: "package main\nfunc main() { }",
    Language.HASKELL: "add x y = x + y",
    Language.RUST: "fn main() { }",
    Language.BASH: "echo hello",
    Language.MAKEFILE: "all:\n\techo hello",
    Language.C: "int main() { return 0; }",
    Language.CPP: "int main() { return 0; }",
    Language.METAL: "int main() { return 0; }",  # MSL is C++14 -> cpp grammar
    Language.OBJC: "@interface MyClass : NSObject\n@end",
    Language.MATLAB: "function result = hello()\nresult = 1;\nend",
    Language.MARKDOWN: "# Hello\nWorld",
    Language.JSON: '{"hello": "world"}',
    Language.YAML: "hello: world",
    Language.TOML: "hello = 'world'",
    Language.HCL: "resource \"aws_s3_bucket\" \"b\" {\n  bucket = \"my-bucket\"\n}\n",
    Language.TEXT: "hello world",
    Language.PDF: "hello world",  # PDF parser handles text content
    Language.ZIG: "fn main() void { }",
    Language.VUE: '<template><div>{{ message }}</div></template>\n<script setup lang="ts">\nconst message = "hello"\n</script>',
    Language.SVELTE: '<script lang="ts">\n  let message = "hello";\n</script>\n<div>{message}</div>',
    Language.PHP: '<?php\nfunction hello() {\n  return "world";\n}\n?>',
    Language.SWIFT: "class MyClass {\n    func hello() -> String {\n        return \"world\"\n    }\n}",
    Language.DART: "void main() { }",
    Language.LUA: "function hello() print('world') end",
    Language.POWERSHELL: "function Get-Hello {\n    Write-Output 'world'\n}",
    Language.SQL: "CREATE TABLE users (id INT PRIMARY KEY, name VARCHAR(100));\nCREATE VIEW active_users AS SELECT * FROM users;\nCREATE FUNCTION get_user_count() RETURNS INT BEGIN RETURN 0; END;\nCREATE TRIGGER audit_insert AFTER INSERT ON users FOR EACH ROW BEGIN INSERT INTO audit_log VALUES (NEW.id); END;\nCREATE INDEX idx_users_name ON users (name);",
    Language.HTML: "<section><h1>Hello</h1></section>",
    Language.CSS: "body { color: red; }",
    Language.SCSS: "$color: red; .btn { color: $color; }",
    Language.JINJA: "<section id='main'>{{ title }}</section>",
    Language.ELIXIR: "defmodule Hello do\n  def world, do: :ok\nend",
    Language.TWINCAT: '<?xml version="1.0" encoding="utf-8"?>\n<TcPlcObject Version="1.1.0.1">\n  <POU Name="PRG_Main" Id="{00000000-0000-0000-0000-000000000000}" SpecialFunc="None">\n    <Declaration><![CDATA[PROGRAM PRG_Main\nVAR\n    x : INT;\nEND_VAR\n]]></Declaration>\n    <Implementation>\n      <ST><![CDATA[x := 1;\n]]></ST>\n    </Implementation>\n  </POU>\n</TcPlcObject>',
}


def create_large_array_content(language: Language, item_count: int = 150) -> str:
    """Create realistic large array content for testing line calculations.

    This function generates content with large arrays/lists to test that
    parsers correctly handle line number calculations when splitting chunks.
    """
    if language == Language.TOML:
        # Create a large dependencies array similar to the actual pyproject.toml that broke
        # Include realistic package names, version constraints, and comments
        dependencies = []
        for i in range(item_count):
            pkg_type = i % 6
            if pkg_type == 0:
                dependencies.append(f'"duckdb>={i % 3}.{i % 10}.0"')
            elif pkg_type == 1:
                dependencies.append(f'"tree-sitter-{["python", "rust", "go", "java"][i % 4]}>={i % 2}.{i % 20}.0,<{(i % 2)+1}.{(i % 20)+5}.0"')
            elif pkg_type == 2:
                dependencies.append(f'"fastapi>={i % 3}.{i % 10}.0"')
            elif pkg_type == 3:
                dependencies.append(f'"pytest>={i % 2}.{i % 15}.0"')
            elif pkg_type == 4:
                # Add a comment line occasionally to match real structure
                if i % 10 == 0:
                    dependencies.append(f'# "commented-package>=1.0.0",  # Using alternative instead')
                dependencies.append(f'"package-{i}>=1.{i % 10}.0"')
            else:
                dependencies.append(f'"pydantic>={i % 3}.{i % 8}.0"')

        deps_text = ',\n    '.join(dependencies)
        return f'''[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "test-project"
version = "1.0.0"
description = "Test project with large dependency array"
dependencies = [
    {deps_text}
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4.0",
    "black>=23.0.0",
]
'''

    elif language == Language.JSON:
        # Create a package.json-style file with large dependencies
        items = [f'"package-{i}": ">=1.{i % 10}.0"' for i in range(item_count)]
        items_text = ',\n        '.join(items)
        return f'''{{
    "name": "test-project",
    "dependencies": {{
        {items_text}
    }},
    "devDependencies": {{}}
}}'''

    elif language == Language.YAML:
        # Create a YAML file with large list
        items = [f'  - package-{i}>=1.{i % 10}.0' for i in range(item_count)]
        items_text = '\n'.join(items)
        return f'''name: test-project
dependencies:
{items_text}

build:
  requires: ["setuptools"]
'''

    elif language == Language.PYTHON:
        # Create a Python file with large list literal
        items = [f'"package-{i}"' for i in range(item_count)]
        items_text = ',\n    '.join(items)
        return f'''# Test module with large list
dependencies = [
    {items_text}
]

def setup():
    return dependencies
'''

    elif language == Language.JAVASCRIPT:
        # Create a JavaScript file with large array
        items = [f'"package-{i}"' for i in range(item_count)]
        items_text = ',\n    '.join(items)
        return f'''// Test module with large array
const dependencies = [
    {items_text}
];

module.exports = dependencies;
'''

    elif language == Language.TYPESCRIPT:
        # Create a TypeScript file with large array
        items = [f'"package-{i}"' for i in range(item_count)]
        items_text = ',\n    '.join(items)
        return f'''// Test module with large array
const dependencies: string[] = [
    {items_text}
];

export default dependencies;
'''

    elif language == Language.ZIG:
        # Create a Zig file with large array
        items = [f'"{i}"' for i in range(item_count)]
        items_text = ',\n    '.join(items)
        return f'''// Test module with large array
const dependencies = [_][]const u8{{
    {items_text}
}};

pub fn main() void {{
    const count = dependencies.len;
    _ = count;
}}
'''

    else:
        # Fallback - use the minimal sample for unsupported languages
        return LANGUAGE_SAMPLES.get(language, "")


class TestParserValidation:
    """Test that all parsers can parse minimal valid code."""

    @pytest.mark.parametrize("language", [lang for lang in Language if lang not in (Language.UNKNOWN, Language.GIT_DIFF)])
    def test_parser_can_parse_minimal_code(self, language):
        """Test that each parser can parse a minimal valid code sample."""
        factory = get_parser_factory()
        
        # Create parser
        parser = factory.create_parser(language)
        assert parser is not None, f"Failed to create parser for {language.value}"
        
        # Get sample code
        sample_code = LANGUAGE_SAMPLES.get(language)
        assert sample_code is not None, f"No sample code defined for {language.value}"
        
        # Parse the sample
        try:
            chunks = parser.parse_content(sample_code, "test_file", FileId(1))
            assert isinstance(chunks, list), f"Parser for {language.value} didn't return a list"
            # Web-language parsers must produce at least one chunk for their sample inputs
            _must_have_chunks = {Language.HTML, Language.CSS, Language.SCSS, Language.JINJA}
            if language in _must_have_chunks:
                assert len(chunks) > 0, (
                    f"Parser for {language.value} returned 0 chunks for minimal sample"
                )
            # Other parsers may legitimately return empty for minimal code
        except SetupError as e:
            # SetupError indicates critical parser initialization failure (e.g., version incompatibility)
            # This should cause immediate test failure
            pytest.fail(f"CRITICAL: Parser setup failed for {language.value}: {e}")
        except Exception as e:
            pytest.fail(f"Parser for {language.value} failed to parse minimal code: {e}")

    @pytest.mark.parametrize("language", [lang for lang in Language if lang not in (Language.UNKNOWN, Language.GIT_DIFF)])
    def test_parser_initializes_tree_sitter_language(self, language):
        """Test that parsers can initialize tree-sitter Language objects without version conflicts.

        This test specifically targets the tree-sitter language initialization where version
        compatibility is checked. This was the missing piece that allowed incompatible
        versions to pass CI tests.
        """
        factory = get_parser_factory()

        # Create parser - this should work even with version issues
        try:
            parser = factory.create_parser(language)
            assert parser is not None, f"Failed to create parser for {language.value}"
        except SetupError as e:
            # SetupError during parser creation indicates missing or incompatible dependencies
            pytest.fail(f"CRITICAL: Cannot create parser for {language.value}: {e}")

        # For text and PDF parsers, skip tree-sitter language initialization
        if language in (Language.TEXT, Language.PDF):
            return

        # Force tree-sitter Language object creation by accessing the engine's language
        # This is where version compatibility errors actually occur
        try:
            if hasattr(parser, 'engine') and parser.engine is not None:
                # Access the _language property which contains the Language object
                ts_language = parser.engine._language
                assert ts_language is not None, f"Tree-sitter language is None for {language.value}"
        except SetupError as e:
            # This is the critical error we want to catch - version incompatibility
            pytest.fail(f"CRITICAL: Tree-sitter version incompatibility for {language.value}: {e}")
        except Exception as e:
            # Check if this is a version incompatibility error
            if "Incompatible Language version" in str(e):
                pytest.fail(f"CRITICAL: Tree-sitter version incompatibility for {language.value}: {e}")
            else:
                pytest.fail(f"Unexpected error initializing tree-sitter language for {language.value}: {e}")

    @pytest.mark.parametrize("language,item_count", [
        (Language.TOML, 150),       # Original bug: large dependency arrays
        (Language.JSON, 150),       # Similar structure in package.json
        (Language.YAML, 150),       # Similar structure in YAML configs
        (Language.PYTHON, 100),     # Large list literals
        (Language.JAVASCRIPT, 100), # Large array literals
        (Language.TYPESCRIPT, 100), # Large array literals with types
        (Language.ZIG, 100),        # Large array literals in Zig
    ])
    def test_parser_handles_long_arrays(self, language, item_count):
        """Test that parsers correctly handle files with long arrays/lists.

        This test specifically validates the fix for the line calculation bug
        that occurred when parsing TOML files with large dependency arrays.
        The bug would cause invalid line ranges (start_line > end_line) when
        the universal parser split chunks containing large arrays.

        The test ensures:
        1. No chunks are skipped due to invalid line ranges
        2. All chunks have valid line numbers (start_line <= end_line)
        3. Line numbers stay within content bounds
        4. The fix works universally across all parser types
        """
        factory = get_parser_factory()

        # Create parser
        parser = factory.create_parser(language)
        assert parser is not None, f"Failed to create parser for {language.value}"

        # Generate large array content
        large_content = create_large_array_content(language, item_count)
        total_lines = large_content.count('\n') + 1

        print(f"\nTesting {language.value} with {item_count} array items ({total_lines} lines)")

        # Parse the content
        try:
            chunks = parser.parse_content(large_content, f"test_large_array.{language.value}", FileId(1))
            assert isinstance(chunks, list), f"Parser for {language.value} didn't return a list"

            # Critical validation: ensure no chunks have invalid line ranges
            invalid_chunks = []
            for chunk in chunks:
                if chunk.start_line > chunk.end_line:
                    invalid_chunks.append(f"{chunk.symbol}: {chunk.start_line} > {chunk.end_line}")
                elif chunk.start_line < 1:
                    invalid_chunks.append(f"{chunk.symbol}: start_line < 1 ({chunk.start_line})")
                elif chunk.end_line > total_lines:
                    invalid_chunks.append(f"{chunk.symbol}: end_line > total_lines ({chunk.end_line} > {total_lines})")

            # Fail the test if any chunks have invalid line ranges
            if invalid_chunks:
                error_msg = f"Found {len(invalid_chunks)} chunks with invalid line ranges in {language.value}:\n"
                error_msg += "\n".join(f"  - {error}" for error in invalid_chunks)
                pytest.fail(error_msg)

            print(f"✓ Successfully parsed {len(chunks)} chunks with valid line ranges")

        except Exception as e:
            pytest.fail(f"Parser for {language.value} failed to parse large array content: {e}")


class TestSqlMetadata:
    """Test SQL parser metadata extraction for specific constructs."""

    def test_sql_create_index_metadata(self):
        """CREATE INDEX produces kind='index' and correct target_table."""
        factory = get_parser_factory()
        parser = factory.create_parser(Language.SQL)
        assert parser is not None

        sql = "CREATE INDEX idx_users_name ON users (name);"
        chunks = parser.parse_content(sql, "test.sql", FileId(1))

        index_chunks = [c for c in chunks if "idx_users_name" in (c.symbol or "")]
        assert index_chunks, "No chunk found with index name idx_users_name"

        chunk = index_chunks[0]
        assert chunk.metadata.get("kind") == "index"
        assert chunk.metadata.get("target_table") == "users"

    @pytest.mark.parametrize(
        ("sql", "symbol", "kind", "chunk_type"),
        [
            (
                "CREATE MATERIALIZED VIEW app.totals AS SELECT id FROM orders;",
                "materialized_view_app.totals",
                "materialized_view",
                ChunkType.TABLE,
            ),
            (
                "CREATE TYPE mood AS ENUM ('sad', 'ok');",
                "type_mood",
                "type",
                ChunkType.TYPE,
            ),
            ("CREATE SCHEMA app;", "schema_app", "schema", ChunkType.BLOCK),
            (
                "CREATE SEQUENCE order_seq START 1;",
                "sequence_order_seq",
                "sequence",
                ChunkType.BLOCK,
            ),
            (
                "CREATE EXTENSION IF NOT EXISTS pgcrypto;",
                "extension_pgcrypto",
                "extension",
                ChunkType.BLOCK,
            ),
            (
                "ALTER TYPE mood ADD VALUE 'great';",
                "alter_type_mood",
                "alter_type",
                ChunkType.BLOCK,
            ),
            ("DROP TYPE mood;", "drop_type_mood", "drop_type", ChunkType.BLOCK),
        ],
    )
    def test_sql_file_with_one_ddl_statement_is_indexed(
        self, sql, symbol, kind, chunk_type
    ):
        """A migration that only holds this statement can be found by its text."""
        parser = get_parser_factory().create_parser(Language.SQL)

        chunks = parser.parse_content(sql, "migration.sql", FileId(1))

        assert [(c.symbol, c.metadata.get("kind"), c.chunk_type) for c in chunks] == [
            (symbol, kind, chunk_type)
        ]
        assert chunks[0].code == sql.rstrip(";")

    @pytest.mark.parametrize(
        ("statement", "symbol"),
        [
            (
                """CREATE TABLE "account" (
    "id" UUID NOT NULL,
    "created_at" TIMESTAMPTZ(6) NOT NULL,
    "owner" TEXT DEFAULT ';'
);""",
                'table_"account"',
            ),
            (
                """CREATE TABLE città (
    a TIMESTAMPTZ(6) NOT NULL, -- set by the app; never null
    è INT
);""",
                "table_città",
            ),
            ("ALTER TABLE x ADD INDEX i (a, b);", "alter_table_x"),
            ("ALTER TABLE x DROP FOREIGN KEY fk_owner;", "alter_table_x"),
            ("CREATE TABLE x (id INT) ENGINE = Log ORDER BY id;", "table_x"),
        ],
    )
    @pytest.mark.parametrize("newline", ["\n", "\r\n"])
    def test_sql_statement_with_unknown_syntax_is_indexed_to_its_end(
        self, statement, symbol, newline
    ):
        """What the grammar cannot parse still belongs to its statement."""
        # The view is not a neighbour that small chunks are merged with
        sql = f"{statement}\n\n\n\n\n\n\nCREATE VIEW v AS SELECT 1;"
        parser = get_parser_factory().create_parser(Language.SQL)

        chunks = parser.parse_content(
            sql.replace("\n", newline), "migration.sql", FileId(1)
        )

        chunks = [c for c in chunks if c.chunk_type != ChunkType.COMMENT]
        end = statement.count("\n") + 1
        assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
            (symbol, 1, end),
            ("view_v", end + 7, end + 7),
        ]
        assert chunks[0].code == statement.rstrip(";")

    def test_sql_unparsed_rest_does_not_reach_into_the_next_statement(self):
        """The rest of a statement stops at its semicolon."""
        sql = "ALTER TABLE x ADD INDEX i (a);\nDROP TABLE y;"
        parser = get_parser_factory().create_parser(Language.SQL)
        content = sql.encode()
        root = parser.engine.parse_to_ast(sql).root_node

        chunks = parser.extractor.extract_all_concepts(root, content)

        assert [c.content for c in chunks] == [
            "ALTER TABLE x ADD INDEX i (a)",
            "DROP TABLE y",
        ]

    @pytest.mark.parametrize(
        "first_statement",
        [
            "ALTER TABLE t ADD INDEX i ((lower(id)));",
            "ALTER TABLE t ADD INDEX i ((coalesce(id, ';')));",
            "ALTER TABLE t ADD INDEX i ((f($$a;b$$)));",
        ],
    )
    def test_sql_recovery_stops_at_semicolon_inside_nested_error(self, first_statement):
        """A semicolon inside a nested ERROR ends the statement, not string literals."""
        sql = f"{first_statement}\nSELECT 1;"
        parser = get_parser_factory().create_parser(Language.SQL)

        chunks = parser.parse_content(sql, "migration.sql", FileId(1))

        assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
            ("alter_table_t", 1, 1),
        ]
        assert chunks[0].code == first_statement

    def test_sql_complete_definition_with_internal_semicolon_does_not_absorb_next(
        self,
    ):
        """A definition ending with ';' does not scan into following ERROR nodes."""
        sql = "CREATE FUNCTION f() RETURNS INT RETURN 1;\nDROP TABLE y;"
        parser = get_parser_factory().create_parser(Language.SQL)

        chunks = parser.parse_content(sql, "migration.sql", FileId(1))

        func_chunks = [c for c in chunks if c.symbol == "function_f"]
        assert [(c.symbol, c.start_line, c.end_line) for c in func_chunks] == [
            ("function_f", 1, 1),
        ]
        assert func_chunks[0].code == "CREATE FUNCTION f() RETURNS INT RETURN 1;"
        assert "DROP TABLE y" not in func_chunks[0].code

    @pytest.mark.parametrize(
        ("first_statement", "first_end_line", "drop_line"),
        [
            (
                "CREATE TABLE x (id INT) ENGINE=MergeTree /* keep */ ORDER BY id;",
                1,
                2,
            ),
            (
                "CREATE TABLE x (id INT) ENGINE=MergeTree -- keep\nORDER BY id;",
                2,
                3,
            ),
        ],
    )
    def test_sql_recovery_scans_past_comments_to_error_tail(
        self, first_statement, first_end_line, drop_line
    ):
        """Comments between a definition and its ERROR tail do not truncate it."""
        sql = f"{first_statement}\nDROP TABLE y;"
        parser = get_parser_factory().create_parser(Language.SQL)

        chunks = parser.parse_content(sql, "migration.sql", FileId(1))

        assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
            ("table_x", 1, first_end_line),
            ("drop_table_y", drop_line, drop_line),
        ]
        assert chunks[0].code == first_statement.rstrip(";")
        assert chunks[1].code == "DROP TABLE y"

    def test_sql_recovery_does_not_attach_standalone_comments_without_error_tail(self):
        """Scanning past comments does not extend a definition when no ERROR follows."""
        parser = get_parser_factory().create_parser(Language.SQL)
        for sql in [
            "CREATE TABLE x (id INT) /* note */ ;\nDROP TABLE y;",
            "CREATE TABLE x (id INT);\n-- next table\nDROP TABLE y;",
            "CREATE TABLE x (id INT)\n-- next table\nCREATE TABLE y (id INT);",
            "CREATE TABLE x (id INT);\n/* note */\nBOGUS SYNTAX;\nDROP TABLE y;",
        ]:
            content = sql.encode()
            root = parser.engine.parse_to_ast(sql).root_node
            definitions = [
                c
                for c in parser.extractor.extract_all_concepts(root, content)
                if c.name == "table_x"
            ]
            assert [(c.start_line, c.end_line, c.content) for c in definitions] == [
                (1, 1, "CREATE TABLE x (id INT)"),
            ]

    def test_every_sql_definition_row_matches_a_real_statement(self):
        """Each row of the table names a node that the installed grammar produces."""
        statements = {
            "create_table": "CREATE TABLE x (id INT);",
            "create_view": "CREATE VIEW x AS SELECT 1;",
            "create_materialized_view": "CREATE MATERIALIZED VIEW x AS SELECT 1;",
            "create_function": (
                "CREATE FUNCTION x() RETURNS INT AS $$ SELECT 1 $$ LANGUAGE sql;"
            ),
            "create_index": "CREATE INDEX x ON t (id);",
            "create_trigger": (
                "CREATE TRIGGER x BEFORE INSERT ON t "
                "FOR EACH ROW EXECUTE FUNCTION f();"
            ),
            "create_type": "CREATE TYPE x AS ENUM ('a');",
            "create_sequence": "CREATE SEQUENCE x START 1;",
            "create_schema": "CREATE SCHEMA x;",
            "create_extension": "CREATE EXTENSION x;",
            "create_role": "CREATE ROLE x;",
            "create_database": "CREATE DATABASE x;",
            "alter_table": "ALTER TABLE x ADD COLUMN c INT;",
            "alter_view": "ALTER VIEW x RENAME TO y;",
            "alter_index": "ALTER INDEX x RENAME TO y;",
            "alter_type": "ALTER TYPE x ADD VALUE 'b';",
            "alter_sequence": "ALTER SEQUENCE x RESTART WITH 5;",
            "alter_schema": "ALTER SCHEMA x RENAME TO y;",
            "alter_role": "ALTER ROLE x RENAME TO y;",
            "alter_database": "ALTER DATABASE x RENAME TO y;",
            "drop_table": "DROP TABLE x;",
            "drop_view": "DROP VIEW x;",
            "drop_function": "DROP FUNCTION x;",
            "drop_index": "DROP INDEX x;",
            "drop_type": "DROP TYPE x;",
            "drop_sequence": "DROP SEQUENCE x;",
            "drop_schema": "DROP SCHEMA x;",
            "drop_extension": "DROP EXTENSION x;",
            "drop_role": "DROP ROLE x;",
            "drop_database": "DROP DATABASE x;",
        }
        assert statements.keys() == _DEFINITIONS.keys()
        parser = get_parser_factory().create_parser(Language.SQL)

        for node_type, sql in statements.items():
            chunks = parser.parse_content(sql, "migration.sql", FileId(1))
            assert [(c.metadata["node_type"], c.symbol) for c in chunks] == [
                (node_type, f"{_DEFINITIONS[node_type][0]}_x")
            ]
