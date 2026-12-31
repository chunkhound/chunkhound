"""SQL language mapping for unified parser architecture.

This module provides SQL-specific tree-sitter queries and extraction logic
for the universal concept system. It maps SQL's AST nodes to universal
semantic concepts used by the unified parser.

Supported constructs: every CREATE, ALTER and DROP statement the grammar has a
node for (see _DEFINITIONS), comments, and BEGIN...END blocks.

Note: CREATE PROCEDURE and DROP TRIGGER are not supported because
tree-sitter-sql 0.3.11 lacks grammar rules for them (produces ERROR nodes).
0.3.12 adds create_procedure, but the query cannot name it while older versions
are allowed: one unknown node type makes the whole query fail to compile.
Tracked upstream: https://github.com/DerekStride/tree-sitter-sql/issues/354

DML statements (SELECT, INSERT, UPDATE, DELETE) are intentionally excluded —
they are better captured as embedded SQL in host-language files where they
have richer application context.
"""

from typing import Any

from tree_sitter import Node as TSNode

from chunkhound.core.types.common import Language
from chunkhound.parsers.mappings.base import BaseMapping
from chunkhound.parsers.universal_engine import UniversalConcept

# One row per DDL statement: node_type -> (kind, name_strategy, chunk_type_hint).
# The query, the symbol prefix and metadata["kind"] all come from this table.
# strategy "object_ref": look for object_reference child (falls back to identifier).
# strategy "identifier": look for identifier child directly on the node.
# hint: the chunk type for kinds the shared mapping does not know; it would call
# them functions. None where it already knows the kind.
_DEFINITIONS: dict[str, tuple[str, str, str | None]] = {
    "create_table": ("table", "object_ref", None),
    "create_view": ("view", "object_ref", None),
    "create_materialized_view": ("materialized_view", "object_ref", "table"),
    "create_function": ("function", "object_ref", None),
    "create_index": ("index", "identifier", None),
    "create_trigger": ("trigger", "object_ref", None),
    # No hint: the shared mapping turns kind "type" into ChunkType.TYPE.
    "create_type": ("type", "object_ref", None),
    "create_sequence": ("sequence", "object_ref", "block"),
    "create_schema": ("schema", "identifier", "block"),
    "create_extension": ("extension", "identifier", "block"),
    "create_role": ("role", "identifier", "block"),
    "create_database": ("database", "identifier", "block"),
    "alter_table": ("alter_table", "object_ref", None),
    "alter_view": ("alter_view", "object_ref", "table"),
    "alter_index": ("alter_index", "identifier", "block"),
    "alter_type": ("alter_type", "identifier", "block"),
    "alter_sequence": ("alter_sequence", "object_ref", "block"),
    "alter_schema": ("alter_schema", "identifier", "block"),
    "alter_role": ("alter_role", "identifier", "block"),
    "alter_database": ("alter_database", "identifier", "block"),
    "drop_table": ("drop_table", "object_ref", None),
    "drop_view": ("drop_view", "object_ref", None),
    "drop_function": ("drop_function", "object_ref", None),
    "drop_index": ("drop_index", "identifier", None),
    "drop_type": ("drop_type", "object_ref", "block"),
    "drop_sequence": ("drop_sequence", "object_ref", "block"),
    "drop_schema": ("drop_schema", "identifier", "block"),
    "drop_extension": ("drop_extension", "identifier", "block"),
    "drop_role": ("drop_role", "identifier", "block"),
    "drop_database": ("drop_database", "identifier", "block"),
}


class SqlMapping(BaseMapping):
    """SQL-specific tree-sitter mapping for universal concepts."""

    def __init__(self) -> None:
        """Initialize SQL mapping."""
        super().__init__(Language.SQL)

    # BaseMapping required methods
    def get_function_query(self) -> str:
        """Get tree-sitter query pattern for function definitions.

        Delegates to get_query_for_concept to avoid dead sub-captures.
        """
        return self.get_query_for_concept(UniversalConcept.DEFINITION) or ""

    def get_class_query(self) -> str:
        """Get tree-sitter query for class definitions (N/A for SQL)."""
        return ""

    def get_comment_query(self) -> str:
        """Get tree-sitter query pattern for comments.

        Delegates to get_query_for_concept to avoid capture name inconsistency.
        """
        return self.get_query_for_concept(UniversalConcept.COMMENT) or ""

    def extract_function_name(self, node: TSNode | None, source: str) -> str:
        """Extract function name from a function definition node."""
        if node is None:
            return self.get_fallback_name(node, "function")

        name = self._extract_object_name(node, source)
        if name:
            return name

        return self.get_fallback_name(node, "function")

    def extract_class_name(self, node: TSNode | None, source: str) -> str:
        """Extract class name (not applicable to SQL)."""
        return ""

    def _extract_object_name(self, node: TSNode, source: str) -> str:
        """Extract the full name from an object_reference child.

        Handles schema-qualified names like dbo.Users by returning
        the full object_reference text (e.g. 'dbo.Users' -> 'dbo.Users').
        """
        obj_ref = self.find_child_by_type(node, "object_reference")
        if obj_ref:
            return self.get_node_text(obj_ref, source).strip()
        # Some constructs put the identifier directly on the node
        ident = self.find_child_by_type(node, "identifier")
        if ident:
            return self.get_node_text(ident, source).strip()
        return ""

    def _statement_tail(self, definition: TSNode) -> TSNode | None:
        """The last node of the statement that the grammar could not parse.

        At syntax that tree-sitter-sql does not know, such as the column type
        TIMESTAMPTZ(6), the definition ends and the rest of the statement
        follows as ERROR nodes. None if the definition is complete.
        """
        statement = definition.parent
        tail: TSNode | None = None
        following = statement.next_sibling if statement else None
        while following is not None and following.type == "ERROR":
            for child in following.children:
                if child.type == ";":
                    return child  # the rest belongs to later statements
            tail = following
            following = following.next_sibling
        return tail

    # LanguageMapping protocol methods
    def get_query_for_concept(self, concept: UniversalConcept) -> str | None:
        """Get tree-sitter query for universal concept in SQL."""

        if concept == UniversalConcept.DEFINITION:
            return "\n".join(f"({node}) @definition" for node in _DEFINITIONS)

        elif concept == UniversalConcept.BLOCK:
            return """
            (block) @block
            """

        elif concept == UniversalConcept.COMMENT:
            return """
            (comment) @comment

            (marginalia) @comment
            """

        elif concept == UniversalConcept.IMPORT:
            # SQL has no import concept
            return None

        elif concept == UniversalConcept.STRUCTURE:
            return None

        return None

    def extract_name(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> str:
        """Extract name from captures for this concept."""

        source = content.decode("utf-8")

        if concept == UniversalConcept.DEFINITION:
            node = captures.get("definition")
            if node is None:
                return "unnamed_definition"

            entry = _DEFINITIONS.get(node.type)
            if entry:
                prefix, strategy, _ = entry
                if strategy == "identifier":
                    ident = self.find_child_by_type(node, "identifier")
                    if ident:
                        return f"{prefix}_{self.get_node_text(ident, source).strip()}"
                    return self.get_fallback_name(node, prefix)
                else:  # object_ref
                    name = self._extract_object_name(node, source)
                    if name:
                        return f"{prefix}_{name}"
                    return self.get_fallback_name(node, prefix)
            else:
                name = self._extract_object_name(node, source)
                if name:
                    return name
                return self.get_fallback_name(node, "definition")

        elif concept == UniversalConcept.BLOCK:
            node = captures.get("block")
            if node:
                line = node.start_point[0] + 1
                return f"block_line_{line}"
            return "unnamed_block"

        elif concept == UniversalConcept.COMMENT:
            node = captures.get("comment")
            if node:
                line = node.start_point[0] + 1
                return f"comment_line_{line}"
            return "unnamed_comment"

        return "unnamed"

    def extract_content(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> str:
        """Extract content from captures for this concept.

        A definition runs to the end of its statement, see _statement_tail.
        """

        source = content.decode("utf-8")

        if concept == UniversalConcept.BLOCK and "block" in captures:
            node = captures["block"]
            return self.get_node_text(node, source)
        elif concept == UniversalConcept.COMMENT and "comment" in captures:
            node = captures["comment"]
            return self.get_node_text(node, source)
        elif "definition" in captures:
            node = captures["definition"]
            tail = self._statement_tail(node)
            if tail is None:
                return self.get_node_text(node, source)
            captures["definition_end"] = tail
            return content[node.start_byte : tail.end_byte].decode("utf-8")
        elif captures:
            node = list(captures.values())[0]
            return self.get_node_text(node, source)

        return ""

    def extract_metadata(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> dict[str, Any]:
        """Extract SQL-specific metadata."""

        source = content.decode("utf-8")
        metadata: dict[str, Any] = {}

        if concept == UniversalConcept.DEFINITION:
            def_node = captures.get("definition")
            if def_node:
                metadata["node_type"] = def_node.type

                entry = _DEFINITIONS.get(def_node.type)
                if entry:
                    metadata["kind"] = entry[0]
                    if entry[2]:
                        metadata["chunk_type_hint"] = entry[2]

                if def_node.type == "create_table":
                    # Count columns
                    col_defs = self.find_child_by_type(def_node, "column_definitions")
                    if col_defs:
                        cols = self.find_children_by_type(col_defs, "column_definition")
                        metadata["column_count"] = len(cols)

                elif def_node.type == "create_index":
                    # Extract target table from object_reference
                    obj_ref = self.find_child_by_type(def_node, "object_reference")
                    if obj_ref:
                        metadata["target_table"] = self.get_node_text(
                            obj_ref, source
                        ).strip()

        elif concept == UniversalConcept.BLOCK:
            if "block" in captures:
                block_node = captures["block"]
                metadata["block_type"] = "begin_end"
                # Count statements
                stmts = self.find_children_by_type(block_node, "statement")
                metadata["statement_count"] = len(stmts)

        elif concept == UniversalConcept.COMMENT:
            if "comment" in captures:
                comment_node = captures["comment"]
                comment_text = self.get_node_text(comment_node, source)

                clean_text = self.clean_comment_text(comment_text)

                comment_type = "regular"
                if comment_node.type == "marginalia":
                    comment_type = "block"
                elif clean_text:
                    upper_text = clean_text.upper()
                    if any(
                        prefix in upper_text
                        for prefix in ["TODO:", "FIXME:", "HACK:", "NOTE:", "WARNING:"]
                    ):
                        comment_type = "annotation"

                metadata["comment_type"] = comment_type

        return metadata
