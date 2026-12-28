"""Haskell language mapping for the unified parser architecture.

This mapping extracts semantic concepts from Haskell source using the
Tree-sitter grammar. It leverages the base mapping adapter so function
definitions, data/newtype declarations, type synonyms, and type classes can be
fed into the universal ConceptExtractor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tree_sitter import Node as TSNode

from chunkhound.core.types.common import Language
from chunkhound.parsers.mappings.base import MAX_CONSTANT_VALUE_LENGTH, BaseMapping
from chunkhound.parsers.universal_engine import UniversalConcept

_FUNCTION_LIKE_NODES = {
    "function",
    "bind",
    "pattern_synonym",
    "signature",
    "foreign_import",
}

# A top-level name is spread over these sibling nodes: its signature and equations
_EQUATION_NODES = {"function", "bind"}
_COMMENT_NODES = {"comment", "haddock"}

_DEFINITION_KINDS = {
    "bind": "variable",
    "function": "function",
    "foreign_import": "function",
    "data_type": "type",
    "newtype": "type",
    "data_family": "type",
    "data_instance": "type",
    "type_family": "type",
    "type_synomym": "type_alias",
    "type_instance": "type_alias",
    "class": "class",
    "instance": "instance",
    "deriving_instance": "instance",
}


class HaskellMapping(BaseMapping):
    """Haskell-specific mapping implementation."""

    def __init__(self) -> None:
        super().__init__(Language.HASKELL)

    # BaseMapping abstract methods -------------------------------------------------
    def get_function_query(self) -> str:
        """Capture top-level function bindings."""
        return """
            (function
                name: (_) @function_name
            ) @function_def

            (bind
                name: (_) @function_name
            ) @function_def

            (pattern_synonym
                (signature
                    synonym: (_) @function_name
                )
            ) @function_def

            (pattern_synonym
                (equation
                    synonym: (_) @function_name
                )
            ) @function_def
        """

    def get_class_query(self) -> str:
        """Capture algebraic data types, newtypes, type synonyms, and type classes."""
        return """
            (data_type
                name: (_) @class_name
            ) @class_def

            (newtype
                name: (_) @class_name
            ) @class_def

            (type_synomym
                name: (_) @class_name
            ) @class_def

            (type_family
                name: (_) @class_name
            ) @class_def

            (data_family
                name: (_) @class_name
            ) @class_def

            (instance
                name: (_) @class_name
            ) @class_def

            (class
                name: (_) @class_name
            ) @class_def
        """

    def get_method_query(self) -> str:
        """Capture methods defined inside type classes."""
        return """
            (class
                declarations: (class_declarations
                    (function
                        name: (_) @method_name
                    ) @method_def
                )
            )

            (class
                declarations: (_
                    (function
                        name: (_) @method_name
                    ) @method_def
                )
            )

            (class
                declarations: (_
                    (bind
                        name: (_) @method_name
                    ) @method_def
                )
            )

            (instance
                declarations: (_
                    (function
                        name: (_) @method_name
                    ) @method_def
                )
            )

            (instance
                declarations: (_
                    (bind
                        name: (_) @method_name
                    ) @method_def
                )
            )
        """

    def get_comment_query(self) -> str:
        """Capture line, block, and Haddock comments."""
        return """
            (comment) @comment
            (haddock) @comment
        """

    def extract_function_name(self, node: TSNode | None, source: str) -> str:
        """Extract the bound function name, falling back when necessary."""
        if node is None:
            return self.get_fallback_name(node, "function")

        # Reached by the _FUNCTION_LIKE_NODES, which all have a named child.
        # An infix definition such as `a |+| b = ...` has the operator as its name
        head = node.named_child(0)
        while head is not None and head.type in {"parens", "function_head_parens"}:
            head = head.named_child(0)
        if head is not None and head.type == "infix":
            operator = head.child_by_field_name("operator")
            if operator is not None:
                return self.get_node_text(operator, source).strip().strip("`")

        if node.type == "foreign_import":
            node = node.child_by_field_name("signature") or node

        # Functions and binds expose 'name'; pattern synonyms expose 'synonym'
        name_node = node.child_by_field_name("name")
        if name_node is None:
            # `f, g :: Int -> Int` declares several names
            name_node = node.child_by_field_name("names")
        if name_node is None and node.type == "pattern_synonym":
            name_node = node.child_by_field_name("synonym")
        if name_node is None and node.child_count > 0:
            name_node = node.child(0)

        if name_node is not None:
            text = self.get_node_text(name_node, source).strip()
            if name_node.type == "prefix_id":
                text = text.strip("()").strip()
            if text:
                return text

        return self.get_fallback_name(node, "function")

    def extract_class_name(self, node: TSNode | None, source: str) -> str:
        """Extract the declared type name for data/newtype/class/type synonym."""
        if node is None:
            return self.get_fallback_name(node, "type")

        if node.type == "data_instance":
            # Wraps the data_type or newtype that it declares
            node = next(iter(node.named_children), node)

        name_node = node.child_by_field_name("name")
        if name_node is None:
            return self.get_fallback_name(node, "type")

        text = self.get_node_text(name_node, source).strip()
        # Instances share the name of their class, so add the type they are for
        patterns = node.child_by_field_name("patterns")
        if patterns is not None and patterns.type == "type_patterns":
            text = f"{text} {self.get_node_text(patterns, source).strip()}"
        if text:
            return text

        return self.get_fallback_name(node, "type")

    # Optional overrides -----------------------------------------------------------
    # Uses BaseMapping default filtering behaviour.

    # LanguageMapping protocol methods --------------------------------------------
    def get_query_for_concept(self, concept: UniversalConcept) -> str | None:  # type: ignore[override]
        """Provide universal concept queries for Haskell.

        Returns:
            Tree-sitter query string for the requested universal concept, or None.
        """
        if concept == UniversalConcept.DEFINITION:
            # The grammar uses "function" for the type `a -> b` as well; only that
            # one has a parameter field. "type_synomym" is the grammar's spelling.
            return """
            (function !parameter) @definition

            (bind) @definition

            (pattern_synonym) @definition

            (foreign_import) @definition

            (declarations
                [
                    (signature)
                    (data_type)
                    (newtype)
                    (type_synomym)
                    (type_family)
                    (data_family)
                    (type_instance)
                    (data_instance)
                    (class)
                    (instance)
                    (deriving_instance)
                ] @definition
            )
            """

        elif concept == UniversalConcept.BLOCK:
            # Methods (functions/binds) defined within class or instance declarations
            return """
            (class
                declarations: (_
                    (function
                        name: (_) @method_name
                    ) @definition
                )
            )

            (class
                declarations: (_
                    (bind
                        name: (_) @method_name
                    ) @definition
                )
            )

            (instance
                declarations: (_
                    (function
                        name: (_) @method_name
                    ) @definition
                )
            )

            (instance
                declarations: (_
                    (bind
                        name: (_) @method_name
                    ) @definition
                )
            )
            """

        elif concept == UniversalConcept.COMMENT:
            return """
            (comment) @definition
            (haddock) @definition
            """

        elif concept == UniversalConcept.IMPORT:
            # Capture import declarations (module name will be parsed from text)
            return """
            (import) @definition
            """

        elif concept == UniversalConcept.STRUCTURE:
            # Capture module header (module X where ...) if present
            return """
            (header
                module: (module) @module_name
            ) @definition
            """

        return None

    def extract_name(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> str:  # type: ignore[override]
        """Extract name for a universal concept using Haskell semantics."""
        # Decode once
        source = content.decode("utf-8", errors="replace")

        # Prefer unified name capture when present
        if concept == UniversalConcept.DEFINITION:
            if "name" in captures:
                text = self.get_node_text(captures["name"], source).strip()
                if text:
                    return text
            # Fallback to function/class extractors
            def_node = captures.get("definition") or next(iter(captures.values()), None)
            # Heuristic: use function extractor when node appears to be function-like
            if def_node is not None:
                if def_node.type in _FUNCTION_LIKE_NODES:
                    return self.extract_function_name(def_node, source)
                else:
                    return self.extract_class_name(def_node, source)
            return "unnamed_definition"

        elif concept == UniversalConcept.BLOCK:
            if "method_name" in captures:
                text = self.get_node_text(captures["method_name"], source).strip()
                if text:
                    return text
            # Fallback to function name from definition node
            def_node = captures.get("definition") or next(iter(captures.values()), None)
            return (
                self.extract_method_name(def_node, source)
                if def_node
                else "unnamed_block"
            )

        elif concept == UniversalConcept.COMMENT:
            # Location-based comment name for consistency
            node = captures.get("definition") or next(iter(captures.values()), None)
            if node is not None:
                line = node.start_point[0] + 1
                return f"comment_line_{line}"
            return "unnamed_comment"

        elif concept == UniversalConcept.IMPORT:
            # Parse module name from the import line text
            node = captures.get("definition") or next(iter(captures.values()), None)
            if node is not None:
                text = self.get_node_text(node, source)
                return self._extract_import_module_name(text)
            return "import_unknown"

        elif concept == UniversalConcept.STRUCTURE:
            if "module_name" in captures:
                return self.get_node_text(captures["module_name"], source).strip()
            return "module_unknown"

        return f"unnamed_{concept.value}"

    def extract_content(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> str:  # type: ignore[override]
        """Extract raw content for the captured node."""
        source = content.decode("utf-8", errors="replace")
        node = captures.get("definition") or next(iter(captures.values()), None)
        if node is None:
            return ""
        if concept == UniversalConcept.DEFINITION:
            group = self._declaration_group(node, source)
            if group:
                if node != group[0]:
                    # Part of the chunk that starts at the first of the group
                    return ""
                captures["definition_end"] = group[-1]
                for member in group:
                    if member.type in _EQUATION_NODES:
                        captures["equation"] = member
                        break
                return content[node.start_byte : group[-1].end_byte].decode(
                    "utf-8", errors="replace"
                )
        return self.get_node_text(node, source)

    def extract_metadata(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> dict[str, Any]:  # type: ignore[override]
        """Provide light metadata for concepts."""
        meta: dict[str, Any] = {
            "concept": concept.value,
            "language": self.language.value,
        }
        node = captures.get("definition") or next(iter(captures.values()), None)
        if node is not None:
            meta["node_type"] = getattr(node, "type", "")
        if concept == UniversalConcept.DEFINITION and node is not None:
            kind = self._definition_kind(node)
            equation = captures.get("equation")
            # A signature through a type synonym does not show that it is a function
            if equation is not None and equation.type == "function":
                kind = "function"
            if kind:
                meta["kind"] = kind
            if kind == "instance":
                meta["chunk_type_hint"] = "class"
        if concept == UniversalConcept.IMPORT:
            # Also include full import text
            src = content.decode("utf-8", errors="replace")
            if node is not None:
                meta["import_text"] = self.get_node_text(node, src).strip()
        return meta

    # Helpers ----------------------------------------------------------------------
    def _definition_kind(self, node: TSNode) -> str | None:
        """Return the semantic kind of a definition node."""
        if node.type == "signature":
            # `f :: forall a. Show a => a -> String` nests the function type
            type_node = node.child_by_field_name("type")
            while type_node is not None and type_node.type in {"forall", "context"}:
                type_node = type_node.child_by_field_name("type")
            is_function = type_node is not None and type_node.type == "function"
            return "function" if is_function else "variable"
        return _DEFINITION_KINDS.get(node.type)

    def _declaration_group(self, node: TSNode, source: str) -> list[TSNode]:
        """Return the signature and equations of the name that node declares.

        Empty when node is not a top-level signature or equation of one name.
        Comments between the parts are skipped.
        """
        name = self._declared_name(node, source)
        if name is None:
            return []

        group = [node]
        for step in ("prev_named_sibling", "next_named_sibling"):
            sibling = getattr(node, step)
            while sibling is not None:
                if sibling.type not in _COMMENT_NODES:
                    if self._declared_name(sibling, source) != name:
                        break
                    group.append(sibling)
                sibling = getattr(sibling, step)
        return sorted(group, key=lambda member: member.start_byte)

    def _declared_name(self, node: TSNode, source: str) -> str | None:
        """Name of a top-level signature or equation, else None."""
        if node.parent is None or node.parent.type != "declarations":
            return None
        is_signature = (
            node.type == "signature" and node.child_by_field_name("name") is not None
        )
        if not is_signature and node.type not in _EQUATION_NODES:
            return None
        return self.extract_function_name(node, source)

    def _extract_import_module_name(self, text: str) -> str:
        """Heuristic extraction of module name from an import line."""
        # Remove leading/trailing spaces and normalize whitespace
        stripped = " ".join((text or "").strip().split())
        if not stripped.lower().startswith("import "):
            return "import_unknown"
        # Remove leading 'import'
        rest = stripped[len("import ") :]
        # Drop optional qualifiers and take the first token as module name
        tokens = rest.replace("(", " ").replace(")", " ").split()
        filtered: list[str] = []
        skip_next = False
        keywords = {"qualified", "safe", "{-#", "#-"}
        for i, tok in enumerate(tokens):
            if skip_next:
                skip_next = False
                continue
            low = tok.lower()
            if low in keywords:
                continue
            if low == "as" or low == "hiding":
                # Stop before alias/hiding details
                break
            filtered.append(tok)
            break
        return filtered[0] if filtered else "import_unknown"

    def extract_constants(
        self, concept: UniversalConcept, captures: dict[str, TSNode], content: bytes
    ) -> list[dict[str, str]] | None:
        """Extract constant definitions from Haskell code.

        Identifies bindings with simple constant patterns (literals, lists, etc.)
        from multiple contexts:
        - Top-level bindings: `maxValue = 100`
        - Let bindings: `let localConst = 42 in ...`
        - Where clauses: `... where x = 10`

        Rejects function definitions (bindings with parameters) and complex
        expressions (lambdas, case, let, do, etc.).

        Args:
            concept: The universal concept being extracted
            captures: Dictionary of capture names to tree-sitter nodes
            content: Source code as bytes

        Returns:
            List of constant dictionaries with 'name' and 'value' keys, or None
        """
        if concept != UniversalConcept.DEFINITION:
            return None

        # The equation when the chunk starts at its signature
        def_node = captures.get("equation") or captures.get("definition")
        if not def_node or def_node.type not in ["function", "bind"]:
            return None

        # Skip function definitions (they have patterns)
        if def_node.type == "function":
            return None

        source = content.decode("utf-8")

        # Extract name from variable node
        name_node = def_node.child_by_field_name("name")
        if not name_node:
            return None

        name = self.get_node_text(name_node, source).strip()

        # Must start with lowercase (Haskell naming convention)
        if not name or not name[0].islower():
            return None

        # Get the match node (contains = and RHS)
        match_node = def_node.child_by_field_name("match")
        if not match_node:
            return None

        # Find the RHS value node (skip the '=' token)
        value_node = None
        for child in match_node.children:
            if child.type != "=":
                value_node = child
                break

        if not value_node:
            return None

        # Check if the value is a simple constant
        # Accept: literal, list, variable, record, tuple, string
        # Reject: lambda, case, let, where, do, function application with complex args
        simple_value_types = {
            "literal",
            "list",
            "variable",
            "record",
            "tuple",
            "string",
            "quoted_name",
            "con_unit",
            "integer",
            "float",
            "char",
        }

        # Reject complex expressions
        if value_node.type in {"lambda", "case", "let_in", "do"}:
            return None

        # For other types, check if children are simple (heuristic)
        # This handles constructors like "Just 42" or "Config {...}"
        if value_node.type not in simple_value_types:
            # Check if it contains lambda, case, let, etc. in subtree
            if self._contains_complex_expression(value_node):
                return None

        # Extract value text
        value = self.get_node_text(value_node, source).strip()

        # Truncate long values
        if len(value) > MAX_CONSTANT_VALUE_LENGTH:
            value = value[:MAX_CONSTANT_VALUE_LENGTH] + "..."

        return [{"name": name, "value": value}]

    def _contains_complex_expression(self, node: TSNode) -> bool:
        """Check if node contains complex expressions (lambda, case, let, etc.)."""
        complex_types = {"lambda", "case", "let_in", "do", "where"}

        if node.type in complex_types:
            return True

        # Recursively check children (limit depth to avoid performance issues)
        for child in node.children:
            if self._contains_complex_expression(child):
                return True

        return False

    def resolve_import_paths(
        self, import_text: str, base_dir: Path, source_file: Path
    ) -> list[Path]:
        """Resolve import path for Haskell.

        Haskell module resolution is complex and typically handled by the build system.

        Args:
            import_text: The import statement text
            base_dir: Base directory of the project
            source_file: Path to the file containing the import

        Returns:
            Empty list (Haskell module resolution is complex, not file-based)
        """
        # Haskell module resolution is complex, return empty list
        return []
