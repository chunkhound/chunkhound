"""Go language mapping for unified parser architecture.

This module provides Go-specific tree-sitter queries and extraction logic
for the universal concept system. It maps Go's AST nodes to universal
semantic concepts used by the unified parser.
"""

import re
from pathlib import Path
from typing import Any, assert_never

from tree_sitter import Node

from chunkhound.core.types.common import Language
from chunkhound.parsers.mappings.base import MAX_CONSTANT_VALUE_LENGTH, BaseMapping
from chunkhound.parsers.universal_engine import UniversalConcept


class GoMapping(BaseMapping):
    """Go-specific tree-sitter mapping for universal concepts."""

    def __init__(self) -> None:
        """Initialize Go mapping."""
        super().__init__(Language.GO)

    # BaseMapping required methods
    def get_function_query(self) -> str:
        """Get tree-sitter query pattern for function definitions."""
        return """
        (function_declaration
            name: (identifier) @func_name
        ) @func_def
        """

    def get_class_query(self) -> str:
        """Get tree-sitter query for struct definitions.

        Go's equivalent of classes.
        """
        return """
        (type_declaration
            (type_spec
                name: (type_identifier) @struct_name
                type: (struct_type) @struct_type
            )
        ) @struct_def
        """

    def get_comment_query(self) -> str:
        """Get tree-sitter query pattern for comments."""
        return """
        (comment) @comment
        """

    def extract_function_name(self, node: Node | None, source: str) -> str:
        """Extract function name from a function definition node."""
        if node is None:
            return self.get_fallback_name(node, "function")

        # Find the function name child
        name_node = self.find_child_by_type(node, "identifier")
        if name_node:
            return self.get_node_text(name_node, source).strip()

        return self.get_fallback_name(node, "function")

    def extract_class_name(self, node: Node | None, source: str) -> str:
        """Extract struct name from a struct definition node."""
        if node is None:
            return self.get_fallback_name(node, "struct")

        # Navigate to the type_spec and find the type_identifier
        for child in self.walk_tree(node):
            if child and child.type == "type_identifier":
                return self.get_node_text(child, source).strip()

        return self.get_fallback_name(node, "struct")

    # LanguageMapping protocol methods
    def get_query_for_concept(self, concept: UniversalConcept) -> str | None:
        """Get tree-sitter query for universal concept in Go."""

        if concept == UniversalConcept.DEFINITION:
            return """
            (function_declaration
                name: (identifier) @name
            ) @definition

            (method_declaration
                receiver: (parameter_list
                    (parameter_declaration
                        type: (_) @receiver_type
                    )
                )
                name: (field_identifier) @name
            ) @definition

            (type_declaration
                [
                    (type_spec name: (type_identifier) @name)
                    (type_alias name: (type_identifier) @name)
                ] @type_spec
            ) @definition

            (const_declaration) @definition
            """

        elif concept == UniversalConcept.BLOCK:
            return """
            (block) @definition

            (if_statement
                condition: (_)
                consequence: (block) @block
            ) @definition

            (for_statement
                body: (block) @block
            ) @definition

            (expression_switch_statement
                (expression_case) @case
            ) @definition
            """

        elif concept == UniversalConcept.COMMENT:
            return """
            (comment) @definition
            """

        elif concept == UniversalConcept.IMPORT:
            return """
            (import_declaration
                (import_spec
                    path: (_) @import_path
                )
            ) @definition

            (import_declaration
                (import_spec_list
                    (import_spec
                        path: (_) @import_path
                    ) @definition
                )
            )

            (package_clause
                (package_identifier) @package_name
            ) @definition
            """

        elif concept == UniversalConcept.STRUCTURE:
            return """
            (source_file
                (package_clause) @package
                (import_declaration)* @imports
            ) @definition
            """

        assert_never(concept)

    def extract_name(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> str:
        """Extract name from captures for this concept."""

        source = content

        if concept == UniversalConcept.DEFINITION:
            # Check if this is a const_declaration
            def_node = captures.get("definition")
            if def_node and def_node.type == "const_declaration":
                # For const blocks with multiple constants, use location-based naming
                const_specs = self.find_children_by_type(def_node, "const_spec")
                if len(const_specs) > 1:
                    line = def_node.start_point[0] + 1
                    return f"const_block_line_{line}"
                # For single const, extract name from const_spec
                elif len(const_specs) == 1:
                    name_node = self.find_child_by_type(const_specs[0], "identifier")
                    if name_node:
                        return self.get_node_text(name_node, source).strip()

            # Try to get the name from various capture groups
            if "name" in captures:
                name_node = captures["name"]
                name = self.get_node_text(name_node, source).strip()

                # For methods, prepend receiver type
                if "receiver_type" in captures:
                    receiver_type_node = captures["receiver_type"]
                    receiver_type = self.get_node_text(
                        receiver_type_node, source
                    ).strip()
                    # Remove pointer indicators for cleaner names
                    receiver_type = receiver_type.lstrip("*")
                    return f"{receiver_type}.{name}"

                return name

            return "unnamed_definition"

        elif concept == UniversalConcept.BLOCK:
            # Use location-based naming for blocks
            if "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                return f"block_line_{line}"

            return "unnamed_block"

        elif concept == UniversalConcept.COMMENT:
            # Use location-based naming for comments
            if "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                return f"comment_line_{line}"

            return "unnamed_comment"

        elif concept == UniversalConcept.IMPORT:
            if "import_path" in captures:
                path_node = captures["import_path"]
                path = self.get_node_text(path_node, source).strip()
                # Remove quotes from string literal
                path = path.strip('"`')
                # Extract package name from path
                parts = path.split("/")
                if parts:
                    return f"import_{parts[-1]}"
                return "import_unknown"
            elif "package_name" in captures:
                pkg_node = captures["package_name"]
                pkg_name = self.get_node_text(pkg_node, source).strip()
                return f"package_{pkg_name}"

            return "unnamed_import"

        elif concept == UniversalConcept.STRUCTURE:
            return "file_structure"

        assert_never(concept)

    def extract_content(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> str:
        """Extract content from captures for this concept."""

        source = content

        if "definition" in captures:
            node = captures["definition"]
            return self.get_node_text(node, source)
        elif captures:
            # Use the first available capture
            node = list(captures.values())[0]
            return self.get_node_text(node, source)

        return ""

    def extract_metadata(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> dict[str, Any]:
        """Extract Go-specific metadata."""

        source = content
        metadata: dict[str, Any] = {}

        if concept == UniversalConcept.DEFINITION:
            # Extract function/method specific metadata
            def_node = captures.get("definition")
            if def_node:
                metadata["node_type"] = def_node.type

                # For functions, extract parameters and return type
                if def_node.type == "function_declaration":
                    metadata["kind"] = "function"
                    params = self._extract_function_parameters(def_node, source)
                    metadata["parameters"] = params
                    return_type = self._extract_function_return_type(def_node, source)
                    if return_type:
                        metadata["return_type"] = return_type

                # For methods, extract receiver info
                elif def_node.type == "method_declaration":
                    metadata["kind"] = "method"
                    params = self._extract_function_parameters(def_node, source)
                    metadata["parameters"] = params
                    return_type = self._extract_function_return_type(def_node, source)
                    if return_type:
                        metadata["return_type"] = return_type

                    if "receiver_type" in captures:
                        receiver_node = captures["receiver_type"]
                        metadata["receiver_type"] = self.get_node_text(
                            receiver_node, source
                        ).strip()

                # For type definitions, extract type kind
                elif def_node.type == "type_declaration":
                    metadata["kind"] = "type"
                    # Record whether the named type is a struct or an interface
                    type_spec = captures.get("type_spec")
                    type_node = (
                        type_spec.child_by_field_name("type") if type_spec else None
                    )
                    if type_node and type_node.type in (
                        "struct_type",
                        "interface_type",
                    ):
                        metadata["type_kind"] = type_node.type

                # For const declarations
                elif def_node.type == "const_declaration":
                    metadata["kind"] = "constant"

        elif concept == UniversalConcept.IMPORT:
            if "import_path" in captures:
                path_node = captures["import_path"]
                import_path = self.get_node_text(path_node, source).strip().strip('"`')
                metadata["import_path"] = import_path

                # Extract package name from import path
                parts = import_path.split("/")
                if parts:
                    metadata["package_name"] = parts[-1]

            elif "package_name" in captures:
                pkg_node = captures["package_name"]
                metadata["package_name"] = self.get_node_text(pkg_node, source).strip()

        elif concept == UniversalConcept.COMMENT:
            if "definition" in captures:
                comment_node = captures["definition"]
                comment_text = self.get_node_text(comment_node, source)

                # Determine comment type
                if comment_text.startswith("//"):
                    metadata["comment_type"] = "line"
                elif comment_text.startswith("/*"):
                    metadata["comment_type"] = "block"

                # Check if it's a doc comment (starts with specific patterns)
                clean_text = self.clean_comment_text(comment_text)
                is_doc = False
                if clean_text:
                    if clean_text.startswith("Package "):
                        is_doc = True
                    else:
                        for prefix in ["TODO:", "FIXME:", "NOTE:", "HACK:"]:
                            if clean_text.startswith(prefix):
                                is_doc = True
                                break

                if is_doc:
                    metadata["is_doc_comment"] = True

        return metadata

    def _extract_function_parameters(self, func_node: Node, source: bytes) -> list[str]:
        """Extract parameter types from a Go function or method node."""
        parameters: list[str] = []

        # A method has its receiver in a parameter_list too, so go by field name
        param_list = func_node.child_by_field_name("parameters")
        if param_list is None:
            return parameters

        for param_decl in param_list.named_children:
            type_node = param_decl.child_by_field_name("type")
            if type_node is None:
                continue

            param_type = self.get_node_text(type_node, source).strip()
            if param_decl.type == "variadic_parameter_declaration":
                param_type = f"...{param_type}"

            # `a, b int` is one declaration with two names
            names = param_decl.children_by_field_name("name")
            parameters.extend([param_type] * max(len(names), 1))

        return parameters

    def _extract_function_return_type(
        self, func_node: Node, source: bytes
    ) -> str | None:
        """Extract return type from a Go function or method node."""
        result = func_node.child_by_field_name("result")
        if result is None:
            return None
        return self.get_node_text(result, source).strip()

    def extract_constants(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> list[dict[str, str]] | None:
        """Extract constant definitions from Go const declarations.

        Args:
            concept: Universal concept being processed
            captures: Captured nodes from tree-sitter query
            content: Source file content as bytes

        Returns:
            List of constant dictionaries with name, value, and optional type,
            or None if no constants found
        """
        if concept != UniversalConcept.DEFINITION:
            return None

        def_node = captures.get("definition")
        if not def_node or def_node.type != "const_declaration":
            return None

        source = content
        constants = []

        # Find all const_spec nodes (handles both single and block const declarations)
        const_specs = self.find_children_by_type(def_node, "const_spec")

        for const_spec in const_specs:
            # Extract name (identifier)
            name_node = self.find_child_by_type(const_spec, "identifier")
            if not name_node:
                continue

            name = self.get_node_text(name_node, source).strip()

            # Extract value (expression after =)
            value = None
            const_type = None

            # Navigate children to find type and value
            found_equals = False
            for i in range(const_spec.child_count):
                child = const_spec.child(i)
                if not child:
                    continue

                # After identifier, look for optional type then value
                if child == name_node:
                    continue

                # Check for type (appears before = or value)
                if not found_equals and child.type in [
                    "type_identifier",
                    "qualified_type",
                    "pointer_type",
                    "array_type",
                    "slice_type",
                ]:
                    const_type = self.get_node_text(child, source).strip()
                    continue

                # Check for equals sign
                if child.type == "=":
                    found_equals = True
                    continue

                # After equals, next non-whitespace is the value
                if found_equals or (i > 0 and not value):
                    # Extract value expression (literal, iota, expression, etc.)
                    value_text = self.get_node_text(child, source).strip()
                    if value_text and value_text != "=":
                        # Handle iota specially
                        if value_text == "iota" or "iota" in value_text:
                            value = "iota"
                        else:
                            # Truncate if longer than limit
                            value = (
                                value_text[:MAX_CONSTANT_VALUE_LENGTH]
                                if len(value_text) > MAX_CONSTANT_VALUE_LENGTH
                                else value_text
                            )
                        break

            # Build constant entry
            const_entry: dict[str, str] = {"name": name}
            if value:
                const_entry["value"] = value
            if const_type:
                const_entry["type"] = const_type

            constants.append(const_entry)

        return constants if constants else None

    def resolve_import_paths(
        self, import_text: str, base_dir: Path, source_file: Path
    ) -> list[Path]:
        """Resolve Go import to file path.

        Args:
            import_text: Import statement text (e.g., 'import "path/to/pkg"')
            base_dir: Project root directory
            source_file: Path to the file containing the import

        Returns:
            Path to the imported file (empty list if not found)
        """
        # Extract package path from: import "path/to/pkg" or "pkg"
        match = re.search(r"""import\s+(?:[\w.]+\s+)?["'`](.+?)["'`]""", import_text)
        if not match:
            # A spec from an import block has no `import` keyword
            match = re.search(r"""["'`](.+?)["'`]""", import_text)

        if not match:
            return []

        pkg_path = match.group(1)
        if not pkg_path:
            return []

        # Skip standard library (no dots typically) and external packages
        # Local packages typically start with the module name
        # For simplicity, try to find in project

        # Try as relative path from base_dir
        pkg_dir = base_dir / pkg_path
        if pkg_dir.is_dir():
            # Return first .go file in the package
            go_files = list(pkg_dir.glob("*.go"))
            if go_files:
                # Prefer non-test file
                for f in go_files:
                    if not f.name.endswith("_test.go"):
                        return [f]
                return [go_files[0]]

        # Try internal/ or pkg/ directories
        for prefix in ["internal/", "pkg/", "cmd/"]:
            pkg_dir = base_dir / prefix / pkg_path.split("/")[-1]
            if pkg_dir.is_dir():
                go_files = list(pkg_dir.glob("*.go"))
                if go_files:
                    return [go_files[0]]

        return []
