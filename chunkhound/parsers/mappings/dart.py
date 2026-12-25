"""Dart language mapping for unified parser architecture.

This module provides Dart-specific tree-sitter queries and extraction logic
for mapping Dart AST nodes to semantic chunks.
"""

import re
from pathlib import Path
from typing import Any

from chunkhound.core.types.common import Language
from chunkhound.parsers.mappings.base import MAX_CONSTANT_VALUE_LENGTH, BaseMapping
from chunkhound.parsers.universal_engine import UniversalConcept

_FUNCTION_NODES = {
    "function_signature",
    "getter_signature",
    "setter_signature",
    "method_signature",
    "declaration",
    "lambda_expression",
}

_VARIABLE_LISTS = {"initialized_identifier_list", "static_final_declaration_list"}

_VARIABLE_PREFIXES = {
    "late",
    "const_builtin",
    "final_builtin",
    "inferred_type",
    "type_identifier",
    "type_arguments",
    "nullable_type",
    "function_type",
    "record_type",
    "static",
    ".",
}

_IMPORT_KEYWORDS = {"library_export": "export", "part_directive": "part"}


class DartMapping(BaseMapping):
    """Dart-specific tree-sitter mapping implementation.

    Handles Dart's unique language features including:
    - Function definitions with async support
    - Class definitions with inheritance and mixins
    - Method definitions within classes
    - Dart-specific constructs (async/await, extensions, mixins)
    - Comments and documentation
    - Import statements

    Implements both BaseMapping and LanguageMapping protocols for universal
    concept extraction and rich metadata generation.
    """

    def __init__(self) -> None:
        """Initialize Dart mapping."""
        super().__init__(Language.DART)

    def get_function_query(self) -> str:
        """Get tree-sitter query pattern for Dart function definitions.

        Delegates to UniversalConcept.DEFINITION query to avoid duplication.
        """
        return self.get_query_for_concept(UniversalConcept.DEFINITION) or ""

    def get_class_query(self) -> str:
        """Get tree-sitter query pattern for Dart class definitions.

        Delegates to UniversalConcept.DEFINITION query to avoid duplication.
        """
        return self.get_query_for_concept(UniversalConcept.DEFINITION) or ""

    def get_method_query(self) -> str:
        """Get tree-sitter query pattern for Dart method definitions.

        Delegates to UniversalConcept.DEFINITION query to avoid duplication.
        """
        return self.get_query_for_concept(UniversalConcept.DEFINITION) or ""

    def get_comment_query(self) -> str:
        """Get tree-sitter query pattern for Dart comments.

        Delegates to UniversalConcept.COMMENT query to avoid duplication.
        """
        return self.get_query_for_concept(UniversalConcept.COMMENT) or ""

    def get_docstring_query(self) -> str:
        """Get tree-sitter query pattern for Dart documentation comments.

        Delegates to UniversalConcept.COMMENT query to avoid duplication.
        """
        return self.get_query_for_concept(UniversalConcept.COMMENT) or ""

    def get_import_query(self) -> str:
        """Get tree-sitter query pattern for Dart import statements.

        Handles:
        - Regular imports: import 'package:...'
        - Prefixed imports: import 'package:...' as prefix
        - Show/hide imports: import 'package:...' show X hide Y
        - Deferred imports: import 'package:...' deferred as prefix

        Returns:
            Tree-sitter query string for finding Dart import statements
        """
        return """
            (library_import) @import
        """

    def extract_function_name(self, node: Any, source: str) -> str:
        """Extract function name from a Dart function definition node.

        Args:
            node: Tree-sitter function definition node
            source: Source code string

        Returns:
            Function name or fallback name if extraction fails
        """
        if node is None:
            return self.get_fallback_name(node, "function")

        # Try to find identifier child node for function name
        name_node = self.find_child_by_type(node, "identifier")
        if name_node:
            name = self.get_node_text(name_node, source).strip()
            if name:
                return name

        # Handle function signatures separately
        if node.type == "function_signature":
            name_node = self.find_child_by_type(node, "identifier")
            if name_node:
                name = self.get_node_text(name_node, source).strip()
                if name:
                    return name

        return self.get_fallback_name(node, "function")

    def extract_class_name(self, node: Any, source: str) -> str:
        """Extract class name from a Dart class definition node.

        Args:
            node: Tree-sitter class definition node
            source: Source code string

        Returns:
            Class name or fallback name if extraction fails
        """
        if node is None:
            return self.get_fallback_name(node, "class")

        # Handle regular classes, enums, and mixins
        if node.type in ["class_definition", "enum_declaration", "mixin_declaration"]:
            name_node = self.find_child_by_type(node, "identifier")
            if name_node:
                name = self.get_node_text(name_node, source).strip()
                if name:
                    return name

        return self.get_fallback_name(node, "class")

    def extract_method_name(self, node: Any, source: str) -> str:
        """Extract method name from a Dart method definition node.

        Args:
            node: Tree-sitter method definition node
            source: Source code string

        Returns:
            Method name or fallback name if extraction fails
        """
        if node is None:
            return self.get_fallback_name(node, "method")

        # Handle method signatures within classes
        if node.type == "method_signature":
            # Look for the function signature within the method signature
            func_sig_node = self.find_child_by_type(node, "function_signature")
            if func_sig_node:
                name_node = self.find_child_by_type(func_sig_node, "identifier")
                if name_node:
                    name = self.get_node_text(name_node, source).strip()
                    if name:
                        return name

        # Fallback to looking for identifier directly
        name_node = self.find_child_by_type(node, "identifier")
        if name_node:
            name = self.get_node_text(name_node, source).strip()
            if name:
                return name

        return self.get_fallback_name(node, "method")

    def extract_parameters(self, node: Any, source: str) -> list[str]:
        """Extract parameter names from a Dart function/method node.

        Handles:
        - Regular parameters
        - Optional positional parameters
        - Named parameters
        - Default values

        Args:
            node: Tree-sitter function/method definition node
            source: Source code string

        Returns:
            List of parameter names
        """
        if node is None:
            return []

        parameters: list[str] = []

        # Find the formal parameter list
        params_node = self.find_child_by_type(node, "formal_parameter_list")
        if not params_node:
            return parameters

        # Extract parameters from the parameter list
        for child in self.walk_tree(params_node):
            if child and child.type == "formal_parameter":
                # Get the parameter name
                name_node = self.find_child_by_type(child, "identifier")
                if name_node:
                    param_name = self.get_node_text(name_node, source).strip()
                    if param_name:
                        parameters.append(param_name)

        return parameters

    def should_include_node(self, node: Any, source: str) -> bool:
        """Determine if a node should be included as a chunk.

        Override to add Dart-specific filtering logic.

        Args:
            node: Tree-sitter node
            source: Source code string

        Returns:
            True if node should be included, False otherwise
        """
        if node is None:
            return False

        # Exclude synthetic nodes or nodes without meaningful content
        node_text = self.get_node_text(node, source).strip()
        if len(node_text) < 3:  # Too short to be meaningful
            return False

        return True

    # UniversalConcept interface methods

    def get_query_for_concept(self, concept: "UniversalConcept") -> str | None:
        """Get tree-sitter query for universal concept in Dart."""

        if concept == UniversalConcept.DEFINITION:
            # A body is the next sibling of its signature, not a child of it
            return """
            (program
                [
                    (function_signature)
                    (getter_signature)
                    (setter_signature)
                ] @definition
                .
                (function_body)? @definition_end
            )

            (_
                [
                    (method_signature)
                    (declaration (function_signature))
                    (declaration (getter_signature))
                    (declaration (setter_signature))
                    (declaration (operator_signature))
                    (declaration (constructor_signature))
                    (declaration (constant_constructor_signature))
                    (declaration (redirecting_factory_constructor_signature))
                ] @definition
                .
                (function_body)? @definition_end
            )

            (lambda_expression
                parameters: (function_signature
                    name: (identifier) @name
                )
            ) @definition

            (class_definition
                name: (identifier) @name
            ) @definition

            (enum_declaration
                name: (identifier) @name
            ) @definition

            (mixin_declaration
                (identifier) @name
            ) @definition

            (extension_declaration) @definition

            (type_alias) @definition

            (program
                (initialized_identifier_list
                    .
                    (initialized_identifier
                        (identifier) @name
                    )
                ) @definition
            )

            (static_final_declaration_list
                (static_final_declaration
                    (identifier) @name
                )
            ) @definition
            """

        elif concept == UniversalConcept.COMMENT:
            return """
            (comment) @definition
            """

        elif concept == UniversalConcept.IMPORT:
            return """
            (library_import) @definition
            (library_export) @definition
            (part_directive) @definition
            """

        elif concept == UniversalConcept.BLOCK:
            return """
            (block) @definition

            (if_statement
                consequence: (block) @block
            ) @definition

            (if_statement
                alternative: (block) @block
            ) @definition

            (for_statement
                body: (block) @block
            ) @definition

            (while_statement
                body: (block) @block
            ) @definition

            (do_statement
                body: (block) @block
            ) @definition

            (try_statement
                (block) @block
            ) @definition

            (finally_clause
                (block) @block
            ) @definition
            """

        return None

    def extract_name(
        self, concept: "UniversalConcept", captures: dict[str, Any], content: bytes
    ) -> str:
        """Extract name from captures for this concept."""
        source = content.decode("utf-8")

        if concept == UniversalConcept.DEFINITION:
            if "name" in captures:
                name_node = captures["name"]
                name = self.get_node_text(name_node, source).strip()
                if name:
                    return name
            if "definition" in captures:
                name = self._declared_name(captures["definition"], source)
                if name:
                    return name
            return "unnamed_definition"

        elif concept == UniversalConcept.COMMENT:
            if "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                return f"comment_line_{line}"
            return "unnamed_comment"

        elif concept == UniversalConcept.IMPORT:
            if "definition" in captures:
                node = captures["definition"]
                uri = self._extract_uri(node, source)
                if uri:
                    keyword = _IMPORT_KEYWORDS.get(node.type, "import")
                    return f"{keyword} {uri}"
            return "unnamed_import"

        elif concept == UniversalConcept.BLOCK:
            # Use location-based naming for blocks
            if "block" in captures:
                node = captures["block"]
                line = node.start_point[0] + 1
                return f"block_line_{line}"
            elif "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                return f"block_line_{line}"

            return "unnamed_block"

        return "unnamed"

    def extract_content(
        self, concept: "UniversalConcept", captures: dict[str, Any], content: bytes
    ) -> str:
        """Extract content from captures for this concept."""
        source = content.decode("utf-8")

        if concept == UniversalConcept.BLOCK and "block" in captures:
            node = captures["block"]
            return self.get_node_text(node, source)
        elif "definition" in captures:
            node = captures["definition"]
            end_node = captures.get("definition_end") or node
            if node.type in _VARIABLE_LISTS:
                node = self._first_node_of_declaration(node)
                # The chunk's first line must match where its content starts
                captures["definition_start"] = node
            return content[node.start_byte : end_node.end_byte].decode("utf-8")
        elif captures:
            node = list(captures.values())[0]
            return self.get_node_text(node, source)

        return ""

    def extract_metadata(
        self, concept: "UniversalConcept", captures: dict[str, Any], content: bytes
    ) -> dict[str, Any]:
        """Extract Dart-specific metadata."""
        source = content.decode("utf-8")
        metadata: dict[str, Any] = {}

        if concept == UniversalConcept.DEFINITION:
            def_node = captures.get("definition")
            if def_node:
                metadata["node_type"] = def_node.type

                # Determine kind based on node type
                if def_node.type in _FUNCTION_NODES:
                    metadata["kind"] = self._function_kind(def_node)
                    # Check for async functions
                    body = captures.get("definition_end")
                    if body and self._is_async_function(body, source):
                        metadata["async"] = True

                elif def_node.type == "class_definition":
                    metadata["kind"] = "class"
                    # Extract inheritance and mixins
                    inheritance = self._extract_inheritance(def_node, source)
                    if inheritance:
                        metadata["inherits"] = inheritance

                elif def_node.type == "enum_declaration":
                    metadata["kind"] = "enum"

                elif def_node.type == "mixin_declaration":
                    metadata["kind"] = "mixin"
                    metadata["chunk_type_hint"] = "class"

                elif def_node.type == "extension_declaration":
                    metadata["kind"] = "extension"
                    metadata["chunk_type_hint"] = "class"
                    extended_type = self._extract_extended_type(def_node, source)
                    if extended_type:
                        metadata["extends"] = extended_type

                elif def_node.type == "type_alias":
                    metadata["kind"] = "type_alias"

                elif def_node.type in _VARIABLE_LISTS:
                    metadata["kind"] = "variable"

        elif concept == UniversalConcept.COMMENT:
            if "definition" in captures:
                comment_node = captures["definition"]
                comment_text = self.get_node_text(comment_node, source)

                if comment_text.startswith("///"):
                    metadata["comment_type"] = "doc"
                    metadata["is_doc_comment"] = True
                elif comment_text.startswith("//"):
                    metadata["comment_type"] = "line"
                elif comment_text.startswith("/*") and comment_text.endswith("*/"):
                    metadata["comment_type"] = "block"

        elif concept == UniversalConcept.IMPORT:
            if "definition" in captures:
                uri = self._extract_uri(captures["definition"], source)
                if uri:
                    metadata["module"] = uri

        elif concept == UniversalConcept.BLOCK:
            block_node = captures.get("block") or captures.get("definition")
            if block_node:
                metadata["node_type"] = block_node.type

                # Determine block context based on parent
                parent = block_node.parent
                if parent:
                    if parent.type == "if_statement":
                        # Check if this is consequence or alternative
                        for i, child in enumerate(parent.children):
                            if child == block_node:
                                if (
                                    i < len(parent.children) - 1
                                    and parent.children[i + 1].type == "else"
                                ):
                                    metadata["block_context"] = "if_consequence"
                                elif parent.children[0] == block_node:
                                    metadata["block_context"] = "if_consequence"
                                else:
                                    metadata["block_context"] = "if_alternative"
                                break
                    elif parent.type == "for_statement":
                        metadata["block_context"] = "for_body"
                    elif parent.type == "while_statement":
                        metadata["block_context"] = "while_body"
                    elif parent.type == "do_statement":
                        metadata["block_context"] = "do_body"
                    elif parent.type == "try_statement":
                        metadata["block_context"] = "try_block"
                    elif parent.type == "finally_clause":
                        metadata["block_context"] = "finally_block"
                    else:
                        metadata["block_context"] = "standalone"

        return metadata

    # Helper methods for metadata extraction
    def _is_async_function(self, node: Any, source: str) -> bool:
        """Check if a function body is async."""
        # `=> ...` bodies have the keyword directly, `{ ... }` bodies as well
        return any(child.type in ("async", "async*") for child in node.children)

    def _extract_inheritance(self, node: Any, source: str) -> list[str]:
        """Extract the superclass, mixins and interfaces from a class definition."""
        inheritance: list[str] = []

        superclass = node.child_by_field_name("superclass")
        interfaces = node.child_by_field_name("interfaces")
        clauses = [superclass, interfaces]
        if superclass is not None:
            clauses.insert(1, self.find_child_by_type(superclass, "mixins"))

        for clause in clauses:
            if clause is None:
                continue
            for type_node in self.find_children_by_type(clause, "type_identifier"):
                inheritance.append(self.get_node_text(type_node, source))

        return inheritance

    def _declared_name(self, node: Any, source: str) -> str:
        """Get the name of a declaration whose grammar node has no simple name."""
        if node.type == "extension_declaration":
            name_node = node.child_by_field_name("name")
            if name_node is None:
                return f"extension on {self._extract_extended_type(node, source)}"
            return self.get_node_text(name_node, source)

        if node.type == "type_alias":
            # `typedef Name = ...` or the older `typedef int Name(int a)`
            names = self.find_children_by_type(node, "type_identifier")
            if not names:
                return ""
            has_equals = any(child.type == "=" for child in node.children)
            return self.get_node_text(names[0 if has_equals else -1], source)

        signature = self._signature_of(node)
        if signature.type == "operator_signature":
            operator = self.find_child_by_type(signature, "binary_operator")
            if operator is None:
                # `operator []`, `operator []=` and `operator ~`
                text = self.get_node_text(signature, source)
                match = re.search(r"\boperator\s*([^\s(]+)", text)
                return f"operator {match.group(1)}" if match else "operator"
            return f"operator {self.get_node_text(operator, source)}"
        if "constructor" in signature.type:
            identifiers = self.find_children_by_type(signature, "identifier")
            return ".".join(self.get_node_text(i, source) for i in identifiers)
        name_node = signature.child_by_field_name("name")
        return self.get_node_text(name_node, source) if name_node else ""

    def _signature_of(self, node: Any) -> Any:
        """Unwrap the node around the signature of a class member."""
        if node.type in ("method_signature", "declaration"):
            for child in node.named_children:
                if child.type.endswith("_signature"):
                    return child
        return node

    def _function_kind(self, node: Any) -> str:
        """Get the kind of a function-like definition."""
        if "constructor" in self._signature_of(node).type:
            return "constructor"
        return (
            "method" if node.type in ("method_signature", "declaration") else "function"
        )

    def _first_node_of_declaration(self, node: Any) -> Any:
        """Find where a variable declaration starts.

        A top-level `final int count = 0;` has no node of its own: `final`, `int`
        and the list of names are siblings.
        """
        while (previous := node.prev_sibling) is not None:
            if previous.type not in _VARIABLE_PREFIXES:
                break
            node = previous
        return node

    def _extract_uri(self, node: Any, source: str) -> str:
        """Extract the uri of an import, export or part directive."""
        for child in self.walk_tree(node):
            if child and child.type in ("configurable_uri", "uri"):
                # Conditional imports list more uris after the first
                match = re.match(r"r?(['\"])(.*?)\1", self.get_node_text(child, source))
                return match.group(2) if match else ""
        return ""

    def _extract_extended_type(self, node: Any, source: str) -> str:
        """Extract the type being extended from extension declaration."""
        type_node = self.find_child_by_type(node, "type_identifier")
        if type_node:
            return self.get_node_text(type_node, source)
        return ""

    def extract_constants(
        self, concept: "UniversalConcept", captures: dict[str, Any], content: bytes
    ) -> list[dict[str, str]] | None:
        """Extract constant definitions from Dart code.

        Identifies const and final top-level variables as constants.

        Args:
            concept: The universal concept being extracted
            captures: Dictionary of capture names to tree-sitter nodes
            content: Source code as bytes

        Returns:
            List of constant dictionaries with 'name' and 'value' keys, or None
        """
        try:
            from chunkhound.parsers.universal_engine import UniversalConcept
        except ImportError:
            return None

        if concept != UniversalConcept.DEFINITION:
            return None

        # Get the definition node
        def_node = captures.get("definition")
        if not def_node or def_node.type != "static_final_declaration_list":
            return None

        source = content.decode("utf-8")

        # Look for const_builtin or final_builtin as SIBLINGS of the declaration list
        # In Dart AST: const/final keywords are at the same level as static_final_declaration_list
        # This works for both top-level (parent: program) and class-level (parent: declaration) scopes
        has_const_or_final = False
        decl_parent = def_node.parent
        if decl_parent:
            for sibling in decl_parent.children:
                if sibling.type in ["const_builtin", "final_builtin"]:
                    has_const_or_final = True
                    break

        if not has_const_or_final:
            return None

        # Extract variable name
        name_node = captures.get("name")
        if not name_node:
            return None

        name = self.get_node_text(name_node, source).strip()

        # Try to extract value from static_final_declaration
        value = ""
        # `const a = 1, b = 2` is one list, so use the declaration of this name
        found_equals = False
        for decl_child in name_node.parent.children:
            if found_equals:
                value = self.get_node_text(decl_child, source).strip()
                break
            found_equals = decl_child.type == "="

        # Truncate long values
        if len(value) > MAX_CONSTANT_VALUE_LENGTH:
            value = value[:MAX_CONSTANT_VALUE_LENGTH] + "..."

        return [{"name": name, "value": value}]

    def resolve_import_paths(
        self, import_text: str, base_dir: Path, source_file: Path
    ) -> list[Path]:
        """Resolve import path for Dart.

        Resolves uris relative to the importing file, and `package:` uris of the
        package that the importing file belongs to. Files outside the project
        are not returned.

        Args:
            import_text: The import, export or part directive
            base_dir: Base directory of the project
            source_file: Path to the file containing the import

        Returns:
            Path to the imported file (empty list if not found)
        """
        match = re.search(r"(?:import|export|part)\s+(['\"])(.+?)\1", import_text)
        if not match:
            return []

        path = match.group(2)
        if path.startswith("package:"):
            package, _, rest = path.removeprefix("package:").partition("/")
            package_dir = self._find_package_dir(package, base_dir, source_file)
            if package_dir is None:
                return []
            resolved = (package_dir / "lib" / rest).resolve()
        elif path.startswith("dart:"):
            return []
        else:
            resolved = (source_file.parent / path).resolve()

        inside = resolved.is_relative_to(base_dir.resolve())
        return [resolved] if inside and resolved.is_file() else []

    def _find_package_dir(
        self, package: str, base_dir: Path, source_file: Path
    ) -> Path | None:
        """Find the directory of the enclosing package if it has the given name."""
        for directory in source_file.parents:
            pubspec = directory / "pubspec.yaml"
            if pubspec.is_file():
                text = pubspec.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"^name:\s*['\"]?(\w+)", text, re.MULTILINE)
                return directory if match and match.group(1) == package else None
            if directory == base_dir:
                break
        return None
