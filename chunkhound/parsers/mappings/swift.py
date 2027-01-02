"""Swift language mapping for unified parser architecture.

This module provides Swift-specific tree-sitter queries and extraction logic
for the unified parser system. It handles Swift's unique features including:
- Classes and structs (value/reference types)
- Protocols (Swift's interface mechanism)
- Extensions (type augmentation)
- Actors (modern concurrency primitives)
- Property wrappers (@State, @Published, etc.)
- Functions and methods
- Enums with associated values
- Macro declarations
- Top-level code, as in main.swift, Package.swift and #Preview blocks
"""

import re
from pathlib import Path
from typing import Any

from loguru import logger
from tree_sitter import Node as TSNode

from chunkhound.core.types.common import Language
from chunkhound.parsers.universal_engine import TOP_LEVEL_STATEMENT, UniversalConcept

from .base import MAX_CONSTANT_VALUE_LENGTH, BaseMapping

# Code that runs with the file: main.swift, scripts, Package.swift. The grammar
# parses `#Preview { ... }` and `defer { ... }` as calls.
_TOP_LEVEL_STATEMENT_TYPES = (
    "assignment",
    "await_expression",
    "call_expression",
    "do_statement",
    "for_statement",
    "guard_statement",
    "if_statement",
    "macro_invocation",
    "repeat_while_statement",
    "switch_statement",
    "try_expression",
    "while_statement",
)


class SwiftMapping(BaseMapping):
    """Swift-specific tree-sitter mapping for semantic code extraction."""

    def __init__(self) -> None:
        """Initialize Swift mapping."""
        super().__init__(Language.SWIFT)

    def get_function_query(self) -> str:
        """Get tree-sitter query pattern for Swift function definitions.

        Captures functions, methods, initializers, and computed properties.

        Returns:
            Tree-sitter query string for finding function definitions
        """
        return """
        (function_declaration) @function_def

        (init_declaration) @function_def

        (deinit_declaration) @function_def

        (subscript_declaration) @function_def
        """

    def get_class_query(self) -> str:
        """Get tree-sitter query pattern for Swift class definitions.

        Captures classes, structs, protocols, enums, actors, and extensions.
        Note: Swift tree-sitter uses class_declaration for all type declarations
        except protocols. The actual type is determined by keyword child nodes.

        Returns:
            Tree-sitter query string for finding class definitions
        """
        return """
        (class_declaration) @class_def

        (protocol_declaration) @protocol_def
        """

    def get_comment_query(self) -> str:
        """Get tree-sitter query pattern for Swift comments.

        Captures both line comments (//) and block comments (/* */).

        Returns:
            Tree-sitter query string for finding comments
        """
        return """
        (comment) @comment

        (multiline_comment) @comment
        """

    def get_extension_query(self) -> str:
        """Get tree-sitter query pattern for Swift extensions.

        Extensions should be separate chunks per user requirements.

        Returns:
            Tree-sitter query string for finding extension declarations
        """
        return """
        (extension_declaration) @extension_def
        """

    def extract_function_name(self, node: TSNode | None, source: str) -> str:
        """Extract function name from a Swift function definition node.

        Handles functions, methods, initializers, and deinit.

        Args:
            node: Tree-sitter function definition node
            source: Source code string

        Returns:
            Function name or fallback name if extraction fails
        """
        if node is None:
            return self.get_fallback_name(node, "function")

        try:
            # Handle initializers
            if node.type == "init_declaration":
                # Check for failable initializer
                if self.find_child_by_type(node, "?"):
                    return "init?"
                return "init"

            # Handle deinitializers
            if node.type == "deinit_declaration":
                return "deinit"

            # Handle subscripts
            if node.type == "subscript_declaration":
                # Extract parameter types for subscript signature
                params = self.extract_parameter_types(node, source)
                if params:
                    return f"subscript({', '.join(params)})"
                return "subscript"

            # Handle regular functions, methods and operators such as `func ==`
            name_node = node.child_by_field_name("name")
            if name_node:
                return self.get_node_text(name_node, source).strip()

        except Exception as e:
            logger.error(f"Failed to extract Swift function name: {e}")

        return self.get_fallback_name(node, "function")

    def extract_class_name(self, node: TSNode | None, source: str) -> str:
        """Extract type name from a Swift type definition node.

        Handles classes, structs, protocols, enums, and actors.
        Note: Swift tree-sitter uses class_declaration for all except protocols.

        Args:
            node: Tree-sitter type definition node
            source: Source code string

        Returns:
            Type name or fallback name if extraction fails
        """
        if node is None:
            return self.get_fallback_name(node, "type")

        try:
            # Find type name identifier
            name_node = self.find_child_by_type(node, "type_identifier")
            if name_node:
                type_name = self.get_node_text(name_node, source).strip()

                # For class_declaration, check the keyword child to determine actual type
                if node.type == "class_declaration":
                    # Only add prefix for actors (to distinguish from classes)
                    # Other types (struct, enum, class) don't get prefixes in symbol names
                    for child in node.children:
                        if child.type == "actor":
                            type_name = f"actor {type_name}"
                            break

                return type_name

        except Exception as e:
            logger.error(f"Failed to extract Swift type name: {e}")

        return self.get_fallback_name(node, "type")

    def extract_extension_name(self, node: TSNode | None, source: str) -> str:
        """Extract extended type name from a Swift extension node.

        Args:
            node: Tree-sitter extension declaration node
            source: Source code string

        Returns:
            Extended type name (e.g., "extension Array<Element>")
        """
        if node is None:
            return self.get_fallback_name(node, "extension")

        try:
            # Find the type being extended
            type_node = self.find_child_by_type(node, "user_type")
            if not type_node:
                type_node = self.find_child_by_type(node, "type_identifier")

            if type_node:
                type_name = self.get_node_text(type_node, source).strip()

                # Check for protocol conformances in extension
                protocols = self.extract_inherited_types(node, source)
                if protocols:
                    return f"extension {type_name}: {', '.join(protocols)}"

                return f"extension {type_name}"

        except Exception as e:
            logger.error(f"Failed to extract Swift extension name: {e}")

        return self.get_fallback_name(node, "extension")

    def extract_generic_parameters(self, node: TSNode | None, source: str) -> list[str]:
        """Extract generic parameter names from a Swift type or function.

        Args:
            node: Tree-sitter node (function or type declaration)
            source: Source code string

        Returns:
            List of generic parameter names (e.g., ["T", "U"])
        """
        if node is None:
            return []

        generic_params: list[str] = []

        try:
            # Find type_parameters node
            type_params_node = self.find_child_by_type(node, "type_parameters")
            if type_params_node:
                # `T` and `T: Hashable` are both a type_parameter
                for type_param in self.find_children_by_type(
                    type_params_node, "type_parameter"
                ):
                    identifier = self.find_child_by_type(type_param, "type_identifier")
                    if identifier is None:
                        continue
                    param_name = self.get_node_text(identifier, source).strip()
                    if param_name:
                        generic_params.append(param_name)

        except Exception as e:
            logger.error(f"Failed to extract generic parameters: {e}")

        return generic_params

    def extract_parameter_types(self, node: TSNode | None, source: str) -> list[str]:
        """Extract the parameter types that name a subscript overload.

        Keeps what follows the colon as written, so `Int`, `inout Int` and
        `Int...` stay apart.

        Args:
            node: Tree-sitter subscript node
            source: Source code string

        Returns:
            List of parameter types as written
        """
        if node is None:
            return []

        param_types: list[str] = []

        try:
            for param in self.find_children_by_type(node, "parameter"):
                colon = self.find_child_by_type(param, ":")
                if colon is None or param.text is None:
                    continue
                type_bytes = param.text[colon.end_byte - param.start_byte :]
                type_text = " ".join(type_bytes.decode("utf-8").split())
                if type_text:
                    param_types.append(type_text)

        except Exception as e:
            logger.error(f"Failed to extract parameter types: {e}")

        return param_types

    def extract_inherited_types(self, node: TSNode | None, source: str) -> list[str]:
        """Extract inherited types (superclasses and protocols) from a type declaration.

        Args:
            node: Tree-sitter type or extension declaration node
            source: Source code string

        Returns:
            List of inherited types as written (e.g., ["Base<T>", "Module.Proto"])
        """
        if node is None:
            return []

        inherited: list[str] = []

        try:
            # The grammar emits one inheritance_specifier per listed type
            for spec in self.find_children_by_type(node, "inheritance_specifier"):
                type_name = " ".join(self.get_node_text(spec, source).split())
                if type_name:
                    inherited.append(type_name)

        except Exception as e:
            logger.error(f"Failed to extract inherited types: {e}")

        return inherited

    def is_protocol_in_file(self, node: TSNode, name: str, content: bytes) -> bool:
        """Check if a type name used by a declaration is a protocol in the same file.

        Args:
            node: Tree-sitter declaration node that lists the type
            name: Listed type name
            content: Source code as bytes

        Returns:
            True if the nearest enclosing-scope declaration of name is a protocol
        """
        scope = node.parent
        while scope is not None:
            for decl in scope.children:
                if decl.type in ("class_declaration", "protocol_declaration"):
                    declared = self.find_child_by_type(decl, "type_identifier")
                    if declared and self.get_node_text(declared, content) == name:
                        return decl.type == "protocol_declaration"
            scope = scope.parent
        return False

    def extract_access_modifier(self, node: TSNode | None, source: str) -> str | None:
        """Extract access modifier from a Swift declaration.

        Args:
            node: Tree-sitter declaration node
            source: Source code string

        Returns:
            Access modifier string (public, private, internal, fileprivate, open) or None
        """
        if node is None:
            return None

        try:
            # Find modifiers node
            modifiers_node = self.find_child_by_type(node, "modifiers")
            if modifiers_node:
                modifier_text = self.get_node_text(modifiers_node, source).strip()

                # Check for access modifiers
                access_modifiers = [
                    "open",
                    "public",
                    "internal",
                    "fileprivate",
                    "private",
                ]
                for modifier in access_modifiers:
                    if modifier in modifier_text:
                        return modifier

        except Exception as e:
            logger.error(f"Failed to extract access modifier: {e}")

        return None

    def is_async_function(self, node: TSNode | None, source: str) -> bool:
        """Check if a function is async.

        Args:
            node: Tree-sitter function declaration node
            source: Source code string

        Returns:
            True if function is async, False otherwise
        """
        if node is None:
            return False

        return self._has_keyword(node, "async")

    def is_throwing_function(self, node: TSNode | None, source: str) -> bool:
        """Check if a function can throw errors.

        Args:
            node: Tree-sitter function declaration node
            source: Source code string

        Returns:
            True if function can throw, False otherwise
        """
        if node is None:
            return False

        return self._has_keyword(node, "throws", "rethrows")

    def _has_keyword(self, node: TSNode, *keywords: str) -> bool:
        """Check for a keyword in a function's signature, not in its body."""
        for child in node.children:
            if child.type in keywords:
                return True
            # The grammar lacks typed `throws(MyError)` and wraps it in an ERROR
            if child.type == "ERROR" and any(
                c.type in keywords for c in child.children
            ):
                return True
        return False

    def _extract_statement_name(self, node: TSNode, source: str) -> str:
        """Name a top-level statement by what it calls or assigns to.

        Args:
            node: Tree-sitter node of the statement
            source: Source code string

        Returns:
            `app.get` for `try await app.get("x") { ... }`, `app.port` for
            `app.port = 80`, `statement_line_<n>` for control flow
        """
        target: TSNode | None = node
        while target and (
            target.type in ("try_expression", "await_expression")
            # `_ = run()` assigns to nothing
            or target.type == "assignment"
            and self.get_node_text(target.children[0], source) == "_"
        ):
            target = target.named_child(target.named_child_count - 1)

        if target and target.type == "assignment":
            target = target.named_child(0)
        elif target and target.type not in ("call_expression", "macro_invocation"):
            target = None

        if target:
            # Up to the first argument list or closure
            name = re.split(r"[({]", self.get_node_text(target, source), maxsplit=1)[0]
            if name.strip():
                return " ".join(name.split())
        return f"statement_line_{node.start_point[0] + 1}"

    def should_include_node(self, node: TSNode | None, source: str) -> bool:
        """Determine if a Swift node should be included as a chunk.

        Filters out very small nodes and empty definitions.

        Args:
            node: Tree-sitter node
            source: Source code string

        Returns:
            True if node should be included, False otherwise
        """
        if node is None:
            return False

        # Get the node text to check size
        text = self.get_node_text(node, source)

        # Skip very small nodes (e.g., empty protocols, forward declarations)
        if len(text.strip()) < 20:
            return False

        # For functions/methods, ensure they have actual implementation
        if node.type in ("function_declaration", "init_declaration"):
            # Check if there's a function body
            body_node = self.find_child_by_type(node, "function_body")
            if not body_node:
                # No body means it's just a protocol requirement or declaration
                return False

        return True

    # UniversalConcept interface methods

    def get_query_for_concept(self, concept: "UniversalConcept") -> str | None:
        """Get tree-sitter query for universal concept in Swift.

        Args:
            concept: The universal concept to query

        Returns:
            Tree-sitter query string or None if concept not supported
        """
        if concept == UniversalConcept.DEFINITION:
            return """
            (class_declaration) @definition

            (protocol_declaration) @definition

            (function_declaration) @definition

            (init_declaration) @definition

            (deinit_declaration) @definition

            (property_declaration) @definition

            ; Not the ones in a protocol body: those only state a requirement
            (class_body (subscript_declaration) @definition)

            (enum_class_body (subscript_declaration) @definition)

            (typealias_declaration) @definition

            (macro_declaration) @definition
            """

        elif concept == UniversalConcept.BLOCK:
            statements = self.statement_alternatives(_TOP_LEVEL_STATEMENT_TYPES)
            return f"(source_file [{statements}] @definition)"

        elif concept == UniversalConcept.COMMENT:
            return """
            (comment) @definition

            (multiline_comment) @definition
            """

        elif concept == UniversalConcept.IMPORT:
            return """
            (import_declaration) @definition
            """

        return None

    def extract_name(
        self, concept: "UniversalConcept", captures: dict[str, TSNode], content: bytes
    ) -> str:
        """Extract name from captures for this concept.

        Args:
            concept: The universal concept being extracted
            captures: Dictionary of captured nodes from tree-sitter query
            content: Source code as bytes

        Returns:
            Extracted name string
        """
        source = content.decode("utf-8")

        if concept == UniversalConcept.DEFINITION:
            if "definition" in captures:
                def_node = captures["definition"]

                # Functions, initializers, deinitializers
                if def_node.type in (
                    "function_declaration",
                    "init_declaration",
                    "deinit_declaration",
                    "subscript_declaration",
                ):
                    return self.extract_function_name(def_node, source)

                # Classes, structs, protocols, enums, actors, extensions
                # Note: class_declaration is used for classes, structs, enums, actors, and extensions
                elif def_node.type in (
                    "class_declaration",
                    "protocol_declaration",
                ):
                    # Check if it's an extension (uses class_declaration with extension keyword child)
                    if def_node.type == "class_declaration":
                        for child in def_node.children:
                            if child.type == "extension":
                                return self.extract_extension_name(def_node, source)
                    return self.extract_class_name(def_node, source)

                # Properties
                elif def_node.type == "property_declaration":
                    pattern = self.find_child_by_type(def_node, "pattern")
                    if pattern:
                        # `var (width, height) = size` binds a tuple of patterns
                        return " ".join(self.get_node_text(pattern, source).split())

                # Type aliases
                elif def_node.type == "typealias_declaration":
                    name_node = self.find_child_by_type(def_node, "type_identifier")
                    if name_node:
                        return self.get_node_text(name_node, source).strip()

                # Macros
                elif def_node.type == "macro_declaration":
                    name_node = self.find_child_by_type(def_node, "simple_identifier")
                    if name_node:
                        return self.get_node_text(name_node, source).strip()

            return "unnamed_definition"

        elif concept == UniversalConcept.BLOCK:
            if "definition" in captures:
                return self._extract_statement_name(captures["definition"], source)
            return "unnamed_block"

        elif concept == UniversalConcept.COMMENT:
            if "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                return f"comment_line_{line}"
            return "unnamed_comment"

        elif concept == UniversalConcept.IMPORT:
            if "definition" in captures:
                node = captures["definition"]
                # Extract imported module name
                node_text = self.get_node_text(node, source).strip()
                # Remove "import " prefix
                if node_text.startswith("import"):
                    module_name = node_text[6:].strip()
                    return f"import {module_name}"
            return "unnamed_import"

        return "unnamed"

    def extract_content(
        self, concept: "UniversalConcept", captures: dict[str, TSNode], content: bytes
    ) -> str:
        """Extract content from captures for this concept.

        Args:
            concept: The universal concept being extracted
            captures: Dictionary of captured nodes from tree-sitter query
            content: Source code as bytes

        Returns:
            Extracted content string
        """
        source = content.decode("utf-8")

        if "definition" in captures:
            node = captures["definition"]
            return self.get_node_text(node, source)
        elif captures:
            # Use the first available capture
            node = list(captures.values())[0]
            return self.get_node_text(node, source)

        return ""

    def extract_metadata(
        self, concept: "UniversalConcept", captures: dict[str, TSNode], content: bytes
    ) -> dict[str, Any]:
        """Extract Swift-specific metadata.

        Args:
            concept: The universal concept being extracted
            captures: Dictionary of captured nodes from tree-sitter query
            content: Source code as bytes

        Returns:
            Dictionary of metadata
        """
        source = content.decode("utf-8")
        metadata: dict[str, Any] = {}

        if concept == UniversalConcept.DEFINITION:
            def_node = captures.get("definition")
            if def_node:
                metadata["node_type"] = def_node.type

                # Extract access modifier for all definitions
                access = self.extract_access_modifier(def_node, source)
                if access:
                    metadata["access"] = access

                # For function declarations
                if def_node.type == "function_declaration":
                    metadata["kind"] = "function"

                    # Check for async/await
                    if self.is_async_function(def_node, source):
                        metadata["async"] = True

                    # Check for throws
                    if self.is_throwing_function(def_node, source):
                        metadata["throws"] = True

                    # Extract generic parameters
                    generic_params = self.extract_generic_parameters(def_node, source)
                    if generic_params:
                        metadata["generic_parameters"] = generic_params

                # For initializers
                elif def_node.type == "init_declaration":
                    metadata["kind"] = "initializer"

                    # Check for failable initializer
                    if self.find_child_by_type(def_node, "?"):
                        metadata["failable"] = True

                # For class_declaration (handles classes, structs, enums, actors, extensions)
                elif def_node.type == "class_declaration":
                    # Determine actual kind by checking keyword child
                    declaration_kind = "class"  # default
                    for child in def_node.children:
                        if child.type == "struct":
                            declaration_kind = "struct"
                            metadata["value_type"] = True  # Structs are value types
                            break
                        elif child.type == "enum":
                            declaration_kind = "enum"
                            break
                        elif child.type == "actor":
                            declaration_kind = "actor"
                            metadata["concurrency"] = (
                                True  # Mark as concurrency-related
                            )
                            break
                        elif child.type == "extension":
                            declaration_kind = "extension"
                            break

                    metadata["kind"] = declaration_kind

                    # Extract inherited types/protocols (or protocols for extensions)
                    if declaration_kind == "extension":
                        protocols = self.extract_inherited_types(def_node, source)
                        if protocols:
                            metadata["adds_conformance"] = protocols
                    elif declaration_kind == "class":
                        inherited = self.extract_inherited_types(def_node, source)
                        # A superclass must be listed first, so later entries
                        # are protocols. The first entry is a conformance when
                        # this file declares it as a protocol; otherwise it is
                        # recorded as the superclass.
                        split = 1
                        if inherited and self.is_protocol_in_file(
                            def_node, inherited[0], content
                        ):
                            split = 0
                        if inherited[:split]:
                            metadata["inherits"] = inherited[:split]
                        if inherited[split:]:
                            metadata["conforms_to"] = inherited[split:]
                    else:
                        # For structs, enums, actors
                        inherited = self.extract_inherited_types(def_node, source)
                        if inherited:
                            metadata["conforms_to"] = inherited

                    # Extract generic parameters
                    generic_params = self.extract_generic_parameters(def_node, source)
                    if generic_params:
                        metadata["generic_parameters"] = generic_params

                # For protocols
                elif def_node.type == "protocol_declaration":
                    metadata["kind"] = "protocol"

                    # Extract protocol inheritance
                    inherited = self.extract_inherited_types(def_node, source)
                    if inherited:
                        metadata["inherits"] = inherited

                    # Primary associated types, as in `protocol Store<Element>`
                    generic_params = self.extract_generic_parameters(def_node, source)
                    if generic_params:
                        metadata["generic_parameters"] = generic_params

                # For properties
                elif def_node.type == "property_declaration":
                    metadata["kind"] = "property"

                elif def_node.type == "typealias_declaration":
                    metadata["kind"] = "type_alias"

                elif def_node.type == "macro_declaration":
                    metadata["kind"] = "macro"

        elif concept == UniversalConcept.BLOCK:
            metadata[TOP_LEVEL_STATEMENT] = True

        elif concept == UniversalConcept.COMMENT:
            if "definition" in captures:
                comment_node = captures["definition"]
                comment_text = self.get_node_text(comment_node, source)

                # Determine comment type
                if comment_text.startswith("///"):
                    metadata["comment_type"] = "doc"
                    metadata["is_doc_comment"] = True
                elif comment_text.startswith("//"):
                    metadata["comment_type"] = "line"
                elif comment_text.startswith("/*") and comment_text.endswith("*/"):
                    metadata["comment_type"] = "block"

        elif concept == UniversalConcept.IMPORT:
            if "definition" in captures:
                import_node = captures["definition"]
                import_text = self.get_node_text(import_node, source).strip()

                # Extract module name
                if import_text.startswith("import"):
                    module_name = import_text[6:].strip()
                    metadata["module"] = module_name

        return metadata

    def extract_constants(
        self, concept: "UniversalConcept", captures: dict[str, TSNode], content: bytes
    ) -> list[dict[str, str]] | None:
        """Extract constant definitions from Swift code.

        Detects:
        - let declarations at module/type level
        - static let properties

        Args:
            concept: The universal concept being processed
            captures: Tree-sitter query captures
            content: Source file content as bytes

        Returns:
            List of dictionaries with "name", "value", and optionally "type" keys, or None
        """
        source = content.decode("utf-8")
        constants: list[dict[str, str]] = []

        # Only process DEFINITION concept
        if concept != UniversalConcept.DEFINITION:
            return None

        def_node = captures.get("definition")
        if not def_node:
            return None

        # Handle property declarations
        if def_node.type == "property_declaration":
            # Check if it's a let declaration (immutable) using AST node types
            is_let = False

            # Check for let keyword using AST structure (not text matching)
            # Swift AST: property_declaration -> value_binding_pattern -> let|var
            value_binding = self.find_child_by_type(def_node, "value_binding_pattern")
            if value_binding:
                let_node = self.find_child_by_type(value_binding, "let")
                if let_node:
                    is_let = True

            # Extract all let bindings (Swift let is immutable)
            # Includes module-level, static, and instance properties
            if is_let:
                # `let a = 1, b: Int = 2` repeats pattern, type_annotation and value
                constant: dict[str, str] = {}
                for i, child in enumerate(def_node.children):
                    if child.type == "pattern":
                        constant = {"name": "", "value": ""}
                        identifier = child.child_by_field_name("bound_identifier")
                        # A tuple pattern has no single name
                        if identifier:
                            constant["name"] = self.get_node_text(identifier, source)
                            constants.append(constant)
                    elif child.type == "type_annotation":
                        text = self.get_node_text(child, source).strip()
                        constant["type"] = text.removeprefix(":").strip()
                    elif def_node.field_name_for_child(i) == "value":
                        text = self.get_node_text(child, source).strip()
                        constant["value"] = text[:MAX_CONSTANT_VALUE_LENGTH]

        return constants if constants else None

    def resolve_import_paths(
        self, import_text: str, base_dir: Path, source_file: Path
    ) -> list[Path]:
        """Resolve import path for Swift.

        Swift imports are typically framework imports, not file paths.

        Args:
            import_text: The import statement text
            base_dir: Base directory of the project
            source_file: Path to the file containing the import

        Returns:
            Empty list (Swift imports are framework-based, not file-based)
        """
        # Swift imports are typically framework imports, return empty list
        return []
