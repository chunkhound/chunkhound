"""Rust language mapping for unified parser architecture.

This module provides Rust-specific tree-sitter queries and extraction logic
for the universal concept system. It maps Rust's AST nodes to universal
semantic concepts used by the unified parser.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import tree_sitter_rust as ts_rust
from tree_sitter import Language as TSLanguage
from tree_sitter import Node
from tree_sitter import Parser as TSParser

from chunkhound.core.types.common import Language
from chunkhound.parsers.mappings.base import MAX_CONSTANT_VALUE_LENGTH, BaseMapping
from chunkhound.parsers.universal_engine import UniversalConcept


class RustMapping(BaseMapping):
    """Rust-specific tree-sitter mapping for universal concepts."""

    def __init__(self) -> None:
        """Initialize Rust mapping."""
        super().__init__(Language.RUST)

    # BaseMapping required methods
    def get_function_query(self) -> str:
        """Get tree-sitter query pattern for function definitions."""
        return """
        (function_item
            name: (identifier) @func_name
        ) @func_def
        """

    def get_class_query(self) -> str:
        """Get tree-sitter query pattern for struct definitions.

        Returns patterns for Rust's equivalent of classes (structs and enums).
        """
        return """
        (struct_item
            name: (type_identifier) @struct_name
        ) @struct_def

        (enum_item
            name: (type_identifier) @enum_name
        ) @enum_def
        """

    def get_comment_query(self) -> str:
        """Get tree-sitter query pattern for comments."""
        return """
        (line_comment) @comment
        (block_comment) @comment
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
        """Extract struct/enum name from a definition node."""
        if node is None:
            return self.get_fallback_name(node, "struct")

        # Find the type_identifier child
        name_node = self.find_child_by_type(node, "type_identifier")
        if name_node:
            return self.get_node_text(name_node, source).strip()

        return self.get_fallback_name(node, "struct")

    # LanguageMapping protocol methods
    def get_query_for_concept(self, concept: UniversalConcept) -> str | None:
        """Get tree-sitter query for universal concept in Rust."""

        if concept == UniversalConcept.DEFINITION:
            return """
            (function_item
                name: (identifier) @name
            ) @definition

            ; In a trait or an extern block
            (function_signature_item
                name: (identifier) @name
            ) @definition

            (impl_item
                type: (_) @impl_type
            ) @definition

            (struct_item
                name: (type_identifier) @name
            ) @definition

            (enum_item
                name: (type_identifier) @name
            ) @definition

            (union_item
                name: (type_identifier) @name
            ) @definition

            (mod_item
                name: (identifier) @name
                body: (declaration_list)
            ) @definition

            (trait_item
                name: (type_identifier) @name
            ) @definition

            (type_item
                name: (type_identifier) @name
            ) @definition

            (const_item
                name: (identifier) @name
            ) @definition

            (static_item
                name: (identifier) @name
            ) @definition

            (macro_definition
                name: (identifier) @name
            ) @definition

            (let_declaration
                pattern: (identifier) @name
            ) @definition
            """

        elif concept == UniversalConcept.BLOCK:
            return """
            (block) @block

            (if_expression
                consequence: (block) @block
            )

            (while_expression
                body: (block) @block
            )

            (for_expression
                body: (block) @block
            )

            (loop_expression
                body: (block) @block
            )

            (match_expression) @block

            (closure_expression
                body: (block) @block
            )
            """

        elif concept == UniversalConcept.COMMENT:
            return """
            (line_comment) @definition
            (block_comment) @definition
            """

        elif concept == UniversalConcept.IMPORT:
            return """
            (use_declaration
                argument: (_) @use_clause
            ) @definition

            ; mod name; is another file, a mod with a body is a definition
            (mod_item
                name: (identifier) @mod_name
                !body
            ) @definition

            (extern_crate_declaration
                name: (identifier) @crate_name
            ) @definition
            """

        elif concept == UniversalConcept.STRUCTURE:
            return """
            (source_file
                (attribute_item)* @attributes
                (use_declaration)* @imports
            ) @definition
            """

        return None

    def extract_name(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> str:
        """Extract name from captures for this concept."""

        # Convert bytes to string for processing
        source = content.decode("utf-8")

        if concept == UniversalConcept.DEFINITION:
            if "name" in captures:
                name = self.get_node_text(captures["name"], source).strip()
                # Methods of an impl block are called Foo::new
                def_node = captures.get("definition")
                if type_node := self._enclosing_impl_type(def_node):
                    return f"{self._type_name(type_node, source)}::{name}"
                return name

            if "impl_type" in captures:
                # impl<T> Shape for Box<T> is called impl_Shape_for_Box
                name = self._type_name(captures["impl_type"], source)
                trait_node = captures["definition"].child_by_field_name("trait")
                if trait_node is not None:
                    trait = self._type_name(trait_node, source)
                    return f"impl_{trait}_for_{name}"
                return f"impl_{name}"

            return "unnamed_definition"

        elif concept == UniversalConcept.BLOCK:
            # Use location-based naming for blocks
            if "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                return f"block_line_{line}"
            elif "block" in captures:
                node = captures["block"]
                line = node.start_point[0] + 1
                return f"block_line_{line}"
            elif "match_arm" in captures:
                node = captures["match_arm"]
                line = node.start_point[0] + 1
                return f"match_arm_line_{line}"

            return "unnamed_block"

        elif concept == UniversalConcept.COMMENT:
            # Use location-based naming for comments
            if "definition" in captures:
                node = captures["definition"]
                line = node.start_point[0] + 1
                comment_text = self.get_node_text(node, source)

                # Check for doc comments
                if comment_text.startswith("///") or comment_text.startswith("//!"):
                    return f"doc_comment_line_{line}"
                elif comment_text.startswith("/**") or comment_text.startswith("/*!"):
                    return f"doc_comment_line_{line}"
                else:
                    return f"comment_line_{line}"

            return "unnamed_comment"

        elif concept == UniversalConcept.IMPORT:
            if "use_clause" in captures:
                return f"use_{self._use_name(captures['use_clause'], source)}"
            elif "mod_name" in captures:
                mod_node = captures["mod_name"]
                mod_name = self.get_node_text(mod_node, source).strip()
                return f"mod_{mod_name}"
            elif "crate_name" in captures:
                crate_node = captures["crate_name"]
                crate_name = self.get_node_text(crate_node, source).strip()
                return f"extern_crate_{crate_name}"

            return "unnamed_import"

        elif concept == UniversalConcept.STRUCTURE:
            return "file_structure"

        return "unnamed"

    def _type_name(self, node: Node, source: str) -> str:
        """Get the name of a type without its path, generics, &, * or dyn."""
        while True:
            if node.type in ("reference_type", "pointer_type", "generic_type"):
                inner = node.child_by_field_name("type")
            elif node.type == "scoped_type_identifier":
                inner = node.child_by_field_name("name")
            elif node.type == "dynamic_type":
                inner = node.child_by_field_name("trait")
            elif node.type == "bounded_type":  # dyn Foo + Send
                inner = node.named_children[0]
            else:
                return self.get_node_text(node, source).strip()
            if inner is None:
                return self.get_node_text(node, source).strip()
            node = inner

    def _enclosing_impl_type(self, node: Node | None) -> Node | None:
        """Get the type of the impl block that a method is directly in."""
        if node is None or node.type != "function_item" or node.parent is None:
            return None
        impl = node.parent.parent
        if impl is None or impl.type != "impl_item":
            return None
        return impl.child_by_field_name("type")

    def _use_name(self, node: Node, source: str) -> str:
        """Get the name a use declaration brings into scope.

        For several names it is the module that they come from.
        """
        if node.type == "use_as_clause":
            alias = node.child_by_field_name("alias")
            # use foo::Bar as _ brings no name into scope, so keep the original
            if alias is not None and self.get_node_text(alias, source) != "_":
                node = alias
            else:
                node = node.child_by_field_name("path") or node
        elif node.type == "use_wildcard":
            # The path is its only child: use super::*
            path = next(iter(node.named_children), None)
            return f"{self._use_name(path, source)}_all" if path else "all"
        elif node.type == "use_list":
            names = [self._use_name(child, source) for child in node.named_children]
            return "_".join(names)
        elif node.type == "scoped_use_list":
            return self._use_group_name(node, source)
        return self.get_node_text(node, source).strip().split("::")[-1]

    def _use_group_name(self, node: Node, source: str) -> str:
        """Name a::{..} by its items if the path alone does not tell it apart."""
        path = node.child_by_field_name("path")
        braces = node.child_by_field_name("list")
        children = braces.named_children if braces else []
        items = [c for c in children if not c.type.endswith("comment")]
        prefix = self._use_name(path, source) if path else ""
        single = len(items) == 1 and items[0].type != "self"
        if path is None or single or prefix in ("crate", "self", "super"):
            return "_".join(self._use_name(i, source) for i in items) or "group"
        return self._use_name(path, source)

    def extract_content(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> str:
        """Extract content from captures for this concept."""

        # Convert bytes to string for processing
        source = content.decode("utf-8")

        if concept == UniversalConcept.BLOCK and "block" in captures:
            node = captures["block"]
            return self.get_node_text(node, source)
        elif "definition" in captures:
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
        """Extract Rust-specific metadata."""

        source = content.decode("utf-8")
        metadata = {}

        if concept == UniversalConcept.DEFINITION:
            # Extract definition-specific metadata
            def_node = captures.get("definition")
            if def_node:
                metadata["node_type"] = def_node.type

                # For functions, extract parameters, return type, and attributes
                if def_node.type in ("function_item", "function_signature_item"):
                    metadata["kind"] = "function"
                    params = self._extract_function_parameters(def_node, source)
                    metadata["parameters"] = params
                    if type_node := self._enclosing_impl_type(def_node):
                        # As written, without generics
                        text = self.get_node_text(type_node, source).strip()
                        metadata["impl_type"] = text.split("<")[0]
                    return_type = self._extract_function_return_type(def_node, source)
                    if return_type:
                        metadata["return_type"] = return_type

                    # Check for async
                    if self._has_async_modifier(def_node, source):
                        metadata["is_async"] = True

                    # Check for unsafe
                    if self._has_unsafe_modifier(def_node, source):
                        metadata["is_unsafe"] = True

                    # Extract visibility
                    visibility = self._extract_visibility(def_node, source)
                    if visibility:
                        metadata["visibility"] = visibility

                # For impl blocks
                elif def_node.type == "impl_item":
                    metadata["kind"] = "impl"
                    metadata["chunk_type_hint"] = "class"
                    if "impl_type" in captures:
                        impl_type_node = captures["impl_type"]
                        metadata["impl_type"] = self.get_node_text(
                            impl_type_node, source
                        ).strip()

                    # Check if it's a trait impl
                    if self._is_trait_impl(def_node, source):
                        metadata["impl_kind"] = "trait"
                        trait_name = self._extract_trait_name(def_node, source)
                        if trait_name:
                            metadata["trait_name"] = trait_name
                    else:
                        metadata["impl_kind"] = "inherent"

                # For structs, enums and unions
                elif def_node.type in ["struct_item", "enum_item", "union_item"]:
                    metadata["kind"] = def_node.type.replace("_item", "")
                    # Extract generics
                    generics = self._extract_generics(def_node, source)
                    if generics:
                        metadata["generics"] = generics

                    # Extract visibility
                    visibility = self._extract_visibility(def_node, source)
                    if visibility:
                        metadata["visibility"] = visibility

                # For modules with their code in this file
                elif def_node.type == "mod_item":
                    metadata["kind"] = "namespace"

                    # Extract visibility
                    visibility = self._extract_visibility(def_node, source)
                    if visibility:
                        metadata["visibility"] = visibility

                # For traits
                elif def_node.type == "trait_item":
                    metadata["kind"] = "trait"

                    # Extract generics
                    generics = self._extract_generics(def_node, source)
                    if generics:
                        metadata["generics"] = generics

                    # Check if unsafe
                    if self._has_unsafe_modifier(def_node, source):
                        metadata["is_unsafe"] = True

                # For type aliases
                elif def_node.type == "type_item":
                    metadata["kind"] = "type_alias"

                    # Extract the aliased type
                    aliased_type = self._extract_aliased_type(def_node, source)
                    if aliased_type:
                        metadata["aliased_type"] = aliased_type

                # For constants and statics
                elif def_node.type in ["const_item", "static_item"]:
                    metadata["kind"] = def_node.type.replace("_item", "")

                    # Extract type
                    type_annotation = self._extract_type_annotation(def_node, source)
                    if type_annotation:
                        metadata["type"] = type_annotation

                # For macros
                elif def_node.type == "macro_definition":
                    metadata["kind"] = "macro"

                # For let bindings
                elif def_node.type == "let_declaration":
                    metadata["kind"] = "variable"

                    # Extract type if present
                    type_annotation = self._extract_type_annotation(def_node, source)
                    if type_annotation:
                        metadata["type"] = type_annotation

                    # Check if mutable
                    if self._is_mutable_binding(def_node, source):
                        metadata["is_mutable"] = True

        elif concept == UniversalConcept.IMPORT:
            if "use_clause" in captures:
                use_node = captures["use_clause"]
                use_text = self.get_node_text(use_node, source).strip()
                metadata["use_path"] = use_text

                # Detect glob imports
                if use_text.endswith("*"):
                    metadata["is_glob"] = True

                # Detect aliased imports
                nodes = self.walk_tree(use_node)
                if any(n and n.type == "use_as_clause" for n in nodes):
                    metadata["is_aliased"] = True
                if use_node.type == "use_as_clause":
                    parts = use_text.split(" as ")
                    if len(parts) == 2:
                        metadata["original_name"] = parts[0].strip()
                        metadata["alias"] = parts[1].strip()

            elif "mod_name" in captures:
                mod_node = captures["mod_name"]
                metadata["module_name"] = self.get_node_text(mod_node, source).strip()

            elif "crate_name" in captures:
                crate_node = captures["crate_name"]
                metadata["crate_name"] = self.get_node_text(crate_node, source).strip()

        elif concept == UniversalConcept.COMMENT:
            if "definition" in captures:
                comment_node = captures["definition"]
                comment_text = self.get_node_text(comment_node, source)

                # Determine comment type and if it's documentation
                if comment_text.startswith("///"):
                    metadata["comment_type"] = "line_doc"
                    metadata["is_doc_comment"] = True
                elif comment_text.startswith("//!"):
                    metadata["comment_type"] = "line_module_doc"
                    metadata["is_doc_comment"] = True
                elif comment_text.startswith("/**"):
                    metadata["comment_type"] = "block_doc"
                    metadata["is_doc_comment"] = True
                elif comment_text.startswith("/*!"):
                    metadata["comment_type"] = "block_module_doc"
                    metadata["is_doc_comment"] = True
                elif comment_text.startswith("//"):
                    metadata["comment_type"] = "line"
                elif comment_text.startswith("/*"):
                    metadata["comment_type"] = "block"

        return metadata

    def _extract_function_parameters(self, func_node: Node, source: str) -> list[str]:
        """Get the parameters of a Rust function as written, self included."""
        parameters = func_node.child_by_field_name("parameters")
        if parameters is None:
            return []
        return [
            " ".join(self.get_node_text(child, source).split())
            for child in parameters.named_children
            if child.type in ("parameter", "self_parameter", "variadic_parameter")
        ]

    def _extract_function_return_type(self, func_node: Node, source: str) -> str | None:
        """Extract return type from a Rust function node."""

        # Look for -> after parameters
        for i in range(func_node.child_count):
            child = func_node.child(i)
            if child and self.get_node_text(child, source).strip() == "->":
                # Next non-whitespace node should be the return type
                if i + 1 < func_node.child_count:
                    type_child = func_node.child(i + 1)
                    if type_child and type_child.type != "block":
                        return self.get_node_text(type_child, source).strip()

        return None

    def _has_async_modifier(self, node: Node, source: str) -> bool:
        """Check if a function has async modifier."""
        # Look for async keyword before the function
        for child in self.walk_tree(node):
            if child and child.type == "async":
                return True
        return False

    def _has_unsafe_modifier(self, node: Node, source: str) -> bool:
        """Check if a function/trait has unsafe modifier."""
        # Look for unsafe keyword
        for child in self.walk_tree(node):
            if child and child.type == "unsafe":
                return True
        return False

    def _extract_visibility(self, node: Node, source: str) -> str | None:
        """Extract visibility modifier from a node."""
        # Look for visibility_modifier
        vis_node = self.find_child_by_type(node, "visibility_modifier")
        if vis_node:
            return self.get_node_text(vis_node, source).strip()
        return None

    def _is_trait_impl(self, impl_node: Node, source: str) -> bool:
        """Check if an impl block implements a trait."""
        # Look for 'for' keyword in impl
        for child in self.walk_tree(impl_node):
            if child and self.get_node_text(child, source).strip() == "for":
                return True
        return False

    def _extract_trait_name(self, impl_node: Node, source: str) -> str | None:
        """Extract trait name from trait impl block."""
        # Find pattern: impl TraitName for Type
        found_impl = False
        for i in range(impl_node.child_count):
            child = impl_node.child(i)
            if child is None:
                continue

            text = self.get_node_text(child, source).strip()
            if text == "impl":
                found_impl = True
            elif found_impl and text != "for" and child.type == "type_identifier":
                # This might be the trait name
                next_child = (
                    impl_node.child(i + 1) if i + 1 < impl_node.child_count else None
                )
                if (
                    next_child
                    and self.get_node_text(next_child, source).strip() == "for"
                ):
                    return text

        return None

    def _extract_generics(self, node: Node, source: str) -> list[str]:
        """Extract generic parameters from a node."""
        generics = []

        # Find type_parameters node
        type_params_node = self.find_child_by_type(node, "type_parameters")
        if type_params_node:
            # Find type_parameter nodes
            param_nodes = self.find_children_by_type(type_params_node, "type_parameter")
            for param_node in param_nodes:
                param_name = self.get_node_text(param_node, source).strip()
                generics.append(param_name)

        return generics

    def _extract_aliased_type(self, type_node: Node, source: str) -> str | None:
        """Extract the aliased type from a type alias."""
        # Look for = followed by the type
        found_equals = False
        for i in range(type_node.child_count):
            child = type_node.child(i)
            if child is None:
                continue

            if self.get_node_text(child, source).strip() == "=":
                found_equals = True
            elif found_equals and child.type != ";":
                # This should be the aliased type
                return self.get_node_text(child, source).strip()

        return None

    def _extract_type_annotation(self, node: Node, source: str) -> str | None:
        """Extract type annotation from a node."""
        # Look for : followed by type
        found_colon = False
        for i in range(node.child_count):
            child = node.child(i)
            if child is None:
                continue

            if self.get_node_text(child, source).strip() == ":":
                found_colon = True
            elif found_colon and child.type not in ["=", ";"]:
                # This should be the type
                return self.get_node_text(child, source).strip()

        return None

    def _is_mutable_binding(self, let_node: Node, source: str) -> bool:
        """Check if a let binding is mutable."""
        # Look for 'mut' keyword
        for child in self.walk_tree(let_node):
            if child and self.get_node_text(child, source).strip() == "mut":
                return True
        return False

    def extract_constants(
        self, concept: UniversalConcept, captures: dict[str, Node], content: bytes
    ) -> list[dict[str, str]] | None:
        """Extract constant definitions with their values.

        Returns list of dicts with 'name', 'value', and optionally 'type' keys,
        or None if this is not a constant definition.

        In Rust, this includes:
        - const items (const MAX: i32 = 100)
        - static items (static COUNTER: i32 = 0)
        - immutable let bindings (let MAX = 100) - mutable let bindings are excluded
        """
        if concept != UniversalConcept.DEFINITION:
            return None

        # Get the definition node
        def_node = captures.get("definition")
        if not def_node or def_node.type not in [
            "const_item",
            "static_item",
            "let_declaration",
        ]:
            return None

        source = content.decode("utf-8")

        # For let_declaration, skip mutable bindings
        if def_node.type == "let_declaration":
            if self._is_mutable_binding(def_node, source):
                return None

        # Extract metadata to get kind and type
        metadata = self.extract_metadata(concept, captures, content)
        if metadata.get("kind") not in ["const", "static", "variable"]:
            return None

        # Extract constant name
        name_node = captures.get("name")
        if not name_node:
            return None

        const_name = self.get_node_text(name_node, source).strip()

        # Extract value by finding the assignment after "="
        const_value = None
        found_equals = False
        for i in range(def_node.child_count):
            child = def_node.child(i)
            if child is None:
                continue

            if self.get_node_text(child, source).strip() == "=":
                found_equals = True
            elif found_equals and child.type != ";":
                # Extract the value, truncating to 50 chars if longer
                value_text = self.get_node_text(child, source).strip()
                if len(value_text) > MAX_CONSTANT_VALUE_LENGTH:
                    const_value = value_text[:MAX_CONSTANT_VALUE_LENGTH]
                else:
                    const_value = value_text
                break

        # Build result dict
        result: dict[str, str] = {"name": const_name}

        if const_value is not None:
            result["value"] = const_value

        # Include type if available
        if "type" in metadata:
            result["type"] = metadata["type"]

        # For static items, check if mutable
        if def_node.type == "static_item":
            # Look for 'mut' keyword
            for child in self.walk_tree(def_node):
                if child and self.get_node_text(child, source).strip() == "mut":
                    result["mutable"] = "true"
                    break

        return [result]

    def resolve_import_paths(
        self, import_text: str, base_dir: Path, source_file: Path
    ) -> list[Path]:
        """Resolve Rust use/mod statement to file path."""

        source_file = (
            source_file if source_file.is_absolute() else base_dir / source_file
        )
        if mod_match := re.search(r"\bmod\s+(\w+)\s*;", import_text):
            found = _declared_module(source_file, mod_match.group(1))
            return [found] if found else []
        if use_match := re.search(r"\buse\s+(.+?)\s*;", import_text, re.DOTALL):
            return _use_targets(use_match.group(1), source_file, base_dir)
        return []


def _module_dir(source_file: Path) -> Path:
    """Get the folder of a file's submodules: a.rs has a/b.rs, mod.rs has b.rs."""
    if source_file.name in ("mod.rs", "lib.rs", "main.rs"):
        return source_file.parent
    return source_file.parent / source_file.stem


def _declared_module(source_file: Path, name: str) -> Path | None:
    """Get the file of ``mod name;``."""
    # A crate root such as src/bin/tool.rs has its modules beside it
    return _module_file(_module_dir(source_file), name) or _module_file(
        source_file.parent, name
    )


def _use_targets(tree: str, source_file: Path, base_dir: Path) -> list[Path]:
    """Get the files that a use tree imports from."""
    resolved: list[Path] = []
    for path in _expand_use(tree):
        parts = path.split("::")
        # self and super start at the inline module (mod tests { ... }) that the
        # statement is in, and the same statement can be in more than one
        scopes: list[list[str]] = [[]]
        if parts[0] in ("self", "super"):
            scopes = _inline_modules(tree, source_file)
        for scope in scopes:
            found = _use_target(parts, scope, source_file, base_dir)
            if found and found != source_file and found not in resolved:
                resolved.append(found)
    return resolved


def _use_target(
    parts: list[str], scope: list[str], source_file: Path, base_dir: Path
) -> Path | None:
    """Get the file of one use path written inside the inline modules of scope."""
    directory, rest = _use_start(parts, scope, source_file, base_dir)
    if directory is None:
        return None
    found = _root_file(directory)
    for part in rest:
        module = _module_file(directory, part)
        if module is None:
            # The rest are items of this module
            break
        found = module
        directory /= part
    return found


def _use_start(
    parts: list[str], scope: list[str], source_file: Path, base_dir: Path
) -> tuple[Path | None, list[str]]:
    """Get the folder a use path starts from, and the names to follow from it."""
    modules, rest = list(scope), list(parts)
    directory = _module_dir(source_file)
    if rest[0] == "crate":
        return _crate_dir(source_file, base_dir), rest[1:]
    if rest[0] == "self":
        rest.pop(0)
    elif rest[0] != "super":
        # A module of this file, or of the crate root as 2015 edition paths
        # write it. Anything else is another crate.
        places = (directory, _crate_dir(source_file, base_dir))
        return next((p for p in places if _module_file(p, rest[0])), None), rest
    while rest and rest[0] == "super":
        # super leaves the inline modules first, and then the file
        if modules:
            modules.pop()
        else:
            directory = directory.parent
        rest.pop(0)
    return directory.joinpath(*modules), rest


def _use_key(tree: str) -> str:
    """A use tree without comments and spacing, to find it again in its file."""
    return "".join(re.sub(r"//[^\n]*", "", tree).split())


def _inline_modules(tree: str, source_file: Path) -> list[list[str]]:
    """Get the names of the inline modules around each use of a tree."""
    try:
        stat = source_file.stat()
        scopes = _use_scopes(source_file, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return [[]]
    # A tree that is no longer in the file has no known place
    return scopes.get(_use_key(tree), [])


# A file is resolved one statement at a time, so it is parsed only once
@lru_cache(maxsize=16)
def _use_scopes(
    source_file: Path, mtime_ns: int, size: int
) -> dict[str, list[list[str]]]:
    """Get the inline modules around every use declaration of a file.

    The time and size of the file are only there to drop an outdated result.
    """
    source = source_file.read_bytes().replace(b"\r", b"")

    found: dict[str, list[list[str]]] = {}
    nodes = [TSParser(TSLanguage(ts_rust.language())).parse(source).root_node]
    while nodes:
        node = nodes.pop()
        tree = node.child_by_field_name("argument")
        if node.type != "use_declaration" or tree is None or tree.text is None:
            nodes.extend(node.named_children)
            continue
        modules: list[str] = []
        parent = node.parent
        while parent is not None:
            name = parent.child_by_field_name("name")
            if parent.type == "mod_item" and name is not None and name.text:
                modules.insert(0, name.text.decode("utf-8", errors="replace"))
            parent = parent.parent
        key = _use_key(tree.text.decode("utf-8", errors="replace"))
        scopes = found.setdefault(key, [])
        if modules not in scopes:
            scopes.append(modules)
    return found


def _module_file(directory: Path, name: str) -> Path | None:
    """Get the file of the module ``name`` in the folder of its parent module."""
    for file in (directory / f"{name}.rs", directory / name / "mod.rs"):
        if file.is_file():
            return file
    return None


def _root_file(directory: Path) -> Path | None:
    """Get the file of the module that has its submodules in a folder."""
    for file in (
        directory / "mod.rs",
        directory / "lib.rs",
        directory / "main.rs",
        directory.with_suffix(".rs"),
    ):
        if file.is_file():
            return file
    return None


def _crate_dir(source_file: Path, base_dir: Path) -> Path:
    """Get the folder of the crate's root module.

    A workspace has several crates, so it is the closest one to the file.
    """
    for directory in source_file.parents:
        if any((directory / root).is_file() for root in ("lib.rs", "main.rs")):
            return directory
        if directory == base_dir or (directory / "Cargo.toml").is_file():
            break
    else:
        directory = base_dir
    source_dir = directory / "src"
    return source_dir if source_dir.is_dir() else directory


def _expand_use(tree: str) -> list[str]:
    """Get the paths of a use tree: ``a::{b, c::d}`` is a::b and a::c::d."""
    tree = re.sub(r"\s+as\s+\w+", "", tree)
    tree = re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", tree))
    head, brace, rest = tree.partition("{")
    head = head.removeprefix("::")  # use ::{a, b}
    if not brace:
        return [head] if head else []

    paths: list[str] = []
    depth, item = 0, ""
    for character in rest:
        if depth == 0 and character in ",}":
            paths += [head + path for path in _expand_use(item)]
            item = ""
        else:
            depth += (character == "{") - (character == "}")
            item += character
    return paths
