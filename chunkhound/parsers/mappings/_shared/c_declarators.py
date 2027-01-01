"""Shared reading of declarations for the C and C++ mappings.

The grammar nests the name of a declaration in one declarator per operator:
``char *(*table[4])(int)`` is a pointer to a function to a pointer to an array
named ``table``. Queries can't follow that, so the mappings match the whole
declaration and look the name up here.
"""

from tree_sitter import Node as TSNode

from chunkhound.parsers.mappings.base import MAX_CONSTANT_VALUE_LENGTH

# Declarations outside of functions and classes. Include guards, conditional code,
# namespaces and extern "C" are still file scope.
FILE_SCOPE_DECLARATIONS = """
            (translation_unit (declaration) @definition)
            (preproc_ifdef (declaration) @definition)
            (preproc_if (declaration) @definition)
            (preproc_else (declaration) @definition)
            (preproc_elif (declaration) @definition)
            (linkage_specification (declaration) @definition)
            (declaration_list (declaration) @definition)
"""

# Constants inside of functions
LOCAL_CONSTANTS = """
            (compound_statement (declaration (type_qualifier)) @definition)
            (case_statement (declaration (type_qualifier)) @definition)
"""

_KINDS = {
    "function_definition": "function",
    "preproc_def": "macro",
    "preproc_function_def": "macro",
    "struct_specifier": "struct",
    "union_specifier": "union",
    "enum_specifier": "enum",
    "type_definition": "typedef",
}

_LITERALS = {
    "number_literal",
    "string_literal",
    "char_literal",
    "true",
    "false",
    "null",
}


def _text(node: TSNode, end: int | None = None) -> str:
    raw = node.text or b""
    if end is not None:
        raw = raw[: end - node.start_byte]
    return " ".join(raw.decode("utf-8", errors="replace").split())


def _inner(declarator: TSNode) -> TSNode | None:
    """Get the declarator inside of another one."""
    if declarator.type == "operator_cast":
        return None
    inner = declarator.child_by_field_name("declarator")
    if inner is None and declarator.type in (
        "attributed_declarator",
        "parenthesized_declarator",
        "reference_declarator",
    ):
        # The grammar has no field for these
        inner = next(iter(declarator.named_children[::-1]), None)
    return inner


def declared_names(node: TSNode) -> list[str]:
    """Get the names a declaration, definition or typedef declares."""
    names = [
        name
        for declarator in node.children_by_field_name("declarator")
        if (name := _declarator_name(declarator))
    ]
    if not names and (declared := node.child_by_field_name("type")) is not None:
        # After a syntax error the grammar can read ``auto x = 1`` as an unnamed
        # variable of type x
        if declared.type == "macro_type_specifier":
            declared = declared.child_by_field_name("name")
        if declared is not None and declared.type in ("identifier", "type_identifier"):
            names.append(_text(declared))
    return names


def joined_names(node: TSNode) -> str:
    """Get the declared names as one string: ``int a, b;`` is ``a, b``."""
    return ", ".join(declared_names(node))


def _declarator_name(declarator: TSNode) -> str:
    node = declarator
    while inner := _inner(node):
        node = inner

    # operator bool() and Foo::operator bool() include the parameter list
    cast: TSNode | None = node
    while cast is not None and cast.type == "qualified_identifier":
        cast = cast.child_by_field_name("name")
    if cast is not None and cast.type == "operator_cast":
        parameters = cast.child_by_field_name("declarator")
        if parameters is not None:
            return _text(node, parameters.start_byte)
    return _text(node)


def function_declarator(node: TSNode) -> TSNode | None:
    """Get the declarator with the parameters of a function definition or prototype.

    Returns None for a variable, also if it is a pointer to a function.
    """
    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        inner = _inner(declarator)
        if declarator.type == "function_declarator" and (
            inner is None or _inner(inner) is None
        ):
            return declarator
        declarator = inner
    return None


def definition_type(node: TSNode) -> str:
    """Get the node type of a definition as it would be without macros.

    The grammar doesn't know macros and reads ``class API_EXPORT Foo { ... };`` as
    a function named ``Foo`` that returns a ``class API_EXPORT``.
    """
    if node.type == "function_definition" and function_declarator(node) is None:
        returned = node.child_by_field_name("type")
        if returned is not None and returned.type in (
            "class_specifier",
            "struct_specifier",
            "union_specifier",
        ):
            return returned.type
    return node.type


def definition_kind(node: TSNode) -> str | None:
    """Get the ``kind`` metadata of a C definition, or None for another node."""
    node_type = definition_type(node)
    if node_type == "declaration":
        return "function" if function_declarator(node) else "variable"
    return _KINDS.get(node_type)


def parameters(node: TSNode) -> list[str]:
    """Get the parameters of a function as written, with type and name."""
    declarator = function_declarator(node)
    listed = declarator and declarator.child_by_field_name("parameters")
    if not listed:
        return []
    return [_text(p) for p in listed.named_children if p.type != "comment"]


def return_type(node: TSNode) -> str | None:
    """Get the return type of a function, with its pointers and references."""
    result = node.child_by_field_name("type")
    function = function_declarator(node)
    if result is None or function is None:
        return None

    for child in function.named_children:
        if child.type == "trailing_return_type":
            return _text(child).removeprefix("->").strip()

    suffix = ""
    declarator = node.child_by_field_name("declarator")
    while declarator is not None and declarator != function:
        if declarator.type in ("pointer_declarator", "reference_declarator"):
            suffix += _text(declarator.children[0])
        declarator = _inner(declarator)
    return _text(result) + suffix


def constants(declaration: TSNode) -> list[dict[str, str]]:
    """Get name and value of the const variables a declaration sets to a literal."""
    qualifiers = {
        _text(child) for child in declaration.children if child.type == "type_qualifier"
    }
    if not qualifiers & {"const", "constexpr"}:
        return []

    result = []
    for declarator in declaration.children_by_field_name("declarator"):
        value = declarator.child_by_field_name("value")
        if value is not None and _has_literal(value):
            result.append(
                {
                    "name": _declarator_name(declarator),
                    "value": _text(value)[:MAX_CONSTANT_VALUE_LENGTH],
                }
            )
    return result


def _has_literal(node: TSNode) -> bool:
    return node.type in _LITERALS or any(_has_literal(c) for c in node.named_children)
