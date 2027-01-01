"""Shared tree-sitter query fragments for JS-family mappings (JS/TS/JSX)."""

# The initializer types captured here and by the function declarator queries are
# repeated in _CAPTURED_VALUE_TYPES (js_family_extraction.py): keep them in step.

# const/let with any value type (any scope)
LEXICAL_DECLARATION_CONFIG = """
; const/let with any value type (any scope)
(lexical_declaration
    (variable_declarator
        name: (identifier) @name
        value: [(object) (array) (number) (string) (true) (false) (null) (undefined)] @init
    )
) @definition
"""

# var with any value type (any scope)
VAR_DECLARATION_CONFIG = """
; var with any value type (any scope)
(variable_declaration
    (variable_declarator
        name: (identifier) @name
        value: [(object) (array) (number) (string) (true) (false) (null) (undefined)] @init
    )
) @definition
"""

# const/let/var at the top level with any other value, such as express(),
# new PrismaClient() or z.object({...}), or without one. A query can't exclude
# node types, so extract_content() skips what the patterns above, the function
# declarators and TOP_LEVEL_IMPORTS capture, and the results of IIFEs.
TOP_LEVEL_VARIABLES = """
; Top-level const/let/var with a computed value
(program
    [(lexical_declaration) (variable_declaration)] @definition @top_level_variable
)
"""

# function* name() {} (any scope, like function_declaration)
GENERATOR_FUNCTION_DECLARATION = """
; Generator functions, sync and async
(generator_function_declaration
    name: (identifier) @name
) @definition
"""

# Top-level imports (UniversalConcept.IMPORT): ES imports, re-exports from
# another module and CommonJS require. _is_require() and
# _needs_no_variable_chunk() (js_family_extraction.py) repeat the pattern for
# const x = require("module"): keep them in step.
TOP_LEVEL_IMPORTS = """
; Top-level import statements
(program
    (import_statement) @definition
)

; export ... from "module"
(program
    (export_statement
        source: (string)
    ) @definition
)

; const x = require("module"), const { x } = require("module").member
(program
    (_
        (variable_declarator
            value: [
                (call_expression
                    function: (identifier) @require
                    arguments: (arguments . (string) @module .)
                )
                (member_expression
                    object: (call_expression
                        function: (identifier) @require
                        arguments: (arguments . (string) @module .)
                    )
                )
            ]
        )
    ) @definition
    (#eq? @require "require")
)

; require("module") for its side effects
(program
    (expression_statement
        (call_expression
            function: (identifier) @require
            arguments: (arguments . (string) @module .)
        )
    ) @definition
    (#eq? @require "require")
)
"""

# Top-level assignments (UniversalConcept.DEFINITION): res.send = function () {},
# Foo.prototype.bar = () => {}, module.exports = {...}. A query can't look through
# a = b = value, so extract_content() skips the ones without a function, class,
# object or array: they are part of TOP_LEVEL_STATEMENTS.
TOP_LEVEL_ASSIGNMENTS = """
; Top-level assignment of a function, class, object or array
(program
    (expression_statement
        (assignment_expression) @definition
    )
)
"""

# Top-level statements (UniversalConcept.BLOCK): describe/it/test, IIFEs, main(),
# app.listen(...), top-level await, exports.x = y, if, for, try. extract_content()
# skips directives and what TOP_LEVEL_ASSIGNMENTS captures.
TOP_LEVEL_STATEMENTS = """
; Statements that run when the file is loaded
(program
    [
        (expression_statement)
        (if_statement)
        (for_statement)
        (for_in_statement)
        (while_statement)
        (do_statement)
        (switch_statement)
        (try_statement)
        (throw_statement)
        (return_statement)
        (labeled_statement)
        (with_statement)
        (statement_block)
    ] @definition
)
"""
