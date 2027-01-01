"""JS/TS/JSX/TSX top-level statements are searchable (#449).

A spec file is almost entirely top-level `describe(...)`/`it(...)` calls plus
imports, and a CommonJS file is mostly assignments such as `res.send = function`.
Those must produce chunks, and no code may be indexed twice.
"""

from pathlib import Path

import pytest

from chunkhound.core.types.common import ChunkType, Language
from chunkhound.parsers.parser_factory import ParserFactory


def _parse(code: str, filename: str, language: Language):
    parser = ParserFactory().create_parser(language)
    return parser.parse_content(code, Path(filename), file_id=1)


SPEC = (
    'import { add } from "./math";\n'
    "\n"
    "const fixture = { a: 1, b: 2 };\n"
    "\n"
    'describe("add", () => {\n'
    '  it("sums two numbers", () => {\n'
    "    expect(add(fixture.a, fixture.b)).toBe(3);\n"
    "  });\n"
    "});\n"
)


@pytest.mark.parametrize(
    ("filename", "language"),
    [
        ("math.spec.ts", Language.TYPESCRIPT),
        ("math.spec.tsx", Language.TSX),
        ("math.spec.js", Language.JAVASCRIPT),
        ("math.spec.jsx", Language.JSX),
    ],
)
def test_spec_file_imports_and_describe_blocks_are_chunked(filename, language):
    chunks = _parse(SPEC, filename, language)
    code = "\n".join(c.code for c in chunks)

    assert "import { add }" in code
    assert 'describe("add"' in code
    assert "sums two numbers" in code
    # What was already chunked is still there, exactly once.
    assert sum("const fixture" in c.code for c in chunks) == 1
    assert sum("sums two numbers" in c.code for c in chunks) == 1


def test_commonjs_exports_are_not_duplicated_by_call_statement_chunks():
    code = (
        "const fs = require('fs');\n"
        "\n"
        "module.exports = {\n"
        "  serviceUrl: process.env.SERVICE_URL,\n"
        "};\n"
        "\n"
        "exports.other = { key: process.env.OTHER_KEY };\n"
        "\n"
        "app.listen(PORT_VALUE);\n"
        "await main();\n"
    )
    chunks = _parse(code, "server.mjs", Language.JAVASCRIPT)

    assert sum("SERVICE_URL" in c.code for c in chunks) == 1
    assert sum("OTHER_KEY" in c.code for c in chunks) == 1
    assert any("app.listen(PORT_VALUE)" in c.code for c in chunks)
    assert any("await main()" in c.code for c in chunks)


LANGUAGES = [
    ("x.spec.ts", Language.TYPESCRIPT),
    ("x.spec.tsx", Language.TSX),
    ("x.spec.js", Language.JAVASCRIPT),
    ("x.spec.jsx", Language.JSX),
]

NESTED = (
    "(function () {\n"
    "  setup();\n"
    "})();\n"
    "function helper() { return 1; }\n"
    'describe("math", () => {\n'
    "  function inner() {\n"
    "    return 2;\n"
    "  }\n"
    "  class Fixture {\n"
    "    value() {\n"
    "      return inner();\n"
    "    }\n"
    "  }\n"
    '  it("adds", () => {\n'
    "    expect(new Fixture().value()).toBe(2);\n"
    "  });\n"
    "});\n"
)


@pytest.mark.parametrize(("filename", "language"), LANGUAGES)
def test_definitions_nested_in_a_call_are_chunked_once(filename, language):
    chunks = _parse(NESTED, filename, language)

    # Named definitions inside describe(...) keep their own chunk, and their
    # code is not repeated in the describe block.
    assert sum("function inner()" in c.code for c in chunks) == 1
    assert sum("class Fixture" in c.code for c in chunks) == 1
    assert any(c.symbol == "inner" for c in chunks)
    # The statement's own code around them is still searchable, once.
    assert sum('describe("math"' in c.code for c in chunks) == 1
    assert sum("expect(new Fixture().value())" in c.code for c in chunks) == 1


@pytest.mark.parametrize(("filename", "language"), LANGUAGES)
def test_call_statements_do_not_merge_across_definitions(filename, language):
    chunks = _parse(NESTED, filename, language)

    # The IIFE and describe(...) are close enough for the block merge, but
    # helper() sits between them, so no chunk may hold both.
    assert not any("setup()" in c.code and 'describe("math"' in c.code for c in chunks)
    names = {c.symbol for c in chunks if "setup()" in c.code}
    assert names == {"iife_line_1"}


@pytest.mark.parametrize(("filename", "language"), LANGUAGES)
@pytest.mark.parametrize(
    ("code", "name"),
    [
        (
            "it('says \"hi\"', () => {\n  expect(greet()).toBe('hi');\n});\n",
            'it("says "hi"")',
        ),
        (
            "test(`adds ${n}`, () => {\n  expect(add(n)).toBe(n);\n});\n",
            'test("adds ${n}")',
        ),
        ("(async () => {\n  await main();\n})();\n", "iife_line_1"),
    ],
)
def test_call_statement_names(filename, language, code, name):
    assert [c.symbol for c in _parse(code, filename, language)] == [name]


JS_FAMILY = [
    ("app.ts", Language.TYPESCRIPT),
    ("app.tsx", Language.TSX),
    ("app.js", Language.JAVASCRIPT),
    ("app.jsx", Language.JSX),
]

VARIABLES = """\
const app = express();
const prisma = new PrismaClient({
  log: ["query"],
});
let total = 1 + 2, server;
const { data, error: failure, page = 1 } = await load();
const [first, ...others] = names;
function start() {
  app.listen(3000);
}
"""


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
def test_variables_with_a_computed_value_are_indexed(filename, language):
    chunks = _parse(VARIABLES, filename, language)

    # Each has its own chunk. One merged with start() would hide its name.
    assert [(c.chunk_type, c.symbol, c.start_line, c.end_line) for c in chunks] == [
        (ChunkType.VARIABLE, "app", 1, 1),
        (ChunkType.VARIABLE, "prisma", 2, 4),
        (ChunkType.VARIABLE, "total, server", 5, 5),
        (ChunkType.VARIABLE, "data, failure, page", 6, 6),
        (ChunkType.VARIABLE, "first, others", 7, 7),
        (ChunkType.FUNCTION, "start", 8, 10),
    ]


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
@pytest.mark.parametrize(
    "statement",
    [
        "const limit = 5;",
        "const options = { a: make() };",
        "var options = { a: make() };",
        "const add = (a, b) => a + b;",
        'const fs = require("fs");',
        'const { join } = require("path").posix;',
        "export const router = Router();",
        # named after the import, like every top-level require()
        'const x = new Foo(), y = require("a");',
    ],
)
def test_other_variables_are_still_indexed_once(statement, filename, language):
    chunks = _parse(f"{statement}\n", filename, language)
    assert len(chunks) == 1


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
def test_function_and_computed_value_in_one_statement(filename, language):
    code = "const load = () => {\n  return 1;\n}, value = load();\n"
    chunks = _parse(code, filename, language)
    assert any("value = load()" in c.code for c in chunks)
    assert "load" in {c.symbol for c in chunks}


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
@pytest.mark.parametrize(
    ("statement", "name"),
    [
        ("let x;", "x"),
        ("let x, y;", "x, y"),
        ("const a = 1, b = express();", "a, b"),
        ("const b = express(), a = 1;", "b, a"),
        ("var a = {}, b = 2;", "a, b"),
        ("export const a = 1, b = express();", "a, b"),
        ("const [, x, x2 = x] = f(), x3 = x;", "x, x2, x3"),
        # Any longer and the symbol would be a list of the whole statement.
        (
            "const { a, b, c, d, e, f, g, h, i, j } = all;",
            "a, b, c, d, e, f, g, h, i, j",
        ),
        (
            "const { a, b, c, d, e, f, g, h, i, j, k, l } = all;",
            "a, b, c, d, e, f, g, h, i, j, ...",
        ),
    ],
)
def test_statement_is_named_after_all_its_variables(
    statement, name, filename, language
):
    chunks = _parse(f"{statement}\n", filename, language)
    assert [c.symbol for c in chunks] == [name]


def test_svelte_script_variables_are_indexed():
    code = (
        '<script lang="ts">\n'
        "  const store = writable(0);\n"
        "  let { name } = $props();\n"
        "  function reset() {\n"
        "    store.set(0);\n"
        "  }\n"
        "</script>\n"
        "<h1>{name}</h1>\n"
    )
    chunks = _parse(code, "App.svelte", Language.SVELTE)
    found = {(c.symbol, c.start_line, c.end_line) for c in chunks}
    assert {("store", 2, 2), ("name", 3, 3), ("reset", 4, 6)} <= found


def test_variables_in_functions_are_part_of_the_function():
    code = "function run() {\n  const app = express();\n  return app;\n}\n"
    assert [c.symbol for c in _parse(code, "a.ts", Language.TYPESCRIPT)] == ["run"]


def test_bundle_in_an_iife_is_not_indexed_twice():
    code = "var Lib = function () {\n  function run() {\n    go();\n  }\n}();\n"
    chunks = _parse(code, "lib.js", Language.JAVASCRIPT)
    assert [c.symbol for c in chunks] == ["run"]


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
@pytest.mark.parametrize(
    "code",
    [
        "const x = (() => { go() })();\n",
        "const x = (() => {\n  const run = () => go();\n  return { run };\n})();\n",
        "const x = (() => {\n  const options = { a: 1 };\n  go(options);\n})();\n",
        "const x = function () {\n  go();\n}();\n",
    ],
)
def test_iife_without_definitions_of_its_own_is_indexed(code, filename, language):
    chunks = _parse(code, filename, language)
    assert [(c.symbol, c.start_line) for c in chunks if "go(" in c.code] == [("x", 1)]


ASSIGNMENTS = """\
"use strict";
exports = module.exports = createServer;
res.send = function send(body) {
  const type = "json";
  return this.end(body, type);
};
Store.prototype.load = async (id) => [id];
Store.Cursor = class {
  next() {}
};
exports.parse = require("./parse");
total += 1;
proto.fn = proto.prototype = {
  size: 0,
};
"""


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
def test_assignments_are_indexed(filename, language):
    chunks = _parse(ASSIGNMENTS, filename, language)

    found = [(c.chunk_type, c.symbol, c.start_line, c.end_line) for c in chunks]
    assert found == [
        (ChunkType.BLOCK, "module_exports", 2, 2),
        (ChunkType.FUNCTION, "res.send", 3, 6),
        (ChunkType.VARIABLE, "type", 4, 4),
        (ChunkType.FUNCTION, "Store.prototype.load", 7, 7),
        (ChunkType.CLASS, "Store.Cursor", 8, 10),
        (ChunkType.BLOCK, "exports.parse", 11, 12),
        (ChunkType.OBJECT, "proto.fn", 13, 15),
    ]
    # Whole, like any other function: the variable in it doesn't cut it in two
    assert "const type" in chunks[1].code
    assert "return this.end(body, type)" in chunks[1].code


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
@pytest.mark.parametrize(
    ("code", "name"),
    [
        ("if (isMain) {\n  start();\n} else {\n  load();\n}\n", "statement_line_1"),
        ("for (const name of names) {\n  add(name);\n}\n", "statement_line_1"),
        ("for (; i < n; i++) add(i);\n", "statement_line_1"),
        ("while (next()) {\n  add();\n}\n", "statement_line_1"),
        ("do {\n  add();\n} while (next());\n", "statement_line_1"),
        ("switch (mode) {\n  case 1:\n    add();\n}\n", "statement_line_1"),
        ("try {\n  load();\n} catch (e) {\n  add(e);\n}\n", "statement_line_1"),
        ("isMain && start();\n", "statement_line_1"),
        ("new Server().start;\n", "statement_line_1"),
        ("void main();\n", "main"),
        ("!function () {\n  setup();\n}();\n", "iife_line_1"),
        ("(function () {\n  setup();\n}());\n", "iife_line_1"),
        ("routes[path] = handler;\n", "routes[path]"),
        ("routes.home ||= handler;\n", "routes.home"),
    ],
)
def test_other_statements_are_indexed_once(code, name, filename, language):
    chunks = _parse(code, filename, language)
    assert [(c.chunk_type, c.symbol) for c in chunks] == [(ChunkType.BLOCK, name)]
    assert (chunks[0].start_line, chunks[0].end_line) == (1, code.count("\n"))


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
@pytest.mark.parametrize(
    "opening",
    ["if (isMain) {", "(function (root, factory) {", "Lib = (function () {"],
)
def test_definitions_nested_in_a_statement_are_indexed_once(
    opening, filename, language
):
    closing = {"i": "}", "(": "}(this, make));", "L": "})();"}[opening[0]]
    code = f"{opening}\n  setup();\n  function run() {{\n    go();\n  }}\n{closing}\n"
    chunks = _parse(code, filename, language)
    assert sum("setup()" in c.code for c in chunks) == 1
    assert [c.symbol for c in chunks if "go()" in c.code] == ["run"]


@pytest.mark.parametrize(("filename", "language"), JS_FAMILY)
def test_bundle_on_one_line_is_not_indexed_twice(filename, language):
    code = "!function(){function run(){go()}run()}();\n"
    assert [c.symbol for c in _parse(code, filename, language)] == ["run"]


def test_svelte_reactive_statements_are_indexed():
    code = "<script>\n  let count = 1;\n  $: doubled = count * 2;\n</script>\n"
    chunks = _parse(code, "App.svelte", Language.SVELTE)
    assert sum("$: doubled" in c.code for c in chunks) == 1
