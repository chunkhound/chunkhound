"""JS-family imports, re-exports and requires resolve to project files."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.services.research.shared.import_resolver import ImportResolverService

EXTENSIONS = ["js", "jsx", "ts", "tsx"]


async def _resolve(base_dir, files, content, source="src/main.ts"):
    for file in files:
        path = base_dir / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    (base_dir / source).parent.mkdir(parents=True, exist_ok=True)
    (base_dir / source).write_text(content)

    resolver = ImportResolverService(get_parser_factory())
    paths = await resolver.resolve_imports(source, content, base_dir)
    return [path.relative_to(base_dir).as_posix() for path in paths]


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", EXTENSIONS)
@pytest.mark.parametrize(
    "statement",
    [
        'import api from "./lib/api";',
        'import {\n  get,\n  post,\n} from "./lib/api";',
        'import "./lib/api";',
        'export * from "./lib/api";',
        'export { get } from "./lib/api";',
        'const api = require("./lib/api");',
        'const { get } = require("./lib/api");',
        'var get = require("./lib/api").get;',
        'require("./lib/api");',
    ],
)
async def test_statement_forms(tmp_path, extension, statement):
    api = f"src/lib/api.{extension}"

    assert await _resolve(
        tmp_path, [api], f"{statement}\n", source=f"src/main.{extension}"
    ) == [api]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("specifier", "files", "expected"),
    [
        # A dot in the name is not an extension
        ("./user.service", ["src/user.service.ts", "src/user.ts"], "user.service.ts"),
        ("./user.service", ["src/user.ts"], None),
        # TypeScript files are imported as the JavaScript they compile to
        ("./api.js", ["src/api.ts"], "api.ts"),
        ("./api.js", ["src/api.jsx"], "api.jsx"),
        ("./styles.css", ["src/styles.css"], "styles.css"),
        ("./data.json", ["src/data.json"], "data.json"),
        ("./view.jsx", ["src/view.tsx"], "view.tsx"),
        ("./tool.mjs", ["src/tool.mts"], "tool.mts"),
        ("./api.js", ["src/api.js", "src/api.ts"], "api.js"),
        ("./lib", ["src/lib/index.ts"], "lib/index.ts"),
        ("./types", ["src/types/index.d.ts"], "types/index.d.ts"),
        ("react", ["src/react.ts"], None),
    ],
)
async def test_specifiers(tmp_path, specifier, files, expected):
    resolved = await _resolve(tmp_path, files, f'import x from "{specifier}";\n')

    assert resolved == ([f"src/{expected}"] if expected else [])


@pytest.mark.parametrize("language", [Language.JAVASCRIPT, Language.TYPESCRIPT])
def test_requires_are_searchable(language):
    parser = get_parser_factory().create_parser(language)
    content = 'const fs = require("node:fs");\n\nmodule.exports = { fs };\n'

    chunks = parser.parse_content(content, "main", FileId(1))

    imports = [c for c in chunks if c.chunk_type == ChunkType.IMPORT]
    assert [(c.symbol, c.code) for c in imports] == [
        ("import_node:fs", 'const fs = require("node:fs");')
    ]


@pytest.mark.asyncio
async def test_every_require_of_one_statement_resolves(tmp_path):
    content = 'const a = require("./a"), b = require("./b");\n'

    resolved = await _resolve(tmp_path, ["src/a.js", "src/b.js"], content)

    assert resolved == ["src/a.js", "src/b.js"]


@pytest.mark.parametrize(
    "language", [Language.JAVASCRIPT, Language.TYPESCRIPT, Language.JSX, Language.TSX]
)
def test_re_exports_are_searchable_as_imports(language):
    parser = get_parser_factory().create_parser(language)

    chunks = parser.parse_content('export * from "./api";\n', "main", FileId(1))

    assert [(c.chunk_type, c.symbol) for c in chunks] == [
        (ChunkType.IMPORT, "import_./api")
    ]


@pytest.mark.asyncio
async def test_adjacent_imports_all_resolve(tmp_path):
    content = 'import a from "./a";\nrequire("./side");\n'

    resolved = await _resolve(tmp_path, ["src/a.js", "src/side.js"], content)

    assert resolved == ["src/a.js", "src/side.js"]
