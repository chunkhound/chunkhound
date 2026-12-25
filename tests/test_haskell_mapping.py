
from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from tests.helpers.mapping_helpers import assert_chunk_contains, find_chunk


def parse_haskell(content: str):
    factory = get_parser_factory()
    parser = factory.create_parser(Language.HASKELL)
    return parser.parse_content(content, "test.hs", FileId(1))


def test_haskell_captures_pattern_synonyms_signature_and_equation():
    # Based on tree-sitter-haskell corpus patterns
    content = (
        "pattern A :: A -> A -> (A, A)\n"
        "pattern A, A :: A\n"
        "pattern A {a, a} = (a, a)\n"
        "pattern (:->) :: A\n"
        "pattern a :-> b <- a\n"
    )

    chunks = parse_haskell(content)

    # Ensure we got some function-definition-like chunks for patterns
    names = {c.symbol for c in chunks if c.chunk_type == ChunkType.FUNCTION}

    assert any("A" == n or n.startswith("A") for n in names), (
        f"Expected pattern synonym name 'A' in FUNCTION chunks, got: {sorted(names)}"
    )


def test_haskell_captures_top_level_bind_and_function():
    content = (
        "const = 42\n"
        "add x y = x + y\n"
    )

    chunks = parse_haskell(content)
    function_names = {c.symbol for c in chunks if c.chunk_type == ChunkType.FUNCTION}
    variable_names = {c.symbol for c in chunks if c.chunk_type == ChunkType.VARIABLE}

    assert "const" in variable_names, (
        f"Expected 'const' bind to be VARIABLE, got: {sorted(variable_names)}"
    )
    assert "add" in function_names, (
        f"Expected 'add' function to be FUNCTION, got: {sorted(function_names)}"
    )


def test_haskell_captures_class_and_instance_methods():
    content = (
        "class C a where\n"
        "  m :: a -> a\n"
        "  m x = x\n"
        "\n"
        "instance C Int where\n"
        "  m x = x\n"
    )

    chunks = parse_haskell(content)

    # Methods are emitted as BLOCKs by the universal pipeline
    method_names = {c.symbol for c in chunks if c.chunk_type == ChunkType.BLOCK}
    assert "m" in method_names, (
        f"Expected method 'm' in BLOCK chunks, got: {sorted(method_names)}"
    )


def test_haskell_captures_type_level_declarations():
    """Types, classes and instances are chunked under their own name."""
    declarations = {
        "data Shape = Circle Double | Square { side :: Double -> Int }": (
            "Shape",
            ChunkType.TYPE,
        ),
        "newtype Parser a = Parser { runParser :: String -> Maybe a }": (
            "Parser",
            ChunkType.TYPE,
        ),
        "type Handler a = Request -> IO a": ("Handler", ChunkType.TYPE_ALIAS),
        "class Container f where\n  insert :: a -> f a -> f a": (
            "Container",
            ChunkType.CLASS,
        ),
        "instance Show a => Show (Parser a) where\n  show _ = \"<parser>\"": (
            "Show (Parser a)",
            ChunkType.CLASS,
        ),
        "deriving instance Eq Shape": ("Eq Shape", ChunkType.CLASS),
        "type family Elem c": ("Elem", ChunkType.TYPE),
        "data instance Vec Int = VInt ByteArray": ("Vec Int", ChunkType.TYPE),
    }

    chunks = parse_haskell("module Demo where\n\n" + "\n\n".join(declarations))

    for code, (symbol, chunk_type) in declarations.items():
        assert_chunk_contains(chunks, code, chunk_type, symbol)


def test_haskell_function_types_are_not_functions():
    """Only the declared names are functions, not the types in a signature."""
    content = (
        "module Demo.Main (main, area) where\n"
        "\n"
        "area :: Shape -> Double -> Double\n"
        "area (Circle r) k = k * pi * r * r\n"
        "\n"
        "label :: forall a. Show a => a -> String\n"
        "label x = show x\n"
        "\n"
        "(|+|) :: Int -> Int -> Int\n"
        "a |+| b = a + b\n"
        "\n"
        "x `plus` y = x + y\n"
        "\n"
        "foreign import ccall \"math.h sin\" c_sin :: Double -> Double\n"
    )

    chunks = parse_haskell(content)

    functions = {c.symbol for c in chunks if c.chunk_type == ChunkType.FUNCTION}
    assert functions == {"area", "label", "|+|", "plus", "c_sin"}

    code = "\n".join(c.code for c in chunks if c.chunk_type == ChunkType.FUNCTION)
    for signature in ("area :: Shape", "label :: forall a.", "(|+|) :: Int"):
        assert signature in code

    # The header is the module's chunk; an import isn't
    module = find_chunk(chunks, ChunkType.NAMESPACE)
    assert module.symbol == "Demo.Main"


def test_haskell_signature_and_equations_are_one_chunk():
    """A name is found once, with its signature and every equation."""
    content = (
        "fact :: Int -> Int\n"
        "fact 0 = 1\n"
        "-- the recursive case\n"
        "fact n = n * fact (n - 1)\n"
        "\n"
        "limit :: Int\n"
        "limit = 10\n"
    )

    chunks = [c for c in parse_haskell(content) if c.symbol in {"fact", "limit"}]

    assert [(c.symbol, c.chunk_type, c.start_line, c.end_line) for c in chunks] == [
        ("fact", ChunkType.FUNCTION, 1, 4),
        ("limit", ChunkType.VARIABLE, 6, 7),
    ]
    assert chunks[1].metadata["constants"] == [{"name": "limit", "value": "10"}]
