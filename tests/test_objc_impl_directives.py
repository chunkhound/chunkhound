"""Regression tests: ObjC @implementation ivars, @synthesize and @dynamic."""

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory


def parse_objc(content: str):
    parser = get_parser_factory().create_parser(Language.OBJC)
    return parser.parse_content(content, "test.m", FileId(1))


def test_implementation_brace_ivars_are_captured():
    chunks = parse_objc(
        """
static const int kLimit = 3;
@implementation MyClass {
    NSString *_internalState;
    NSInteger _counter, *_cursor;
    NSString *(^_block)(int x);
}

- (void)incrementCounter {
    _counter++;
    int x = 1;
    int y = 2;
    int z = 3;
}

@end
"""
    )
    ivars = [c for c in chunks if c.metadata.get("ivars")]
    assert len(ivars) == 1, [c.code for c in chunks]
    assert ivars[0].chunk_type == ChunkType.FIELD
    assert ivars[0].metadata["ivars"] == [
        "_internalState",
        "_counter",
        "_cursor",
        "_block",
    ]
    assert ivars[0].code.startswith("@implementation MyClass {\n")
    assert "NSString *_internalState;" in ivars[0].code
    assert "incrementCounter" not in ivars[0].code


def test_each_synthesize_and_dynamic_directive_is_discoverable():
    chunks = parse_objc(
        """
@implementation MyClass
@dynamic a; @synthesize b = _b;
@synthesize c = _c, d = _d, e;
@dynamic x, y;

- (void)someMethod {
    int x = 1;
    int y = 2;
    int z = 3;
}

@end
"""
    )
    found = {
        c.symbol: (c.metadata["directive"], c.metadata["properties"], c.code)
        for c in chunks
        if c.chunk_type == ChunkType.PROPERTY and c.metadata.get("directive")
    }
    assert found == {
        "@dynamic a": ("dynamic", ["a"], "@dynamic a;"),
        "@synthesize b": ("synthesize", ["b"], "@synthesize b = _b;"),
        "@synthesize c, d, e": (
            "synthesize",
            ["c", "d", "e"],
            "@synthesize c = _c, d = _d, e;",
        ),
        "@dynamic x, y": ("dynamic", ["x", "y"], "@dynamic x, y;"),
    }
