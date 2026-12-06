"""Regression tests: ObjC @implementation ivars, @synthesize and @dynamic."""

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory


def parse_objc(content: str):
    parser = get_parser_factory().create_parser(Language.OBJC)
    return parser.parse_content(content, "test.m", FileId(1))


def test_implementation_brace_ivars_are_captured():
    chunks = parse_objc(
        """
@implementation MyClass {
    NSString *_internalState;
    NSInteger _counter;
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
    assert ivars[0].metadata["ivars"] == ["_internalState", "_counter"]
    assert "NSString *_internalState;" in ivars[0].code


def test_synthesize_and_dynamic_list_properties_not_backing_ivars():
    chunks = parse_objc(
        """
@implementation MyClass
@synthesize a = _a, b, c = _c;
@dynamic x, y;

- (void)someMethod {
    int x = 1;
    int y = 2;
    int z = 3;
}

@end
"""
    )
    directives = [c for c in chunks if c.metadata.get("directive")]
    assert len(directives) == 1, [c.code for c in chunks]
    chunk = directives[0]
    assert chunk.chunk_type == ChunkType.PROPERTY
    assert chunk.metadata["directive"] == "synthesize"
    assert chunk.metadata["properties"] == ["a", "b", "c"]
    assert "@synthesize a = _a, b, c = _c;" in chunk.code
    assert "@dynamic x, y;" in chunk.code
