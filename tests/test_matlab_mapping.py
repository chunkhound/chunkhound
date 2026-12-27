"""Tests for the types of MATLAB chunks."""

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory


def _parse(code: str):
    parser = ParserFactory().create_parser(Language.MATLAB)
    return parser.parse_content(code, "test.m", FileId(1))


def test_class_members_keep_their_own_types():
    code = """classdef Account < handle
    properties
        Balance = 0
    end
    methods
        function deposit(obj, amount)
            obj.Balance = obj.Balance + amount;
        end
    end
end
"""
    chunks = _parse(code)
    assert [(c.symbol, c.chunk_type, c.start_line, c.end_line) for c in chunks] == [
        ("Account", ChunkType.CLASS, 1, 10),
        ("properties_line_2", ChunkType.PROPERTY, 2, 4),
        ("deposit", ChunkType.METHOD, 6, 8),
    ]


def test_function_file_and_constant_types():
    code = """MAX_ITER = 100;

function y = double_it(x)
    y = 2 * x;
end
"""
    chunks = _parse(code)
    assert [(c.symbol, c.chunk_type) for c in chunks] == [
        ("MAX_ITER", ChunkType.VARIABLE),
        ("double_it", ChunkType.FUNCTION),
    ]
