"""Tests for the chunks of MATLAB files."""

import pytest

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


SCRIPT = """%% Load the measurements and find the peaks
clear all
import signal.Filter
data = load('measurements.mat');
WINDOW = 25;
settings.scale = 2;
smoothed = movmean(data.y, WINDOW);
[pks, locs] = findpeaks(smoothed);

% Report every peak
for k = 1:numel(pks)
    if pks(k) > 10
        fprintf('peak at %d\\n', locs(k));
    end
end
while isBusy()
    pause(1);
end
switch settings.scale
    case 2
        disp('double');
end
try
    plot(data.x, smoothed);
catch err
    rethrow(err);
end
result = rescale(pks);

function out = rescale(in)
    out = in * 2;
end
"""


def test_script_code_is_indexed_once() -> None:
    indexed = "\n".join(chunk.code for chunk in _parse(SCRIPT))
    # A statement's node does not include its semicolon
    lines = {line.strip(" ;") for line in SCRIPT.splitlines() if line}
    for line in lines:
        assert indexed.count(line) == SCRIPT.count(line), line


def test_comments_inside_a_definition_have_no_chunk_of_their_own() -> None:
    code = """% PEAKS Find the peaks of a signal
function out = peaks(in)
    % drop the noise first
    in = in(in > 1);
    out = findpeaks(in); % trailing note
end

classdef Filter
    properties
        % cutoff in Hz
        Cutoff = 5
    end
    methods
        function obj = Filter(cutoff)
            % validated by the caller
            obj.Cutoff = cutoff;
        end
    end
end
"""
    chunks = _parse(code)
    assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
        ("peaks", 1, 6),
        ("Filter", 8, 19),
        ("properties_line_9", 9, 12),
        ("Filter", 14, 17),
    ]


@pytest.mark.parametrize(
    ("statement", "name"),
    [
        ("data = load('m.mat');", "data"),
        ("settings.scale = 2;", "settings.scale"),
        ("[pks, locs] = findpeaks(y);", "[pks, locs]"),
        ("plot(x, y);", "plot"),
        ("hold on", "hold"),
        ("if ready\n    go();\nend", "statement_line_1"),
    ],
)
def test_statement_names(statement: str, name: str) -> None:
    chunks = _parse(f"{statement}\n")
    assert [(c.symbol, c.chunk_type) for c in chunks] == [(name, ChunkType.BLOCK)]


def test_help_text_before_a_function_is_indexed_with_it() -> None:
    chunks = _parse(
        "% RESCALE Scale a signal to its peak value\n"
        "function out = rescale(in)\n"
        "    out = in / max(in);\n"
        "end\n"
    )
    assert [(c.symbol, c.start_line) for c in chunks] == [("rescale", 1)]
    assert "Scale a signal to its peak value" in chunks[0].code


def test_code_the_grammar_cannot_parse_is_indexed() -> None:
    code = "x = 1;\ny = ((3;\ndisp('after the error')\n"
    assert "disp('after the error')" in "\n".join(c.code for c in _parse(code))


def test_assignment_is_not_named_after_a_constant_it_reads() -> None:
    assert [c.symbol for c in _parse("speed = MAX_SPEED;\n")] == ["speed"]
