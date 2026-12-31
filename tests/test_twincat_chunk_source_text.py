"""TwinCAT chunk text is the source at the chunk's offsets (#854).

Field and import chunks used to be rebuilt from the parse tree
(``name : TYPE;``), which dropped indentation and ``:=`` initializers, so
their text was not in the file and their byte offsets fell back to whole
lines.
"""

from pathlib import Path

import pytest

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.twincat.twincat_mapping import TwinCATMapping
from chunkhound.parsers.twincat.twincat_parser import TwinCATParser
from chunkhound.utils.normalization import normalize_content

FIXTURES = Path(__file__).parent / "fixtures" / "twincat"

POU = """<?xml version="1.0" encoding="utf-8"?>
<TcPlcObject Version="1.1.0.1">
  <POU Name="FB_St" Id="{1234}" SpecialFunc="None">
    <Declaration><![CDATA[FUNCTION_BLOCK FB_St EXTENDS FB_Base IMPLEMENTS I_Run, I_Stop
VAR_INPUT
    // Speed setpoint, in mm/s
    nSpeed : INT := 100;
    sLabel : STRING(20) := 'Fräse';
END_VAR
VAR
    {attribute 'hide'}
    fbMotor : FB_Motor := (nPoles := 4,
                           bEnabled := TRUE);
    aSlots : ARRAY[0..3] OF ST_Slot;
END_VAR
VAR_EXTERNAL
    gConfig : ST_Config;
END_VAR
]]></Declaration>
    <Implementation><ST><![CDATA[nSpeed := nSpeed + 1;]]></ST></Implementation>
    <Method Name="Reset" Id="{5678}">
      <Declaration><![CDATA[METHOD Reset : BOOL
VAR_INPUT
    bForce : BOOL := FALSE;
END_VAR
]]></Declaration>
      <Implementation><ST><![CDATA[Reset := bForce;]]></ST></Implementation>
    </Method>
  </POU>
</TcPlcObject>
"""


def _parse(path: Path) -> list[Chunk]:
    return (
        get_parser_factory().create_parser(Language.TWINCAT).parse_file(path, FileId(1))
    )


def _assert_offsets_slice_to_chunk_text(path: Path) -> list[Chunk]:
    # parse_file reads with universal newlines, so offsets count bytes of that text
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    chunks = _parse(path)
    assert chunks, path.name
    for chunk in chunks:
        where = f"{path.name}:{chunk.chunk_type.value}:{chunk.symbol}"
        where += f"@{chunk.start_line}-{chunk.end_line}"
        assert chunk.start_byte is not None, where
        assert chunk.end_byte is not None, where
        stored = raw[chunk.start_byte : chunk.end_byte].decode("utf-8")
        assert stored == normalize_content(chunk.code), where
    return chunks


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.TcPOU")), ids=lambda p: p.name)
def test_fixture_chunks_slice_to_their_text(path: Path) -> None:
    _assert_offsets_slice_to_chunk_text(path)


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_declarations_keep_initializers_comments_and_indentation(
    tmp_path: Path, newline: str
) -> None:
    path = tmp_path / "FB_St.TcPOU"
    path.write_bytes(POU.replace("\n", newline).encode("utf-8"))

    chunks = _assert_offsets_slice_to_chunk_text(path)

    code = "\n".join(c.code for c in chunks if c.chunk_type.value == "field")
    assert "    nSpeed : INT := 100;" in code
    assert "sLabel : STRING(20) := 'Fräse';" in code
    assert "bForce : BOOL := FALSE;" in code
    assert (
        "{attribute 'hide'}\n    fbMotor : FB_Motor := (nPoles := 4,\n"
        "                           bEnabled := TRUE);"
    ) in code


def test_unmerged_chunks_are_source_text_on_their_lines() -> None:
    """Every field and import chunk, before cAST merging, is in the source."""
    parser = TwinCATParser()
    chunks = parser.extract_universal_chunks(POU)
    assert not parser.parse_errors
    lines = POU.split("\n")

    kinds: dict[str, set[str]] = {}
    for chunk in chunks:
        kind = chunk.metadata.get("kind")
        if kind not in ("field", "import"):
            continue
        span = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.content in span, (chunk.name, chunk.content)
        kinds.setdefault(kind, set()).add(chunk.content)

    assert kinds["field"] >= {
        "nSpeed : INT := 100;",
        "bForce : BOOL := FALSE;",
        "aSlots : ARRAY[0..3] OF ST_Slot;",
    }
    assert kinds["import"] >= {
        "EXTENDS FB_Base",
        "IMPLEMENTS I_Run",
        "I_Stop",
        "gConfig : ST_Config;",
        "FB_Motor",
        "ARRAY[0..3] OF ST_Slot",
    }


@pytest.mark.parametrize(
    "import_text",
    [
        "motor : FB_Motor := (nPoles := 4, bEnabled := TRUE);",
        "{attribute 'hide'}\n    motor : FB_Motor;",
        "ARRAY[0..3] OF FB_Motor",
    ],
)
def test_source_text_imports_resolve_to_the_type(
    tmp_path: Path, import_text: str
) -> None:
    motor_file = tmp_path / "FB_Motor.TcPOU"
    motor_file.write_text("<xml/>")

    resolved = TwinCATMapping().resolve_import_paths(
        import_text, tmp_path, tmp_path / "Main.TcPOU"
    )
    assert resolved == [motor_file.resolve()]
