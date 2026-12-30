"""Tests for PowerShell language mapping and parsing.

These are contract tests through the real parser: they fail on a build that
routes .ps1 through the UNKNOWN fallback (which only emits generic chunks) and
pass once PowerShell is wired with function/class/method-aware chunking.
"""

from pathlib import Path

from chunkhound.core.detection import detect_language
from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory


def parse_powershell(content: str):
    """Parse PowerShell content through the real parser factory."""
    factory = get_parser_factory()
    parser = factory.create_parser(Language.POWERSHELL)
    return parser.parse_content(content, "test.ps1", FileId(1))


def test_ps1_routes_to_powershell():
    """.ps1 / .psm1 must resolve to Language.POWERSHELL (not UNKNOWN)."""
    assert detect_language(Path("x.ps1")) == Language.POWERSHELL
    assert detect_language(Path("x.psm1")) == Language.POWERSHELL


class TestPowerShellTypedChunks:
    """The fallback parser cannot emit these typed symbols — only the real
    PowerShell mapping can."""

    def test_function_class_method_chunks(self):
        content = """function Get-Foo {
    param([string]$Name)
    Write-Output "Hello $Name"
    Write-Output "again $Name"
}

class Widget {
    [int]$Size

    [int] Spin() {
        $result = $this.Size * 2
        Write-Output "spinning to $result"
        return $result
    }
}
"""
        chunks = parse_powershell(content)

        def has(chunk_type, symbol):
            return any(
                c.chunk_type == chunk_type and c.symbol == symbol for c in chunks
            )

        symbols = sorted(c.symbol for c in chunks)
        assert has(ChunkType.FUNCTION, "Get-Foo"), symbols
        assert has(ChunkType.CLASS, "Widget"), symbols
        assert has(ChunkType.METHOD, "Spin"), symbols
        assert has(ChunkType.PROPERTY, "Size"), symbols

    def test_filter_is_a_function(self):
        """PowerShell `filter` uses function_statement and chunks as FUNCTION."""
        content = """filter Convert-Upper {
    $_.ToString().ToUpper()
    Write-Output "converted"
}
"""
        chunks = parse_powershell(content)
        assert any(
            c.chunk_type == ChunkType.FUNCTION and c.symbol == "Convert-Upper"
            for c in chunks
        ), sorted(c.symbol for c in chunks)

    def test_enum_chunk(self):
        content = """enum Color {
    Red
    Green
    Blue
}
"""
        chunks = parse_powershell(content)
        assert any(
            c.chunk_type == ChunkType.ENUM and c.symbol == "Color" for c in chunks
        ), sorted(c.symbol for c in chunks)


class TestPowerShellTopLevelCode:
    """Most .ps1 files are scripts: their code is outside any function."""

    def test_script_code_is_indexed(self):
        content = """#Requires -Version 7
param(
    [string]$Environment = 'staging'
)

Import-Module Az.Accounts
. ./helpers.ps1
$ErrorActionPreference = 'Stop'
Connect-AzAccount -Subscription $Environment
Get-AzResourceGroup | ForEach-Object {
    Write-Host $_.Name
}
if ($Environment -eq 'prod') {
    Publish-AzWebApp -Name shop
}
foreach ($slot in 'blue', 'green') { Restart-Slot $slot }
for ($i = 0; $i -lt 3; $i++) { Step-Release $i }
while (Test-Busy) { Start-Sleep 1 }
do { Wait-Poll } until ($done)
switch ($Environment) { 'prod' { Send-Notice } }
try { Invoke-Migration } catch { Write-Error $_ } finally { Close-Session }
trap { Write-Error $_ }
exit 0
"""
        indexed = "\n".join(c.code for c in parse_powershell(content))
        missing = [line for line in content.splitlines() if line not in indexed]
        assert missing == []

    def test_statements_are_named(self):
        # Long enough that the statements stay in chunks of their own
        entries = "\n".join(f"    Setting{i} = 'value number {i}'" for i in range(40))
        steps = "\n".join(f"    Publish-Part{i} -Verbose" for i in range(60))
        content = f"""$Settings = @{{
{entries}
}}
Invoke-Build {{
{steps}
}}
if ($Deploy) {{
{steps}
}}
"""
        blocks = {
            c.symbol
            for c in parse_powershell(content)
            if c.chunk_type == ChunkType.BLOCK
        }
        assert any(s.startswith("Settings") for s in blocks), blocks
        assert any(s.startswith("Invoke-Build") for s in blocks), blocks
        assert any(s.startswith("statement_line_") for s in blocks), blocks

    def test_functions_are_not_indexed_twice(self):
        content = """function Get-Foo {
    Write-Output 'inside the function'
}

if ($IsWindows) {
    function Get-Home {
        Write-Output 'inside the nested function'
    }
}

Get-Foo
"""
        chunks = parse_powershell(content)
        symbols = {c.symbol for c in chunks if c.chunk_type == ChunkType.FUNCTION}
        assert {"Get-Foo", "Get-Home"} <= symbols
        indexed = "\n".join(c.code for c in chunks)
        assert indexed.count("inside the function") == 1
        assert indexed.count("inside the nested function") == 1
