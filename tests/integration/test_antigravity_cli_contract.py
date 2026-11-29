"""Contract check of the flags we pass against the real Antigravity CLI.

Skipped when no ``agy`` is installed. It only reads ``agy --help``: no prompt is
sent, so it needs no authentication and makes no network calls. It catches a CLI
release that renames or drops a flag the provider depends on, which the mocked
unit tests cannot see.
"""

import shutil
import subprocess

import pytest

pytestmark = pytest.mark.integration

AGY = shutil.which("agy")


@pytest.mark.skipif(AGY is None, reason="agy CLI is not installed")
def test_agy_help_lists_every_flag_the_provider_passes():
    result = subprocess.run(
        [AGY, "--help"], capture_output=True, text=True, timeout=30, check=False
    )
    help_text = result.stdout + result.stderr

    for flag in ("--sandbox", "--disable-slash-commands", "--output-format", "--model"):
        assert flag in help_text, f"agy no longer documents {flag}"

    # The provider passes ``--output-format json`` and parses the JSON envelope.
    output_format_lines = [
        line for line in help_text.splitlines() if "--output-format" in line
    ]
    assert any("json" in line for line in output_format_lines)
