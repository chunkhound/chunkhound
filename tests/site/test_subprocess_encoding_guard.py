"""Guard: the UTF-8 text-process helper round-trips non-ASCII child output.

WHY: ``subprocess.run(text=True)`` decodes pipes with the host locale code page
(cp1252 on Windows), which silently corrupts the UTF-8 bytes Node/npm emit.
``tests/site/process_runner.run_text_process`` pins UTF-8; this test proves the
helper round-trips non-ASCII bytes intact.
"""

from __future__ import annotations

import sys


def test_utf8_helper_round_trips_non_ascii_bytes() -> None:
    """A cp1252 decode would mangle these bytes; the helper must not."""
    from tests.site.process_runner import run_text_process

    payload = "\u2014\u00b7\u2192"  # em dash, middle dot, right arrow
    code = f"import sys; sys.stdout.buffer.write({payload!r}.encode('utf-8'))"
    result = run_text_process([sys.executable, "-c", code], check=True)
    assert result.stdout == payload
