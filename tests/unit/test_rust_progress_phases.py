"""Keep realtime stall detection aligned with the native progress events."""

import re
from pathlib import Path

from chunkhound.providers.database.serial_executor import SerialDatabaseExecutor
from chunkhound.services.realtime.service import RealtimeIndexingService


def test_rust_progress_phases():
    source = (
        Path(__file__).resolve().parents[2] / "src/pipeline/pipeline.rs"
    ).read_text()
    phase_list = source.split("Phases:", 1)[1].split(".", 1)[0]
    documented = set(re.findall(r'"([^"]+)"', phase_list))

    # store_batches reports via progress(); other threads use the emit
    # helpers or invoke the Python callback directly for embedding progress.
    code = re.sub(r"//[^\n]*", "", source)
    store = set(re.findall(r'\bprogress\(\s*"([^"]+)"', code))
    other = set(
        re.findall(
            r"(?:\bemit_progress\(py,\s*[^,]+,|\bemit_progress_gil\(\s*[^,]+,"
            r'|\bcb\.call1\(\()\s*"([^"]+)"',
            code,
        )
    )
    assert documented == store | other
    executor = SerialDatabaseExecutor()
    for phases, is_store in ((store, True), (other, False)):
        for phase in phases:
            assert phase.startswith("write-") == is_store, phase
            executor.set_rust_pipeline_in_progress(True)
            executor.note_rust_pipeline_progress(phase)
            assert executor.rust_pipeline_store_phase() == (phase if is_store else None)

    single_step = set(RealtimeIndexingService._RUST_SINGLE_STEP_PHASES)
    assert single_step == {"write-compact", "write-index"}
    assert single_step <= store
