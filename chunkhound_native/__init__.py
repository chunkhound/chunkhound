import importlib
import importlib.machinery
import sys
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent


def _find_bundled_duckdb_files() -> list[Path]:
    """Look for a bundled DuckDB runtime library both directly inside this
    package and in a sibling directory (e.g. `chunkhound_native.libs/`).
    Wheel-repair tools (maturin's built-in auditwheel/delocate/delvewheel
    re-implementation) bundle the library into such a sibling directory, not
    inside the package itself -- checking only _PKG_DIR would report every
    real installed wheel as "missing" regardless of the actual problem.
    Returns full paths (not just names) so a caller can report where each
    file actually lives -- for a real installed wheel that's the sibling
    directory, not _PKG_DIR."""
    candidates = list(_PKG_DIR.glob("*duckdb*"))
    for sibling in _PKG_DIR.parent.glob(f"{_PKG_DIR.name}.*"):
        if sibling.is_dir():
            candidates.extend(sibling.glob("*duckdb*"))
    return sorted(candidates)


# Windows has no RPATH equivalent, so register the extension directory before
# importing it; local builds place duckdb.dll there.
if sys.platform == "win32":
    import os

    os.add_dll_directory(str(_PKG_DIR))

try:
    # Import the compiled submodule itself first, separately from any name
    # inside it: a failure here is a genuine load failure (dlopen/DLL-load,
    # e.g. the bundled DuckDB runtime library missing or unloadable) and gets
    # the diagnostic below. A missing attribute (e.g. a stale build lacking
    # scan_files_with_errors) is a different problem and should raise its own plain,
    # undisguised AttributeError instead of being blamed on DuckDB.
    # importlib.import_module (not `from . import chunkhound_native`) is
    # required here: the bare `from package import name` form resolves via
    # getattr(package, name) if that attribute already exists from a prior
    # successful import, silently skipping the sys.modules check entirely --
    # which would mask a genuinely broken reimport.
    _native_module = importlib.import_module(".chunkhound_native", __name__)
except ImportError as e:
    # A source checkout ships only this __init__.py; the compiled extension
    # appears here after `make dev`. Until then this directory shadows any
    # installed chunkhound-native wheel on sys.path, so reinstalling the
    # wheel can't help -- say what's actually going on.
    if (_PKG_DIR.parent / "Cargo.toml").is_file() and not any(
        (_PKG_DIR / f"chunkhound_native{suffix}").exists()
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    ):
        raise ImportError(
            f"chunkhound_native is being imported from the source tree "
            f"({_PKG_DIR}), which has no compiled extension yet. It shadows "
            "any installed chunkhound-native wheel, so reinstalling the wheel "
            "won't help. Run 'make dev' to build the extension into the "
            f"source tree (needs Rust, see CONTRIBUTING.md). Loader error: {e}"
        ) from e
    _bundled = _find_bundled_duckdb_files()
    if not _bundled:
        raise ImportError(
            "chunkhound_native failed to load because its bundled DuckDB "
            f"runtime library could not be found in {_PKG_DIR} or its "
            f"sibling wheel-repair directories. Loader error: {e}. This "
            "usually means the chunkhound-native install is incomplete or "
            "corrupted. Try: pip install --force-reinstall chunkhound-native"
        ) from e
    _bundled_list = ", ".join(str(p) for p in _bundled)
    raise ImportError(
        "chunkhound_native failed to load even though a bundled DuckDB "
        f"runtime library was found ({_bundled_list}). Loader error: {e}. This "
        "usually means an architecture mismatch, a corrupted file, or the "
        "file being blocked/quarantined by antivirus or security software."
    ) from e

scan_files_with_errors = _native_module.scan_files_with_errors
IndexingPipeline = _native_module.IndexingPipeline
delete_paths = _native_module.delete_paths
PipelineReport = _native_module.PipelineReport
ParseCallConfig = _native_module.ParseCallConfig
AnalyticsRecorder = _native_module.AnalyticsRecorder
IgnoreMatcher = _native_module.IgnoreMatcher
DatabaseLease = _native_module.DatabaseLease
InstallLease = _native_module.InstallLease
acquire_database_lease = _native_module.acquire_database_lease
acquire_install_lease = _native_module.acquire_install_lease
DatabaseBusyError = _native_module.DatabaseBusyError
DatabaseInterruptedError = _native_module.DatabaseInterruptedError
DatabaseLayoutError = _native_module.DatabaseLayoutError
DatabaseFilesystemError = _native_module.DatabaseFilesystemError
PipelineCancellationToken = _native_module.PipelineCancellationToken
PipelineCancelledError = _native_module.PipelineCancelledError
RustRealtimeConsumer = _native_module.RustRealtimeConsumer
DEFAULT_MAX_FILES = getattr(_native_module, "DEFAULT_MAX_FILES", 100)
DEFAULT_MAX_WAIT_SECONDS = getattr(_native_module, "DEFAULT_MAX_WAIT_SECONDS", 3.0)
