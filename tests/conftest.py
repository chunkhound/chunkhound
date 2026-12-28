import os
from collections.abc import Iterator

import pytest
from loguru import logger

from chunkhound.watchman_runtime.loader import is_packaged_watchman_runtime_available

logger.remove()

_WATCHMAN_RUNTIME_VALIDATION_ENV = "CHUNKHOUND_RUN_WATCHMAN_RUNTIME_VALIDATION"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "heavy: mark tests that generate large synthetic trees (skipped by default)",
    )
    config.addinivalue_line(
        "markers",
        "requires_native_watchman: mark tests that require either a packaged "
        "native Watchman runtime or the explicit runtime-validation opt-in",
    )


def pytest_collection_modifyitems(config, items):
    run_heavy = os.getenv("CHUNKHOUND_RUN_HEAVY_TESTS") == "1"
    native_watchman_ready = is_packaged_watchman_runtime_available() or (
        os.getenv(_WATCHMAN_RUNTIME_VALIDATION_ENV) == "1"
    )
    if run_heavy:
        skip_heavy = None
    else:
        skip_heavy = pytest.mark.skip(
            reason=(
                "heavy tests skipped by default "
                "(set CHUNKHOUND_RUN_HEAVY_TESTS=1 to run)"
            )
        )
    skip_native_watchman = pytest.mark.skip(
        reason=(
            "native Watchman runtime is unavailable for this source install "
            f"(set {_WATCHMAN_RUNTIME_VALIDATION_ENV}=1 in the dedicated "
            "validation lane to exercise hydration)"
        )
    )
    for item in items:
        if skip_heavy is not None and "heavy" in item.keywords:
            item.add_marker(skip_heavy)
        if not native_watchman_ready and "requires_native_watchman" in item.keywords:
            item.add_marker(skip_native_watchman)


@pytest.fixture(scope="session", autouse=True)
def _ignore_user_global_config(tmp_path_factory):
    """Keep the developer's user-wide config out of every test.

    ``Config()`` merges the first file it finds among
    ``Config.get_global_config_candidates()`` (``~/.config/chunkhound/...``),
    so a test that builds a Config without an ``embedding`` section inherits
    whatever provider the machine is configured with. On a machine whose
    global config selects ``voyageai`` with the key in the environment, every
    realtime test that calls ``create_services`` then fails in
    ``EmbeddingProviderFactory`` (or, with the key present, builds a real
    provider). Pinning ``CHUNKHOUND_GLOBAL_CONFIG_FILE`` to an existing empty
    file makes the global layer empty, as it is in CI. Tests that exercise
    global-config discovery set or delete the variable themselves.
    """
    empty = tmp_path_factory.mktemp("global-config") / "chunkhound.json"
    empty.write_text("{}", encoding="utf-8")
    previous = os.environ.get("CHUNKHOUND_GLOBAL_CONFIG_FILE")
    os.environ["CHUNKHOUND_GLOBAL_CONFIG_FILE"] = str(empty)
    yield empty
    if previous is None:
        os.environ.pop("CHUNKHOUND_GLOBAL_CONFIG_FILE", None)
    else:
        os.environ["CHUNKHOUND_GLOBAL_CONFIG_FILE"] = previous


@pytest.fixture
def released_install(monkeypatch, tmp_path_factory):
    """A released 4.0.0 install with an empty cache directory, which it returns.

    Without it, the new-version check is off in every test: a source checkout is
    an editable install.
    """
    from chunkhound.utils import update_check
    from tests.helpers.update_check import install

    cache_dir = tmp_path_factory.mktemp("update-check")
    for name in ("CI", "CHUNKHOUND_UPDATE_CHECK__ENABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(update_check, "platform_cache_root", lambda: cache_dir)
    monkeypatch.setattr(update_check, "_fetch_unrecorded_at", None)
    install(monkeypatch)
    yield cache_dir
    monkeypatch.undo()
    update_check.reset_install_cache()


@pytest.fixture
def fake_pypi(released_install, monkeypatch):
    """A local server in the place of pypi.org, publishing 4.1.0."""
    from tests.helpers.update_check import serve_pypi

    with serve_pypi(monkeypatch) as pypi:
        yield pypi


@pytest.fixture
def isolated_mcp_mode() -> Iterator[None]:
    """Restore CHUNKHOUND_MCP_MODE after tests that run an MCP entry point.

    mcp_command and async_main set it for the process lifetime. Restore it by
    hand: monkeypatch.delenv records no undo when the variable is unset, so it
    would let those writes leak into later tests.
    """
    saved = os.environ.get("CHUNKHOUND_MCP_MODE")
    yield
    if saved is None:
        os.environ.pop("CHUNKHOUND_MCP_MODE", None)
    else:
        os.environ["CHUNKHOUND_MCP_MODE"] = saved


@pytest.fixture
def clean_environment(monkeypatch):
    """Ensure tests run with a clean environment.

    - Unset CHUNKHOUND_* variables that can alter discovery/backends.
    - Unset common embedding API keys to avoid accidental network init.
    """
    to_clear = [k for k in os.environ.keys() if k.startswith("CHUNKHOUND_")]
    to_clear += [
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "VOYAGE_API_KEY",
        "ANTHROPIC_API_KEY",
    ]
    for k in to_clear:
        monkeypatch.delenv(k, raising=False)
    yield
