"""``gitignore_backend`` name -> matcher-mode mapping.

After the Phase 6 cutover every backend name is served by the native
``IgnoreMatcher``; the name selects its *mode* (python-mode vs libgit2-mode
rules). ``rust`` / ``rust-libgit2`` are the migration's pre-cutover names for
those same two modes, and they must keep selecting the mode they always did:
the setting reaches users through the config file, the
``CHUNKHOUND_INDEXING__GITIGNORE_BACKEND`` env var and published (untagged)
alphas, so a ``rust-libgit2`` value silently served python-mode rules would drop
``core.excludesFile`` and ``.git/info/exclude`` with no diagnostic.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from loguru import logger

from chunkhound.utils.ignore_engine import (
    NATIVE_BACKEND_MODES,
    build_repo_aware_ignore_engine,
    native_backend_mode,
)


@pytest.mark.parametrize(
    ("backend", "mode"),
    [
        ("python", "python"),
        ("libgit2", "libgit2"),
        ("rust", "python"),
        ("rust-libgit2", "libgit2"),
    ],
)
def test_backend_names_map_to_their_mode(backend: str, mode: str) -> None:
    assert native_backend_mode(backend) == mode
    assert NATIVE_BACKEND_MODES[backend] == mode


def test_unknown_backend_warns_and_serves_python_mode() -> None:
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        mode = native_backend_mode("rust-libgit3")
    finally:
        logger.remove(sink_id)

    assert mode == "python", "an unknown name must not change which rules are served"
    assert any("rust-libgit3" in message for message in messages), (
        f"an unknown gitignore_backend must be reported, not swallowed; got {messages}"
    )


@pytest.mark.parametrize(
    ("backend", "reads_info_exclude"),
    [
        ("python", False),
        ("libgit2", True),
        ("rust", False),
        ("rust-libgit2", True),
    ],
)
def test_legacy_backend_names_keep_their_rule_set(
    tmp_path: Path, backend: str, reads_info_exclude: bool
) -> None:
    """Behaviour, not just the mapping: ``.git/info/exclude`` is libgit2-mode only."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    info_exclude = repo / ".git" / "info" / "exclude"
    info_exclude.parent.mkdir(parents=True, exist_ok=True)
    info_exclude.write_text("secret.py\n", encoding="utf-8")
    (repo / "secret.py").write_text("x = 1\n", encoding="utf-8")

    engine = build_repo_aware_ignore_engine(repo, ["gitignore"], backend=backend)

    ignored = engine.matches(repo / "secret.py", is_dir=False) is not None
    assert ignored is reads_info_exclude, (
        f"gitignore_backend={backend!r} must select the "
        f"{'libgit2' if reads_info_exclude else 'python'}-mode rule set"
    )
