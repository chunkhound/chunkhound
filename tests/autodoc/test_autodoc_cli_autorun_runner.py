from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from chunkhound.api.cli.commands import autodoc_autorun as autorun


@pytest.mark.asyncio
async def test_autorun_code_mapper_for_autodoc_returns_plan_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: dict[str, object] = {}

    monkeypatch.setattr(
        autorun,
        "confirm_autorun_and_validate_prereqs",
        lambda **_kwargs: None,
    )

    options = autorun.AutoMapOptions(
        map_out_dir=(tmp_path / "maps").resolve(),
        comprehensiveness="high",
        audience="technical",
        map_context=tmp_path / "ctx.md",
    )
    resolved: dict[str, object] = {}

    def fake_resolve(*, args, output_dir, target_dir):  # type: ignore[no-untyped-def]
        resolved["target_dir"] = target_dir
        return options

    monkeypatch.setattr(autorun, "resolve_auto_map_options", fake_resolve)

    async def fake_run(**kwargs):  # type: ignore[no-untyped-def]
        called.update(kwargs)
        return autorun.AutoMapPlan(
            map_out_dir=options.map_out_dir,
            map_scope=tmp_path,
            comprehensiveness=options.comprehensiveness,
            audience=options.audience,
        )

    monkeypatch.setattr(autorun, "run_code_mapper_for_autodoc", fake_run)

    formatter = SimpleNamespace(info=lambda _m: None)
    args = SimpleNamespace(verbose=True, config=None)

    out_dir = await autorun.autorun_code_mapper_for_autodoc(
        args=args,
        config=SimpleNamespace(target_dir=tmp_path),  # type: ignore[arg-type]
        formatter=formatter,  # type: ignore[arg-type]
        output_dir=tmp_path / "site",
        question="Proceed?",
        decline_error="nope",
        decline_exit_code=2,
    )

    assert out_dir == options.map_out_dir
    assert called["map_out_dir"] == options.map_out_dir
    # The map is scoped to the configured workspace, never the shell CWD.
    assert resolved["target_dir"] == tmp_path
    assert called["map_context"] == options.map_context
    assert called["comprehensiveness"] == options.comprehensiveness
    assert called["audience"] == options.audience

