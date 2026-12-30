"""Contract: the ``hub`` configuration section and its environment layer."""

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from chunkhound.core.config.config import Config
from chunkhound.core.config.hub_config import HubConfig

TOKEN_URL = "https://hub.example.com/manifest.json?token=secret-token"
ARCHIVE_LIMITS = [
    name for name in HubConfig.model_fields if name.startswith("archive_")
]


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("CHUNKHOUND_"):
            monkeypatch.delenv(key, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    path = tmp_path / "proj"
    path.mkdir()
    return path


def test_hub_url_is_not_shown_in_config_repr(proj: Path) -> None:
    config = Config(target_dir=proj, hub={"url": TOKEN_URL})

    assert config.hub.url == TOKEN_URL
    assert "secret-token" not in repr(config.hub)
    assert "secret-token" not in repr(config)


@pytest.mark.parametrize("name", ARCHIVE_LIMITS)
@pytest.mark.parametrize("value", [0, -1])
def test_archive_limits_reject_non_positive_values(name: str, value: int) -> None:
    with pytest.raises(ValidationError):
        HubConfig.model_validate({name: value})


def test_hub_env_is_read_from_chunkhound_hub_variables(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_HUB__URL", TOKEN_URL)
    monkeypatch.setenv("CHUNKHOUND_HUB__DOWNLOAD_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("CHUNKHOUND_HUB__ARCHIVE_MAX_MEMBERS", "12")

    hub = Config(target_dir=proj).hub

    assert hub.url == TOKEN_URL
    assert hub.download_timeout_seconds == 90
    assert hub.archive_limits.max_members == 12
    assert hub.archive_limits.max_path_depth == HubConfig().archive_max_path_depth


def test_hub_env_is_ignored_when_env_layer_is_skipped(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_HUB__URL", TOKEN_URL)
    monkeypatch.setenv("CHUNKHOUND_HUB__ARCHIVE_MAX_MEMBERS", "12")

    hub = Config(target_dir=proj, skip_layers={"env"}).hub

    assert hub == HubConfig()


def test_hub_url_in_a_config_file_overrides_the_env(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_HUB__URL", "https://env.example.com/manifest.json")
    (proj / ".chunkhound.json").write_text(
        json.dumps({"hub": {"url": "https://file.example.com/manifest.json"}}),
        encoding="utf-8",
    )

    assert Config(target_dir=proj).hub.url == "https://file.example.com/manifest.json"


@pytest.mark.parametrize("raw", ["1_000", "12.0", "-5", "", "١٢"])
def test_env_archive_limit_that_is_not_a_positive_integer_is_refused(
    proj: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("CHUNKHOUND_HUB__ARCHIVE_MAX_MEMBERS", raw)

    with pytest.raises(ValidationError):
        Config(target_dir=proj)


def test_blank_hub_url_means_no_hub(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_HUB__URL", "   ")

    assert Config(target_dir=proj).hub.url is None
