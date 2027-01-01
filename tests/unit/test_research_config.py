"""Unit tests for research configuration parsing."""

import pytest

from chunkhound.core.config.research_config import ResearchConfig
from chunkhound.services.research.shared.models import FACT_EXTRACTION_TOKENS


def test_extraction_token_budget_matches_service_default() -> None:
    assert ResearchConfig().extraction_max_completion_tokens == FACT_EXTRACTION_TOKENS


def test_load_from_env_parses_extraction_token_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CHUNKHOUND_RESEARCH_EXTRACTION_MAX_COMPLETION_TOKENS",
        "12345",
    )

    config = ResearchConfig.load_from_env()

    assert config["extraction_max_completion_tokens"] == 12345


def test_extraction_token_budget_is_positive() -> None:
    with pytest.raises(ValueError):
        ResearchConfig(extraction_max_completion_tokens=0)


def test_load_from_env_parses_depth_exploration_token_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CHUNKHOUND_RESEARCH_DEPTH_EXPLORATION_MAX_COMPLETION_TOKENS",
        "12345",
    )

    config = ResearchConfig.load_from_env()

    assert config["depth_exploration_max_completion_tokens"] == 12345


def test_depth_exploration_token_budget_is_positive() -> None:
    with pytest.raises(ValueError):
        ResearchConfig(depth_exploration_max_completion_tokens=0)
