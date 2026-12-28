import pytest

from chunkhound.core.config.llm_config import LLMConfig


def test_autodoc_cleanup_config_fields_are_removed() -> None:
    assert not any(
        name.startswith("autodoc_cleanup") for name in LLMConfig.model_fields
    )


def test_autodoc_cleanup_roles_are_rejected() -> None:
    cfg = LLMConfig(provider="codex-cli")
    with pytest.raises(ValueError, match="Unknown"):
        cfg.get_provider_config_for_role("autodoc_cleanup")
