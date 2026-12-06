"""Contract tests for the configuration docs generator.

These protect what a user of the docs sees: every documented option appears,
private plumbing never does, a new undocumented option fails the build instead of
disappearing silently, and machine-dependent defaults are shown as fixed text.
"""

import importlib.util
import pathlib
import re
import sys

import pytest
from pydantic import ValidationError

from chunkhound.core.config.indexing_config import IndexingConfig
from chunkhound.core.config.llm_config import REMOVED_PROVIDERS, LLMConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "generate_config_docs", ROOT / "scripts" / "generate_config_docs.py"
)
assert _spec and _spec.loader
gen = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gen
_spec.loader.exec_module(gen)

TEMPLATE = (
    ROOT / "site" / "src" / "content-src" / "configuration.template.md"
).read_text(encoding="utf-8")


def _rendered_option_names(table: str) -> set[str]:
    return set(re.findall(r"^\| `([a-z_]+)` \|", table, flags=re.MULTILINE))


def test_every_described_setting_appears_in_its_table() -> None:
    """A user who reads the docs can find every setting the code exposes with a
    description. Dropping one silently would make the docs lie by omission."""
    section = gen.SECTIONS["indexing"]
    table = gen._render_table(section)
    names = _rendered_option_names(table)

    described = {n for n, f in section.model.model_fields.items() if f.description}
    assert described <= names


def test_private_plumbing_is_never_documented() -> None:
    """Internal bookkeeping fields must not leak into user-facing docs."""
    table = gen._render_table(gen.SECTIONS["indexing"])
    assert "exclude_sentinel" not in table
    assert "exclude_user_supplied" not in table


def test_undocumented_setting_fails_the_build() -> None:
    """A new config field with no description must fail the build, so it cannot
    go undocumented without anyone noticing."""
    section = gen.Section("indexing", IndexingConfig)
    original = IndexingConfig.model_fields["batch_size"].description
    try:
        IndexingConfig.model_fields["batch_size"].description = None
        with pytest.raises(SystemExit, match="batch_size has no description"):
            gen._render_table(section)
    finally:
        IndexingConfig.model_fields["batch_size"].description = original


def test_machine_dependent_defaults_are_pinned() -> None:
    """Defaults that depend on the build machine must show fixed text, not
    whatever the generating machine happens to compute."""
    table = gen._render_table(gen.SECTIONS["indexing"])
    assert "*platform-dependent*" in table
    assert "*built-in list*" in table


def test_template_and_generator_agree_on_slots() -> None:
    """Every placeholder in the template has a section, and every section has a
    placeholder. A mismatch would ship a page with missing or raw tables."""
    used = set(gen.SLOT.findall(TEMPLATE))
    assert used == set(gen.SECTIONS)


def test_rendered_page_has_no_leftover_placeholders() -> None:
    """The output must be a finished page: no raw slot text reaches readers."""
    page = gen.render_page(TEMPLATE)
    assert "{{CONFIG_TABLE:" not in page


def test_advertised_llm_providers_are_not_removed_providers() -> None:
    """The LLM table must not advertise a provider that config rejects as removed
    (e.g. ollama), for any field that takes a provider."""
    table = gen._render_table(gen.SECTIONS["llm"])
    for field in (
        "provider",
        "utility_provider",
        "synthesis_provider",
        "map_hyde_provider",
        "autodoc_cleanup_provider",
    ):
        row = re.search(rf"^\| `{field}` \| (.*)$", table, flags=re.MULTILINE)
        assert row, field
        advertised = re.findall(r'`"([a-z0-9\-]+)"`', row.group(1))
        assert advertised, field
        assert not set(advertised) & set(REMOVED_PROVIDERS), field
        # Removed providers are rejected by the same validator the docs now mirror.
        with pytest.raises(ValidationError, match="has been removed"):
            LLMConfig(**{field: "ollama"})


def test_azure_api_version_docs_name_the_preview_suffix_form() -> None:
    """Runtime accepts YYYY-MM-DD and YYYY-MM-DD-<suffix> (e.g. -preview). The
    generated table must name both, or users are told a valid value is invalid."""
    table = gen._render_table(gen.SECTIONS["embedding"])
    row = re.search(r"^\| `api_version` \|.*$", table, flags=re.MULTILINE)
    assert row, "api_version row missing"
    assert "YYYY-MM-DD-<suffix>" in row.group(0)
    # And the runtime still accepts the suffix form the docs promise.
    from chunkhound.core.config.embedding_config import EmbeddingConfig

    EmbeddingConfig(
        provider="openai",
        api_version="2024-02-01-preview",
        base_url="https://x.openai.azure.com",
    )
