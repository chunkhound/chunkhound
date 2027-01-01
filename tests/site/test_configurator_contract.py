from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from chunkhound.api.cli.utils.config_factory import create_validated_config
from chunkhound.core.config.config import Config
from tests.site.tsx_runner import run_tsx_json


def _selection_defaults() -> dict:
    """Return the configurator's default route ids (agent/retrieval/research)."""
    script = """
import {
  DEFAULT_AGENT,
  DEFAULT_RESEARCH,
  DEFAULT_RETRIEVAL,
} from './site/src/components/configurator/index.ts';

console.log(JSON.stringify({
  defaultAgent: DEFAULT_AGENT,
  defaultRetrieval: DEFAULT_RETRIEVAL,
  defaultResearch: DEFAULT_RESEARCH,
}));
"""
    return run_tsx_json(script)


def _build_chunkhound_config(
    embedding_id: str, llm_id: str, reranker: dict | None = None
) -> dict:
    script = f"""
import {{
  buildChunkhoundConfig,
  embeddingProviders,
  llmProviders,
}} from './site/src/components/configurator/index.ts';

const embedding = embeddingProviders.find(
  (provider) => provider.id === '{embedding_id}'
);
const llm = llmProviders.find(
  (provider) => provider.id === '{llm_id}'
);
if (!embedding || !llm) {{
  throw new Error('missing provider');
}}

console.log(JSON.stringify(buildChunkhoundConfig(
  embedding,
  llm,
  {json.dumps(reranker)},
)));
"""
    return run_tsx_json(script)


def test_reranker_override_is_trimmed_and_round_trips(
    tmp_path, clean_environment
) -> None:
    blank = _build_chunkhound_config("ollama-embed", "ollama-llm", {"url": " "})
    override = "https://reranker.example.com/rerank"
    config = _build_chunkhound_config(
        "ollama-embed", "ollama-llm", {"url": override, "format": "tei"}
    )

    assert "rerank_url" not in blank["embedding"]
    assert config["embedding"]["rerank_url"] == override
    assert config["embedding"]["rerank_format"] == "tei"
    assert Config(target_dir=tmp_path, **config).embedding.rerank_url == override


@pytest.mark.parametrize(
    ("reranker", "expected"),
    [
        (
            {"url": "https://tei.example.com/rerank", "format": "tei"},
            {"rerank_url": "https://tei.example.com/rerank", "rerank_format": "tei"},
        ),
        (
            {
                "url": "https://cohere.example.com/rerank",
                "format": "cohere",
                "model": "rerank-v3.5",
            },
            {
                "rerank_url": "https://cohere.example.com/rerank",
                "rerank_format": "cohere",
                "rerank_model": "rerank-v3.5",
            },
        ),
    ],
)
def test_openai_external_reranker_config_round_trips(
    tmp_path, clean_environment, reranker: dict, expected: dict
) -> None:
    config = _build_chunkhound_config("openai-embed", "ollama-llm", reranker)

    assert {key: config["embedding"][key] for key in expected} == expected
    assert Config(target_dir=tmp_path, **config).embedding is not None


def test_tei_reranker_without_url_round_trips(tmp_path, clean_environment) -> None:
    """TEI derives /rerank from a preset's base_url, so a URL-less TEI override
    must still emit rerank_format and let the backend derive rerank_url."""
    config = _build_chunkhound_config("ollama-embed", "ollama-llm", {"format": "tei"})

    assert config["embedding"]["rerank_format"] == "tei"
    assert "rerank_url" not in config["embedding"]
    assert "rerank_model" not in config["embedding"]

    validated = Config(target_dir=tmp_path, **config)
    # Backend auto-derives the rerank endpoint from base_url for TEI.
    assert validated.embedding.rerank_url == "/rerank"
    assert validated.embedding.rerank_format == "tei"


def test_url_less_tei_without_preset_base_url_is_rejected_by_backend(
    tmp_path, clean_environment
) -> None:
    """The configurator now refuses a URL-less TEI reranker when the preset has
    no base_url (openai-embed). Prove the UI and backend agree: the override the
    UI blocks is exactly the one the backend validator rejects."""
    config = _build_chunkhound_config("openai-embed", "ollama-llm", {"format": "tei"})

    assert config["embedding"]["rerank_format"] == "tei"
    assert "rerank_url" not in config["embedding"]
    assert "base_url" not in config["embedding"]
    with pytest.raises(
        ValidationError, match="requires base_url or explicit rerank_url"
    ):
        Config(target_dir=tmp_path, **config)


@pytest.mark.parametrize(
    "url",
    ["HTTPS://tei.example.com/rerank", "http:/tei.example.com/rerank"],
)
def test_backend_tolerates_unused_rerank_url(tmp_path, clean_environment, url) -> None:
    """An unused endpoint does not block embedding-only configurations."""
    config = _build_chunkhound_config("ollama-embed", "ollama-llm", {"url": url})

    Config(target_dir=tmp_path, **config)


def _rerank_url_ui_verdicts(rows: list[tuple[str, str]]) -> list[dict]:
    """Run the site's rerankUrlValidationError for (url, preset) rows.

    The preset's own base_url decides ``hasBaseUrl``, so the UI sees the same
    input the emitted backend config would carry."""
    script = f"""
import {{
  buildChunkhoundConfig,
  embeddingProviders,
  llmProviders,
}} from './site/src/components/configurator/index.ts';
import {{
  rerankUrlValidationError,
}} from './site/src/components/configurator/rerank-validate.ts';

const llm = llmProviders.find((provider) => provider.id === 'ollama-llm');
const rows = {json.dumps(rows)};
console.log(JSON.stringify(rows.map(([url, preset]) => {{
  const embedding = embeddingProviders.find((provider) => provider.id === preset);
  if (!embedding || !llm) throw new Error('missing provider');
  const {{ base_url: baseUrl }} = buildChunkhoundConfig(embedding, llm).embedding;
  const hasBaseUrl = typeof baseUrl === 'string';
  const error = rerankUrlValidationError(url, hasBaseUrl) ?? null;
  return {{ preset, url, hasBaseUrl, error }};
}})));
"""
    return run_tsx_json(script)


def _rerank_model_ui_verdicts(
    models: list[str], preset: str = "openai-embed"
) -> list[dict]:
    """Run the site validator and emitter for cohere model inputs."""
    script = f"""
import {{
  buildChunkhoundConfig,
  embeddingProviders,
  llmProviders,
}} from './site/src/components/configurator/index.ts';
import {{
  rerankerValidationError,
}} from './site/src/components/configurator/rerank-validate.ts';

const embedding = embeddingProviders.find((p) => p.id === {json.dumps(preset)});
const llm = llmProviders.find((provider) => provider.id === 'ollama-llm');
if (!embedding || !llm) throw new Error('missing provider');
const models = {json.dumps(models)};
const reranker = (model) => ({{
  url: 'https://reranker.example.com/rerank',
  format: 'cohere',
  model,
}});
console.log(JSON.stringify(models.map((model) => {{
  const error = rerankerValidationError(
    embedding,
    reranker(model).url,
    'cohere',
    model,
  );
  const embeddingConfig = buildChunkhoundConfig(
    embedding,
    llm,
    reranker(model),
  ).embedding;
  return {{
    model,
    error: error?.message ?? null,
    emitted: embeddingConfig.rerank_model ?? null,
  }};
}})));
"""
    return run_tsx_json(script)


def test_rerank_url_accept_reject_matrix(tmp_path, clean_environment) -> None:
    """Active reranking accepts valid scheme casing, not ambiguous URLs."""
    # (url, embedding preset, format, backend accepts, UI accepts)
    matrix = [
        ("https://tei.example.com/rerank", "ollama-embed", "tei", True, True),
        ("/rerank", "ollama-embed", "tei", True, True),
        ("HTTPS://tei.example.com/rerank", "ollama-embed", "tei", True, True),
        ("HTTPS://tei.example.com/rerank", "openai-embed", "tei", True, True),
        ("http:/tei.example.com/rerank", "ollama-embed", "tei", False, False),
        ("http:/tei.example.com/rerank", "openai-embed", "tei", False, False),
        ("//tei.example.com/rerank", "ollama-embed", "tei", False, False),
        ("http://", "ollama-embed", "tei", False, False),
        ("http:///p", "ollama-embed", "tei", False, False),
        # Backslashes make the effective host parser-dependent; the UI and the
        # backend must reject them together (rerank_url.normalize_rerank_url).
        (r"http://host\@evil/rerank", "ollama-embed", "tei", False, False),
        (r"http://example.com/a\b", "ollama-embed", "tei", False, False),
        (r"https://host\evil", "ollama-embed", "tei", False, False),
        # Brackets in userinfo: WHATWG accepts and percent-encodes them, so the
        # site could emit them; both layers reject them to keep the verdict
        # independent of the backend's CPython patch level.
        ("https://user:pass[@host/rerank", "ollama-embed", "tei", False, False),
        ("https://user[foo]@host/rerank", "ollama-embed", "tei", False, False),
        ("https://user[foo]:secret@[::1]/rerank", "ollama-embed", "tei", False, False),
        # Host brackets (IPv6) remain valid in both.
        ("https://[::1]:8080/rerank", "ollama-embed", "tei", True, True),
        # Percent-encoded userinfo brackets are WHATWG's output form: accept.
        ("https://user%5Bfoo%5D@host/rerank", "ollama-embed", "tei", True, True),
        # Whitespace classes must agree with Python str.isspace(): JS \s omits
        # NEL/C0 and includes U+FEFF, so pin the shared class explicitly.
        ("http://tei.example.com/rer\u0085ank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u001cank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u001dank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u001fank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u00a0ank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u1680ank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u2000ank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u200aank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u2028ank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u202fank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u205fank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\u3000ank", "ollama-embed", "tei", False, False),
        ("http://tei.example.com/rer\ufeffank", "ollama-embed", "tei", True, True),
    ]
    ui_verdicts = {
        (verdict["url"], verdict["preset"]): verdict["error"] is None
        for verdict in _rerank_url_ui_verdicts(
            [(url, preset) for url, preset, _, _, _ in matrix]
        )
    }

    for url, preset, fmt, backend_ok, ui_ok in matrix:
        label = f"{url!r} on {preset}"
        config = _build_chunkhound_config(
            preset, "ollama-llm", {"url": url, "format": fmt}
        )
        if backend_ok:
            validated = Config(target_dir=tmp_path, **config)
            assert validated.embedding.rerank_url == re.sub(
                r"^HTTPS:", "https:", url
            ), label
        else:
            with pytest.raises(ValidationError):
                Config(target_dir=tmp_path, **config)
        assert ui_verdicts[(url, preset)] is ui_ok, label


def test_percent_encoded_userinfo_brackets_round_trip(
    tmp_path, clean_environment
) -> None:
    """Site emit and backend load must keep %5B/%5D userinfo unchanged."""
    url = "https://user%5Bfoo%5D@host/rerank"
    config = _build_chunkhound_config(
        "ollama-embed", "ollama-llm", {"url": url, "format": "tei"}
    )

    assert config["embedding"]["rerank_url"] == url
    validated = Config(target_dir=tmp_path, **config)
    assert validated.embedding.rerank_url == url


def test_ui_rejects_every_python_whitespace_codepoint() -> None:
    """The site classifier must agree with Python str.isspace() for every
    codepoint, not only the readable sample in the acceptance matrix."""
    whitespace = [c for c in map(chr, range(0x3100)) if c.isspace()]
    verdicts = _rerank_url_ui_verdicts(
        [(f"http://host/rer{c}ank", "ollama-embed") for c in whitespace]
    )

    assert len(verdicts) == len(whitespace)
    for verdict in verdicts:
        assert verdict["error"] is not None, verdict


def test_rerank_model_whitespace_parity(tmp_path, clean_environment) -> None:
    """A Python-whitespace-only model is unset in the site, as it is in the backend.

    The backend uses str.strip(), which removes NEL (U+0085) and C0 separators
    that JS trim() keeps. Such a model must fail in the UI exactly as it fails at
    config load, not be emitted as a valid configuration.
    """
    whitespace = [c for c in map(chr, range(0x3100)) if c.isspace()]
    verdicts = _rerank_model_ui_verdicts(whitespace)

    assert len(verdicts) == len(whitespace)
    for verdict in verdicts:
        assert verdict["error"] == "A Cohere or Voyage reranker requires a model.", (
            verdict
        )
        assert verdict["emitted"] is None, verdict
        config = _build_chunkhound_config(
            "openai-embed",
            "ollama-llm",
            {
                "url": "https://reranker.example.com/rerank",
                "format": "cohere",
                "model": verdict["model"],
            },
        )
        with pytest.raises(ValidationError):
            Config(target_dir=tmp_path, **config)


@pytest.mark.parametrize(
    ("preset", "default_model"),
    [("voyageai", "rerank-3-lite"), ("vllm-embed", "Qwen/Qwen3-Reranker-0.6B")],
)
def test_preset_rerank_model_fills_whitespace_only_override(
    tmp_path, clean_environment, preset, default_model
) -> None:
    """A whitespace-only override is unset before the preset fallback.

    The emitted config already carries the preset model the backend accepts.
    """
    verdicts = _rerank_model_ui_verdicts(["", "\u0085", "\t"], preset)
    assert len(verdicts) == 3
    for verdict in verdicts:
        assert verdict["error"] is None, verdict
        assert verdict["emitted"] == default_model, verdict
        config = _build_chunkhound_config(
            preset, "ollama-llm", {"model": verdict["model"]}
        )
        validated = Config(target_dir=tmp_path, **config)
        assert validated.embedding.rerank_model == default_model


def test_internal_python_whitespace_in_model_is_preserved(
    tmp_path, clean_environment
) -> None:
    """Only edges are stripped: Python str.strip() keeps internal whitespace."""
    model = "\u0085re\u0085rank\u001c"
    verdicts = _rerank_model_ui_verdicts([model])

    assert verdicts[0]["error"] is None, verdicts[0]
    assert verdicts[0]["emitted"] == "re\u0085rank"
    config = _build_chunkhound_config(
        "openai-embed",
        "ollama-llm",
        {
            "url": "https://reranker.example.com/rerank",
            "format": "cohere",
            "model": model,
        },
    )
    validated = Config(target_dir=tmp_path, **config)
    assert validated.embedding.rerank_model == "re\u0085rank"


def test_rerank_url_validator_accepts_padded_canonical_urls() -> None:
    """The configurator trims the field before validating and emitting
    (configurator.ts and builders.ts configWithReranker), so the validator must
    trim too: a whitespace-padded canonical URL is accepted, not misread as a
    scheme fault."""
    verdicts = _rerank_url_ui_verdicts(
        [("  https://tei.example.com/rerank  ", "ollama-embed")]
    )

    assert verdicts[0]["error"] is None, verdicts[0]


def test_relative_rerank_url_with_base_url_round_trips(
    tmp_path, clean_environment
) -> None:
    """Relative rerank paths stay valid next to a base_url — the scheme
    rejection must not tighten them away."""
    config = _build_chunkhound_config(
        "ollama-embed", "ollama-llm", {"url": "/rerank", "format": "tei"}
    )

    validated = Config(target_dir=tmp_path, **config)
    assert validated.embedding.rerank_url == "/rerank"


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("model", "voyage-rerank-2.0", "voyage-rerank-2.0"),
        # The preset ships an explicit model, so a format-only override keeps
        # it (cohere needs a model anyway).
        ("format", "cohere", "rerank-3-lite"),
    ],
)
def test_voyageai_url_less_reranker_overrides_round_trip(
    tmp_path, clean_environment, field, value, expected
) -> None:
    """SDK-based reranking accepts model-only and format-only overrides
    without an external endpoint or its model requirement."""
    config = _build_chunkhound_config("voyageai", "openrouter", {field: value})
    config_field = f"rerank_{field}"

    assert config["embedding"][config_field] == value
    assert config["embedding"]["rerank_model"] == expected
    assert "rerank_url" not in config["embedding"]

    validated = Config(target_dir=tmp_path, **config)
    assert getattr(validated.embedding, config_field) == value
    assert validated.embedding.rerank_model == expected
    assert validated.embedding.rerank_url is None


def test_local_openai_compatible_presets_round_trip_through_backend_config(
    tmp_path, clean_environment
) -> None:
    ollama_config = Config(
        target_dir=tmp_path,
        **_build_chunkhound_config("ollama-embed", "ollama-llm"),
    )
    vllm_config = Config(
        target_dir=tmp_path,
        **_build_chunkhound_config("vllm-embed", "vllm-llm"),
    )

    assert ollama_config.embedding is not None
    assert ollama_config.embedding.base_url == "http://localhost:11434/v1"
    assert ollama_config.embedding.rerank_url is None
    assert ollama_config.embedding.rerank_model is None
    assert ollama_config.llm is not None
    assert ollama_config.llm.base_url == "http://localhost:11434/v1"
    assert ollama_config.llm.model == "qwen3-coder:30b"

    assert vllm_config.embedding is not None
    assert vllm_config.embedding.base_url == "http://localhost:8000/v1"
    assert vllm_config.embedding.rerank_url == "http://localhost:8001/v1/rerank"
    assert vllm_config.embedding.rerank_model == "Qwen/Qwen3-Reranker-0.6B"
    assert vllm_config.llm is not None
    assert vllm_config.llm.base_url == "http://localhost:8002/v1"
    assert vllm_config.llm.model == "Qwen/Qwen3-Coder-30B-A3B-Instruct"


def _write_config(tmp_path, embedding_id: str, llm_id: str) -> str:
    config_path = tmp_path / ".chunkhound.json"
    config_path.write_text(
        json.dumps(_build_chunkhound_config(embedding_id, llm_id)),
        encoding="utf-8",
    )
    return str(config_path)


def _validated_config_errors(
    tmp_path, command: str, embedding_id: str, llm_id: str
) -> list[str]:
    args = SimpleNamespace(
        command=command,
        config=_write_config(tmp_path, embedding_id, llm_id),
        path=str(tmp_path),
        no_embeddings=False,
        overview_only=False,
        assets_only=False,
    )
    _config, errors = asyncio.run(create_validated_config(args, command))
    return errors


def test_ollama_generated_config_passes_index_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "index", "ollama-embed", "ollama-llm")

    assert errors == []


def test_ollama_generated_config_passes_research_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(
        tmp_path, "research", "ollama-embed", "ollama-llm"
    )

    assert errors == []


def test_vllm_generated_config_passes_index_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "index", "vllm-embed", "vllm-llm")

    assert errors == []


def test_vllm_generated_config_passes_research_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "research", "vllm-embed", "vllm-llm")

    assert errors == []


@pytest.mark.parametrize(
    ("llm_id", "provider", "model"),
    [
        ("anthropic", "anthropic", None),
        ("openai-llm", "openai", None),
        ("codex-cli", "codex-cli", None),
        ("claude-code-cli", "claude-code-cli", None),
        # opencode-cli's backend validation requires a provider/model-formatted
        # model, so the preset must carry one (main's catalog omits it).
        ("opencode-cli", "opencode-cli", "opencode/deepseek-v4.1-flash"),
        # Cloud presets must emit the model their registry entry serves; the
        # backend does not validate model IDs, so a stale label stays silent.
        ("api-route", "api-route", "gemini-3.5-flash"),
        ("opper", "opper", "claude-sonnet-5"),
        ("obscurify-ai", "obscurify-ai", "deepseek/deepseek-v4-flash"),
        ("atlascloud", "atlascloud", "deepseek-ai/deepseek-v4-flash"),
        ("runcrate", "runcrate", "deepseek-ai/DeepSeek-V4.1-Flash"),
        ("cheapaimodel", "cheapaimodel", "deepseek-v4-1-flash"),
        ("uberllm", "uberllm", "deepseek/deepseek-v4.1-flash"),
        ("kunavo", "kunavo", "claude-haiku-4-5"),
        ("bf16", "bf16", "deepseek/deepseek-v4.1-flash-uncensored"),
        ("infer", "infer", "infer/gpt-6.2-sol:low-cost"),
        ("airub", "airub", "claude-sonnet-5-5"),
        ("worldrouter", "worldrouter", "claude-sonnet-4-6:value-lite"),
        ("atlara", "atlara", "DeepSeek-V4.1-Flash"),
        ("hopscotch", "hopscotch", "google-aistudio/gemini-4-neon"),
        ("sidehop", "sidehop", "glm-5.3"),
        ("flatkey", "flatkey", "deepseek-v4-1-flash-1214"),
        ("gmicloud", "gmicloud", "deepseek-ai/DeepSeek-V4.1-Flash"),
        ("xindu", "xindu", "deepseek-v3.2"),
        ("fluence", "fluence", "deepseek/deepseek-v4.1-flash"),
        ("haryai", "haryai", "deepseek-flash"),
        ("voight", "voight", "qwen/qwen3.8-27b"),
        ("nodecode", "nodecode", "nodecode-cyber-v1"),
        ("aiapi-network", "aiapi-network", "deepseek-v4.1-flash-1214"),
    ],
)
def test_every_supported_llm_preset_parses_through_backend_config(
    tmp_path, clean_environment, llm_id: str, provider: str, model: str | None
) -> None:
    """Every configurator LLM preset must survive Config() validation."""
    config = Config(
        target_dir=tmp_path,
        **_build_chunkhound_config("voyageai", llm_id),
    )

    assert config.llm is not None
    assert config.llm.provider == provider
    if model is not None:
        assert config.llm.model == model


def test_recommended_route_config_round_trips_through_backend_config(
    tmp_path, clean_environment
) -> None:
    defaults = _selection_defaults()
    config = Config(
        target_dir=tmp_path,
        **_build_chunkhound_config(
            defaults["defaultRetrieval"], defaults["defaultResearch"]
        ),
    )

    assert config.embedding is not None
    assert config.embedding.model == "voyage-4-lite"
    # Rerank side read from the site's single source so the preset and the
    # assertion cannot drift; the literal model pin above keeps the UX check.
    recommended_rerank = run_tsx_json(
        "import { RECOMMENDED_VOYAGE_RERANK_MODEL "
        "} from './site/src/components/configurator/index.ts';\n"
        "console.log(JSON.stringify(RECOMMENDED_VOYAGE_RERANK_MODEL));"
    )
    assert config.embedding.rerank_model == recommended_rerank
    assert config.llm is not None
    assert config.llm.model == "deepseek/deepseek-v4.1-flash"
    assert config.llm.provider == "vercel"


@pytest.mark.parametrize("command", ["index", "research"])
def test_recommended_route_config_passes_cli_validation(
    tmp_path, clean_environment, command: str
) -> None:
    defaults = _selection_defaults()

    errors = _validated_config_errors(
        tmp_path, command, defaults["defaultRetrieval"], defaults["defaultResearch"]
    )

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_openrouter_config_passes_research_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "openrouter")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_voyage_4_lite_config_passes_cli_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "index", "voyageai", "openrouter")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_api_route_config_passes_research_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "api-route")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_kunavo_llm_configurator_emits_model_and_key_placeholder() -> None:
    config = _build_chunkhound_config("voyageai", "kunavo")

    assert config["llm"] == {
        "provider": "kunavo",
        "model": "claude-haiku-4-5",
        "api_key": "<YOUR_KUNAVO_API_KEY>",
    }


def test_bf16_llm_configurator_emits_model_and_key_placeholder() -> None:
    config = _build_chunkhound_config("voyageai", "bf16")

    assert config["llm"] == {
        "provider": "bf16",
        "model": "deepseek/deepseek-v4.1-flash-uncensored",
        "api_key": "<YOUR_BF16_API_KEY>",
    }


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_bf16_config_passes_research_validation(tmp_path, clean_environment) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "bf16")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_deepseek_config_passes_research_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "deepseek")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_grok_config_passes_research_validation(tmp_path, clean_environment) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "grok")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_gemini_config_passes_research_validation(tmp_path, clean_environment) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "gemini")

    assert errors == []


@pytest.mark.filterwarnings("ignore::UserWarning:.*configurator.*")
def test_requesty_config_passes_research_validation(
    tmp_path, clean_environment
) -> None:
    errors = _validated_config_errors(tmp_path, "research", "voyageai", "requesty")

    assert errors == []
def test_llm_providers_recommend_their_default_model() -> None:
    """Every recommendation names a concrete fitted model, and the emitted
    config uses that model, so the default is never a guess."""
    script = """
import { llmProviders } from './site/src/components/configurator/index.ts';
console.log(JSON.stringify(llmProviders.map((provider) => ({
  id: provider.id,
  model: provider.config.model ?? null,
  recommendation: provider.recommendation ?? null,
}))));
"""
    rendered = run_tsx_json(script)
    by_id = {row["id"]: row for row in rendered}

    expected_models = {
        "vercel": "deepseek/deepseek-v4.1-flash",
        "openrouter": "deepseek/deepseek-v4.1-flash",
        "orcarouter": "qwen/qwen3.7-flash",
        "gemini": "gemini-3.5-flash",
        "grok": "grok-4.3",
        "deepseek": "deepseek-v4-flash",
        "requesty": "deepseek/deepseek-v4.1-flash",
        "api-route": "gemini-3.5-flash",
        "opper": "claude-sonnet-5",
        "obscurify-ai": "deepseek/deepseek-v4-flash",
        "atlascloud": "deepseek-ai/deepseek-v4-flash",
        "runcrate": "deepseek-ai/DeepSeek-V4.1-Flash",
        "cheapaimodel": "deepseek-v4-1-flash",
        "uberllm": "deepseek/deepseek-v4.1-flash",
        "aigrow": "claude-haiku-5.5",
        "teamorouter": "deepseek-v4-flash",
        "llmtr": "qwen/qwen3.8-flash",
        "morse": "deepseek/deepseek-v4.1-flash",
        "infer": "infer/gpt-6.2-sol:low-cost",
        "airub": "claude-sonnet-5-5",
        "kunavo": "claude-haiku-4-5",
        "bf16": "deepseek/deepseek-v4.1-flash-uncensored",
        "worldrouter": "claude-sonnet-4-6:value-lite",
        "atlara": "DeepSeek-V4.1-Flash",
        "hopscotch": "google-aistudio/gemini-4-neon",
        "sidehop": "glm-5.3",
        "flatkey": "deepseek-v4-1-flash-1214",
        "gmicloud": "deepseek-ai/DeepSeek-V4.1-Flash",
        "xindu": "deepseek-v3.2",
        "fluence": "deepseek/deepseek-v4.1-flash",
        "haryai": "deepseek-flash",
        "voight": "qwen/qwen3.8-27b",
        "nodecode": "nodecode-cyber-v1",
        "aiapi-network": "deepseek-v4.1-flash-1214",
        "ollama-llm": "qwen3-coder:30b",
        "vllm-llm": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "opencode-cli": "opencode/deepseek-v4.1-flash",
    }
    for provider_id, model in expected_models.items():
        assert by_id[provider_id]["model"] == model, provider_id
        assert by_id[provider_id]["recommendation"], provider_id

    # Drift guard: `expected_models` must cover exactly the catalog rows that
    # carry a fitted model (native/agent-backed providers omit `model` and
    # defer to the product default). Adding a preset without pinning its model
    # here would otherwise leave it unverified.
    native_or_modeless = {
        "anthropic",
        "openai-llm",
        "codex-cli",
        "claude-code-cli",
        "antigravity-cli",
    }
    catalog_ids = {row["id"] for row in rendered}
    assert set(expected_models) == catalog_ids - native_or_modeless, (
        "expected_models drifted from the catalog's modelled providers: "
        f"{sorted(set(expected_models) ^ (catalog_ids - native_or_modeless))}"
    )

    # Providers whose config omits `model` defer to the product default.
    for provider_id in ("anthropic", "openai-llm"):
        assert by_id[provider_id]["model"] is None

    # The default route's rationale must state the default is not a compromise.
    assert "not a compromise" in by_id["vercel"]["recommendation"]

    # The rationale must not claim unverified cost or latency wins: catalog
    # prices show cheaper text routes and no catalog publishes latency.
    banned = re.compile(r"\b(cheap|cost|fast|stronger|strongest|better|best)")
    for pid in ("vercel", "openrouter"):
        assert not banned.search(by_id[pid]["recommendation"].lower()), pid

    # Both gateway presets must name the model they pin, so a reader sees the
    # exact ID without opening the emitted config block.
    for provider_id in ("vercel", "openrouter"):
        assert by_id[provider_id]["model"] in by_id[provider_id]["recommendation"], (
            provider_id
        )
