import type {
  ConfiguratorEditor,
  ConfiguratorEmbeddingProviderOption,
  ConfiguratorProviderGroup,
  ConfiguratorProviderOption,
} from "./types.ts";
import {
  ANTHROPIC_SVG,
  API_ROUTE_SVG,
  ATLASCLOUD_SVG,
  CHEAPAIMODEL_SVG,
  DEEPSEEK_SVG,
  GEMINI_SVG,
  GROK_SVG,
  OBSCURIFY_SVG,
  OLLAMA_SVG,
  OPENAI_SVG,
  OPENCODE_SVG,
  OPENROUTER_SVG,
  OPPER_SVG,
  ORCAROUTER_SVG,
  REQUESTY_SVG,
  RUNCRATE_SVG,
  UBERLLM_SVG,
  AIGROW_SVG,
  TEAMOROUTER_SVG,
  LLMTR_SVG,
  MORSE_SVG,
  INFER_SVG,
  AIRUB_SVG,
  KUNAVO_SVG,
  BF16_SVG,
  WORLDROUTER_SVG,
  ATLARA_SVG,
  HOPSCOTCH_SVG,
  FLUENCE_SVG,
  SIDEHOP_SVG,
  FLATKEY_SVG,
  XINDU_SVG,
  HARYAI_SVG,
  VOIGHT_SVG,
  NODECODE_SVG,
  AIAPI_NETWORK_SVG,
  VERCEL_SVG,
  VLLM_SVG,
  VOYAGEAI_SVG,
} from "./icons.ts";
import {
  PROVIDER_GROUP_ORDER,
  RECOMMENDED_VOYAGE_EMBEDDING_MODEL,
  RECOMMENDED_VOYAGE_RERANK_MODEL,
  RESEARCH_MODEL,
} from "./constants.ts";
import { requirements } from "./requirements.ts";

export const editors: ConfiguratorEditor[] = [
  {
    id: "pi",
    name: "Pi",
    svg: requirements.pi.svg,
    requirements: [requirements.pi],
    mcpFile: ".pi/mcp.json",
    mcp: {
      mcpServers: {
        // Pi 1.0 ships built-in MCP: `timeout` is seconds (20 min covers long
        // research calls; the default is 60), and `direct` declares the tools
        // to the model without codemode indirection.
        ChunkHound: {
          command: "chunkhound",
          args: ["mcp"],
          timeout: 1200,
          exposure: "direct",
        },
      },
    },
    gitignoreEntries: [".pi/mcp.json"],
    setupNote: "Restart Pi from your project root and grant project trust so it can read .pi/mcp.json.",
  },
  {
    id: "cursor",
    name: "Cursor",
    svg: requirements.cursor.svg,
    requirements: [requirements.cursor],
    mcpFile: ".cursor/mcp.json",
    mcp: {
      mcpServers: {
        ChunkHound: {
          command: "chunkhound",
          args: ["mcp"],
        },
      },
    },
  },
  {
    id: "claude-code",
    name: "Claude Code",
    svg: requirements.claudeCode.svg,
    requirements: [requirements.claudeCode],
    rawCmd: "claude mcp add ChunkHound -- chunkhound mcp",
  },
  {
    id: "vscode",
    name: "VS Code",
    svg: requirements.vscode.svg,
    requirements: [requirements.vscode],
    mcpFile: ".vscode/mcp.json",
    mcp: {
      servers: {
        ChunkHound: {
          type: "stdio",
          command: "chunkhound",
          args: ["mcp"],
        },
      },
    },
  },
  {
    id: "opencode",
    name: "OpenCode",
    svg: requirements.opencode.svg,
    requirements: [requirements.opencode],
    mcpFile: "opencode.json",
    mcp: {
      mcp: {
        ChunkHound: {
          type: "local",
          command: ["chunkhound", "mcp"],
        },
      },
    },
  },
  {
    id: "codex",
    name: "Codex",
    svg: requirements.codex.svg,
    requirements: [requirements.codex],
    rawCmd: "codex mcp add ChunkHound -- chunkhound mcp",
  },
  {
    id: "windsurf",
    name: "Windsurf",
    svg: requirements.windsurf.svg,
    requirements: [requirements.windsurf],
    mcpFile: "~/.codeium/windsurf/mcp_config.json",
    mcpFilePowerShell: "$HOME/.codeium/windsurf/mcp_config.json",
    mcp: {
      mcpServers: {
        ChunkHound: {
          command: "chunkhound",
          args: ["mcp"],
        },
      },
    },
  },
  {
    id: "roo-code",
    name: "Roo Code",
    svg: requirements.rooCode.svg,
    requirements: [requirements.rooCode],
    mcpFile: ".roo/mcp.json",
    mcp: {
      mcpServers: {
        ChunkHound: {
          command: "chunkhound",
          args: ["mcp"],
        },
      },
    },
  },
  {
    id: "zed",
    name: "Zed",
    svg: requirements.zed.svg,
    requirements: [requirements.zed],
    mcpFile: ".zed/settings.json",
    mcp: {
      context_servers: {
        chunkhound: {
          command: "chunkhound",
          args: ["mcp"],
        },
      },
    },
  },
];

export const embeddingProviders: ConfiguratorEmbeddingProviderOption[] = [
  {
    id: "voyageai",
    name: "VoyageAI",
    svg: VOYAGEAI_SVG,
    description: "VoyageAI neural embeddings with built-in reranking",
    config: {
      provider: "voyageai",
      model: RECOMMENDED_VOYAGE_EMBEDDING_MODEL,
      rerank_model: RECOMMENDED_VOYAGE_RERANK_MODEL,
    },
    apiKeyPlaceholder: "<YOUR_VOYAGE_API_KEY>",
    group: "cloud",
    requirements: [requirements.voyageApiKey, requirements.voyageTrainingOptOut],
    reranker: {
      included: true,
      status: "Included by VoyageAI.",
      // The VoyageAI provider implements TEI, Cohere, and native Voyage
      // (`top_k`/`data`) rerank shapes (voyageai_provider.py _RERANK_LIMIT_PARAM).
      formats: ["tei", "cohere", "voyage"],
    },
    // VoyageAI is recommended for the best out-of-box results, ROI, and setup
    // ease. Local providers remain an explicit choice when their data boundary
    // matters more; embeddings only set recall and its bundled reranker drives relevance.
    recommended: true,
    recommendation:
      "<strong>Voyage-4-Lite</strong> — a fast, low-cost embedder paired with VoyageAI's included reranker, which drives retrieval quality.",
  },
  {
    id: "openai-embed",
    name: "OpenAI",
    svg: OPENAI_SVG,
    description: "OpenAI text embedding model",
    config: {
      provider: "openai",
      model: "text-embedding-3-small",
    },
    apiKeyPlaceholder: "<YOUR_OPENAI_API_KEY>",
    group: "cloud",
    requirements: [requirements.openaiApiKey],
    // OpenAIEmbeddingProvider implements only TEI and Cohere rerank shapes.
    reranker: { included: false, formats: ["tei", "cohere"] },
  },
  {
    id: "ollama-embed",
    name: "Ollama",
    svg: OLLAMA_SVG,
    description: "Local embedding model via Ollama",
    config: {
      provider: "openai",
      model: "qwen3-embedding",
      base_url: "http://localhost:11434/v1",
    },
    setupHint: "ollama pull qwen3-embedding",
    group: "local",
    requirements: [requirements.ollama, requirements.ollamaEmbedModel],
    reranker: { included: false, formats: ["tei", "cohere"] },
  },
  {
    id: "vllm-embed",
    name: "vLLM",
    svg: VLLM_SVG,
    description: "Local embedding model via vLLM",
    config: {
      provider: "openai",
      model: "Qwen/Qwen3-Embedding-0.6B",
      base_url: "http://localhost:8000/v1",
      rerank_model: "Qwen/Qwen3-Reranker-0.6B",
      // vLLM serves one model per process, so the reranker is a second service.
      // The Qwen reranker needs `--task score` + HF overrides to expose the
      // Cohere-compatible /rerank API (see docs/configuration.template.md "vLLM").
      rerank_url: "http://localhost:8001/v1/rerank",
      rerank_format: "cohere",
    },
    setupHint: `# Embeddings
vllm serve Qwen/Qwen3-Embedding-0.6B --port 8000
# Reranker
vllm serve Qwen/Qwen3-Reranker-0.6B --task score --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' --port 8001`,
    group: "local",
    requirements: [requirements.vllm, requirements.vllmEmbedEndpoints],
    reranker: {
      included: true,
      status: "Included by this preset — runs as a separate local vLLM service on port 8001.",
      formats: ["tei", "cohere"],
    },
  },
];

// Model IDs verified against live catalogs; CATALOG_VERIFIED in constants.ts
// owns the date, and configuration.template.md plus CHANGELOG.md hold guarded copies.
// OpenRouter's API (openrouter.ai/api/v1/models), Vercel AI Gateway (ai-gateway.vercel.sh/v1/models),
// models.dev (orcarouter, opencode), and provider docs (ai.google.dev,
// api-docs.deepseek.com, docs.x.ai). The backend does not validate LLM model IDs —
// a typo surfaces only as a provider API error.
export const llmProviders: ConfiguratorProviderOption[] = [
  {
    id: "vercel",
    name: "Vercel AI Gateway",
    svg: VERCEL_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: {
      provider: "vercel",
      model: RESEARCH_MODEL,
    },
    apiKeyPlaceholder: "<YOUR_VERCEL_API_KEY>",
    group: "cloud",
    requirements: [requirements.vercelApiKey],
    recommendation: `<strong>DeepSeek V4.1 Flash</strong> (<code>${RESEARCH_MODEL}</code>) — DeepSeek's open-weights model for coding and agentic work, served through Vercel AI Gateway. It is the default research route, not a compromise.`,
  },
  {
    id: "openrouter",
    name: "OpenRouter",
    svg: OPENROUTER_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: {
      provider: "openrouter",
      model: RESEARCH_MODEL,
    },
    apiKeyPlaceholder: "<YOUR_OPENROUTER_API_KEY>",
    group: "cloud",
    requirements: [requirements.openrouterApiKey],
    recommendation: `<strong>DeepSeek V4.1 Flash</strong> — the OpenRouter preset for research workloads, pinned to <code>${RESEARCH_MODEL}</code>.`,
  },
  {
    id: "orcarouter",
    name: "OrcaRouter",
    svg: ORCAROUTER_SVG,
    description: "Qwen3.7 Flash via OrcaRouter",
    config: { provider: "orcarouter", model: "qwen/qwen3.7-flash" },
    apiKeyPlaceholder: "<YOUR_ORCAROUTER_API_KEY>",
    group: "cloud",
    requirements: [requirements.orcarouterApiKey],
    recommendation:
      "<strong>Qwen3.7 Flash</strong> — a fast, cost-effective research model routed through OrcaRouter.",
  },
  {
    id: "requesty",
    name: "Requesty",
    svg: REQUESTY_SVG,
    description: "DeepSeek V4.1 Flash via Requesty",
    config: { provider: "requesty", model: "deepseek/deepseek-v4.1-flash" },
    apiKeyPlaceholder: "<YOUR_REQUESTY_API_KEY>",
    group: "cloud",
    requirements: [requirements.requestyApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> — a fast, cost-efficient model routed through Requesty.",
  },
  {
    id: "api-route",
    name: "API Route",
    svg: API_ROUTE_SVG,
    description: "Gemini 3.5 Flash via API Route",
    config: { provider: "api-route", model: "gemini-3.5-flash" },
    apiKeyPlaceholder: "<YOUR_API_ROUTE_API_KEY>",
    group: "cloud",
    requirements: [requirements.apiRouteApiKey],
    recommendation:
      "<strong>Gemini 3.5 Flash</strong> — a fast, low-cost model routed through API Route.",
  },
  {
    id: "opper",
    name: "Opper",
    svg: OPPER_SVG,
    description: "Claude Sonnet 5 via Opper",
    config: { provider: "opper", model: "claude-sonnet-5" },
    apiKeyPlaceholder: "<YOUR_OPPER_API_KEY>",
    group: "cloud",
    requirements: [requirements.opperApiKey],
    recommendation:
      "<strong>Claude Sonnet 5</strong> — a strong synthesis model routed through Opper.",
  },
  {
    id: "obscurify-ai",
    name: "Obscurify.ai",
    svg: OBSCURIFY_SVG,
    description: "DeepSeek V4 Flash via Obscurify.ai",
    config: { provider: "obscurify-ai", model: "deepseek/deepseek-v4-flash" },
    apiKeyPlaceholder: "<YOUR_OBSCURIFY_API_KEY>",
    group: "cloud",
    requirements: [requirements.obscurifyApiKey],
    recommendation:
      "<strong>DeepSeek V4 Flash</strong> — a fast, cost-efficient model routed through Obscurify.ai.",
  },
  {
    id: "atlascloud",
    name: "Atlas Cloud",
    svg: ATLASCLOUD_SVG,
    description: "DeepSeek V4 Flash via Atlas Cloud",
    config: { provider: "atlascloud", model: "deepseek-ai/deepseek-v4-flash" },
    apiKeyPlaceholder: "<YOUR_ATLASCLOUD_API_KEY>",
    group: "cloud",
    requirements: [requirements.atlascloudApiKey],
    recommendation:
      "<strong>DeepSeek V4 Flash</strong> — a fast, cost-efficient model routed through Atlas Cloud.",
  },
  {
    id: "runcrate",
    name: "Runcrate",
    svg: RUNCRATE_SVG,
    description: "DeepSeek V4.1 Flash via Runcrate",
    config: { provider: "runcrate", model: "deepseek-ai/DeepSeek-V4.1-Flash" },
    apiKeyPlaceholder: "<YOUR_RUNCRATE_API_KEY>",
    group: "cloud",
    requirements: [requirements.runcrateApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> — a fast, cost-efficient model routed through Runcrate.",
  },
  {
    id: "cheapaimodel",
    name: "cheapaimodel",
    svg: CHEAPAIMODEL_SVG,
    description: "DeepSeek V4.1 Flash via cheapaimodel",
    config: { provider: "cheapaimodel", model: "deepseek-v4-1-flash" },
    apiKeyPlaceholder: "<YOUR_CHEAPAIMODEL_API_KEY>",
    group: "cloud",
    requirements: [requirements.cheapaimodelApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> — a fast, cost-efficient model routed through cheapaimodel.",
  },
  {
    id: "uberllm",
    name: "MartLLM",
    svg: UBERLLM_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "uberllm", model: RESEARCH_MODEL },
    apiKeyPlaceholder: "<YOUR_MARTLLM_API_KEY>",
    group: "cloud",
    requirements: [requirements.uberllmApiKey],
    recommendation: `<strong>DeepSeek V4.1 Flash</strong> (<code>${RESEARCH_MODEL}</code>) — the OpenAI-compatible route through MartLLM.`,
  },
  {
    id: "aigrow",
    name: "AIGROW",
    svg: AIGROW_SVG,
    description: "Recommended model: Claude Haiku 5.5",
    config: { provider: "aigrow", model: "claude-haiku-5.5" },
    apiKeyPlaceholder: "<YOUR_AIGROW_API_KEY>",
    group: "cloud",
    requirements: [requirements.aigrowApiKey],
    recommendation:
      "<strong>Claude Haiku 5.5</strong> — the OpenAI-compatible route through AIGROW.",
  },
  {
    id: "teamorouter",
    name: "TeamoRouter",
    svg: TEAMOROUTER_SVG,
    description: "Recommended model: DeepSeek V4 Flash",
    config: { provider: "teamorouter", model: "deepseek-v4-flash" },
    apiKeyPlaceholder: "<YOUR_TEAMOROUTER_API_KEY>",
    group: "cloud",
    requirements: [requirements.teamorouterApiKey],
    recommendation:
      "<strong>DeepSeek V4 Flash</strong> — the OpenAI-compatible route through TeamoRouter.",
  },
  {
    id: "llmtr",
    name: "LLMTR",
    svg: LLMTR_SVG,
    description: "Recommended model: Qwen3.8 Flash",
    config: { provider: "llmtr", model: "qwen/qwen3.8-flash" },
    apiKeyPlaceholder: "<YOUR_LLMTR_API_KEY>",
    group: "cloud",
    requirements: [requirements.llmtrApiKey],
    recommendation:
      "<strong>Qwen3.8 Flash</strong> — the OpenAI-compatible route through LLMTR.",
  },
  {
    id: "morse",
    name: "Morse",
    svg: MORSE_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "morse", model: "deepseek/deepseek-v4.1-flash" },
    apiKeyPlaceholder: "<YOUR_MORSE_API_KEY>",
    group: "cloud",
    requirements: [requirements.morseApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> — the OpenAI-compatible route through Morse, with zero data retention.",
  },
  {
    id: "infer",
    name: "Infer by Flow7",
    svg: INFER_SVG,
    description: "Recommended model: GPT-6.2 Sol",
    config: { provider: "infer", model: "infer/gpt-6.2-sol:low-cost" },
    apiKeyPlaceholder: "<YOUR_INFER_API_KEY>",
    group: "cloud",
    requirements: [requirements.inferApiKey],
    recommendation:
      "<strong>GPT-6.2 Sol</strong> — the OpenAI-compatible route through Infer, on its Low cost route. The <code>:low-cost</code> suffix picks the route; <code>:official</code> uses the lab's own API.",
  },
  {
    id: "airub",
    name: "airub",
    svg: AIRUB_SVG,
    description: "Recommended model: Claude Sonnet 5.5",
    config: { provider: "airub", model: "claude-sonnet-5-5" },
    apiKeyPlaceholder: "<YOUR_AIRUB_API_KEY>",
    group: "cloud",
    requirements: [requirements.airubApiKey],
    recommendation:
      "<strong>Claude Sonnet 5.5</strong> — through airub's OpenAI-compatible API.",
  },
  {
    id: "kunavo",
    name: "Kunavo",
    svg: KUNAVO_SVG,
    description: "Recommended model: Claude Haiku 4.5",
    config: { provider: "kunavo", model: "claude-haiku-4-5" },
    apiKeyPlaceholder: "<YOUR_KUNAVO_API_KEY>",
    group: "cloud",
    requirements: [requirements.kunavoApiKey],
    recommendation:
      "<strong>Claude Haiku 4.5</strong> (<code>claude-haiku-4-5</code>) — research sends code to Kunavo and may incur charges.",
  },
  {
    id: "bf16",
    name: "bf16.ai",
    svg: BF16_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash (Uncensored)",
    config: {
      provider: "bf16",
      model: "deepseek/deepseek-v4.1-flash-uncensored",
    },
    apiKeyPlaceholder: "<YOUR_BF16_API_KEY>",
    group: "cloud",
    requirements: [requirements.bf16ApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash (Uncensored)</strong> (<code>deepseek/deepseek-v4.1-flash-uncensored</code>) — 1M-context open-weight model routed through bf16.ai with zero prompt retention; research sends code to bf16.ai and may incur charges.",
  },
  {
    id: "worldrouter",
    name: "WorldRouter",
    svg: WORLDROUTER_SVG,
    description: "Recommended model: Claude Sonnet 4.6",
    config: { provider: "worldrouter", model: "claude-sonnet-4-6:value-lite" },
    apiKeyPlaceholder: "<YOUR_WORLDROUTER_API_KEY>",
    group: "cloud",
    requirements: [requirements.worldrouterApiKey],
    recommendation:
      "<strong>Claude Sonnet 4.6</strong> — the OpenAI-compatible route through WorldRouter.",
  },
  {
    id: "atlara",
    name: "Atlara",
    svg: ATLARA_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "atlara", model: "DeepSeek-V4.1-Flash" },
    apiKeyPlaceholder: "<YOUR_ATLARA_API_KEY>",
    group: "cloud",
    requirements: [requirements.atlaraApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> — the OpenAI-compatible route through Atlara, with a 1M-token context window.",
  },
  {
    id: "hopscotch",
    name: "Hopscotch",
    svg: HOPSCOTCH_SVG,
    description: "Recommended model: Gemini 4 Neon",
    config: { provider: "hopscotch", model: "google-aistudio/gemini-4-neon" },
    apiKeyPlaceholder: "<YOUR_HOPSCOTCH_API_KEY>",
    group: "cloud",
    requirements: [requirements.hopscotchApiKey],
    recommendation:
      "<strong>Gemini 4 Neon</strong>, through Hopscotch's OpenAI-compatible API. Model IDs name the serving provider (<code>provider/model</code>).",
  },
  {
    id: "fluence",
    name: "Fluence",
    svg: FLUENCE_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "fluence", model: "deepseek/deepseek-v4.1-flash" },
    apiKeyPlaceholder: "<YOUR_FLUENCE_API_KEY>",
    group: "cloud",
    requirements: [requirements.fluenceApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong>, through Fluence Inference's OpenAI-compatible API, with a 1M-token context window. Model IDs use the <code>vendor/model</code> form.",
  },
  {
    id: "sidehop",
    name: "Sidehop",
    svg: SIDEHOP_SVG,
    description: "Recommended model: GLM 5.3",
    config: { provider: "sidehop", model: "glm-5.3" },
    apiKeyPlaceholder: "<YOUR_SIDEHOP_API_KEY>",
    group: "cloud",
    requirements: [requirements.sidehopApiKey],
    recommendation:
      "<strong>GLM 5.3</strong> (<code>glm-5.3</code>) — 1M-context model through Sidehop's OpenAI-compatible API; research sends code to Sidehop and may incur charges.",
  },
  {
    id: "flatkey",
    name: "Flatkey",
    svg: FLATKEY_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "flatkey", model: "deepseek-v4-1-flash-1214" },
    apiKeyPlaceholder: "<YOUR_FLATKEY_API_KEY>",
    group: "cloud",
    requirements: [requirements.flatkeyApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> (<code>deepseek-v4-1-flash-1214</code>) — the OpenAI-compatible route through Flatkey.",
  },
  {
    id: "gmicloud",
    name: "GMI Cloud",
    svg: API_ROUTE_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "gmicloud", model: "deepseek-ai/DeepSeek-V4.1-Flash" },
    apiKeyPlaceholder: "<YOUR_GMI_API_KEY>",
    group: "cloud",
    requirements: [requirements.gmicloudApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> (<code>deepseek-ai/DeepSeek-V4.1-Flash</code>) — 1M-context model through GMI Cloud's OpenAI-compatible API; research sends code to GMI Cloud and may incur charges.",
  },
  {
    id: "xindu",
    name: "Xindu",
    svg: XINDU_SVG,
    description: "Recommended model: DeepSeek V3.2",
    config: { provider: "xindu", model: "deepseek-v3.2" },
    apiKeyPlaceholder: "<YOUR_XINDU_API_KEY>",
    group: "cloud",
    requirements: [requirements.xinduApiKey],
    recommendation:
      "<strong>DeepSeek V3.2</strong> (<code>deepseek-v3.2</code>) — example Chat Completions model through Xindu's OpenAI-compatible API; choose any chat model listed by <code>GET /v1/models</code> for your key. Research sends code to Xindu and may incur charges.",
  },
  {
    id: "haryai",
    name: "HaryAI",
    svg: HARYAI_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash",
    config: { provider: "haryai", model: "deepseek-flash" },
    apiKeyPlaceholder: "<YOUR_HARYAI_API_KEY>",
    group: "cloud",
    requirements: [requirements.haryaiApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> (<code>deepseek-flash</code>) — 1M-context model through HaryAI, a third-party OpenAI-compatible gateway. Research sends code to HaryAI and may incur charges.",
  },
  {
    id: "voight",
    name: "Voight",
    svg: VOIGHT_SVG,
    description: "Recommended model: Qwen3.8 27B",
    config: { provider: "voight", model: "qwen/qwen3.8-27b" },
    apiKeyPlaceholder: "<YOUR_VOIGHT_API_KEY>",
    group: "cloud",
    requirements: [requirements.voightApiKey],
    recommendation:
      "<strong>Qwen3.8 27B</strong> (<code>qwen/qwen3.8-27b</code>) — 131K-context open model through Voight, a third-party OpenAI-compatible gateway. Research sends code to Voight and may incur charges.",
  },
  {
    id: "nodecode",
    name: "Nodecode",
    svg: NODECODE_SVG,
    description: "Recommended model: Cyber v1",
    config: { provider: "nodecode", model: "nodecode-cyber-v1" },
    apiKeyPlaceholder: "<YOUR_NODECODE_API_KEY>",
    group: "cloud",
    requirements: [requirements.nodecodeApiKey],
    recommendation:
      "<strong>Cyber v1</strong> counts reasoning tokens toward the output limit. Choose a separate provider for embeddings.",
  },
  {
    id: "aiapi-network",
    name: "AI API (aiapi.network)",
    svg: AIAPI_NETWORK_SVG,
    description: "Recommended model: DeepSeek V4.1 Flash 1214",
    config: { provider: "aiapi-network", model: "deepseek-v4.1-flash-1214" },
    apiKeyPlaceholder: "<YOUR_AIAPI_NETWORK_API_KEY>",
    group: "cloud",
    requirements: [requirements.aiapiNetworkApiKey],
    recommendation:
      "<strong>DeepSeek V4.1 Flash 1214</strong> (<code>deepseek-v4.1-flash-1214</code>) — 1M-context model through AI API (aiapi.network), a third-party OpenAI-compatible API. Research sends code to AI API and may incur charges.",
  },
  {
    id: "anthropic",
    name: "Anthropic",
    svg: ANTHROPIC_SVG,
    description: "Anthropic Claude",
    config: { provider: "anthropic" },
    apiKeyPlaceholder: "<YOUR_ANTHROPIC_API_KEY>",
    group: "cloud",
    requirements: [requirements.anthropicApiKey],
    recommendation:
      "<strong>Claude Haiku 4.5</strong> — Anthropic's fastest and cheapest model.",
  },
  {
    id: "openai-llm",
    name: "OpenAI",
    svg: OPENAI_SVG,
    description: "OpenAI GPT",
    config: { provider: "openai" },
    apiKeyPlaceholder: "<YOUR_OPENAI_API_KEY>",
    group: "cloud",
    requirements: [requirements.openaiApiKey],
    recommendation:
      "<strong>GPT-5</strong> — OpenAI's default model for deep research.",
  },
  {
    id: "codex-cli",
    name: "Codex CLI",
    svg: OPENAI_SVG,
    description: "OpenAI Codex CLI",
    config: { provider: "codex-cli" },
    group: "agent",
    requirements: [requirements.codex],
  },
  {
    id: "claude-code-cli",
    name: "Claude Code CLI",
    svg: ANTHROPIC_SVG,
    description: "Claude Code CLI",
    config: { provider: "claude-code-cli" },
    group: "agent",
    requirements: [requirements.claudeCode],
  },
  {
    id: "antigravity-cli",
    name: "Antigravity CLI",
    svg: GEMINI_SVG,
    description: "Google Antigravity CLI (agy)",
    config: { provider: "antigravity-cli" },
    // Older agy builds reject the --disable-slash-commands and --output-format
    // flags ChunkHound passes and exit with code 2.
    setupHint: "# Needs agy 1.1.9 or newer\nagy update",
    group: "agent",
    requirements: [requirements.antigravityCli],
  },
  {
    id: "gemini",
    name: "Gemini",
    svg: GEMINI_SVG,
    description: "Google Gemini",
    config: { provider: "gemini", model: "gemini-3.5-flash" },
    apiKeyPlaceholder: "<YOUR_GEMINI_API_KEY>",
    group: "cloud",
    requirements: [requirements.geminiApiKey],
    recommendation:
      "<strong>Gemini 3.5 Flash</strong> — Google's fast, low-cost research model.",
  },
  {
    id: "deepseek",
    name: "DeepSeek",
    svg: DEEPSEEK_SVG,
    description: "DeepSeek",
    config: { provider: "deepseek", model: "deepseek-v4-flash" },
    apiKeyPlaceholder: "<YOUR_DEEPSEEK_API_KEY>",
    group: "cloud",
    requirements: [requirements.deepseekApiKey],
    recommendation:
      "<strong>DeepSeek V4 Flash</strong> — DeepSeek's fastest and cheapest model.",
  },
  {
    id: "grok",
    name: "Grok",
    svg: GROK_SVG,
    description: "xAI Grok",
    config: { provider: "grok", model: "grok-4.3" },
    apiKeyPlaceholder: "<YOUR_XAI_API_KEY>",
    group: "cloud",
    requirements: [requirements.grokApiKey],
    recommendation:
      "<strong>Grok 4.3</strong> — xAI's fastest model for research.",
  },
  {
    id: "ollama-llm",
    name: "Ollama",
    svg: OLLAMA_SVG,
    description: "Local Qwen3 Coder via Ollama",
    config: {
      provider: "openai",
      model: "qwen3-coder:30b",
      base_url: "http://localhost:11434/v1",
    },
    setupHint: "ollama pull qwen3-coder:30b",
    group: "local",
    requirements: [requirements.ollama, requirements.ollamaLlmModel],
    recommendation:
      "<strong>Qwen3 Coder 30B</strong> — the recommended local model for research.",
  },
  {
    id: "vllm-llm",
    name: "vLLM",
    svg: VLLM_SVG,
    description: "Local Qwen3 Coder via vLLM",
    config: {
      provider: "openai",
      model: "Qwen/Qwen3-Coder-30B-A3B-Instruct",
      // Separate port so the LLM cannot collide with the embedding/rerank services.
      base_url: "http://localhost:8002/v1",
    },
    setupHint:
      "# Research\nvllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --port 8002",
    group: "local",
    requirements: [requirements.vllm, requirements.vllmLlmModel],
    recommendation:
      "<strong>Qwen3 Coder 30B</strong> — the recommended local model for research.",
  },
  {
    id: "opencode-cli",
    name: "OpenCode CLI",
    svg: OPENCODE_SVG,
    description: "OpenCode CLI",
    config: { provider: "opencode-cli", model: "opencode/deepseek-v4.1-flash" },
    group: "agent",
    requirements: [requirements.opencode],
    recommendation:
      "<strong>DeepSeek V4.1 Flash</strong> — OpenCode's fastest and cheapest model.",
  },
];

function findById<T extends { id: string }>(
  options: readonly T[],
  id: string,
  kind: string,
): T {
  const option = options.find((item) => item.id === id);
  if (!option) throw new Error(`Unknown ${kind}: ${id}`);
  return option;
}

export function findEditor(id: string): ConfiguratorEditor {
  return findById(editors, id, "editor");
}

export function findEmbeddingProvider(
  id: string,
): ConfiguratorEmbeddingProviderOption {
  return findById(embeddingProviders, id, "embedding provider");
}

export function findLlmProvider(id: string): ConfiguratorProviderOption {
  return findById(llmProviders, id, "LLM provider");
}

export function groupProviders(
  providers: ConfiguratorProviderOption[],
): Array<{ label: string; options: ConfiguratorProviderOption[] }> {
  const groupMap = new Map<
    ConfiguratorProviderGroup,
    ConfiguratorProviderOption[]
  >();
  for (const provider of providers) {
    // Fail fast: a group missing from PROVIDER_GROUP_ORDER would otherwise be
    // silently dropped from the rendered picker.
    if (!PROVIDER_GROUP_ORDER.includes(provider.group)) {
      throw new Error(
        `Provider '${provider.id}' has group '${provider.group}' not present in PROVIDER_GROUP_ORDER`,
      );
    }
    const options = groupMap.get(provider.group);
    if (options) options.push(provider);
    else groupMap.set(provider.group, [provider]);
  }
  return PROVIDER_GROUP_ORDER.flatMap((group) => {
    const options = groupMap.get(group);
    return options ? [{ label: group, options }] : [];
  });
}
