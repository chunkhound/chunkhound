# ruff: noqa: E501  # Embedded JavaScript keeps browser-like expressions intact.
from __future__ import annotations

import json

from chunkhound.core.config.embedding_config import EmbeddingConfig
from tests.site.dom_helpers import browser_dom, dist_body
from tests.site.tsx_runner import run_tsx_json

# The full-mode configurator ships on the getting-started page.
_GETTING_STARTED = "docs/getting-started/index.html"


_INIT = "await import('./site/src/scripts/configurator.ts');\n"

# Shared shorthands over the real section markup (auto-init at import time runs
# the production entry point: initConfigurator on every .configurator).
_SELECTORS = """
const section = window.document.querySelector('.configurator');
const q = (selector) => section.querySelector(selector);
const choose = (attribute, id) => q(`[${attribute}="${id}"]`).click();
const rerankUrl = q('[data-rerank-url]');
const rerankFormat = q('[data-rerank-format]');
const rerankModel = q('[data-rerank-model]');

// There is no detail panel: each stage's checked row owns the reveal that
// describes it, so every "what the visitor reads about their pick" assertion
// goes through that row.
const checkedRow = (role) => q(`[data-${role}]:checked`).closest('.provider-option');
const optionName = (role) =>
  checkedRow(role).querySelector('.option-title strong').textContent;
const optionDescription = (role) =>
  checkedRow(role).querySelector('.option-description')?.textContent ?? null;
// The reveal must hang off the row it describes — a reveal that followed a
// different row would talk about a provider the visitor did not pick.
const revealBelongsToTheCheckedRow = (role) =>
  checkedRow(role).querySelector('[data-option-requirements]').dataset
    .optionRequirements === q(`[data-${role}]:checked`).value;
// Link contract of a rendered requirements list (renderRequirements in
// site/src/components/configurator/utils.ts): new-tab external anchors, each
// carrying one aria-hidden logo span and a visible text label.
const requirementLinks = (role) =>
  [...checkedRow(role).querySelectorAll('.prerequisite-link')].map((a) => ({
    href: a.getAttribute('href'),
    text: a.textContent.trim(),
    target: a.getAttribute('target'),
    rel: a.getAttribute('rel'),
    logo: !!a.querySelector('span[aria-hidden="true"]'),
  }));
"""


def test_configurator_script_updates_selection_callout_and_copy_contract(
    built_site,
) -> None:
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
const callout = q('#prerequisite-callout');
const copyBtn = q('#config-copy-btn');
// The single reranker editor must sit inside the checked retrieval row's reveal.
const rerankHost = () =>
  q('[data-rerank-endpoint]').closest('.provider-option')
    .querySelector('.option-title strong').textContent;
const rerankCount = () => section.querySelectorAll('[data-rerank-endpoint]').length;

const initialHidden = callout.hasAttribute('hidden');

choose('data-retrieval', 'ollama-embed');
const afterEmbed = {
  calloutHidden: callout.hasAttribute('hidden'),
  calloutCopy: q('#prerequisite-copy-btn').getAttribute('data-copy'),
  configCopy: copyBtn.getAttribute('data-copy'),
  embedSelected: q('[data-retrieval="ollama-embed"]').checked,
  voyageSelected: q('[data-retrieval="voyageai"]').checked,
  stageName: optionName('retrieval'),
  stageDescription: optionDescription('retrieval'),
  // Editors carry no description: the row renders no empty line for them.
  agentDescription: optionDescription('agent'),
  revealOwned: revealBelongsToTheCheckedRow('retrieval'),
  rerankHost: rerankHost(),
  rerankCount: rerankCount(),
  retrievalLinks: requirementLinks('retrieval'),
  researchLinks: requirementLinks('research'),
  agentLinks: requirementLinks('agent'),
  state: q('[data-rerank-endpoint]').getAttribute('data-rerank-state'),
  label: q('[data-rerank-state-label]').textContent,
  status: q('[data-rerank-status]').textContent,
  summary: q('[data-rerank-details-summary]').textContent,
  detailsOpen: q('[data-rerank-details]').hasAttribute('open'),
};

rerankUrl.value = 'https://tei.example.com/rerank';
rerankFormat.value = 'tei';
rerankFormat.dispatchEvent(new window.Event('change'));
const afterExternalConfig = {
  configCopy: copyBtn.getAttribute('data-copy'),
  errorHidden: q('[data-rerank-url-error]').hasAttribute('hidden'),
};

choose('data-agent', 'codex');
const afterEditor = {
  researchChecked: q('[data-research="codex-cli"]').checked,
  configCopy: copyBtn.getAttribute('data-copy'),
};

rerankUrl.value = '';
rerankFormat.value = '';
rerankModel.value = '';
rerankUrl.dispatchEvent(new window.Event('input'));
choose('data-retrieval', 'vllm-embed');
choose('data-research', 'vllm-llm');
const afterVllm = {
  calloutCopy: q('#prerequisite-copy-btn').getAttribute('data-copy'),
  configCopy: copyBtn.getAttribute('data-copy'),
  rerankHost: rerankHost(),
  rerankCount: rerankCount(),
  state: q('[data-rerank-endpoint]').getAttribute('data-rerank-state'),
  status: q('[data-rerank-status]').textContent,
  summary: q('[data-rerank-details-summary]').textContent,
  detailsOpen: q('[data-rerank-details]').hasAttribute('open'),
};

choose('data-research', 'anthropic');
rerankUrl.value = '/rerank';
rerankUrl.dispatchEvent(new window.Event('input'));
choose('data-retrieval', 'voyageai');
const afterReset = {
  calloutHidden: callout.hasAttribute('hidden'),
  calloutCopy: q('#prerequisite-copy-btn').getAttribute('data-copy'),
  configCopy: copyBtn.getAttribute('data-copy'),
  error: q('[data-rerank-url-error]').textContent,
  errorHidden: q('[data-rerank-url-error]').hasAttribute('hidden'),
};

console.log(JSON.stringify({ initialHidden, afterEmbed, afterExternalConfig, afterEditor, afterVllm, afterReset }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["initialHidden"] is True
    after_embed = rendered["afterEmbed"]
    assert after_embed["calloutHidden"] is False
    assert "ollama pull qwen3-embedding" in after_embed["calloutCopy"]
    assert "qwen3-embedding" in after_embed["configCopy"]
    assert after_embed["embedSelected"] is True
    assert after_embed["voyageSelected"] is False
    assert '"rerank_url"' not in after_embed["configCopy"]
    assert after_embed["state"] == "required"
    assert after_embed["label"] == "Required dependency"
    assert after_embed["status"] == (
        "Add an external reranker to enable research, web search, and fetch. "
        "Semantic search remains available without one."
    )
    assert after_embed["summary"] == "Add external reranker"
    # A required reranker is the pick's own field, not an option to reveal: its
    # form is open, and its summary (the only toggle) is hidden in CSS.
    assert after_embed["detailsOpen"] is True
    assert after_embed["stageName"] == "Ollama"
    assert after_embed["stageDescription"] == "Local embedding model via Ollama"
    assert after_embed["agentDescription"] is None
    assert after_embed["revealOwned"] is True
    # The reranker editor is the checked row's own override, never a stray
    # stage-level block — and only one instance ever exists.
    assert after_embed["rerankHost"] == "Ollama"
    assert after_embed["rerankCount"] == 1

    # Requirement links, per the configurator requirements map: same hrefs,
    # labels, and new-tab/logo contract as renderRequirements renders.
    def link_contract(href: str, text: str) -> dict:
        return {
            "href": href,
            "text": text,
            "target": "_blank",
            "rel": "noopener noreferrer",
            "logo": True,
        }

    assert after_embed["retrievalLinks"] == [
        link_contract("https://ollama.com/download", "Ollama"),
        link_contract(
            "https://ollama.com/library/qwen3-embedding", "qwen3-embedding model"
        ),
    ]
    # The other two stages keep their server-rendered defaults: the checked
    # Vercel AI Gateway and Pi rows carry their own chips.
    assert after_embed["researchLinks"] == [
        link_contract(
            "https://vercel.com/d?to=%2F%5Bteam%5D%2F%7E%2Fai-gateway%2Fapi-keys&title=AI+Gateway+API+Keys",
            "Vercel AI Gateway API key",
        )
    ]
    assert after_embed["agentLinks"] == [link_contract("https://pi.dev", "Pi 1.0+")]
    assert (
        '"rerank_url": "https://tei.example.com/rerank"'
        in rendered["afterExternalConfig"]["configCopy"]
    )
    assert '"rerank_format": "tei"' in rendered["afterExternalConfig"]["configCopy"]
    assert rendered["afterExternalConfig"]["errorHidden"] is True
    assert rendered["afterEditor"]["researchChecked"] is False
    assert (
        '"model": "deepseek/deepseek-v4.1-flash"'
        in rendered["afterEditor"]["configCopy"]
    )
    vllm_callout = rendered["afterVllm"]["calloutCopy"]
    assert "Qwen/Qwen3-Coder-30B-A3B-Instruct --port 8002" in vllm_callout
    vllm_config = rendered["afterVllm"]["configCopy"]
    assert '"model": "Qwen/Qwen3-Embedding-0.6B"' in vllm_config
    assert '"rerank_model": "Qwen/Qwen3-Reranker-0.6B"' in vllm_config
    assert '"rerank_url": "http://localhost:8001/v1/rerank"' in vllm_config
    assert '"base_url": "http://localhost:8000/v1"' in vllm_config
    assert rendered["afterVllm"]["state"] == "included"
    assert rendered["afterVllm"]["status"] == (
        "Included by this preset — runs as a separate local vLLM service on port 8001."
    )
    # The override followed the pick: still one editor, now hosted by vLLM.
    assert rendered["afterVllm"]["rerankHost"] == "vLLM"
    assert rendered["afterVllm"]["rerankCount"] == 1
    assert rendered["afterVllm"]["summary"] == "Customize reranker"
    # vLLM includes its reranker, so the disclosure is the user's again — and the
    # forced-open state of the previous, required pick must not leak into it.
    assert rendered["afterVllm"]["detailsOpen"] is False
    assert rendered["afterReset"]["calloutHidden"] is True
    assert rendered["afterReset"]["calloutCopy"] is None
    assert '"rerank_url"' not in rendered["afterReset"]["configCopy"]
    assert rendered["afterReset"]["errorHidden"] is True
    assert rendered["afterReset"]["error"] == ""


def test_retrieval_change_drops_custom_reranker_without_resetting_other_picks(
    built_site,
) -> None:
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
choose('data-retrieval', 'ollama-embed');
rerankUrl.value = 'https://tei.example.com/rerank';
rerankFormat.value = 'tei';
rerankFormat.dispatchEvent(new window.Event('change'));
const configured = q('#config-copy-btn').getAttribute('data-copy');

choose('data-research', 'anthropic');
choose('data-agent', 'codex');
const retained = q('#config-copy-btn').getAttribute('data-copy');
choose('data-retrieval', 'voyageai');
const switched = {
  copy: q('#config-copy-btn').getAttribute('data-copy'),
  output: q('#config-output').textContent,
  inputs: [rerankUrl.value, rerankFormat.value, rerankModel.value],
  research: q('[data-research="anthropic"]').checked,
  agent: q('[data-agent="codex"]').checked,
};
console.log(JSON.stringify({ configured, retained, switched }));
"""
    )
    rendered = run_tsx_json(script)

    assert '"rerank_url": "https://tei.example.com/rerank"' in rendered["configured"]
    assert '"rerank_url": "https://tei.example.com/rerank"' in rendered["retained"]
    assert rendered["switched"]["inputs"] == ["", "", ""]
    assert '"rerank_url"' not in rendered["switched"]["copy"]
    assert '"rerank_format"' not in rendered["switched"]["copy"]
    assert "tei.example.com" not in rendered["switched"]["output"]
    assert '"model": "voyage-4-lite"' in rendered["switched"]["copy"]
    assert '"rerank_model": "rerank-3-lite"' in rendered["switched"]["copy"]
    assert rendered["switched"]["research"] is True
    assert rendered["switched"]["agent"] is True


def test_configurator_reranker_errors_flag_only_the_offending_input(
    built_site,
) -> None:
    """aria-invalid marks the exact field to fix: a missing model must not
    flag the URL, and a cleared error clears every flag."""
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
const invalid = () => ['url', 'format', 'model'].map((role) =>
  q(`[data-rerank-${role}]`).getAttribute('aria-invalid'));
const errorText = () => q('[data-rerank-url-error]').textContent;

// ollama-embed requires an external reranker; the details open on selection.
choose('data-retrieval', 'ollama-embed');
// Valid TEI URL: no error, no flags.
rerankUrl.value = 'https://tei.example.com/rerank';
rerankFormat.value = 'tei';
rerankFormat.dispatchEvent(new window.Event('change'));
const validTei = { error: errorText(), invalid: invalid() };

// Cohere without a model: error names the model, only the model is flagged.
rerankFormat.value = 'cohere';
rerankFormat.dispatchEvent(new window.Event('change'));
const modelRequired = { error: errorText(), invalid: invalid(),
  disabled: q('#config-copy-btn').disabled,
  copy: q('#config-copy-btn').getAttribute('data-copy') };

// Filling the model clears the error and all flags.
rerankModel.value = 'bge-reranker-v2-m3';
rerankModel.dispatchEvent(new window.Event('input'));
const resolved = { error: errorText(), invalid: invalid(),
  disabled: q('#config-copy-btn').disabled,
  copy: q('#config-copy-btn').getAttribute('data-copy') };

// URL error (non-HTTP scheme): only the URL is flagged.
rerankUrl.value = 'ftp://example.com/rerank';
rerankUrl.dispatchEvent(new window.Event('input'));
const badUrl = { error: errorText(), invalid: invalid() };

console.log(JSON.stringify({ validTei, modelRequired, resolved, badUrl }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["validTei"] == {"error": "", "invalid": ["false"] * 3}
    assert rendered["modelRequired"]["error"] == (
        "A Cohere or Voyage reranker requires a model."
    )
    assert rendered["modelRequired"]["invalid"] == ["false", "false", "true"]
    assert rendered["modelRequired"]["disabled"] is True
    assert rendered["modelRequired"]["copy"] is None
    assert rendered["resolved"]["error"] == ""
    assert rendered["resolved"]["invalid"] == ["false"] * 3
    assert rendered["resolved"]["disabled"] is False
    assert '"rerank_model": "bge-reranker-v2-m3"' in rendered["resolved"]["copy"]
    assert (
        rendered["badUrl"]["error"] == "Use an absolute HTTP(S) URL or a relative path."
    )
    assert rendered["badUrl"]["invalid"] == ["true", "false", "false"]


def test_active_reranker_accepts_scheme_case_but_rejects_malformed_urls(
    built_site,
) -> None:
    """Only valid HTTP(S) schemes are canonicalized for active reranking."""
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + """
const { INCOMPLETE_URL_ERROR, PROTOCOL_RELATIVE_ERROR } = await import(
  './site/src/components/configurator/rerank-validate.ts');
"""
        + _INIT
        + _SELECTORS
        + """
const errorText = () => q('[data-rerank-url-error]').textContent;
const urlInvalid = () => q('[data-rerank-url]').getAttribute('aria-invalid');

// ollama-embed has a base_url; malformed schemes must still be rejected.
choose('data-retrieval', 'ollama-embed');
rerankFormat.value = 'tei';
const submit = (value) => {
  rerankUrl.value = value;
  rerankUrl.dispatchEvent(new window.Event('input'));
  return { error: errorText(), invalid: urlInvalid() };
};
const upperScheme = submit('HTTPS://tei.example.com/rerank');
const singleSlash = submit('http:/tei.example.com/rerank');
const protocolRelative = submit('//tei.example.com/rerank');
console.log(JSON.stringify({
  incomplete: INCOMPLETE_URL_ERROR,
  protocolRelativeMsg: PROTOCOL_RELATIVE_ERROR,
  upperScheme,
  singleSlash,
  protocolRelative,
}));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["upperScheme"] == {"error": "", "invalid": "false"}
    assert rendered["singleSlash"]["error"] == rendered["incomplete"], rendered[
        "singleSlash"
    ]
    assert rendered["protocolRelative"]["error"] == rendered["protocolRelativeMsg"], (
        rendered["protocolRelative"]
    )
    for case in ("singleSlash", "protocolRelative"):
        assert rendered[case]["invalid"] == "true", rendered[case]


def test_voyageai_url_less_reranker_shows_no_error(built_site) -> None:
    """VoyageAI reranks via SDK with no rerank_url; the backend accepts any
    format/model combination for it (early return in
    validate_rerank_configuration), so the UI must stay silent too — a model
    or format without a URL is a valid voyageai config the operator cannot
    fix by choosing a different format."""
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
const invalid = () => ['url', 'format', 'model'].map((role) =>
  q(`[data-rerank-${role}]`).getAttribute('aria-invalid'));
const errorText = () => q('[data-rerank-url-error]').textContent;

choose('data-retrieval', 'voyageai');
// Model without a URL or format: no error, no flags.
rerankModel.value = 'voyage-rerank-2.0';
rerankModel.dispatchEvent(new window.Event('input'));
const modelOnly = { error: errorText(), invalid: invalid() };

// Cohere format without a model and without a URL: no error either.
rerankModel.value = '';
rerankModel.dispatchEvent(new window.Event('input'));
rerankFormat.value = 'cohere';
rerankFormat.dispatchEvent(new window.Event('change'));
const formatOnly = { error: errorText(), invalid: invalid() };

console.log(JSON.stringify({ modelOnly, formatOnly }));
"""
    )
    rendered = run_tsx_json(script)

    for case in ("modelOnly", "formatOnly"):
        assert rendered[case]["error"] == "", rendered[case]
        assert rendered[case]["invalid"] == ["false"] * 3, rendered[case]


def test_configurator_rejects_url_less_tei_when_preset_has_no_base_url(
    built_site,
) -> None:
    """openai-embed has no base_url, so a URL-less TEI reranker cannot be
    derived by the backend (embedding_config.validate_rerank_config raises
    RERANK_BASE_URL_REQUIRED). The UI must reject it on the URL field instead
    of green-lighting a config that fails on first run."""
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
const invalid = () => ['url', 'format', 'model'].map((role) =>
  q(`[data-rerank-${role}]`).getAttribute('aria-invalid'));
const errorText = () => q('[data-rerank-url-error]').textContent;

// openai-embed carries no base_url; selecting it reveals the external editor.
choose('data-retrieval', 'openai-embed');
rerankFormat.value = 'tei';
rerankFormat.dispatchEvent(new window.Event('change'));
const urlLessTei = { error: errorText(), invalid: invalid() };

// Supplying the missing URL clears the error and every flag.
rerankUrl.value = 'https://tei.example.com/rerank';
rerankUrl.dispatchEvent(new window.Event('input'));
const resolved = { error: errorText(), invalid: invalid() };

console.log(JSON.stringify({ urlLessTei, resolved }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["urlLessTei"]["error"] == (
        "This preset has no base URL — enter the reranker URL."
    )
    assert rendered["urlLessTei"]["invalid"] == ["true", "false", "false"]
    assert rendered["resolved"] == {"error": "", "invalid": ["false"] * 3}


def test_configurator_radio_checked_drives_selection_and_ignores_class_markup(
    built_site,
) -> None:
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + """
// Strip the server-rendered `checked` attributes and mark a non-default
// provider with a `.selected` class: selectedId() reads only `:checked`, so
// the class must not influence the initial selection (which falls back to
// the preset defaults) and only a checked radio can move it.
const section = window.document.querySelector('.configurator');
const markClassButNotChecked = () => {
  section.querySelectorAll('[data-retrieval]').forEach((input) => {
    input.removeAttribute('checked');
  });
  section.querySelector('[data-retrieval="vllm-embed"]').className = 'selected';
};
markClassButNotChecked();
"""
        + _INIT
        + """
const q = (selector) => section.querySelector(selector);
const initialCopy = q('#config-copy-btn').getAttribute('data-copy');
const outputBefore = q('#config-output').innerHTML;
// No `:checked` radio at all, so no row is open and no reveal is shown.
const initialOpenReveals = section.querySelectorAll('[data-retrieval]:checked').length;
q('[data-retrieval="ollama-embed"]').click();
const afterChange = {
  defaultChecked: q('[data-retrieval="voyageai"]').checked,
  newChecked: q('[data-retrieval="ollama-embed"]').checked,
  outputHtml: q('#config-output').innerHTML,
  copy: q('#config-copy-btn').getAttribute('data-copy'),
  // The open reveal is the one inside the row that is now checked.
  requirements: q('[data-retrieval]:checked').closest('.provider-option')
    .querySelector('[data-option-requirements]').innerHTML,
  openRow: q('[data-retrieval]:checked').closest('.provider-option').dataset
    .providerOption,
  // Exactly one open reveal per stage: the CSS opens whatever `:checked` marks.
  checkedRowsPerStage: ['retrieval', 'research', 'agent'].map(
    (role) => section.querySelectorAll(`[data-${role}]:checked`).length,
  ),
};
console.log(JSON.stringify({ initialCopy, initialOpenReveals, outputBefore, afterChange }));
"""
    )
    rendered = run_tsx_json(script)

    # The `.selected` class is ignored: with no `:checked` radio the selection
    # falls back to the preset defaults, not to the class-marked provider.
    # Rerank side read from the site's single source; the literal model pin
    # above keeps the UX check.
    assert "voyage-4-lite" in rendered["initialCopy"]
    recommended_rerank = run_tsx_json(
        "import { RECOMMENDED_VOYAGE_RERANK_MODEL "
        "} from './site/src/components/configurator/index.ts';\n"
        "console.log(JSON.stringify(RECOMMENDED_VOYAGE_RERANK_MODEL));"
    )
    assert recommended_rerank in rendered["initialCopy"]
    assert rendered["initialOpenReveals"] == 0
    assert rendered["afterChange"]["defaultChecked"] is False
    assert rendered["afterChange"]["newChecked"] is True
    assert "qwen3-embedding" in rendered["afterChange"]["outputHtml"]
    assert "qwen3-embedding" in rendered["afterChange"]["copy"]
    assert rendered["afterChange"]["outputHtml"] != rendered["outputBefore"]
    assert "qwen3-embedding model</a></li>" in rendered["afterChange"]["requirements"]
    assert "VoyageAI API key" not in rendered["afterChange"]["requirements"]
    assert rendered["afterChange"]["openRow"] == "retrieval"
    assert rendered["afterChange"]["checkedRowsPerStage"] == [1, 1, 1]


def test_configurator_provider_search_filters_options(built_site) -> None:
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + """
// Real markup ships provider search for the research role.
const section = window.document.querySelector('.configurator');
const filterInput = section.querySelector('[data-provider-search="research"]');
const options = () => [...section.querySelectorAll('[data-provider-option="research"]')];
const groups = () => [...section.querySelectorAll('[data-provider-group="research"]')];
const status = () => section.querySelector('[data-search-status="research"]').textContent;
const type = (value) => {
  filterInput.value = value;
  filterInput.dispatchEvent(new window.Event('input'));
};

const before = {
  total: options().length,
  hidden: options().filter((option) => option.hidden).length,
};
// The checked row stays visible: it owns the reveal (and, on retrieval, the
// reranker editor and its error), so a filter must never hide the user's own pick.
const openRow = () =>
  section.querySelector('[data-research]:checked').closest('[data-provider-option]');
type('ollama');
const visibleRows = options().filter((option) => !option.hidden);
const checkedRow = openRow();
const filtered = {
  checkedVisible: !checkedRow.hidden,
  nonCheckedMatch: visibleRows
    .filter((option) => option !== checkedRow)
    .every((option) => (option.dataset.searchText || '').includes('ollama')),
  visible: visibleRows.length,
  matching: options()
    .filter((option) => (option.dataset.searchText || '').includes('ollama')).length,
  visibleGroups: groups().filter((group) => !group.hidden).length,
  groupsWithVisible: groups()
    .filter((group) => group.querySelector('[data-provider-option]:not([hidden])')).length,
  status: status(),
  openRowHidden: checkedRow.hidden,
  revealTravelsWithTheRow: checkedRow.contains(checkedRow.querySelector('.option-reveal')),
  revealedRows: options().filter((option) => option.querySelector('.option-reveal')).length,
  strayReveals: [...section.querySelectorAll('[data-provider-list="research"] .option-reveal')]
    .filter((reveal) => !reveal.closest('[data-provider-option="research"]')).length,
};
// A query that matches nothing leaves only the checked row visible, and the
// status must announce no matches rather than counting that forced row.
type('no-such-provider');
const noMatch = {
  status: status(),
  checkedVisible: !openRow().hidden,
  visible: options().filter((option) => !option.hidden).length,
};
type('');
const cleared = {
  visible: options().filter((option) => !option.hidden).length,
  groupHidden: groups().map((group) => group.hidden),
  status: status(),
  openRowHidden: openRow().hidden,
};
console.log(JSON.stringify({ before, filtered, noMatch, cleared }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["before"]["hidden"] == 0
    assert rendered["filtered"]["checkedVisible"] is True
    assert rendered["filtered"]["nonCheckedMatch"] is True
    assert rendered["filtered"]["visible"] >= 2
    assert (
        rendered["filtered"]["visibleGroups"]
        == rendered["filtered"]["groupsWithVisible"]
    )
    visible = rendered["filtered"]["visible"]
    # The count reports query matches: the forced-visible checked row is not one.
    matches = rendered["filtered"]["matching"]
    assert matches <= visible
    assert rendered["filtered"]["status"] == (
        f"{matches} {'result' if matches == 1 else 'results'}"
    )
    assert rendered["noMatch"] == {
        "status": "No providers found",
        "checkedVisible": True,
        "visible": 1,
    }
    assert rendered["filtered"]["openRowHidden"] is False
    assert rendered["filtered"]["revealTravelsWithTheRow"] is True
    assert rendered["filtered"]["revealedRows"] == rendered["before"]["total"]
    assert rendered["filtered"]["strayReveals"] == 0
    assert rendered["cleared"]["visible"] == rendered["before"]["total"]
    assert rendered["cleared"]["groupHidden"] == [False, False, False]
    assert rendered["cleared"]["status"] == f"{rendered['before']['total']} results"
    assert rendered["cleared"]["openRowHidden"] is False


def test_configurator_filter_keeps_checked_reranker_error_visible(built_site) -> None:
    """A filter must not hide the checked row's reranker error and fields.

    The checked retrieval row owns the reranker editor. If a filter hides that
    row, the copy button stays disabled with no visible reason while the page
    still emits the checked provider's config.
    """
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + """
const section = window.document.querySelector('.configurator');
const q = (selector) => section.querySelector(selector);
const filter = q('[data-provider-search="retrieval"]');
const type = (value) => {
  filter.value = value;
  filter.dispatchEvent(new window.Event('input'));
};

q('[data-retrieval="voyageai"]').click();
const url = q('[data-rerank-url]');
const format = q('[data-rerank-format]');
url.value = 'ftp://bad';
format.value = 'tei';
format.dispatchEvent(new window.Event('change'));
const before = {
  errorHidden: q('[data-rerank-url-error]').hasAttribute('hidden'),
  copyDisabled: q('#config-copy-btn').disabled,
};
type('ollama');
const checked = q('[data-retrieval]:checked').closest('.provider-option');
const after = {
  checkedVisible: !checked.hidden,
  errorHidden: q('[data-rerank-url-error]').hasAttribute('hidden'),
  errorInCheckedRow: checked.contains(q('#rerank-url-error')),
  copyDisabled: q('#config-copy-btn').disabled,
  configStillEmitsChecked: q('#config-output').textContent.includes('voyage'),
};
console.log(JSON.stringify({ before, after }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["before"]["errorHidden"] is False
    assert rendered["before"]["copyDisabled"] is True
    assert rendered["after"]["checkedVisible"] is True
    assert rendered["after"]["errorHidden"] is False
    assert rendered["after"]["errorInCheckedRow"] is True
    assert rendered["after"]["copyDisabled"] is True
    assert rendered["after"]["configStillEmitsChecked"] is True


def test_configurator_platform_selection_persists_and_updates_code_blocks(
    built_site,
) -> None:
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + """
const pills = () => [...window.document.querySelectorAll('[data-platform-option]')];
const codeBlocks = [...window.document.querySelectorAll('[data-platform-code]')];
const copy = () =>
  window.document.querySelector('#config-copy-btn').getAttribute('data-copy');

// Tabs with real tabpanels report aria-selected; single-panel switchers
// report aria-pressed (no dangling aria-controls).
const stateAttr = (pill) =>
  pill.closest('[data-platform-mode]').dataset.platformMode === 'tabs'
    ? 'aria-selected'
    : 'aria-pressed';

const beforeClick = {
  posixHidden: codeBlocks[0].hidden,
  powershellHidden: codeBlocks[1].hidden,
  copy: copy(),
  switcherControls: pills()
    .filter((pill) => stateAttr(pill) === 'aria-pressed')
    .map((pill) => pill.getAttribute('aria-controls')),
};

window.document.querySelector('[data-platform-option="powershell"]').click();

const afterClick = {
  stored: window.localStorage.getItem('chunkhound:platform'),
  ariaState: pills().map(
    (pill) => `${pill.dataset.platformOption}:${pill.getAttribute(stateAttr(pill))}`,
  ),
  posixHidden: codeBlocks[0].hidden,
  powershellHidden: codeBlocks[1].hidden,
  copy: copy(),
};

console.log(JSON.stringify({ beforeClick, afterClick }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["beforeClick"]["posixHidden"] is False
    assert rendered["beforeClick"]["powershellHidden"] is True
    assert "cat > .chunkhound.json" in rendered["beforeClick"]["copy"]
    assert rendered["beforeClick"]["switcherControls"] == [None, None]
    assert rendered["afterClick"]["stored"] == "powershell"
    assert rendered["afterClick"]["ariaState"] == [
        "posix:false",
        "powershell:true",
        "posix:false",
        "powershell:true",
    ]
    assert rendered["afterClick"]["posixHidden"] is True
    assert rendered["afterClick"]["powershellHidden"] is False
    assert "Set-Content -Path '.chunkhound.json'" in rendered["afterClick"]["copy"]


def test_configurator_layer_pickers_keep_one_open(built_site) -> None:
    """Layer triggers are an always-open accordion: retrieval ships open, a
    click switches the open picker without ever closing all of them, and Escape
    returns focus to the active trigger without collapsing it."""
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + """
const section = window.document.querySelector('.configurator');
const q = (selector) => section.querySelector(selector);
const triggers = [...section.querySelectorAll('[data-stage-trigger]')];
const ids = triggers.map((trigger) => trigger.dataset.stageTrigger);
const triggerById = (id) => q(`[data-stage-trigger="${id}"]`);
const pickerById = (id) => q(`#picker-${id}`);
const snapshot = () => ({
  expanded: ids.filter((id) =>
    triggerById(id).getAttribute('aria-expanded') === 'true'
  ),
  activeTrigger: window.document.activeElement?.dataset?.stageTrigger ?? null,
});

const controlsMatch = triggers.map((trigger) => ({
  controls: trigger.getAttribute('aria-controls'),
  exists: !!pickerById(trigger.dataset.stageTrigger),
}));
const initial = snapshot();

triggerById('research').click();
const afterOpenResearch = snapshot();

triggerById('agent').click();
const afterOpenAgent = snapshot();

triggerById('agent').click();
const afterReclickAgent = snapshot();

triggerById('retrieval').click();
const search = pickerById('retrieval').querySelector('[data-provider-search]');
search.focus();
search.dispatchEvent(new window.KeyboardEvent('keydown', {
  key: 'Escape', bubbles: true, cancelable: true,
}));
const afterEscape = snapshot();

// The collapsed trigger mirrors the current pick and its recommended badge.
const triggerSummary = (id) => ({
  value: triggerById(id).querySelector('[data-layer-value]').textContent,
  recommended: !triggerById(id).querySelector('[data-layer-badge]').hidden,
});
const initialSummary = ids.map(triggerSummary);
q('[data-retrieval="ollama-embed"]').click();
q('[data-research="anthropic"]').click();
const selectedSummary = ids.map(triggerSummary);

console.log(JSON.stringify({
  ids, controlsMatch, initial, afterOpenResearch, afterOpenAgent,
  afterReclickAgent, afterEscape, initialSummary, selectedSummary,
}));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["ids"] == ["retrieval", "research", "agent"]
    assert rendered["controlsMatch"] == [
        {"controls": "picker-retrieval", "exists": True},
        {"controls": "picker-research", "exists": True},
        {"controls": "picker-agent", "exists": True},
    ]
    assert rendered["initial"] == {
        "expanded": ["retrieval"],
        "activeTrigger": None,
    }
    assert rendered["afterOpenResearch"] == {
        "expanded": ["research"],
        "activeTrigger": None,
    }
    assert rendered["afterOpenAgent"] == {
        "expanded": ["agent"],
        "activeTrigger": None,
    }
    assert rendered["afterReclickAgent"] == {
        "expanded": ["agent"],
        "activeTrigger": None,
    }
    assert rendered["afterEscape"] == {
        "expanded": ["retrieval"],
        "activeTrigger": "retrieval",
    }
    assert rendered["initialSummary"] == [
        {"value": "VoyageAI", "recommended": True},
        {"value": "Vercel AI Gateway", "recommended": False},
        {"value": "Pi", "recommended": False},
    ]
    assert rendered["selectedSummary"] == [
        {"value": "Ollama", "recommended": False},
        {"value": "Anthropic", "recommended": False},
        {"value": "Pi", "recommended": False},
    ]


def test_a_pick_lands_in_the_terminal_and_the_copy_at_once(
    built_site,
) -> None:
    """One pick, one state update - nothing waits on presentation.

    The reveal is CSS (`:has(input:checked)`), so a pick must land the radio,
    the generated commands and the copy payload in the same tick as `change`,
    with or without reduced motion and before any frame is flushed. A row that
    opens while the terminal still describes the previous provider lets a
    visitor copy the wrong setup.
    """
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
// Per pass: role, picked id, what proves the pick in the commands, and what
// proves the previous pick is gone. Two passes because re-picking an
// already-checked radio fires no `change`.
const picksFor = (retrieval, research, agent) => [
  ['retrieval', retrieval[0], retrieval[1], 'voyage-4-lite'],
  ['research', research[0], research[1], 'deepseek/deepseek-v4.1-flash'],
  ['agent', agent[0], agent[1], '.pi/mcp.json'],
];
const snapshot = (role) => ({
  terminal: q('#config-output').textContent,
  copy: q('#config-copy-btn').getAttribute('data-copy'),
  row: optionName(role),
  reveal: checkedRow(role).querySelector('[data-option-requirements]').dataset
    .optionRequirements,
});
const pickAll = (picks) =>
  picks.map(([role, id, marker, stale]) => {
    choose(`data-${role}`, id);
    const sameTick = snapshot(role);
    // Whatever the reveal still has queued must be able to change nothing:
    // the state was already final when the tick ended.
    globalThis.flushRaf?.();
    const afterFrame = snapshot(role);
    return {
      role,
      id,
      marker,
      inTerminal: sameTick.terminal.includes(marker),
      inCopy: sameTick.copy.includes(marker),
      staleGone: !sameTick.copy.includes(stale),
      revealIsTheCheckedRow: sameTick.reveal === id,
      deferredWorkChangedAnything:
        JSON.stringify(sameTick) !== JSON.stringify(afterFrame),
    };
  });

const motion = pickAll(picksFor(
  ['ollama-embed', 'qwen3-embedding'],
  ['ollama-llm', 'qwen3-coder:30b'],
  ['codex', 'codex mcp add ChunkHound'],
));
setReducedMotion(true);
const reduced = pickAll(picksFor(
  ['openai-embed', 'text-embedding-3-small'],
  ['anthropic', '"provider": "anthropic"'],
  ['cursor', '.cursor/mcp.json'],
));
setReducedMotion(false);
console.log(JSON.stringify({ motion, reduced }));
"""
    )
    rendered = run_tsx_json(script)

    for result in [*rendered["motion"], *rendered["reduced"]]:
        stage = f"{result['role']} -> {result['id']}"
        assert result["inTerminal"], f"{stage}: the terminal describes another pick"
        assert result["inCopy"], f"{stage}: the copy payload describes another pick"
        assert result["staleGone"], (
            f"{stage}: the copied setup carries the previous pick"
        )
        assert result["revealIsTheCheckedRow"], (
            f"{stage}: the open reveal describes a different row"
        )
        assert result["deferredWorkChangedAnything"] is False, (
            f"{stage}: part of the pick was deferred out of the tick"
        )


def test_rerank_format_options_follow_the_selected_preset(
    built_site, clean_environment
) -> None:
    """The select must not advertise a format the preset's provider cannot run.

    openai-embed runs through OpenAIEmbeddingProvider, which implements only
    TEI and Cohere; offering Voyage would emit a config that fails at rerank
    time, so the option is hidden and any forced pick is dropped.
    """
    script = (
        browser_dom(dist_body(_GETTING_STARTED))
        + _INIT
        + _SELECTORS
        + """
const formatSelect = q('[data-rerank-format]');
const visibleFormats = () =>
  [...formatSelect.options]
    .filter((option) => option.value && !option.hidden)
    .map((option) => option.value);
const voyageHintHidden = () =>
  q('[data-rerank-voyage-hint]').hasAttribute('hidden');

choose('data-retrieval', 'openai-embed');
// Force the hidden value as a programmatic caller would, then repaint.
rerankFormat.value = 'voyage';
rerankFormat.dispatchEvent(new window.Event('change'));
const copy = q('#config-copy-btn').getAttribute('data-copy') ?? '';
const openai = {
  formats: visibleFormats(),
  voyageHidden: formatSelect.querySelector('option[value="voyage"]').hidden,
  voyageHintHidden: voyageHintHidden(),
  selected: rerankFormat.value,
  copyHasVoyage: copy.includes('"rerank_format": "voyage"'),
};

choose('data-retrieval', 'voyageai');
rerankFormat.value = 'voyage';
rerankFormat.dispatchEvent(new window.Event('change'));
rerankUrl.value = 'https://reranker.example.com/rerank';
rerankUrl.dispatchEvent(new window.Event('input'));
rerankModel.value = 'rerank-3-lite';
rerankModel.dispatchEvent(new window.Event('input'));
const copyButton = q('#config-copy-btn');
const voyageai = {
  formats: visibleFormats(),
  voyageHintHidden: voyageHintHidden(),
  voyageDisabled: formatSelect.querySelector('option[value="voyage"]').disabled,
  selected: rerankFormat.value,
  copyDisabled: copyButton.disabled,
  copy: copyButton.getAttribute('data-copy'),
};

console.log(JSON.stringify({ openai, voyageai }));
"""
    )
    rendered = run_tsx_json(script)

    assert rendered["openai"]["formats"] == ["tei", "cohere"]
    assert rendered["openai"]["voyageHidden"] is True
    assert rendered["openai"]["voyageHintHidden"] is True
    # The unsupported pick is dropped, so no emitted config can carry it.
    assert rendered["openai"]["selected"] == ""
    assert rendered["openai"]["copyHasVoyage"] is False
    assert "voyage" in rendered["voyageai"]["formats"]
    assert rendered["voyageai"]["voyageHintHidden"] is False
    assert rendered["voyageai"]["voyageDisabled"] is False
    assert rendered["voyageai"]["selected"] == "voyage"
    assert rendered["voyageai"]["copyDisabled"] is False
    command = rendered["voyageai"]["copy"]
    payload, _ = json.JSONDecoder().raw_decode(command[command.index("{") :])
    embedding = EmbeddingConfig(**payload["embedding"])
    assert embedding.provider == "voyageai"
    assert embedding.rerank_format == "voyage"
    assert embedding.rerank_url == "https://reranker.example.com/rerank"
    assert embedding.rerank_model == "rerank-3-lite"
