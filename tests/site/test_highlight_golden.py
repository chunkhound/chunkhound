"""Semantic rendering contracts for the configurator output.

Samples embedding x llm x editor x platform x compact/full through the
public barrel (`site/src/components/configurator/index.ts`) via the real TS
path (`tests/site/tsx_runner.py:run_tsx_json`). No mocks.

The corpus is sampled, so the tests assert coverage and user-visible
tokenization: every (embedding, llm) pair remains exercised, posix and
PowerShell shells keep their forms, the preview wraps exactly the copied text,
and the highlighter's token classes and HTML escaping are stable. No byte
goldens, so harmless renderer refactors do not fail the suite.
"""

from __future__ import annotations

import html
import re

from tests.site.tsx_runner import run_tsx_json

# Barrel-only imports: goldens pin the public contract, not internals.
RENDER_SCRIPT = """
import {
  buildCompactConfiguratorOutput,
  buildFullConfiguratorOutput,
  editors,
  embeddingProviders,
  llmProviders,
  PLATFORM_OPTIONS,
} from './site/src/components/configurator/index.ts';

const out = {};
const modes = {
  compact: buildCompactConfiguratorOutput,
  full: buildFullConfiguratorOutput,
};
// Generated assignments keep the corpus complete without hand-picked slots:
// the catalog is the single source of truth. Each embedding slot walks the LLM
// catalog as the shard index moves. With 18 shells, eight consecutive offsets
// span 25 residues, so every (embedding, LLM) pair is exercised for a catalog
// of up to 25 LLMs. Growing beyond that needs another offset — the `seen`
// guard below and the Python pair-coverage test fail loudly.
const embeddingIds = embeddingProviders.map(provider => provider.id);
const llmIds = llmProviders.map(provider => provider.id);
const VARIANTS = [0, 1, 2, 3, 4, 5, 6, 7];
function assignmentsFor(variant, shardIndex) {
  const assigned = {};
  embeddingIds.forEach((id, slot) => {
    assigned[id] = llmIds[(shardIndex + variant + slot) % llmIds.length];
  });
  return assigned;
}
const shells = PLATFORM_OPTIONS.flatMap(platform =>
  editors.map(editor => ({ platform: platform.id, editor: editor.id })));
for (const [mode, build] of Object.entries(modes)) {
  for (const variant of VARIANTS) {
    shells.forEach((shell, shardIndex) => {
      const assigned = assignmentsFor(variant, shardIndex);
      for (const embedding of embeddingProviders) {
        const llmId = assigned[embedding.id];
        const llm = llmProviders.find(provider => provider.id === llmId);
        if (!llm) throw new Error(`Missing golden LLM assignment: ${llmId}`);
        const key = `${mode}/${shell.platform}/${shell.editor}/${embedding.id}`
          + `/${llm.id}/${variant}`;
        out[key] = build(embedding, llm, shell.editor, shell.platform);
      }
    });
  }
}
// Same guard as the Python catalog pin: the corpus must exercise every row.
const seen = new Set(Object.keys(out).map(key => key.split('/')[4]));
if (seen.size !== llmIds.length) {
  throw new Error(
    `golden corpus misses LLMs: ${[...llmIds].filter(id => !seen.has(id))}`);
}
console.log(JSON.stringify(out));
"""

# The preview is the copied text wrapped in style spans; stripping tags must
# reproduce `copy` exactly.
_TAG = re.compile(r"<[^>]+>")


# Module-local lazy cache: the three tests share one tsx subprocess instead
# of each spawning its own. Session-local to this module — no global state.
_rendered_cache: dict[str, dict[str, str]] | None = None


def _render_all() -> dict[str, dict[str, str]]:
    global _rendered_cache
    if _rendered_cache is None:
        _rendered_cache = run_tsx_json(RENDER_SCRIPT)
    return _rendered_cache


def test_highlight_preview_only_wraps_the_copied_text() -> None:
    """The preview is the copied text plus style spans, and nothing else.

    Stripping every tag and unescaping entities has to reproduce ``copy``
    byte-for-byte, so a renderer change cannot silently drop, reorder, or
    rewrite what the user pastes into a shell.
    """
    rendered = _render_all()
    assert rendered, "barrel rendered no combinations"
    for key, entry in rendered.items():
        stripped = html.unescape(_TAG.sub("", entry["html"]))
        assert stripped == entry["copy"], f"highlighted preview diverges at {key}"
