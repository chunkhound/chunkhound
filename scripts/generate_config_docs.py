"""Render the configuration option tables into the docs page.

WHY: option names, types, defaults, and descriptions already live on the config
models. Hand-copying them into the docs let the two drift. The hand-written
prose stays in ``site/src/content-src/configuration.template.md``; this script
fills its ``{{CONFIG_TABLE:<key>}}`` slots from the models and writes the
gitignored ``site/src/pages/docs/configuration.md``.

Rules, all enforced here:
- A field is documented if it has a ``description``, or it is listed in
  ``DOCUMENTED_WITHOUT_DESCRIPTION``.
- A field may carry a longer doc-only note in ``json_schema_extra={"docs": ...}``.
  The table uses that note when present, so the short ``description`` stays
  the text the code shows, and the docs keep the full wording.
- A field with no description that is not listed is an error. A new field
  cannot go undocumented silently.
- Fields in ``PRIVATE_FIELDS`` are never documented.
- Defaults that depend on the machine or on factories are pinned in
  ``DEFAULT_OVERRIDES`` so the page never shows a build-machine value.

    uv run python scripts/generate_config_docs.py
"""

from __future__ import annotations

import pathlib
import re
import sys
import types
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.core.config.embedding_config import EmbeddingConfig
from chunkhound.core.config.hub_config import HubConfig
from chunkhound.core.config.indexing_config import IndexingConfig
from chunkhound.core.config.llm_config import REMOVED_PROVIDERS, LLMConfig
from chunkhound.core.config.research_config import ResearchConfig
from chunkhound.core.config.websearch_config import WebSearchConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "site" / "src" / "content-src" / "configuration.template.md"
OUTPUT_PATH = REPO_ROOT / "site" / "src" / "pages" / "docs" / "configuration.md"

SLOT = re.compile(r"\{\{CONFIG_TABLE:(\w+)\}\}")


@dataclass(frozen=True)
class Section:
    key: str
    model: type[BaseModel]
    env_prefix: str | None = None


SECTIONS: dict[str, Section] = {
    s.key: s
    for s in (
        Section("indexing", IndexingConfig),
        Section("database", DatabaseConfig),
        Section("embedding", EmbeddingConfig),
        Section("llm", LLMConfig),
        Section("research", ResearchConfig, env_prefix="CHUNKHOUND_RESEARCH_"),
        Section("websearch", WebSearchConfig, env_prefix="CHUNKHOUND_WEBSEARCH_"),
        Section("hub", HubConfig),
    )
}

# Fields that are user-facing but have no Field(description=...) in code.
# Currently empty; kept as the place to register one if it appears.
DOCUMENTED_WITHOUT_DESCRIPTION: dict[tuple[str, str], str] = {}

# Internal plumbing, never shown to users.
PRIVATE_FIELDS: set[tuple[str, str]] = {
    ("indexing", "exclude_sentinel"),
    ("indexing", "exclude_user_supplied"),
}

# Defaults that depend on the build machine or a factory. The page shows these
# pinned text values instead of whatever the generating machine computes.
DEFAULT_OVERRIDES: dict[tuple[str, str], str] = {
    ("indexing", "realtime_backend"): "*platform-dependent*",
    ("indexing", "include"): "*built-in list*",
    ("indexing", "exclude"): "*built-in list*",
    ("llm", "utility_model"): "*provider default*",
    ("llm", "synthesis_model"): "*provider default*",
}


def _escape(text: str) -> str:
    """Pipes split Markdown table cells, so they must be escaped."""
    return text.replace("|", "\\|")


def _unwrap_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _render_type(annotation: Any) -> str:
    annotation = _unwrap_optional(annotation)
    origin = get_origin(annotation)
    if origin is Literal:
        # Values the runtime rejects (REMOVED_PROVIDERS) stay in the Literal for
        # migration handling, but must not be advertised as choices.
        values = [v for v in get_args(annotation) if v not in REMOVED_PROVIDERS]
        return " \\| ".join(f'`"{value}"`' for value in values)
    if origin is list:
        return "`string[]`"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return "`object`"
    if isinstance(annotation, type):
        name = annotation.__name__
        mapping = {"bool": "`boolean`", "int": "`number`", "float": "`number`"}
        if name in mapping:
            return mapping[name]
        if name in ("str", "Path", "PurePath", "SecretStr"):
            return "`string`"
    return f"`{_escape(str(annotation))}`"


def _render_default(section: str, name: str, field: Any) -> str:
    if (section, name) in DEFAULT_OVERRIDES:
        return DEFAULT_OVERRIDES[(section, name)]
    if field.default_factory is not None:
        return "*built-in*"
    value = field.default
    if value is PydanticUndefined:
        return "*required*"
    if value is None:
        return "`null`"
    if isinstance(value, str):
        return "*provider default*" if value == "" else f'`"{value}"`'
    if isinstance(value, bool):
        return "`true`" if value else "`false`"
    return f"`{value}`"


def _description(section: str, name: str, field: Any) -> str | None:
    """Return the table description, or None when the field is not documented."""
    if (section, name) in PRIVATE_FIELDS:
        return None
    docs_note = (field.json_schema_extra or {}).get("docs")
    if docs_note:
        return str(docs_note)
    if field.description:
        return str(field.description)
    if (section, name) in DOCUMENTED_WITHOUT_DESCRIPTION:
        return DOCUMENTED_WITHOUT_DESCRIPTION[(section, name)]
    raise SystemExit(
        f"{section}.{name} has no description. Add Field(description=...), "
        f"or list it in DOCUMENTED_WITHOUT_DESCRIPTION / PRIVATE_FIELDS."
    )


def _render_table(section: Section) -> str:
    headers = ["Option", "Type", "Default"]
    if section.env_prefix:
        headers.append("Env Var")
    headers.append("Description")
    rows = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for name, field in section.model.model_fields.items():
        description = _description(section.key, name, field)
        if description is None:
            continue
        cells = [
            f"`{name}`",
            _render_type(field.annotation),
            _render_default(section.key, name, field),
        ]
        if section.env_prefix:
            cells.append(f"`{section.env_prefix}{name.upper()}`")
        cells.append(_escape(description))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render_page(template: str) -> str:
    """Replace every slot. Unknown or unused slots are errors."""
    used = SLOT.findall(template)
    unknown = sorted(set(used) - set(SECTIONS))
    if unknown:
        raise SystemExit(f"Unknown config table slot(s): {unknown}")
    missing = sorted(set(SECTIONS) - set(used))
    if missing:
        raise SystemExit(f"Template is missing slot(s): {missing}")
    return SLOT.sub(lambda m: _render_table(SECTIONS[m.group(1)]), template)


def main() -> int:
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    OUTPUT_PATH.write_text(render_page(template), encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
