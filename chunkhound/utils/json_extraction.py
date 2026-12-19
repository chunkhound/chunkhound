"""Shared utilities for extracting JSON from LLM responses."""

import json
import re
from typing import Any

from jsonschema import FormatChecker
from jsonschema.exceptions import ValidationError
from jsonschema.validators import validator_for

_LEADING_THINK_BLOCKS_PATTERN = re.compile(
    r"^\s*(?:<think(?:ing)?>.*?</think(?:ing)?>\s*)+",
    re.DOTALL | re.IGNORECASE,
)
_LEADING_UNCLOSED_THINK_PATTERN = re.compile(
    r"^\s*<think(?:ing)?>.*$",
    re.DOTALL | re.IGNORECASE,
)
_CODE_BLOCK_PATTERN = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?```",
    re.DOTALL | re.IGNORECASE,
)
_ANY_CODE_BLOCK_PATTERN = re.compile(
    r"```[^\n]*\n?.*?```",
    re.DOTALL,
)


def _strip_leading_reasoning_blocks(content: str) -> str:
    """Strip leading ``<think>...</think>`` reasoning traces outside JSON payloads."""
    stripped = _LEADING_THINK_BLOCKS_PATTERN.sub("", content)
    if _LEADING_UNCLOSED_THINK_PATTERN.match(stripped):
        return ""
    return stripped


def extract_json_from_response(content: str) -> str:
    """Extract JSON from response, handling reasoning blocks and markdown code fences.

    Handles multiple patterns:
    - Raw JSON (no code blocks)
    - Leading ``<think>...</think>`` / ``<thinking>...</thinking>`` blocks
    - JSON in ```` ```json ```` (case-insensitive) or generic ```` ``` ```` code blocks
    - Multiple code blocks (takes the first valid JSON block)

    Args:
        content: Response content potentially containing JSON

    Returns:
        Extracted JSON string

    Raises:
        ValueError: If no valid JSON content can be extracted
    """
    cleaned = _strip_leading_reasoning_blocks(content)
    matches = _CODE_BLOCK_PATTERN.findall(cleaned)

    for match in matches:
        candidate = match.strip()
        if not candidate:
            continue
        try:
            json.loads(candidate)
            return candidate  # type: ignore[no-any-return]
        except json.JSONDecodeError:
            continue

    json_content = cleaned.strip()
    if not json_content:
        raise ValueError("No JSON content found in response")

    return json_content


def _extract_balanced_top_level_json(content: str) -> tuple[bool, Any]:
    """Scan prose-wrapped text for a single unambiguous top-level JSON value.

    Only attempts ``JSONDecoder.raw_decode`` at nesting depth 0 so a truncated
    outer JSON object (e.g. ``{"outer": {"inner": 1}``) never falsely extracts
    an inner sub-object.
    """
    without_fences = _ANY_CODE_BLOCK_PATTERN.sub("", content)
    decoder = json.JSONDecoder()
    candidates: list[Any] = []
    in_string = False
    escaped = False
    depth = 0
    idx = 0
    length = len(without_fences)

    while idx < length:
        ch = without_fences[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue

        if depth > 0 and ch == '"':
            in_string = True
            idx += 1
            continue

        if ch in "{[":
            if depth == 0:
                try:
                    parsed, end_idx = decoder.raw_decode(without_fences, idx)
                except json.JSONDecodeError:
                    depth += 1
                    idx += 1
                    continue
                candidates.append(parsed)
                idx = end_idx
                continue
            depth += 1
        elif ch in "}]" and depth > 0:
            depth -= 1

        idx += 1

    if len(candidates) == 1:
        return True, candidates[0]
    return False, None


def _extract_and_parse_json(content: str) -> Any:
    """Extract and parse JSON from response, returning a Python object."""
    extracted = extract_json_from_response(content)
    try:
        return json.loads(extracted)
    except json.JSONDecodeError as first_error:
        found, parsed = _extract_balanced_top_level_json(extracted)
        if found:
            return parsed
        raise first_error


def build_schema_system_instruction(json_schema: dict[str, Any]) -> str:
    """Build a system-prompt instruction that injects a JSON schema.

    Used as a fallback when the LLM API does not support native
    ``response_format`` with ``type: "json_schema"``.

    Args:
        json_schema: JSON Schema dictionary describing the expected output

    Returns:
        Instruction string to append to the system prompt
    """
    schema_text = json.dumps(json_schema, indent=2)
    return (
        "You must respond with valid JSON that conforms to this "
        f"schema:\n{schema_text}\n\n"
        "Respond with JSON only. No additional text, "
        "no markdown formatting."
    )


def parse_and_validate_structured_json(
    content: str, json_schema: dict[str, Any]
) -> dict[str, Any]:
    """Parse and validate structured JSON output against a schema.

    Args:
        content: Raw response content potentially containing JSON
        json_schema: JSON Schema describing the expected output

    Returns:
        Parsed JSON object

    Raises:
        json.JSONDecodeError: If the extracted content is not valid JSON
        ValueError: If the parsed JSON does not conform to the schema
    """
    parsed = _extract_and_parse_json(content)

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")

    validator_cls = validator_for(json_schema)
    validator = validator_cls(json_schema, format_checker=FormatChecker())
    try:
        validator.validate(parsed)
    except ValidationError as exc:
        error_path = ".".join(str(part) for part in exc.absolute_path)
        location = f" at {error_path}" if error_path else ""
        raise ValueError(
            f"Structured output schema validation failed{location}: {exc.message}"
        ) from exc

    return parsed
