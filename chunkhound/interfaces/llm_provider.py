"""LLM Provider Interface for ChunkHound deep research."""

import copy
import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from jsonschema import FormatChecker
from jsonschema.validators import validator_for
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


_SCHEMA_DICT_KEYS = ("$defs", "definitions", "properties")
_SCHEMA_LIST_KEYS = ("anyOf", "oneOf", "prefixItems")
_STRICT_UNSUPPORTED_KEYWORDS = frozenset(
    {"minItems", "maxItems", "minimum", "maximum"}
)

# Bounded LRU dedupe cache so repeated requests with non-false
# additionalProperties do not spam ERROR/WARNING logs on every call.
_LOGGED_ADDITIONAL_PROPERTIES: OrderedDict[tuple[str, str], None] = OrderedDict()
_MAX_ADDITIONAL_PROPERTIES_LOG_CACHE = 64


def _has_non_null_default(schema: dict[str, Any]) -> bool:
    """Return True when a schema node declares a non-null JSON Schema default."""
    return "default" in schema and schema["default"] is not None


def _resolve_schema_ref(
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Resolve local ``#/$defs/...`` or ``#/definitions/...`` references."""
    current = schema
    ref = current.get("$ref")
    while isinstance(ref, str):
        if ref in seen_refs:
            return current
        target: Any = None
        for prefix, container_key in (
            ("#/$defs/", "$defs"),
            ("#/definitions/", "definitions"),
        ):
            if ref.startswith(prefix):
                container = root_schema.get(container_key)
                if isinstance(container, dict):
                    target = container.get(ref[len(prefix) :])
                break
        if not isinstance(target, dict):
            return current
        seen_refs = seen_refs | {ref}
        current = target
        ref = current.get("$ref")
    return current


def _is_schema_nullable(
    schema: dict[str, Any],
    root_schema: dict[str, Any] | None = None,
    seen_refs: frozenset[str] = frozenset(),
) -> bool:
    """Return True when a JSON schema node already accepts null."""
    if root_schema is not None:
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in seen_refs:
            resolved = _resolve_schema_ref(schema, root_schema, seen_refs)
            if resolved is not schema:
                return _is_schema_nullable(resolved, root_schema, seen_refs | {ref})
    if "enum" in schema and isinstance(schema["enum"], list):
        return None in schema["enum"]
    if "const" in schema:
        return schema["const"] is None
    schema_type = schema.get("type")
    type_allows_null = schema_type == "null" or (
        isinstance(schema_type, list) and "null" in schema_type
    )
    if type_allows_null:
        return True
    if schema_type is not None:
        return False
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list):
            return any(
                isinstance(branch, dict)
                and _is_schema_nullable(branch, root_schema, seen_refs)
                for branch in branches
            )
    return False


def _branch_matches_value(
    value: Any,
    branch: dict[str, Any],
    root_schema: dict[str, Any],
    validation_root: dict[str, Any],
) -> bool:
    """Return True when ``value`` validates against ``branch`` in validation mode."""
    candidate = _normalize_schema_node(
        branch,
        root_schema=root_schema,
        require_all_properties=False,
        widen_optional_properties=True,
        log_additional_properties=False,
    )
    for defs_key in ("$defs", "definitions"):
        defs = validation_root.get(defs_key)
        if isinstance(defs, dict) and defs_key not in candidate:
            candidate[defs_key] = defs
    if "$schema" in root_schema and "$schema" not in candidate:
        candidate["$schema"] = root_schema["$schema"]
    validator_cls = validator_for(candidate)
    validator = validator_cls(candidate, format_checker=FormatChecker())
    return bool(validator.is_valid(value))


def _strip_promoted_nulls(
    value: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any] | None = None,
    validation_root: dict[str, Any] | None = None,
) -> Any:
    """Strip ``None`` for optional non-nullable properties widened by strict mode.

    OpenAI strict mode promotes every optional property into ``required`` and
    widens properties without a non-null JSON Schema ``default`` (including
    Pydantic ``Field(default_factory=...)`` fields) to nullable. Stripping
    those ``None`` entries before ``BaseModel.model_validate`` lets Pydantic
    invoke each field's ``default_factory`` instead of raising
    ``ValidationError``, while preserving explicit ``None`` for genuinely
    nullable fields and required fields.
    """
    root = schema if root_schema is None else root_schema
    node = _resolve_schema_ref(schema, root)

    def _get_validation_root() -> dict[str, Any]:
        nonlocal validation_root
        if validation_root is None:
            validation_root = _normalize_schema_node(
                root,
                root_schema=root,
                require_all_properties=False,
                widen_optional_properties=True,
                log_additional_properties=False,
            )
        return validation_root

    if isinstance(value, dict):
        if not isinstance(node.get("properties"), dict):
            for union_key in ("anyOf", "oneOf"):
                branches = node.get(union_key)
                if not isinstance(branches, list):
                    continue
                object_branches = [
                    resolved
                    for branch in branches
                    if isinstance(branch, dict)
                    and isinstance(
                        (resolved := _resolve_schema_ref(branch, root)).get(
                            "properties"
                        ),
                        dict,
                    )
                ]
                if len(object_branches) == 1:
                    node = object_branches[0]
                    break
                if len(object_branches) > 1:
                    val_root = _get_validation_root()
                    matching = [
                        branch
                        for branch in object_branches
                        if _branch_matches_value(value, branch, root, val_root)
                    ]
                    if len(matching) == 1:
                        node = matching[0]
                        break

        properties = node.get("properties")
        if not isinstance(properties, dict):
            return value
        existing_required = node.get("required")
        required = (
            {k for k in existing_required if isinstance(k, str)}
            if isinstance(existing_required, list)
            else set()
        )
        cleaned: dict[str, Any] = {}
        for prop_name, prop_value in value.items():
            prop_schema = properties.get(prop_name)
            if (
                prop_value is None
                and isinstance(prop_schema, dict)
                and prop_name not in required
                and not _has_non_null_default(prop_schema)
                and not _is_schema_nullable(prop_schema, root)
            ):
                continue
            if isinstance(prop_schema, dict):
                cleaned[prop_name] = _strip_promoted_nulls(
                    prop_value, prop_schema, root, validation_root
                )
            else:
                cleaned[prop_name] = prop_value
        return cleaned

    if isinstance(value, list):
        if "items" not in node and "prefixItems" not in node:
            for union_key in ("anyOf", "oneOf"):
                branches = node.get(union_key)
                if not isinstance(branches, list):
                    continue
                array_branches = [
                    resolved
                    for branch in branches
                    if isinstance(branch, dict)
                    and (
                        "items" in (resolved := _resolve_schema_ref(branch, root))
                        or "prefixItems" in resolved
                    )
                ]
                if len(array_branches) == 1:
                    node = array_branches[0]
                    break
                if len(array_branches) > 1:
                    val_root = _get_validation_root()
                    matching_arrays = [
                        branch
                        for branch in array_branches
                        if _branch_matches_value(value, branch, root, val_root)
                    ]
                    if len(matching_arrays) == 1:
                        node = matching_arrays[0]
                        break

        prefix_items = node.get("prefixItems")
        items = node.get("items")
        if isinstance(prefix_items, list):
            result_list: list[Any] = []
            for idx, elem in enumerate(value):
                if idx < len(prefix_items) and isinstance(prefix_items[idx], dict):
                    result_list.append(
                        _strip_promoted_nulls(
                            elem, prefix_items[idx], root, validation_root
                        )
                    )
                elif isinstance(items, dict):
                    result_list.append(
                        _strip_promoted_nulls(elem, items, root, validation_root)
                    )
                else:
                    result_list.append(elem)
            return result_list
        if isinstance(items, dict):
            return [
                _strip_promoted_nulls(elem, items, root, validation_root)
                for elem in value
            ]
        if isinstance(items, list):
            return [
                _strip_promoted_nulls(elem, items[idx], root, validation_root)
                if idx < len(items) and isinstance(items[idx], dict)
                else elem
                for idx, elem in enumerate(value)
            ]
        return value

    return value


def _make_schema_nullable(
    schema: dict[str, Any],
    root_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``schema`` that also accepts ``null``."""
    if _is_schema_nullable(schema, root_schema):
        schema_type = schema.get("type")
        type_allows_null = schema_type == "null" or (
            isinstance(schema_type, list) and "null" in schema_type
        )
        if schema_type is None or type_allows_null:
            return schema
        # Typed enum/const nodes containing None (e.g. {"type": "string",
        # "enum": ["x", None]}) still need "null" in "type" to validate null.
        updated = copy.deepcopy(schema)
        if isinstance(schema_type, str):
            updated["type"] = [schema_type, "null"]
        elif isinstance(schema_type, list):
            updated["type"] = [*schema_type, "null"]
        return updated

    updated = copy.deepcopy(schema)
    has_type = "type" in updated
    has_enum = isinstance(updated.get("enum"), list)

    if has_enum and None not in updated["enum"]:
        updated["enum"].append(None)

    if has_type:
        schema_type = updated["type"]
        if isinstance(schema_type, str):
            updated["type"] = [schema_type, "null"]
        elif isinstance(schema_type, list) and "null" not in schema_type:
            updated["type"] = [*schema_type, "null"]
        return updated

    if has_enum:
        return updated

    for union_key in ("anyOf", "oneOf"):
        if isinstance(updated.get(union_key), list):
            updated[union_key].append({"type": "null"})
            return updated

    if "$ref" in updated:
        return {"anyOf": [updated, {"type": "null"}]}

    return updated


def _log_forced_additional_properties(existing: Any) -> None:
    """Log once per distinct value (bounded) when forcing additionalProperties false."""
    if isinstance(existing, dict):
        kind = "dict"
        level = logging.ERROR
        msg = (
            "additionalProperties=%r defines a free-form map schema, which is "
            "not supported by structured outputs strict mode; forcing to false "
            "(object will only accept empty objects)"
        )
    else:
        kind = "value"
        level = logging.WARNING
        msg = (
            "additionalProperties=%r not supported by structured outputs API, "
            "forcing to false"
        )

    cache_key = (kind, repr(existing))
    if cache_key not in _LOGGED_ADDITIONAL_PROPERTIES:
        if len(_LOGGED_ADDITIONAL_PROPERTIES) >= _MAX_ADDITIONAL_PROPERTIES_LOG_CACHE:
            _LOGGED_ADDITIONAL_PROPERTIES.popitem(last=False)
        _LOGGED_ADDITIONAL_PROPERTIES[cache_key] = None
        logger.log(level, msg, existing)
        return
    _LOGGED_ADDITIONAL_PROPERTIES.move_to_end(cache_key)
    logger.debug(msg, existing)


def _dedupe_required(required: list[Any]) -> list[Any]:
    """Return ``required`` entries with duplicate strings removed in order."""
    deduped: list[Any] = []
    seen: set[str] = set()
    for prop_name in required:
        if isinstance(prop_name, str):
            if prop_name not in seen:
                deduped.append(prop_name)
                seen.add(prop_name)
        else:
            deduped.append(prop_name)
    return deduped


def _normalize_schema_node(
    schema: dict[str, Any],
    *,
    root_schema: dict[str, Any],
    require_all_properties: bool,
    widen_optional_properties: bool,
    log_additional_properties: bool = True,
) -> dict[str, Any]:
    """Recursively normalize a JSON schema node with root ``$ref`` scope."""
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if require_all_properties and key in _STRICT_UNSUPPORTED_KEYWORDS:
            continue
        if key in _SCHEMA_DICT_KEYS and isinstance(value, dict):
            result[key] = {
                entry_name: _normalize_schema_node(
                    entry_schema,
                    root_schema=root_schema,
                    require_all_properties=require_all_properties,
                    widen_optional_properties=widen_optional_properties,
                    log_additional_properties=log_additional_properties,
                )
                if isinstance(entry_schema, dict)
                else copy.deepcopy(entry_schema)
                for entry_name, entry_schema in value.items()
            }
        elif key == "items":
            if isinstance(value, dict):
                result[key] = _normalize_schema_node(
                    value,
                    root_schema=root_schema,
                    require_all_properties=require_all_properties,
                    widen_optional_properties=widen_optional_properties,
                    log_additional_properties=log_additional_properties,
                )
            elif isinstance(value, list):
                result[key] = [
                    _normalize_schema_node(
                        item,
                        root_schema=root_schema,
                        require_all_properties=require_all_properties,
                        widen_optional_properties=widen_optional_properties,
                        log_additional_properties=log_additional_properties,
                    )
                    if isinstance(item, dict)
                    else copy.deepcopy(item)
                    for item in value
                ]
            else:
                result[key] = copy.deepcopy(value)
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            result[key] = [
                _normalize_schema_node(
                    sub_schema,
                    root_schema=root_schema,
                    require_all_properties=require_all_properties,
                    widen_optional_properties=widen_optional_properties,
                    log_additional_properties=log_additional_properties,
                )
                if isinstance(sub_schema, dict)
                else copy.deepcopy(sub_schema)
                for sub_schema in value
            ]
        else:
            result[key] = copy.deepcopy(value)

    schema_type = result.get("type")
    is_object = (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
        or isinstance(result.get("properties"), dict)
    )
    if is_object:
        existing = result.get("additionalProperties")
        if (
            existing is not None
            and existing is not False
            and log_additional_properties
        ):
            _log_forced_additional_properties(existing)
        result["additionalProperties"] = False

        existing_required = result.get("required")
        properties = result.get("properties")
        if (require_all_properties or widen_optional_properties) and isinstance(
            properties, dict
        ):
            ordered_required: list[str] = []
            seen: set[str] = set()
            if isinstance(existing_required, list):
                for prop_name in existing_required:
                    if (
                        isinstance(prop_name, str)
                        and prop_name in properties
                        and prop_name not in seen
                    ):
                        ordered_required.append(prop_name)
                        seen.add(prop_name)
            updated_properties = dict(properties)
            for prop_name, prop_schema in properties.items():
                if prop_name not in seen:
                    if require_all_properties:
                        ordered_required.append(prop_name)
                    seen.add(prop_name)
                    if isinstance(prop_schema, dict) and not _has_non_null_default(
                        prop_schema
                    ):
                        updated_properties[prop_name] = _make_schema_nullable(
                            prop_schema, root_schema=root_schema
                        )
            result["properties"] = updated_properties
            if require_all_properties:
                result["required"] = ordered_required
            elif isinstance(existing_required, list):
                result["required"] = _dedupe_required(existing_required)
        elif isinstance(existing_required, list):
            result["required"] = _dedupe_required(existing_required)

    return result


def normalize_schema_for_structured_outputs(
    schema: dict[str, Any],
    *,
    require_all_properties: bool = False,
    widen_optional_properties: bool = False,
) -> dict[str, Any]:
    """Return a normalized copy of a JSON schema for structured outputs.

    Forces ``additionalProperties: false`` on object schemas (``type == "object"``,
    ``"object"`` in a ``type`` list, or a mapping-valued ``properties`` field).
    This is required by Anthropic's and OpenAI's structured outputs APIs.

    Deduplicates string entries in ``required`` in all modes while preserving
    order. When ``require_all_properties`` is true (OpenAI ``strict: true``
    wire schema), also sets each object's ``required`` array to every key in
    ``properties`` (dropping keys not in ``properties``), makes each promoted
    originally-optional property nullable if it is not already nullable and does
    not declare a non-null ``default``, and strips OpenAI-unsupported bound
    keywords (``minItems``, ``maxItems``, ``minimum``, ``maximum``). When
    ``widen_optional_properties`` is true without ``require_all_properties``
    (local response validation for strict-mode providers), widens originally-
    optional properties without a non-null ``default`` to nullable while keeping
    the caller's deduped ``required`` list and bound keywords so both promoted
    ``null`` values and omitted optional keys are accepted. Properties that were
    already in the caller's ``required`` list are never widened to nullable.

    Recurses only through shape-declaring keywords: ``$defs``, ``definitions``,
    ``properties``, ``items`` (dict or list), ``prefixItems``, ``anyOf``, and
    ``oneOf``. Constraint, condition, and composition keywords (``allOf``,
    ``contains``, ``not``, ``if``, ``then``, ``else``, ``patternProperties``,
    and ``dependentSchemas``) are deep-copied untouched to preserve schema
    semantics, including on the shared Anthropic path.

    Note:
        Free-form map schemas (dict-valued ``additionalProperties``, such as
        Pydantic ``dict[str, X]``) are unsupported by strict structured outputs
        and are collapsed to ``false`` (logged at ``ERROR`` per distinct value
        while present in a bounded LRU cache, then at ``DEBUG``). Other OpenAI
        strict-mode restrictions (root-level ``anyOf``, ``if``/``then``/``else``,
        ``patternProperties``, ``dependentSchemas``, and other unsupported
        validation keywords such as ``minLength``/``maxLength``/``pattern``/
        ``exclusiveMinimum``/``exclusiveMaximum``/``multipleOf``) are out of
        scope for this helper.

    Args:
        schema: JSON schema dictionary to normalize
        require_all_properties: When true, populate ``required`` with every key
            in ``properties``, widen promoted optional properties without a
            non-null ``default`` to nullable, and strip OpenAI-unsupported
            ``minItems``/``maxItems``/``minimum``/``maximum`` keywords
        widen_optional_properties: When true (without ``require_all_properties``),
            widen optional properties without a non-null ``default`` to nullable
            while keeping the caller's deduped ``required`` list and bounds

    Returns:
        Normalized copy of the schema
    """
    if not isinstance(schema, dict):
        return schema  # type: ignore[unreachable]  # Defensive guard for runtime

    return _normalize_schema_node(
        schema,
        root_schema=schema,
        require_all_properties=require_all_properties,
        widen_optional_properties=widen_optional_properties,
    )


@dataclass
class LLMResponse:
    """Response from LLM completion."""

    content: str
    tokens_used: int
    model: str
    finish_reason: str | None = None


class OutputLimitCapability(str, Enum):
    """Whether a provider authoritatively supports omitting its output cap."""

    SUPPORTED = "supported"
    REQUIRED = "required"
    UNKNOWN = "unknown"


class OutputLimitIntent(str, Enum):
    """Named non-numeric output-limit requests."""

    PROVIDER_MANAGED = "provider_managed"


PROVIDER_MANAGED_OUTPUT = OutputLimitIntent.PROVIDER_MANAGED


class OutputLimitDecisionKind(str, Enum):
    """Observable source of the output limit selected for one request."""

    OMIT = "omit"
    DECLARATION = "declaration"
    FALLBACK = "fallback"
    EXPLICIT = "explicit"


@dataclass(frozen=True)
class OutputLimitMetadata:
    """Provider-owned capability and raw declared-limit provenance."""

    omission: OutputLimitCapability = OutputLimitCapability.UNKNOWN
    declared_max_tokens: object = None
    declared_max_source: object = None

    def eligible_declaration(self) -> tuple[int, str] | None:
        """Return a declaration only when both value and provenance are valid."""
        if type(self.declared_max_tokens) is not int:
            return None
        if self.declared_max_tokens <= 0:
            return None
        if not isinstance(self.declared_max_source, str):
            return None
        if not self.declared_max_source.strip():
            return None
        return self.declared_max_tokens, self.declared_max_source


@dataclass(frozen=True)
class OutputLimitDecision:
    """Resolved wire-cap decision with provenance when one exists."""

    kind: OutputLimitDecisionKind
    max_tokens: int | None
    source: str | None = None


@dataclass(frozen=True)
class OutputLimitPolicy:
    """Resolve explicit or provider-managed synthesis output allowances."""

    output_limits_enabled: bool
    fallback_tokens: int
    metadata: OutputLimitMetadata

    def __post_init__(self) -> None:
        if type(self.output_limits_enabled) is not bool:
            raise ValueError("output_limits_enabled must be a boolean")
        if type(self.fallback_tokens) is not int or self.fallback_tokens <= 0:
            raise ValueError("fallback_tokens must be a positive integer")

    def resolve(self, requested: int | OutputLimitIntent) -> OutputLimitDecision:
        """Resolve a request without guessing provider/model output limits."""
        if requested is PROVIDER_MANAGED_OUTPUT:
            if self.output_limits_enabled:
                raise ValueError(
                    "provider-managed output was requested while legacy output "
                    "limits are enabled"
                )
            if self.metadata.omission is OutputLimitCapability.SUPPORTED:
                return OutputLimitDecision(OutputLimitDecisionKind.OMIT, None)
            if declaration := self.metadata.eligible_declaration():
                max_tokens, source = declaration
                return OutputLimitDecision(
                    OutputLimitDecisionKind.DECLARATION, max_tokens, source
                )
            return OutputLimitDecision(
                OutputLimitDecisionKind.FALLBACK, self.fallback_tokens
            )

        if type(requested) is not int or requested <= 0:
            raise ValueError("output allowance must be a positive integer")
        return OutputLimitDecision(OutputLimitDecisionKind.EXPLICIT, requested)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @property
    def output_limit_metadata(self) -> OutputLimitMetadata:
        """Return conservative provider-owned output-limit capabilities."""
        return OutputLimitMetadata()

    @property
    def synthesis_output_limit_policy(self) -> OutputLimitPolicy:
        """Return the immutable policy attached to this synthesis instance."""
        policy = getattr(self, "_synthesis_output_limit_policy", None)
        if policy is None:
            return OutputLimitPolicy(True, 64_000, self.output_limit_metadata)
        return policy

    def configure_synthesis_output_limit_policy(
        self, *, output_limits_enabled: bool, fallback_tokens: int
    ) -> None:
        """Attach synthesis policy using this selected provider's metadata."""
        self._synthesis_output_limit_policy = OutputLimitPolicy(
            output_limits_enabled=output_limits_enabled,
            fallback_tokens=fallback_tokens,
            metadata=self.output_limit_metadata,
        )

    def resolve_synthesis_output_limit(
        self, requested: int | OutputLimitIntent
    ) -> OutputLimitDecision:
        """Resolve one synthesis output allowance through the attached policy."""
        return self.synthesis_output_limit_policy.resolve(requested)

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name (e.g., 'openai', 'anthropic')."""
        ...

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier."""
        ...

    @property
    @abstractmethod
    def timeout(self) -> int:
        """Request timeout in seconds."""
        ...

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_completion_tokens: int | OutputLimitIntent = 4096,
        timeout: int | None = None,
    ) -> LLMResponse:
        """
        Generate a completion for the given prompt.

        Args:
            prompt: User prompt
            system: Optional system message
            max_completion_tokens: Maximum completion tokens to generate
            timeout: Optional timeout in seconds for the request

        Returns:
            LLMResponse with content and metadata

        Raises:
            RuntimeError: If the API call fails for any reason.
        """
        ...

    async def complete_structured(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        system: str | None = None,
        max_completion_tokens: int | OutputLimitIntent = 4096,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """
        Generate a structured JSON completion for the given schema.

        Implementations may use native constrained decoding or a fallback that
        injects the schema into the prompt and validates the parsed response.

        Args:
            prompt: User prompt
            json_schema: JSON Schema definition for structured output
            system: Optional system message
            max_completion_tokens: Maximum completion tokens to generate
            timeout: Optional timeout in seconds for the request

        Returns:
            Parsed JSON object accepted by the provider's structured-output path

        Raises:
            NotImplementedError: If provider doesn't support structured outputs
            RuntimeError: If the API call fails for any reason.
        """
        raise NotImplementedError(
            f"{self.name} provider does not support structured outputs"
        )

    def _normalize_typed_structured_result(
        self, result: dict[str, Any], schema: dict[str, Any]
    ) -> dict[str, Any]:
        """Hook for strict providers that promote optional fields to nullable."""
        return result

    async def complete_structured_typed(
        self,
        prompt: str,
        response_model: type[T],
        system: str | None = None,
        max_completion_tokens: int = 4096,
    ) -> T:
        """
        Generate a typed structured completion using a Pydantic model.

        This is the recommended way to use structured outputs - provides type
        safety, IDE autocomplete, automatic schema generation, and final
        Pydantic validation.

        Automatically normalizes the schema by adding 'additionalProperties: false'
        to all object types, as required by Anthropic's structured outputs API.

        Args:
            prompt: User prompt
            response_model: Pydantic model class defining the response schema
            system: Optional system message
            max_completion_tokens: Maximum completion tokens to generate

        Returns:
            Validated Pydantic model instance

        Raises:
            NotImplementedError: If provider doesn't support structured outputs
            ValidationError: If response doesn't match the schema
        """
        # Generate JSON schema from Pydantic model
        schema = response_model.model_json_schema()

        # Normalize schema: recursively add additionalProperties: false to all objects
        # This is required by Anthropic's structured outputs API for strict validation
        schema = normalize_schema_for_structured_outputs(schema)

        # Call the dict-based method
        result = await self.complete_structured(
            prompt=prompt,
            json_schema=schema,
            system=system,
            max_completion_tokens=max_completion_tokens,
        )

        # Let strict-mode providers strip promoted nulls before Pydantic validation
        # without altering validation behavior on non-strict providers.
        result = self._normalize_typed_structured_result(result, schema)

        # Validate and return typed model
        return response_model.model_validate(result)

    @abstractmethod
    async def batch_complete(
        self,
        prompts: list[str],
        system: str | None = None,
        max_completion_tokens: int = 4096,
    ) -> list[LLMResponse]:
        """
        Generate completions for multiple prompts concurrently.

        Args:
            prompts: List of user prompts
            system: Optional system message (same for all)
            max_completion_tokens: Maximum completion tokens to generate per completion

        Returns:
            List of LLMResponse objects
        """
        ...

    @abstractmethod
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        Args:
            text: Text to estimate

        Returns:
            Estimated token count
        """
        ...

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """
        Perform health check.

        Returns:
            Health status dictionary
        """
        ...

    @abstractmethod
    def get_usage_stats(self) -> dict[str, Any]:
        """
        Get usage statistics.

        Returns:
            Usage stats dictionary
        """
        ...

    def get_synthesis_concurrency(self) -> int:
        """
        Get recommended concurrency for parallel synthesis operations.

        Returns:
            Number of concurrent synthesis tasks this provider can handle.
            Used for map-reduce synthesis to execute cluster summaries in
            parallel. Default implementations return provider-specific values
            based on rate limits.
        """
        return 3  # Conservative default
