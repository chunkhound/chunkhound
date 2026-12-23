"""LLM Provider Interface for ChunkHound deep research."""

import copy
import logging
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


_SCHEMA_DICT_KEYS = ("$defs", "definitions", "properties")
_SCHEMA_LIST_KEYS = ("anyOf", "oneOf", "prefixItems")

# Bounded LRU dedupe cache so repeated requests with non-false
# additionalProperties do not spam ERROR/WARNING logs on every call.
_LOGGED_ADDITIONAL_PROPERTIES: OrderedDict[tuple[str, str], None] = OrderedDict()
_MAX_ADDITIONAL_PROPERTIES_LOG_CACHE = 64


def _is_schema_nullable(schema: dict[str, Any]) -> bool:
    """Return True when a JSON schema node already accepts null."""
    schema_type = schema.get("type")
    type_allows_null = schema_type == "null" or (
        isinstance(schema_type, list) and "null" in schema_type
    )
    if type_allows_null:
        enum_values = schema.get("enum")
        if isinstance(enum_values, list):
            return None in enum_values
        return True
    if schema_type is not None:
        return False
    if "enum" in schema and isinstance(schema["enum"], list):
        return None in schema["enum"]
    if "const" in schema:
        return schema["const"] is None
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list):
            return any(
                isinstance(branch, dict) and _is_schema_nullable(branch)
                for branch in branches
            )
    return False


def _make_schema_nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``schema`` that also accepts ``null``."""
    if _is_schema_nullable(schema):
        return schema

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


def normalize_schema_for_structured_outputs(
    schema: dict[str, Any], *, require_all_properties: bool = False
) -> dict[str, Any]:
    """Return a normalized copy of a JSON schema for structured outputs.

    Forces ``additionalProperties: false`` on object schemas (``type == "object"``,
    ``"object"`` in a ``type`` list, or a mapping-valued ``properties`` field).
    This is required by Anthropic's and OpenAI's structured outputs APIs.

    Deduplicates string entries in ``required`` in both default and strict modes
    while preserving order. When ``require_all_properties`` is true (OpenAI
    ``strict: true``), also sets each object's ``required`` array to every key
    in ``properties`` (dropping keys not in ``properties``) and makes each
    promoted originally-optional property nullable if it is not already nullable
    and does not declare a non-null ``default``. Properties that were already
    in the caller's ``required`` list are not widened to nullable.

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
        ``patternProperties``, ``dependentSchemas``, and certain numeric bounds)
        are out of scope for this helper.

    Args:
        schema: JSON schema dictionary to normalize
        require_all_properties: When true, populate ``required`` with every key
            in ``properties`` and make promoted optional properties without a
            non-null ``default`` nullable

    Returns:
        Normalized copy of the schema
    """
    if not isinstance(schema, dict):
        return schema  # type: ignore[unreachable]  # Defensive guard for runtime

    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMA_DICT_KEYS and isinstance(value, dict):
            result[key] = {
                entry_name: normalize_schema_for_structured_outputs(
                    entry_schema, require_all_properties=require_all_properties
                )
                if isinstance(entry_schema, dict)
                else copy.deepcopy(entry_schema)
                for entry_name, entry_schema in value.items()
            }
        elif key == "items":
            if isinstance(value, dict):
                result[key] = normalize_schema_for_structured_outputs(
                    value, require_all_properties=require_all_properties
                )
            elif isinstance(value, list):
                result[key] = [
                    normalize_schema_for_structured_outputs(
                        item, require_all_properties=require_all_properties
                    )
                    if isinstance(item, dict)
                    else copy.deepcopy(item)
                    for item in value
                ]
            else:
                result[key] = copy.deepcopy(value)
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            result[key] = [
                normalize_schema_for_structured_outputs(
                    sub_schema, require_all_properties=require_all_properties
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
        if existing is not None and existing is not False:
            _log_forced_additional_properties(existing)
        result["additionalProperties"] = False

        existing_required = result.get("required")
        properties = result.get("properties")
        if require_all_properties and isinstance(properties, dict):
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
                    ordered_required.append(prop_name)
                    seen.add(prop_name)
                    if isinstance(prop_schema, dict) and not (
                        "default" in prop_schema and prop_schema["default"] is not None
                    ):
                        updated_properties[prop_name] = _make_schema_nullable(
                            prop_schema
                        )
            result["properties"] = updated_properties
            result["required"] = ordered_required
        elif isinstance(existing_required, list):
            result["required"] = _dedupe_required(existing_required)

    return result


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
