"""Tests for LLM Provider interface utilities."""

import logging
from collections import OrderedDict

import chunkhound.interfaces.llm_provider as llm_provider_module
from chunkhound.interfaces.llm_provider import normalize_schema_for_structured_outputs


class TestNormalizeSchemaForStructuredOutputs:
    """Tests for the schema normalization helper function."""

    def test_adds_additional_properties_to_top_level(self):
        """Test that additionalProperties is added to top-level objects."""
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }

        result = normalize_schema_for_structured_outputs(schema)

        assert result["additionalProperties"] is False

    def test_forces_additional_properties_false_with_warning(
        self, caplog, monkeypatch
    ):
        """Test that invalid additionalProperties is forced to false with warning.

        Anthropic's structured outputs API only supports additionalProperties: false.
        Any other value should be forced to false with a warning log.
        """
        monkeypatch.setattr(
            llm_provider_module, "_LOGGED_ADDITIONAL_PROPERTIES", OrderedDict()
        )
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "additionalProperties": True,  # Invalid - will be forced to false
        }

        with caplog.at_level(logging.WARNING):
            result = normalize_schema_for_structured_outputs(schema)

        # Should force to false, not preserve
        assert result["additionalProperties"] is False

        # Should log a warning
        assert "additionalProperties=True not supported" in caplog.text
        assert "forcing to false" in caplog.text

        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            second = normalize_schema_for_structured_outputs(schema)

        assert second["additionalProperties"] is False
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            r.levelno == logging.DEBUG and "additionalProperties=True" in r.message
            for r in caplog.records
        )

    def test_dict_additional_properties_logs_error_and_forces_false(
        self, caplog, monkeypatch
    ):
        """Free-form map schemas collapse to false and log ERROR once, then DEBUG."""
        monkeypatch.setattr(
            llm_provider_module, "_LOGGED_ADDITIONAL_PROPERTIES", OrderedDict()
        )
        schema = {
            "type": "object",
            "properties": {
                "labels": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                }
            },
            "required": ["labels"],
        }

        with caplog.at_level(logging.WARNING):
            result = normalize_schema_for_structured_outputs(
                schema, require_all_properties=True
            )

        assert result["properties"]["labels"]["additionalProperties"] is False
        assert any(
            r.levelno == logging.ERROR and "free-form map schema" in r.message
            for r in caplog.records
        )
        assert schema["properties"]["labels"]["additionalProperties"] == {
            "type": "string"
        }

        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            second = normalize_schema_for_structured_outputs(
                schema, require_all_properties=True
            )

        assert second["properties"]["labels"]["additionalProperties"] is False
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            r.levelno == logging.DEBUG and "free-form map schema" in r.message
            for r in caplog.records
        )

    def test_additional_properties_log_cache_evicts_oldest(self, caplog):
        """After 64 distinct values, a 65th evicts the oldest and still logs WARNING."""
        for idx in range(64):
            normalize_schema_for_structured_outputs(
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": f"evict-cache-{idx}",
                }
            )

        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            normalize_schema_for_structured_outputs(
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": "evict-cache-64",
                }
            )

        assert any(
            r.levelno == logging.WARNING and "evict-cache-64" in r.message
            for r in caplog.records
        )

        # Re-seeing the evicted entry logs WARNING; repeating the newest logs DEBUG.
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            normalize_schema_for_structured_outputs(
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": "evict-cache-0",
                }
            )
            normalize_schema_for_structured_outputs(
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": "evict-cache-64",
                }
            )

        assert any(
            r.levelno == logging.WARNING and "evict-cache-0" in r.message
            for r in caplog.records
        )
        assert not any(
            r.levelno >= logging.WARNING and "evict-cache-64" in r.message
            for r in caplog.records
        )
        assert any(
            r.levelno == logging.DEBUG and "evict-cache-64" in r.message
            for r in caplog.records
        )

    def test_adds_additional_properties_to_defs(self):
        """Test that additionalProperties is added to nested $defs."""
        schema = {
            "$defs": {
                "Address": {
                    "type": "object",
                    "properties": {
                        "street": {"type": "string"},
                        "city": {"type": "string"},
                    },
                    "required": ["street", "city"],
                }
            },
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "address": {"$ref": "#/$defs/Address"},
            },
            "required": ["name", "address"],
        }

        result = normalize_schema_for_structured_outputs(schema)

        # Top level should have additionalProperties
        assert result["additionalProperties"] is False

        # Nested $defs should also have additionalProperties
        assert result["$defs"]["Address"]["additionalProperties"] is False

    def test_adds_additional_properties_to_array_items(self):
        """Test that additionalProperties is added to array items."""
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                    },
                }
            },
        }

        result = normalize_schema_for_structured_outputs(schema)

        # Top level
        assert result["additionalProperties"] is False

        # Array items
        assert result["properties"]["items"]["items"]["additionalProperties"] is False

    def test_adds_additional_properties_to_prefix_items(self):
        """Test that additionalProperties is added to prefixItems (Pydantic tuples)."""
        schema = {
            "type": "object",
            "properties": {
                "endpoints": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "object", "properties": {"x": {"type": "integer"}}},
                        {"type": "object", "properties": {"y": {"type": "integer"}}},
                    ],
                }
            },
        }

        result = normalize_schema_for_structured_outputs(schema)

        # Top level
        assert result["additionalProperties"] is False

        # prefixItems objects should have additionalProperties
        prefix_items = result["properties"]["endpoints"]["prefixItems"]
        assert prefix_items[0]["additionalProperties"] is False
        assert prefix_items[1]["additionalProperties"] is False

    def test_handles_any_of(self):
        """Test that additionalProperties is added to anyOf schemas."""
        schema = {
            "type": "object",
            "properties": {
                "value": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "properties": {"x": {"type": "number"}},
                        },
                    ]
                }
            },
        }

        result = normalize_schema_for_structured_outputs(schema)

        # The object in anyOf should have additionalProperties
        any_of_schemas = result["properties"]["value"]["anyOf"]
        object_schema = next(s for s in any_of_schemas if s.get("type") == "object")
        assert object_schema["additionalProperties"] is False

    def test_handles_one_of(self):
        """Test that additionalProperties is added to oneOf schemas."""
        schema = {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"type": {"type": "string"}},
                }
            ]
        }

        result = normalize_schema_for_structured_outputs(schema)

        assert result["oneOf"][0]["additionalProperties"] is False

    def test_leaves_all_of_untouched(self):
        """allOf branches are left untouched so disjoint compositions stay valid."""
        schema = {
            "allOf": [
                {
                    "type": "object",
                    "properties": {"base": {"type": "string"}},
                },
                {
                    "type": "object",
                    "properties": {"extra": {"type": "string"}},
                },
            ]
        }

        result = normalize_schema_for_structured_outputs(schema)

        assert result == schema
        assert "additionalProperties" not in result["allOf"][0]
        assert "additionalProperties" not in result["allOf"][1]

    def test_default_path_leaves_constraint_keywords_untouched(self):
        """Shared Anthropic default path must not rewrite condition/constraint nodes."""
        import copy

        schema = {
            "type": "object",
            "properties": {
                "arr_contains": {
                    "type": "array",
                    "contains": {
                        "type": "object",
                        "properties": {"c": {"type": "string"}},
                    },
                },
                "negated": {
                    "not": {
                        "type": "object",
                        "properties": {"n": {"type": "string"}},
                    }
                },
                "conditional": {
                    "if": {"properties": {"kind": {"type": "string"}}},
                    "then": {"properties": {"t": {"type": "string"}}},
                    "else": {"properties": {"e": {"type": "string"}}},
                },
                "patterned": {
                    "type": "object",
                    "patternProperties": {
                        "^x_": {
                            "type": "object",
                            "properties": {"v": {"type": "string"}},
                        }
                    },
                },
                "dependent": {
                    "type": "object",
                    "dependentSchemas": {
                        "flag": {
                            "type": "object",
                            "properties": {"detail": {"type": "string"}},
                        }
                    },
                },
                "combined": {
                    "allOf": [
                        {"properties": {"a": {"type": "string"}}},
                        {"properties": {"b": {"type": "string"}}},
                    ]
                },
            },
            "required": ["arr_contains"],
        }
        snapshot = copy.deepcopy(schema)

        result = normalize_schema_for_structured_outputs(schema)

        assert result["additionalProperties"] is False
        assert result["properties"]["patterned"]["additionalProperties"] is False
        assert result["properties"]["dependent"]["additionalProperties"] is False
        for prop_name in (
            "arr_contains",
            "negated",
            "conditional",
            "combined",
        ):
            assert result["properties"][prop_name] == snapshot["properties"][prop_name]
        assert (
            result["properties"]["patterned"]["patternProperties"]
            == snapshot["properties"]["patterned"]["patternProperties"]
        )
        assert (
            result["properties"]["dependent"]["dependentSchemas"]
            == snapshot["properties"]["dependent"]["dependentSchemas"]
        )
        assert schema == snapshot

    def test_handles_non_object_types(self):
        """Test that non-object types are passed through unchanged."""
        schema = {"type": "string"}

        result = normalize_schema_for_structured_outputs(schema)

        assert result == {"type": "string"}
        assert "additionalProperties" not in result

    def test_handles_non_dict_input(self):
        """Test that non-dict input is returned unchanged."""
        result = normalize_schema_for_structured_outputs("not a dict")  # type: ignore

        assert result == "not a dict"

    def test_does_not_mutate_original(self):
        """Test that the original schema is not modified."""
        original = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }
        original_copy = original.copy()

        normalize_schema_for_structured_outputs(original)

        # Original should be unchanged
        assert original == original_copy
        assert "additionalProperties" not in original

    def test_deeply_nested_objects(self):
        """Test normalization of deeply nested object structures."""
        schema = {
            "type": "object",
            "properties": {
                "level1": {
                    "type": "object",
                    "properties": {
                        "level2": {
                            "type": "object",
                            "properties": {
                                "level3": {
                                    "type": "object",
                                    "properties": {"value": {"type": "string"}},
                                }
                            },
                        }
                    },
                }
            },
        }

        result = normalize_schema_for_structured_outputs(schema)

        # All levels should have additionalProperties
        assert result["additionalProperties"] is False
        assert result["properties"]["level1"]["additionalProperties"] is False
        assert result["properties"]["level1"]["properties"]["level2"]["additionalProperties"] is False
        assert result["properties"]["level1"]["properties"]["level2"]["properties"]["level3"]["additionalProperties"] is False

    def test_pydantic_model_schema_format(self):
        """Test with a typical Pydantic model schema format."""
        # This simulates what Pydantic generates for nested models
        schema = {
            "$defs": {
                "Item": {
                    "properties": {
                        "id": {"title": "Id", "type": "integer"},
                        "name": {"title": "Name", "type": "string"},
                    },
                    "required": ["id", "name"],
                    "title": "Item",
                    "type": "object",
                }
            },
            "properties": {
                "items": {
                    "items": {"$ref": "#/$defs/Item"},
                    "title": "Items",
                    "type": "array",
                }
            },
            "required": ["items"],
            "title": "Response",
            "type": "object",
        }

        result = normalize_schema_for_structured_outputs(schema)

        # Top level should have additionalProperties
        assert result["additionalProperties"] is False

        # $defs/Item should have additionalProperties
        assert result["$defs"]["Item"]["additionalProperties"] is False

    def test_require_all_properties_false_by_default(self):
        """Default mode dedupes required in order without adding optional keys."""
        schema = {
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "integer"},
            },
            "required": ["a", "a"],
        }

        result = normalize_schema_for_structured_outputs(schema)

        assert result["additionalProperties"] is False
        assert result["required"] == ["a"]
        assert result["properties"]["b"] == {"type": "integer"}
        assert schema["required"] == ["a", "a"]

    def test_require_all_properties_fills_and_deduplicates(self):
        """Strict normalization fills missing required keys and dedupes in order."""
        schema = {
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "integer"},
                "c": {"type": "boolean"},
            },
            "required": ["c", "c", "ghost", "a"],
        }

        result = normalize_schema_for_structured_outputs(
            schema, require_all_properties=True
        )

        assert result["additionalProperties"] is False
        assert result["required"] == ["c", "a", "b"]
        assert result["properties"]["c"] == {"type": "boolean"}
        assert result["properties"]["a"] == {"type": "string"}
        assert result["properties"]["b"] == {"type": ["integer", "null"]}
        assert schema["required"] == ["c", "c", "ghost", "a"]
        assert schema["properties"]["b"] == {"type": "integer"}

    def test_require_all_properties_promotes_optional_to_nullable(self):
        """Promoted optional fields become nullable; originally-required do not."""
        import copy

        schema = {
            "$defs": {
                "Meta": {
                    "type": "object",
                    "properties": {"tag": {"type": "string"}},
                    "required": ["tag"],
                }
            },
            "type": "object",
            "properties": {
                "req_str": {"type": "string"},
                "opt_str": {"type": "string"},
                "opt_nullable": {"type": ["integer", "null"]},
                "opt_anyof": {
                    "anyOf": [{"type": "string"}, {"type": "integer"}]
                },
                "opt_anyof_nullable": {
                    "anyOf": [{"type": "string"}, {"type": "null"}]
                },
                "opt_oneof": {
                    "oneOf": [{"type": "string"}, {"type": "boolean"}]
                },
                "opt_enum": {"enum": ["x", "y"]},
                "opt_typed_enum": {"type": "string", "enum": ["x", "y"]},
                "opt_ref": {"$ref": "#/$defs/Meta"},
                "opt_untyped": {"description": "anything"},
            },
            "required": ["req_str"],
        }
        snapshot = copy.deepcopy(schema)

        result = normalize_schema_for_structured_outputs(
            schema, require_all_properties=True
        )
        props = result["properties"]

        assert props["req_str"] == {"type": "string"}
        assert props["opt_str"] == {"type": ["string", "null"]}
        assert props["opt_nullable"] == {"type": ["integer", "null"]}
        assert props["opt_anyof"]["anyOf"] == [
            {"type": "string"},
            {"type": "integer"},
            {"type": "null"},
        ]
        assert props["opt_anyof_nullable"]["anyOf"] == [
            {"type": "string"},
            {"type": "null"},
        ]
        assert props["opt_oneof"]["oneOf"] == [
            {"type": "string"},
            {"type": "boolean"},
            {"type": "null"},
        ]
        assert props["opt_enum"] == {"enum": ["x", "y", None]}
        assert props["opt_typed_enum"] == {
            "type": ["string", "null"],
            "enum": ["x", "y", None],
        }
        assert props["opt_ref"] == {
            "anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]
        }
        assert props["opt_untyped"] == {"description": "anything"}
        assert result["required"] == list(schema["properties"].keys())
        assert schema == snapshot

    def test_require_all_properties_keeps_non_null_defaults_non_nullable(self):
        """Promoted Pydantic fields with non-null defaults stay non-nullable."""
        from pydantic import BaseModel

        class M(BaseModel):
            title: str
            note: str = "default"
            count: int = 0
            flag: bool = False
            tag: str | None = None

        pre_normalized = normalize_schema_for_structured_outputs(M.model_json_schema())
        strict = normalize_schema_for_structured_outputs(
            pre_normalized, require_all_properties=True
        )
        props = strict["properties"]

        assert strict["required"] == ["title", "note", "count", "flag", "tag"]
        assert props["note"]["type"] == "string"
        assert props["count"]["type"] == "integer"
        assert props["flag"]["type"] == "boolean"
        assert {"type": "null"} in props["tag"]["anyOf"]

        validated = M.model_validate(
            {
                "title": "ok",
                "note": "default",
                "count": 0,
                "flag": False,
                "tag": None,
            }
        )
        assert validated == M(
            title="ok", note="default", count=0, flag=False, tag=None
        )

    def test_require_all_properties_detects_ref_nullable_and_typed_enum_null(self):
        """oneOf+$ref-nullable avoids extra null; type+enum-with-None stays nullable."""
        import json

        from chunkhound.utils.json_extraction import parse_and_validate_structured_json

        schema = {
            "$defs": {
                "NullableStr": {"type": ["string", "null"]},
            },
            "type": "object",
            "properties": {
                "oneof_ref": {
                    "oneOf": [
                        {"$ref": "#/$defs/NullableStr"},
                        {"type": "integer"},
                    ]
                },
                "direct_ref": {"$ref": "#/$defs/NullableStr"},
                "typed_enum_null": {"type": "string", "enum": ["x", None]},
                "typed_const_null": {"type": "string", "const": None},
            },
        }

        strict = normalize_schema_for_structured_outputs(
            schema, require_all_properties=True
        )
        props = strict["properties"]

        assert props["oneof_ref"]["oneOf"] == [
            {"$ref": "#/$defs/NullableStr"},
            {"type": "integer"},
        ]
        assert props["direct_ref"] == {"$ref": "#/$defs/NullableStr"}
        assert props["typed_enum_null"] == {
            "type": ["string", "null"],
            "enum": ["x", None],
        }
        assert props["typed_const_null"] == {
            "type": ["string", "null"],
            "const": None,
        }

        payload = {
            "oneof_ref": None,
            "direct_ref": None,
            "typed_enum_null": None,
            "typed_const_null": None,
        }
        validated = parse_and_validate_structured_json(json.dumps(payload), strict)
        assert validated == payload

        # _strip_promoted_nulls must preserve explicit None for already-nullable fields.
        stripped = llm_provider_module._strip_promoted_nulls(payload, schema)
        assert stripped == payload

    def test_widen_optional_properties_keeps_caller_required_and_bounds(self):
        """Validation-only mode widens optional fields without promoting required."""
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "aspect": {"type": "string"},
                "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                },
            },
            "required": ["query", "query"],
        }

        validation = normalize_schema_for_structured_outputs(
            schema, widen_optional_properties=True
        )

        assert validation["additionalProperties"] is False
        assert validation["required"] == ["query"]
        assert validation["properties"]["query"] == {"type": "string"}
        assert validation["properties"]["aspect"] == {"type": ["string", "null"]}
        assert validation["properties"]["score"] == {
            "type": ["number", "null"],
            "minimum": 0.0,
            "maximum": 1.0,
        }
        assert validation["properties"]["tags"] == {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3,
        }

    def test_require_all_properties_strips_openai_unsupported_bounds(self):
        """Strict mode strips array/number bounds while keeping property names."""
        schema = {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "minimum": {"type": "integer"},
                "maxItems": {"type": "integer"},
            },
            "required": ["queries", "confidence", "minimum", "maxItems"],
        }

        default_norm = normalize_schema_for_structured_outputs(schema)
        strict_norm = normalize_schema_for_structured_outputs(
            schema, require_all_properties=True
        )

        # Default mode preserves bounds.
        assert default_norm["properties"]["queries"]["minItems"] == 1
        assert default_norm["properties"]["queries"]["maxItems"] == 3
        assert default_norm["properties"]["confidence"]["minimum"] == 0.0
        assert default_norm["properties"]["confidence"]["maximum"] == 1.0

        # Strict mode strips bound keywords but keeps identically named properties.
        assert "minItems" not in strict_norm["properties"]["queries"]
        assert "maxItems" not in strict_norm["properties"]["queries"]
        assert "minimum" not in strict_norm["properties"]["confidence"]
        assert "maximum" not in strict_norm["properties"]["confidence"]
        assert strict_norm["properties"]["minimum"] == {"type": "integer"}
        assert strict_norm["properties"]["maxItems"] == {"type": "integer"}
        assert strict_norm["required"] == [
            "queries",
            "confidence",
            "minimum",
            "maxItems",
        ]

    async def test_non_strict_provider_rejects_null_for_default_factory_field(self):
        """Base complete_structured_typed does not strip nulls on non-strict paths."""
        import pytest
        from pydantic import BaseModel, Field, ValidationError

        from chunkhound.interfaces.llm_provider import LLMProvider, LLMResponse

        class ModelWithFactory(BaseModel):
            title: str
            tags: list[str] = Field(default_factory=list)

        class NonStrictProvider(LLMProvider):
            @property
            def name(self) -> str:
                return "non-strict"

            @property
            def model(self) -> str:
                return "test"

            @property
            def timeout(self) -> int:
                return 30

            async def complete(
                self, prompt, system=None, max_completion_tokens=4096, timeout=None
            ) -> LLMResponse:
                return LLMResponse(content="ok", tokens_used=1, model="test")

            async def complete_structured(
                self,
                prompt,
                json_schema,
                system=None,
                max_completion_tokens=4096,
                timeout=None,
            ):
                return {"title": "ok", "tags": None}

            async def batch_complete(
                self, prompts, system=None, max_completion_tokens=4096
            ):
                return []

            def estimate_tokens(self, text: str) -> int:
                return len(text)

            async def health_check(self):
                return {"status": "healthy"}

            def get_usage_stats(self):
                return {}

        provider = NonStrictProvider()
        with pytest.raises(ValidationError):
            await provider.complete_structured_typed("?", ModelWithFactory)
