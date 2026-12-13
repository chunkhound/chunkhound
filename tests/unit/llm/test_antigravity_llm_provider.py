import asyncio
import copy
import json
import os
import signal
import sys
from unittest.mock import AsyncMock, MagicMock, patch

# Mock google-antigravity SDK modules if not installed in the current environment
try:
    import google.antigravity  # noqa: F401
except ImportError:
    # Preserve a real `google` namespace if one already exists (e.g. when
    # google-genai is installed but google-antigravity is not); only create a
    # mock `google` module when none is present. This avoids clobbering an
    # unrelated `google` package for the duration of the test session.
    google_mock = sys.modules.get("google")
    if google_mock is None:
        import types

        google_mock = types.ModuleType("google")
        sys.modules["google"] = google_mock
    google_antigravity_mock = MagicMock()
    google_antigravity_hooks_mock = MagicMock()
    google_antigravity_types_mock = MagicMock()

    class MockBuiltinTools:
        # Must expose every tool the provider references in _build_agent_config()
        # so SDK tests stay hermetic when google-antigravity is not installed.
        LIST_DIR = "LIST_DIR"
        SEARCH_DIR = "SEARCH_DIR"
        FIND_FILE = "FIND_FILE"
        VIEW_FILE = "VIEW_FILE"
        FINISH = "FINISH"
        CREATE_FILE = "CREATE_FILE"

    class _FakeCapabilitiesConfig:
        # Real fake (not a bare MagicMock) so tests can assert on the kwargs the
        # provider passes; a MagicMock would expose auto-generated child mocks
        # instead of the actual values.
        def __init__(self, *, enabled_tools=None, enable_subagents=False, **kwargs):
            self.enabled_tools = (
                list(enabled_tools) if enabled_tools is not None else []
            )
            self.enable_subagents = enable_subagents
            for key, value in kwargs.items():
                setattr(self, key, value)

    class _FakeLocalAgentConfig:
        # Mirrors the real SDK config: stores kwargs as attributes and, like the
        # real LocalAgentConfig, exposes response_schema as a string.
        def __init__(self, **kwargs):
            self.system_instructions = kwargs.get("system_instructions")
            for key, value in kwargs.items():
                setattr(self, key, value)
            response_schema = kwargs.get("response_schema")
            if response_schema is not None and not isinstance(response_schema, str):
                self.response_schema = str(response_schema)

    google_antigravity_types_mock.BuiltinTools = MockBuiltinTools
    google_antigravity_mock.CapabilitiesConfig = _FakeCapabilitiesConfig
    google_antigravity_mock.LocalAgentConfig = _FakeLocalAgentConfig
    google_mock.antigravity = google_antigravity_mock
    sys.modules["google.antigravity"] = google_antigravity_mock
    sys.modules["google.antigravity.hooks"] = google_antigravity_hooks_mock
    sys.modules["google.antigravity.types"] = google_antigravity_types_mock

import pytest
from pydantic import BaseModel, ValidationError

from chunkhound.interfaces.llm_provider import PROVIDER_MANAGED_OUTPUT, LLMResponse
from chunkhound.providers.llm.antigravity_cli_provider import AntigravityCLIProvider
from chunkhound.providers.llm.antigravity_llm_provider import (
    SDK_AVAILABLE,
    AntigravityLLMProvider,
)

# Guard against pytest collection order: if an earlier-collected test imported
# `chunkhound.llm_manager` (which imports this provider at module load) before this
# file injected the fake SDK above, the provider module was cached with
# SDK_AVAILABLE=False. When we are running against the injected fake SDK, force the
# module flag/Agent binding so constructor guards and SDK paths exercise the fake
# regardless of collection order. No-op when the real SDK is installed.
if not SDK_AVAILABLE:
    import chunkhound.providers.llm.antigravity_llm_provider as _antigravity_module

    _antigravity_module.SDK_AVAILABLE = True
    _antigravity_module.Agent = sys.modules["google.antigravity"].Agent
    SDK_AVAILABLE = True


@pytest.fixture
def mock_antigravity_agent():
    """Mock the Agent class inside the provider module."""
    with patch(
        "chunkhound.providers.llm.antigravity_llm_provider.Agent", create=True
    ) as mock:
        yield mock


@pytest.fixture
def sdk_provider():
    """Build a provider with test defaults; overrides replace individual kwargs."""

    def _build(**overrides) -> AntigravityLLMProvider:
        kwargs = {
            "api_key": "test-api-key",
            "model": "gemini-3.5-flash",
            "target_dir": "/tmp/chunkhound-test",
            **overrides,
        }
        return AntigravityLLMProvider(**kwargs)

    return _build


@pytest.fixture
def mock_subprocess():
    """Mock subprocess exec for the CLI provider.

    ``shutil.which`` is stubbed so lookup succeeds without a real
    ``agy``/``antigravity`` on PATH; tests that need custom lookup nest their
    own patch, which wins. ``os.killpg``/``subprocess.run`` are neutralized so
    cleanup in ``_run_cli_command``'s ``finally`` never signals a real process:
    a mock ``pid`` would reach ``os.killpg`` as non-int and be coerced to 1
    (the init group) on a root CI runner. Cleanup assertions nest their own
    patches; the real contract is covered by ``test_cli_temp_dir_removed_on_abort``
    and the orphan-cleanup integration test.
    """
    def _fake_which(name, *_args, **_kwargs):
        # Resolve ``taskkill`` to itself so the Windows process-tree cleanup
        # builds ``["taskkill", ...]``; stub the CLI binary lookup otherwise.
        if name == "taskkill":
            return "taskkill"
        return "/usr/local/bin/agy"

    with (
        patch("asyncio.create_subprocess_exec") as mock,
        patch("shutil.which", side_effect=_fake_which),
        patch("os.killpg", create=True),
        patch("subprocess.run"),
    ):
        yield mock


def _make_agent_mock(mock_agent_class: MagicMock) -> MagicMock:
    """Return mock agent instance entered via async context manager."""
    return mock_agent_class.return_value.__aenter__.return_value


class _ThoughtStream:
    """Async iterable stand-in for ``ChatResponse.thoughts`` (never a ``str``)."""

    def __init__(self, text: str = "") -> None:
        self._text = text

    def __aiter__(self):
        async def _deltas():
            if self._text:
                yield self._text

        return _deltas()


def _make_sdk_response(
    text: str,
    thoughts: str = "",
    prompt_tokens: int = 10,
    candidates_tokens: int = 20,
    thoughts_tokens: int = 5,
) -> tuple[MagicMock, MagicMock]:
    """Helper to create nested Agent responses with usage metadata."""
    response = MagicMock()
    response.text = AsyncMock(return_value=text)
    # thoughts is an async iterable, like the real SDK property.
    response.thoughts = _ThoughtStream(thoughts)
    response.structured_output = AsyncMock(return_value={"key": "val"})

    total_usage = MagicMock()
    total_usage.total_token_count = prompt_tokens + candidates_tokens + thoughts_tokens
    total_usage.prompt_token_count = prompt_tokens
    total_usage.candidates_token_count = candidates_tokens
    total_usage.thoughts_token_count = thoughts_tokens

    conversation = MagicMock()
    conversation.total_usage = total_usage

    return response, conversation


# --- SDK Provider Tests ---


def test_sdk_missing_api_key_raises(mock_antigravity_agent):
    """No api_key must fail fast at construction so MCP filters out LLM tools
    instead of advertising them. Auth is the resolved CHUNKHOUND_LLM_API_KEY,
    matching CLI validation."""
    with pytest.raises(ValueError, match="API key"):
        AntigravityLLMProvider(api_key=None, target_dir="/tmp/chunkhound-test")


@pytest.mark.asyncio
async def test_sdk_complete_success(mock_antigravity_agent, sdk_provider):
    provider = sdk_provider()

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    resp_mock, conv_mock = _make_sdk_response(
        "Hello from Antigravity!", thoughts="Let me think..."
    )

    agent_mock.chat = AsyncMock(return_value=resp_mock)
    agent_mock.conversation = conv_mock

    result = await provider.complete("Test prompt", system="Test system")

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello from Antigravity!"
    assert result.tokens_used == 35  # 10 + 20 + 5
    assert result.model == "gemini-3.5-flash"

    mock_antigravity_agent.assert_called_once()
    config_passed = mock_antigravity_agent.call_args[1].get("config")
    assert config_passed.model == "gemini-3.5-flash"
    assert config_passed.system_instructions == "Test system"


@pytest.mark.asyncio
async def test_sdk_complete_error_propagation(mock_antigravity_agent, sdk_provider):
    provider = sdk_provider()

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    agent_mock.chat = AsyncMock(side_effect=Exception("API connection refused"))

    with pytest.raises(RuntimeError, match="API connection refused"):
        await provider.complete("hello")


_KEY_SCHEMA = {
    "type": "object",
    "properties": {"key": {"type": "string"}},
    "required": ["key"],
}


@pytest.mark.asyncio
async def test_sdk_structured_success(mock_antigravity_agent, sdk_provider):
    provider = sdk_provider()

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    resp_mock, conv_mock = _make_sdk_response("{}", thoughts="Structured output...")

    agent_mock.chat = AsyncMock(return_value=resp_mock)
    agent_mock.conversation = conv_mock

    result = await provider.complete_structured(
        "Structured prompt", json_schema=copy.deepcopy(_KEY_SCHEMA)
    )

    assert isinstance(result, dict)
    assert result == {"key": "val"}

    mock_antigravity_agent.assert_called_once()
    config_passed = mock_antigravity_agent.call_args[1].get("config")

    assert isinstance(config_passed.response_schema, str)
    assert "DynamicResponseModel" in config_passed.response_schema


# Sentinel for ``_stub_structured_chat``: the response has no ``structured_output``
# attribute at all, so the provider must parse the model's text instead.
_NO_STRUCTURED = object()


def _stub_structured_chat(mock_agent_class, *, structured, text: str = "") -> None:
    """Make the patched ``Agent`` answer ``chat()`` with a structured response.

    ``structured`` is what ``structured_output()`` returns; ``_NO_STRUCTURED``
    removes the attribute to force the text fallback.
    """
    response = MagicMock()
    if structured is _NO_STRUCTURED:
        del response.structured_output
    else:
        response.structured_output = AsyncMock(return_value=structured)
    response.text = AsyncMock(return_value=text)
    response.thoughts = _ThoughtStream("")
    agent_mock = _make_agent_mock(mock_agent_class)
    agent_mock.chat = AsyncMock(return_value=response)
    agent_mock.conversation = MagicMock()


class _RequiredNullable(BaseModel):
    a: str | None  # required (no default) but nullable
    b: str


class _Inner(BaseModel):
    name: str | None = None  # optional, non-nullable in the JSON schema


class _Outer(BaseModel):
    profile: _Inner


_REQUIRED_NULLABLE_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": ["string", "null"]}, "b": {"type": "string"}},
    "required": ["a", "b"],
}
_OPTIONAL_NULLABLE_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": ["string", "null"]}},
    "required": [],
}
_ROOT_ALLOF_SCHEMA = {
    "$defs": {"Base": _OPTIONAL_NULLABLE_SCHEMA},
    "allOf": [{"$ref": "#/$defs/Base"}],
}
_NESTED_OPTIONAL_SCHEMA = {
    "type": "object",
    "properties": {
        "profile": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": [],
        }
    },
    "required": ["profile"],
}
_CONFIDENCE_SCHEMA = {
    "type": "object",
    "properties": {"confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
    "required": ["confidence"],
}


@pytest.mark.parametrize(
    ("schema", "structured", "text", "expected"),
    [
        pytest.param(
            _REQUIRED_NULLABLE_SCHEMA,
            _RequiredNullable(a=None, b="x"),
            "",
            {"a": None, "b": "x"},
            id="required-nullable-null-kept-from-model",
        ),
        pytest.param(
            _OPTIONAL_NULLABLE_SCHEMA,
            {"a": None},
            "",
            {"a": None},
            id="optional-nullable-null-kept-from-dict",
        ),
        pytest.param(
            _ROOT_ALLOF_SCHEMA,
            {"a": None},
            "",
            {"a": None},
            id="root-allof-nullable-null-kept",
        ),
        pytest.param(
            _NESTED_OPTIONAL_SCHEMA,
            _Outer(profile=_Inner(name=None)),
            "",
            {"profile": {}},
            id="nested-optional-none-dropped-from-model",
        ),
        pytest.param(
            _NESTED_OPTIONAL_SCHEMA,
            {"profile": {"name": None}},
            "",
            {"profile": {}},
            id="nested-optional-none-dropped-from-dict",
        ),
        pytest.param(
            _NESTED_OPTIONAL_SCHEMA,
            _NO_STRUCTURED,
            '{"profile": {"name": null}}',
            {"profile": {}},
            id="nested-optional-none-dropped-from-text",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"a": {"enum": ["x", None]}},
                "required": [],
            },
            {"a": None},
            "",
            {"a": None},
            id="optional-enum-null-kept",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"a": {"const": None}},
                "required": [],
            },
            {"a": None},
            "",
            {"a": None},
            id="optional-const-null-kept",
        ),
    ],
)
@pytest.mark.asyncio
async def test_sdk_structured_null_handling(
    mock_antigravity_agent, sdk_provider, schema, structured, text, expected
):
    """Null handling is the same whatever shape the SDK returns (pydantic model,
    raw dict, or text fallback): an explicit null on a nullable field is a valid
    answer and is kept, while a null on an optional non-nullable field is treated
    as absent instead of failing the schema's strict validation."""
    _stub_structured_chat(mock_antigravity_agent, structured=structured, text=text)

    result = await sdk_provider().complete_structured(
        "Structured prompt", json_schema=copy.deepcopy(schema)
    )

    assert result == expected


@pytest.mark.parametrize(
    ("structured", "text"),
    [
        pytest.param({"confidence": 2.0}, "", id="structured-output"),
        pytest.param(_NO_STRUCTURED, '{"confidence": 2.0}', id="text-fallback"),
    ],
)
@pytest.mark.asyncio
async def test_sdk_structured_rejects_schema_invalid_output(
    mock_antigravity_agent, sdk_provider, structured, text
):
    """Output that violates the schema surfaces as an explicit RuntimeError on
    both the structured and the text-fallback path, never as a silent result."""
    _stub_structured_chat(mock_antigravity_agent, structured=structured, text=text)

    with pytest.raises(RuntimeError, match="schema validation failed"):
        await sdk_provider().complete_structured(
            "Structured prompt", json_schema=copy.deepcopy(_CONFIDENCE_SCHEMA)
        )


@pytest.mark.parametrize("has_usage", [True, False], ids=["usage", "no-usage"])
@pytest.mark.asyncio
async def test_sdk_structured_result_not_blocked_by_slow_text(
    mock_antigravity_agent,
    sdk_provider,
    has_usage,
):
    """A valid structured response must return promptly even when ``res.text()``
    hangs; text is fallback only. Without usage data the estimate uses the
    structured result instead of waiting on text."""
    provider = sdk_provider()

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    resp_mock, conv_mock = _make_sdk_response("{}")
    agent_mock.chat = AsyncMock(return_value=resp_mock)
    # No conversation means no usage data, forcing the token-estimate path.
    agent_mock.conversation = conv_mock if has_usage else None

    async def _hang(*_args, **_kwargs):
        await asyncio.sleep(30)
        return "{}"

    resp_mock.text = AsyncMock(side_effect=_hang)

    schema = _KEY_SCHEMA

    # A 1s request timeout trips only if the provider awaits the hung text().
    result = await provider.complete_structured(
        "Structured prompt", json_schema=schema, timeout=1
    )

    assert result == {"key": "val"}
    resp_mock.text.assert_not_awaited()
    if not has_usage:
        assert provider.get_usage_stats()["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_sdk_complete_token_estimation_includes_thoughts(
    mock_antigravity_agent,
    sdk_provider,
):
    provider = sdk_provider()

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    resp_mock, conv_mock = _make_sdk_response(
        "Hello from Antigravity!", thoughts="Thinking deeply..."
    )

    agent_mock.chat = AsyncMock(return_value=resp_mock)
    agent_mock.conversation = None

    result = await provider.complete("Test prompt", system="Test system")

    # len//4 estimate: 2 (prompt) + 2 (system) + 10 (content+thoughts) = 14.
    assert result.tokens_used == 14


@pytest.mark.asyncio
async def test_sdk_complete_reports_component_tokens_when_total_missing(
    mock_antigravity_agent, sdk_provider,
):
    """Component token counts must be summed when the total is missing/zero,
    not discarded for a character estimate; usage stats must stay consistent."""
    provider = sdk_provider()
    assert provider.get_usage_stats() == {
        "requests_made": 0,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    resp_mock, conv_mock = _make_sdk_response(
        "Hello!", prompt_tokens=50, candidates_tokens=100, thoughts_tokens=25
    )
    # Components are present but the total is missing/zero.
    conv_mock.total_usage.total_token_count = 0
    agent_mock.chat = AsyncMock(return_value=resp_mock)
    agent_mock.conversation = conv_mock

    result = await provider.complete("prompt")

    # 50 (prompt) + 100 (candidates) + 25 (thoughts) = 175, not a len//4 estimate.
    assert result.tokens_used == 175
    assert provider.get_usage_stats() == {
        "requests_made": 1,
        "total_tokens": 175,
        "prompt_tokens": 50,
        "completion_tokens": 125,  # candidates (100) + thoughts (25)
    }


_real_sdk = pytest.mark.skipif(
    isinstance(sys.modules.get("google.antigravity"), MagicMock),
    reason="requires the real google-antigravity SDK (optional extra)",
)


def _real_chat_response(text: str, thoughts: str):
    """A genuine SDK ``ChatResponse``, so ``thoughts`` and ``text()`` keep the
    shapes production code actually receives (mocks cannot catch shape bugs)."""
    from google.antigravity.types import ChatResponse, Text, Thought

    async def _chunks():
        yield Thought(step_index=0, text=thoughts)
        yield Text(step_index=1, text=text)

    return ChatResponse(_chunks(), conversation=None)


@_real_sdk
@pytest.mark.parametrize("structured", [False, True], ids=["complete", "structured"])
@pytest.mark.asyncio
async def test_sdk_estimates_tokens_from_real_thought_stream(
    mock_antigravity_agent, sdk_provider, structured,
):
    """``ChatResponse.thoughts`` is an async iterator, not a string; the
    fallback estimate must consume it on both completion paths."""
    provider = sdk_provider()
    agent_mock = _make_agent_mock(mock_antigravity_agent)
    agent_mock.conversation = None

    if structured:
        agent_mock.chat = AsyncMock(
            return_value=_real_chat_response('{"a": "x"}', "t" * 30)
        )
        result = await provider.complete_structured(
            "Test prompt",
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
            },
        )
        assert result == {"a": "x"}
        # completion: (10 + 30) // 4 = 10
        assert provider.get_usage_stats()["completion_tokens"] == 10
    else:
        agent_mock.chat = AsyncMock(
            return_value=_real_chat_response("answer", "t" * 34)
        )
        result = await provider.complete("Test prompt")
        assert result.content == "answer"
        # prompt: 11 // 4 = 2; completion: (6 + 34) // 4 = 10
        assert result.tokens_used == 12


# --- CLI Provider Tests ---


def _cli_process(stdout=b"", stderr=b"", returncode=0, pid=12345):
    """Build a fake ``agy`` process without installing it on the exec mock."""
    process = AsyncMock()
    process.pid = pid
    process.returncode = returncode
    process.communicate.return_value = (stdout, stderr)
    return process


def _install_cli_process(mock_subprocess, **kwargs):
    process = _cli_process(**kwargs)
    mock_subprocess.return_value = process
    return process


@pytest.mark.asyncio
async def test_cli_complete_success(mock_subprocess):
    provider = AntigravityCLIProvider(model="gemini-3.5-flash")
    _install_cli_process(mock_subprocess, stdout=b"Hello from CLI!")

    # Env vars verify scrubbing and redirection.
    with patch("shutil.which", return_value="/usr/local/bin/agy"):
        with patch.dict(
            os.environ,
            {
                "CHUNKHOUND_TEST": "1",
                "GOOGLE_APPLICATION_CREDENTIALS": "abc",
                "PATH": "/usr/bin",
                "HOME": "/home/user",
                "USERPROFILE": "C:\\Users\\user",
                "APPDATA": "C:\\Users\\user\\AppData\\Roaming",
                "LOCALAPPDATA": "C:\\Users\\user\\AppData\\Local",
            },
        ):
            result = await provider.complete("CLI prompt")

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello from CLI!"
    assert result.model == "gemini-3.5-flash"
    assert result.tokens_used > 0

    mock_subprocess.assert_called_once()
    cmd_args = mock_subprocess.call_args.args
    assert cmd_args[0].endswith("agy") or cmd_args[0].endswith("antigravity")
    assert "--sandbox" in cmd_args
    # --print must NOT be used: it would leak the prompt onto argv and make agy
    # consume the following flag as the prompt (agy reads the prompt from stdin).
    assert "--print" not in cmd_args
    assert "--model" in cmd_args
    assert cmd_args[cmd_args.index("--model") + 1] == "gemini-3.5-flash"

    call_kwargs = mock_subprocess.call_args.kwargs
    cwd_passed = call_kwargs.get("cwd")
    assert cwd_passed is not None
    assert "chunkhound-antigravity-" in os.path.basename(cwd_passed)

    env_passed = call_kwargs.get("env")
    assert env_passed is not None
    assert "CHUNKHOUND_TEST" not in env_passed
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in env_passed
    assert env_passed.get("PATH") == "/usr/bin"
    assert env_passed.get("HOME") == "/home/user"
    assert env_passed.get("USERPROFILE") == "C:\\Users\\user"
    assert env_passed.get("APPDATA") == "C:\\Users\\user\\AppData\\Roaming"
    assert env_passed.get("LOCALAPPDATA") == "C:\\Users\\user\\AppData\\Local"
    # Child temp-file APIs are scoped to the sandbox cwd that cleanup removes.
    assert env_passed["TMPDIR"] == cwd_passed
    assert env_passed["TMP"] == cwd_passed
    assert env_passed["TEMP"] == cwd_passed


@pytest.mark.asyncio
async def test_cli_prompt_sent_via_stdin_not_argv(mock_subprocess):
    """The prompt and merged system instructions must travel over stdin, never
    argv — otherwise workspace snippets, paths, and secrets leak into `ps`. agy
    reads the piped, non-TTY stdin as the prompt when no prompt flag is passed."""
    provider = AntigravityCLIProvider(model="gemini-3.5-flash")
    process = _install_cli_process(mock_subprocess, stdout=b"ok")

    prompt = "SENSITIVE-PROMPT-XYZ"
    system = "SYS-INSTR-ABC"
    with patch("shutil.which", return_value="/usr/local/bin/agy"):
        await provider.complete(prompt, system=system)

    # The prompt must not appear anywhere in argv.
    cmd_args = mock_subprocess.call_args.args
    assert not any(prompt in str(arg) for arg in cmd_args)
    assert not any(system in str(arg) for arg in cmd_args)

    # Flags the CLI contract depends on: sandboxed run, slash commands off (source
    # snippets often start with '/', which agy would otherwise expand as a command)
    # and the JSON envelope that separates "empty answer" from "failed run".
    assert "--sandbox" in cmd_args
    assert "--disable-slash-commands" in cmd_args
    assert cmd_args[cmd_args.index("--output-format") + 1] == "json"

    # The merged prompt must be piped via stdin instead.
    stdin_input = process.communicate.call_args.kwargs.get("input")
    assert stdin_input is not None
    decoded = stdin_input.decode("utf-8")
    assert prompt in decoded
    assert system in decoded


@pytest.mark.parametrize("trigger", ["cancellation", "timeout"])
@pytest.mark.asyncio
async def test_cli_temp_dir_removed_on_abort(mock_subprocess, trigger):
    """The per-call temp dir must be removed whether the run is cancelled or
    times out; teardown re-raising cancellation must not skip removal."""
    provider = AntigravityCLIProvider(model="gemini-3.5-flash", timeout=2)
    process = _install_cli_process(mock_subprocess, returncode=None)
    process.wait = AsyncMock(return_value=0)

    with (
        patch("os.killpg", create=True) as mock_killpg,
        patch("subprocess.run") as mock_run,
    ):
        if trigger == "timeout":
            with (
                patch("asyncio.wait_for", side_effect=TimeoutError()),
                pytest.raises(RuntimeError, match="timed out after 2s"),
            ):
                await provider.complete("CLI prompt")
        else:
            # Cancel while the subprocess call is pending (returncode None
            # forces the kill branch in the finally block).
            process.communicate.side_effect = asyncio.CancelledError()
            with (
                patch.object(
                    provider,
                    "_kill_process_tree",
                    AsyncMock(side_effect=asyncio.CancelledError()),
                ),
                pytest.raises(asyncio.CancelledError),
            ):
                await provider._run_cli_command("prompt")

    if trigger == "timeout":
        if sys.platform == "win32":
            mock_run.assert_called_once()
            args = mock_run.call_args[0][0]
            assert "taskkill" in args
            assert "12345" in args
        else:
            mock_killpg.assert_any_call(12345, signal.SIGTERM)

    cwd_passed = mock_subprocess.call_args.kwargs.get("cwd")
    assert cwd_passed is not None
    assert "chunkhound-antigravity-" in os.path.basename(cwd_passed)
    assert not os.path.exists(cwd_passed), f"temp dir leaked after {trigger}"


@pytest.mark.asyncio
async def test_cli_debug_log_redacts_prompt(mock_subprocess):
    """The CLI debug log must never contain prompt text (which can carry source
    snippets, paths, or secrets) — only the binary and flags, with the prompt
    summarized by length."""
    cli = AntigravityCLIProvider(model="gemini-3.5-flash")
    _install_cli_process(mock_subprocess, stdout=b"ok")

    secret = "super-secret-token-42"
    with (
        patch(
            "chunkhound.providers.llm.antigravity_cli_provider.logger.debug"
        ) as mock_debug,
        patch("shutil.which", return_value="/usr/local/bin/agy"),
    ):
        await cli.complete(secret)

    logged = " ".join(
        str(call.args[0]) for call in mock_debug.call_args_list if call.args
    )
    assert secret not in logged, "prompt content leaked into the CLI debug log"
    assert "--sandbox" in logged
    # Prompt travels via stdin, so it is neither on argv nor in the log; the log
    # only notes its length.
    assert "stdin" in logged


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "expected_message"),
    [
        pytest.param(
            1,
            b"",
            b"Authentication failed: api_key=secret_1234567890",
            "Antigravity CLI command failed (exit code 1)",
            id="nonzero-exit",
        ),
        pytest.param(
            0,
            json.dumps({"status": "ERROR", "response": "quota exhausted"}).encode(),
            b"",
            None,
            id="non-success-envelope",
        ),
    ],
)
@pytest.mark.asyncio
async def test_cli_failure_is_never_an_answer(
    mock_subprocess, returncode, stdout, stderr, expected_message
):
    """A failed run (nonzero exit or non-SUCCESS envelope) surfaces a curated
    error, never the CLI's raw output or diagnostic body.

    Output can echo the piped prompt, source snippets, and paths (only
    token-shaped secrets are redacted), so it must not reach the user-visible
    RuntimeError or the default-level log; sanitized stderr is debug-only.
    """
    provider = AntigravityCLIProvider(model="gemini-3.5-flash")
    provider.RETRY_BACKOFF_BASE_SECONDS = 0
    _install_cli_process(
        mock_subprocess, stdout=stdout, stderr=stderr, returncode=returncode
    )

    with (
        patch(
            "chunkhound.providers.llm.antigravity_cli_provider.logger.debug"
        ) as mock_debug,
        pytest.raises(RuntimeError) as excinfo,
    ):
        await provider.complete("CLI prompt")

    message = str(excinfo.value)
    assert "secret_1234567890" not in message
    assert "api_key" not in message
    assert "quota exhausted" not in message

    if expected_message is None:
        return
    assert message == expected_message
    # Only the sanitized stderr detail is available, at debug level.
    logged = " ".join(
        str(call.args[0]) for call in mock_debug.call_args_list if call.args
    )
    assert "api_key=[REDACTED]" in logged
    assert "secret_1234567890" not in logged


@pytest.mark.asyncio
async def test_cli_retries_when_exit_zero_returns_nothing(mock_subprocess):
    """An exit-0 attempt with no payload is transient and must be retried: the
    CLI can exit 0 with empty stdout when the backend refuses a request, and the
    answer from a later attempt must still be delivered."""
    provider = AntigravityCLIProvider(model="gemini-3.5-flash")
    provider.RETRY_BACKOFF_BASE_SECONDS = 0  # keep the test fast

    empty = _cli_process(pid=12345)
    ok = _cli_process(
        pid=12346,
        stdout=json.dumps(
            {"status": "SUCCESS", "response": "Recovered answer"}
        ).encode(),
    )
    mock_subprocess.side_effect = [empty, ok]

    result = await provider.complete("CLI prompt")

    assert result.content == "Recovered answer"
    assert mock_subprocess.call_count == 2


@pytest.mark.asyncio
async def test_cli_returns_envelope_response_verbatim(mock_subprocess):
    """The envelope's ``response`` is unwrapped and passed through untouched.

    Structured completions parse this string as JSON, so the envelope must be
    stripped without reshaping its payload. ``complete()`` shows it byte for
    byte (a stray ``strip()`` would drop the trailing newline, which parsing it
    as JSON would hide).
    """
    provider = AntigravityCLIProvider(model="gemini-3.5-flash")
    _install_cli_process(
        mock_subprocess,
        stdout=json.dumps(
            {"status": "SUCCESS", "response": '{"answer": "4"}\n'}
        ).encode(),
    )

    assert (await provider.complete("What is 2+2?")).content == '{"answer": "4"}\n'

    parsed = await provider.complete_structured(
        "What is 2+2?",
        {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    )

    assert parsed == {"answer": "4"}


@pytest.mark.asyncio
async def test_cli_binary_fallback(mock_subprocess):
    _install_cli_process(mock_subprocess, stdout=b"Hello from fallback CLI!")

    with patch(
        "shutil.which",
        side_effect={"agy": None, "antigravity": "/usr/local/bin/antigravity"}.get,
    ):
        provider = AntigravityCLIProvider(model="gemini-3.5-flash")
        result = await provider.complete("CLI prompt")

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello from fallback CLI!"
    mock_subprocess.assert_called_once()
    assert mock_subprocess.call_args.args[0] == "/usr/local/bin/antigravity"


@pytest.mark.asyncio
async def test_cli_binary_path_is_absolute_because_the_run_uses_another_cwd(
    mock_subprocess,
):
    """The CLI runs with its sandbox dir as cwd, so a relative PATH entry would
    be looked up there and fail; resolve it to an absolute path before spawn."""
    _install_cli_process(
        mock_subprocess,
        stdout=json.dumps({"status": "SUCCESS", "response": "ok"}).encode(),
    )

    with patch("shutil.which", return_value="relative-bin/agy"):
        provider = AntigravityCLIProvider(model="gemini-3.5-flash")
        await provider.complete("hi")

    assert mock_subprocess.call_args.args[0] == os.path.abspath("relative-bin/agy")


@pytest.mark.asyncio
async def test_cli_windows_cleanup_never_masks_primary_error():
    """On Windows, best-effort process reaping must never raise: it runs in the
    caller's ``finally``, so an escaping psutil error (e.g. AccessDenied) would
    replace the curated timeout/cancel error. ``_kill_process_tree`` must swallow
    it. Runs on any OS by forcing the win32 branch."""
    import types

    provider = AntigravityCLIProvider(model="gemini-3.5-flash")

    process = AsyncMock()
    process.pid = 12345
    process.returncode = None  # still running -> Windows branch does not early-return
    process.wait = AsyncMock(return_value=0)

    class _FakeError(Exception):
        pass

    class _FakeAccessDeniedError(_FakeError):
        pass

    class _FakeNoSuchProcessError(_FakeError):
        pass

    fake_psutil = types.ModuleType("psutil")
    fake_psutil.Error = _FakeError
    fake_psutil.AccessDenied = _FakeAccessDeniedError
    fake_psutil.NoSuchProcess = _FakeNoSuchProcessError

    def _raise_access_denied(_pid):
        raise _FakeAccessDeniedError("denied")

    fake_psutil.Process = _raise_access_denied

    taskkill_result = MagicMock()
    taskkill_result.returncode = 1  # taskkill fails -> psutil fallback runs
    taskkill_result.stderr = b"access denied"

    with (
        patch(
            "chunkhound.providers.llm.antigravity_cli_provider.sys.platform",
            "win32",
        ),
        patch("shutil.which", return_value="taskkill"),
        patch("subprocess.run", return_value=taskkill_result),
        patch.dict(sys.modules, {"psutil": fake_psutil}),
    ):
        # Must return without raising despite the psutil AccessDenied during
        # the best-effort fallback reap.
        await provider._kill_process_tree(process)


@pytest.mark.asyncio
async def test_sdk_timeout(mock_antigravity_agent):
    """A per-call timeout override must bound ``complete()`` and surface as a
    RuntimeError even when the SDK chat call hangs — and it must honor the
    override, not the larger default request timeout."""
    provider = AntigravityLLMProvider(
        api_key="test-api-key",
        model="gemini-3.5-flash",
        timeout=30,
        target_dir="/tmp/chunkhound-test",
    )

    class _HangingChatAgent:
        def __init__(self, *_args, **_kwargs):
            self.conversation = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def chat(self, _prompt):
            await asyncio.sleep(30)

    mock_antigravity_agent.side_effect = _HangingChatAgent

    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(RuntimeError, match="timed out after"):
        await provider.complete("Test prompt", timeout=0.3)
    elapsed = loop.time() - start

    # Must use the 0.3s override, not the 30s default, and return control.
    assert elapsed < 5, f"complete() did not honor the timeout override ({elapsed}s)"


@pytest.mark.parametrize("teardown", ["releases", "raises"])
@pytest.mark.asyncio
async def test_sdk_abandoned_teardown_is_bounded_and_drained(
    mock_antigravity_agent, teardown
):
    """A teardown that ignores cancellation past the grace window must not hang
    the request: it is retained, then drained when it finishes. A late exception
    must be retrieved and logged, not dropped as "never retrieved"."""
    provider = AntigravityLLMProvider(
        api_key="test-api-key",
        model="gemini-3.5-flash",
        timeout=30,
        target_dir="/tmp/chunkhound-test",
    )
    provider.CLEANUP_GRACE_TIMEOUT = 0.3  # keep the test fast
    response, conversation = _make_sdk_response("done")

    class _StubbornTeardownAgent:
        def __init__(self, *_args, **_kwargs):
            self.conversation = conversation

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            # Resist cancellation past the grace window, then release or raise.
            deadline = asyncio.get_running_loop().time() + 0.8
            while asyncio.get_running_loop().time() < deadline:
                try:
                    await asyncio.sleep(0.8)
                except asyncio.CancelledError:
                    continue
            if teardown == "raises":
                raise RuntimeError("teardown blew up")
            return False

        async def chat(self, _prompt):
            return response

    mock_antigravity_agent.side_effect = _StubbornTeardownAgent

    loop = asyncio.get_running_loop()
    start = loop.time()
    with patch(
        "chunkhound.providers.llm.antigravity_llm_provider.logger.warning"
    ) as mock_warning:
        with pytest.raises(RuntimeError, match="timed out after"):
            await provider.complete("hi", timeout=0.3)
        elapsed = loop.time() - start

        # request_timeout (0.3) + grace (0.3) with headroom; must NOT wait for
        # the stuck teardown before returning control to the caller.
        assert elapsed < 2, f"teardown was not abandoned within grace ({elapsed}s)"
        # The running teardown is RETAINED (owned by the provider), not orphaned.
        assert len(provider._abandoned_teardowns) == 1

        # The done-callback drains the tracked task once __aexit__ finishes, so
        # the provider does not leak the reference (or the late exception).
        drain_deadline = loop.time() + 5.0
        while provider._abandoned_teardowns and loop.time() < drain_deadline:
            await asyncio.sleep(0.05)
        assert not provider._abandoned_teardowns, "teardown task was never drained"

    if teardown == "raises":
        warnings = " ".join(
            str(c.args[0]) for c in mock_warning.call_args_list if c.args
        )
        assert "ultimately failed" in warnings
        assert "teardown blew up" in warnings


@pytest.mark.asyncio
async def test_batch_complete_cancels_siblings_on_failure(
    mock_antigravity_agent,
    sdk_provider,
):
    """A failed batch prompt must cancel still-running siblings so their
    ``Agent`` sessions tear down via ``__aexit__`` instead of lingering as
    orphan tasks that keep touching the workspace after the caller has the error.
    """
    provider = sdk_provider()

    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def fake_complete(prompt, **_kwargs):
        if prompt == "fail":
            # Yield once so both prompts start before the failure propagates
            # through ``asyncio.gather``.
            await asyncio.sleep(0)
            raise RuntimeError("boom")
        started.set()
        try:
            # Simulate a sibling blocked inside ``res.text()``.
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return LLMResponse(
            content="slow-done",
            tokens_used=0,
            model="gemini-3.5-flash",
            finish_reason="stop",
        )

    provider.complete = fake_complete  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="boom"):
        await provider.batch_complete(["fail", "slow"])

    assert started.is_set(), "slow sibling should have entered its session"
    assert cancelled.is_set(), (
        "slow sibling should be cancelled (session torn down) on batch failure, "
        "not left running as an orphan task"
    )


@pytest.mark.asyncio
async def test_sdk_security_constraints(mock_antigravity_agent, sdk_provider):
    provider = sdk_provider()

    agent_mock = _make_agent_mock(mock_antigravity_agent)
    resp_mock, conv_mock = _make_sdk_response("Hello!")

    agent_mock.chat = AsyncMock(return_value=resp_mock)
    agent_mock.conversation = conv_mock

    await provider.complete("Test prompt")

    mock_antigravity_agent.assert_called_once()
    config_passed = mock_antigravity_agent.call_args[1].get("config")

    assert config_passed.capabilities is not None
    assert not config_passed.capabilities.enable_subagents
    enabled_tools = config_passed.capabilities.enabled_tools
    assert enabled_tools is not None
    from google.antigravity.types import BuiltinTools

    # Read-only capability contract: exactly the five inspection tools are
    # enabled, and no write/exec-capable tool leaks in.
    for readonly in (
        BuiltinTools.LIST_DIR,
        BuiltinTools.SEARCH_DIR,
        BuiltinTools.FIND_FILE,
        BuiltinTools.VIEW_FILE,
        BuiltinTools.FINISH,
    ):
        assert readonly in enabled_tools
    assert BuiltinTools.CREATE_FILE not in enabled_tools
    assert len(enabled_tools) == 5

    # The real SDK resolves workspace paths (macOS /tmp -> /private/tmp) while the
    # hermetic fake keeps them as given, so compare the resolved forms.
    assert [os.path.realpath(w) for w in config_passed.workspaces] == [
        os.path.realpath("/tmp/chunkhound-test")
    ]


def _output_limit_provider(
    provider_kind, mock_antigravity_agent, sdk_provider, mock_subprocess
):
    """Build a provider and install its transport mock.

    Returns the provider and the logger path used for output-limit warnings.
    """
    if provider_kind == "sdk":
        provider = sdk_provider()
        agent_mock = _make_agent_mock(mock_antigravity_agent)
        resp_mock, conv_mock = _make_sdk_response("ok")
        agent_mock.chat = AsyncMock(return_value=resp_mock)
        agent_mock.conversation = conv_mock
        logger_path = (
            "chunkhound.providers.llm.antigravity_llm_provider.logger.warning"
        )
    else:
        provider = AntigravityCLIProvider(model="gemini-3.5-flash")
        mock_process = AsyncMock()
        mock_process.pid = 12345
        mock_process.returncode = 0
        mock_process.communicate.return_value = (
            json.dumps({"status": "SUCCESS", "response": "ok"}).encode(),
            b"",
        )
        mock_subprocess.return_value = mock_process
        logger_path = (
            "chunkhound.providers.llm.antigravity_cli_provider.logger.warning"
        )
    return provider, logger_path


@pytest.mark.parametrize("provider_kind", ["sdk", "cli"])
@pytest.mark.asyncio
async def test_numeric_output_limit_warning_says_it_is_ignored(
    provider_kind, mock_antigravity_agent, sdk_provider, mock_subprocess
):
    provider, logger_path = _output_limit_provider(
        provider_kind, mock_antigravity_agent, sdk_provider, mock_subprocess
    )

    with patch(logger_path) as mock_warn:
        await provider.complete("prompt", max_completion_tokens=512)

    mock_warn.assert_called_once()
    message = mock_warn.call_args.args[0]
    assert "max_completion_tokens" in message
    assert "512" in message
    assert "ignored" in message


@pytest.mark.parametrize("provider_kind", ["sdk", "cli"])
@pytest.mark.asyncio
async def test_provider_managed_output_request_logs_no_limit_warning(
    provider_kind, mock_antigravity_agent, sdk_provider, mock_subprocess
):
    provider, logger_path = _output_limit_provider(
        provider_kind, mock_antigravity_agent, sdk_provider, mock_subprocess
    )
    provider.configure_synthesis_output_limit_policy(
        output_limits_enabled=False, fallback_tokens=64_000
    )

    with patch(logger_path) as mock_warn:
        result = await provider.complete(
            "hi", max_completion_tokens=PROVIDER_MANAGED_OUTPUT
        )

    assert result.content == "ok"
    mock_warn.assert_not_called()


@pytest.mark.parametrize("healthy", [True, False], ids=["healthy", "unhealthy"])
@pytest.mark.asyncio
async def test_sdk_health_check(mock_antigravity_agent, sdk_provider, healthy):
    provider = sdk_provider()
    agent_mock = _make_agent_mock(mock_antigravity_agent)

    if healthy:
        resp_mock, conv_mock = _make_sdk_response("pong")
        agent_mock.chat = AsyncMock(return_value=resp_mock)
        agent_mock.conversation = conv_mock

        assert await provider.health_check() == {
            "status": "healthy",
            "provider": "antigravity-sdk",
            "model": "gemini-3.5-flash",
            "test_response": "pong",
        }
    else:
        agent_mock.chat = AsyncMock(side_effect=Exception("Connection failed"))

        health = await provider.health_check()
        assert health["status"] == "unhealthy"
        assert health["provider"] == "antigravity-sdk"
        assert "Connection failed" in health["error"]


_CONSTRAINT_SCHEMA = {
    "type": "object",
    "properties": {
        "num_val": {
            "type": "number",
            "minimum": 1.0,
            "maximum": 5.0,
            "exclusiveMinimum": 0.5,
            "exclusiveMaximum": 5.5,
        },
        "str_val": {
            "type": "string",
            "minLength": 2,
            "maxLength": 10,
            "pattern": "^[a-z]+$",
        },
        "arr_val": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 1,
            "maxItems": 3,
        },
        "enum_val": {"type": "string", "enum": ["red", "blue"]},
        "enum_arr": {
            "type": "array",
            "items": {"type": "string", "enum": ["apple", "banana"]},
        },
    },
    "required": ["num_val", "enum_val"],
    "additionalProperties": False,
}
_ROOT_REF_SCHEMA = {
    "$ref": "#/$defs/Result",
    "$defs": {
        "Result": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
    },
}
_BASE_VALID = {"num_val": 3.0, "enum_val": "red"}


@pytest.mark.parametrize(
    ("schema", "valid", "invalid", "expected_fields"),
    [
        pytest.param(
            _CONSTRAINT_SCHEMA,
            _BASE_VALID,
            [
                {"num_val": 0.5, "enum_val": "red"},  # exclusiveMinimum
                {"num_val": 5.5, "enum_val": "red"},  # exclusiveMaximum
                {"num_val": 6.0, "enum_val": "red"},  # maximum
            ],
            None,
            id="numeric-bounds",
        ),
        pytest.param(
            _CONSTRAINT_SCHEMA,
            {**_BASE_VALID, "str_val": "abc"},
            [
                {**_BASE_VALID, "str_val": "a"},  # minLength
                {**_BASE_VALID, "str_val": "abcdefghiklmn"},  # maxLength
                {**_BASE_VALID, "str_val": "abc1"},  # pattern
            ],
            None,
            id="string-length-and-pattern",
        ),
        pytest.param(
            _CONSTRAINT_SCHEMA,
            {**_BASE_VALID, "arr_val": [1, 2]},
            [
                {**_BASE_VALID, "arr_val": []},  # minItems
                {**_BASE_VALID, "arr_val": [1, 2, 3, 4]},  # maxItems
            ],
            None,
            id="array-size",
        ),
        pytest.param(
            _CONSTRAINT_SCHEMA,
            _BASE_VALID,
            [{**_BASE_VALID, "enum_val": "green"}],
            None,
            id="scalar-enum",
        ),
        pytest.param(
            _CONSTRAINT_SCHEMA,
            {**_BASE_VALID, "enum_arr": ["apple", "banana"]},
            [{**_BASE_VALID, "enum_arr": ["orange"]}],
            None,
            id="array-enum",
        ),
        pytest.param(
            _CONSTRAINT_SCHEMA,
            _BASE_VALID,
            [{**_BASE_VALID, "extra_field": "forbidden"}],
            None,
            id="additional-properties-forbidden",
        ),
        pytest.param(
            _ROOT_REF_SCHEMA,
            {"name": "chunkhound"},
            [],
            {"name"},
            id="root-ref-compiles-to-referenced-model",
        ),
    ],
)
def test_sdk_compile_schema_to_pydantic_constraints(
    sdk_provider, schema, valid, invalid, expected_fields
):
    model_cls = sdk_provider()._compile_schema_to_pydantic(copy.deepcopy(schema))

    instance = model_cls(**valid)
    for field, value in valid.items():
        assert getattr(instance, field) == value

    for kwargs in invalid:
        with pytest.raises(ValidationError):
            model_cls(**kwargs)

    if expected_fields is not None:
        assert expected_fields <= set(model_cls.model_fields)


def test_sdk_compile_schema_allof_merges_intersection(
    mock_antigravity_agent,
    sdk_provider,
):
    """allOf is an intersection: subschemas merge into one model that
    requires all fields."""
    provider = sdk_provider()
    schema = {
        "$defs": {
            "Base": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            }
        },
        "allOf": [{"$ref": "#/$defs/Base"}],
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    model_cls = provider._compile_schema_to_pydantic(schema)

    valid = model_cls(id=1, name="chunkhound")
    assert valid.id == 1
    assert valid.name == "chunkhound"

    with pytest.raises(ValidationError):
        model_cls(name="chunkhound")
    with pytest.raises(ValidationError):
        model_cls(id=1)


@pytest.mark.parametrize("comp_key", ["anyOf", "oneOf"])
def test_sdk_root_union_schema_fails_closed(
    mock_antigravity_agent,
    comp_key,
    sdk_provider,
):
    """A root anyOf/oneOf schema raises a clear ChunkHound error, not a cryptic
    SDK config-build failure. The SDK's response_schema needs a single model
    class, not a typing.Union, so this is rejected up front."""
    provider = sdk_provider()
    schema = {
        comp_key: [
            {"type": "object", "properties": {"a": {"type": "string"}}},
            {"type": "object", "properties": {"b": {"type": "integer"}}},
        ]
    }

    with pytest.raises(ValueError, match=f"root '{comp_key}'"):
        provider._compile_schema_to_pydantic(schema)




# --- Review follow-ups ---


class _RecordingPolicy:
    """Delegates to the SDK's policy helpers and records which rules we ask for."""

    def __init__(self, real):
        self._real = real
        self.calls: list[tuple[str, ...]] = []

    def deny_all(self):
        self.calls.append(("deny_all",))
        return self._real.deny_all()

    def allow(self, tool):
        self.calls.append(("allow", tool))
        return self._real.allow(tool)


def test_sdk_policy_is_deny_all_then_read_only_allowlist(monkeypatch, sdk_provider):
    """The tool policy is a deny-all baseline followed by exactly the five
    read-only inspection tools. Asserted on the rules we request, so it holds
    with the real SDK and with the hermetic fake alike: a swapped-in write-capable
    allow rule fails here even when the SDK package is not installed."""
    import importlib

    hooks = importlib.import_module("google.antigravity.hooks")
    recorder = _RecordingPolicy(hooks.policy)
    monkeypatch.setattr(hooks, "policy", recorder)

    sdk_provider()._build_agent_config()

    assert recorder.calls == [
        ("deny_all",),
        ("allow", "list_directory"),
        ("allow", "search_directory"),
        ("allow", "find_file"),
        ("allow", "view_file"),
        ("allow", "finish"),
    ]


def test_sdk_requires_target_dir(sdk_provider):
    """Without a workspace the SDK would fall back to the process working
    directory, so construction fails instead of guessing."""
    with pytest.raises(ValueError, match="target_dir"):
        sdk_provider(target_dir=None)


class _StuckAgent:
    """Agent whose chat never returns and whose teardown resists cancellation."""

    def __init__(self, *_args, **_kwargs):
        self.conversation = None

    async def __aenter__(self):
        return self

    async def chat(self, _prompt):
        await asyncio.sleep(3600)

    async def __aexit__(self, *_exc):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.5
        while loop.time() < deadline:
            try:
                await asyncio.sleep(1.5)
            except asyncio.CancelledError:
                continue
        return False


@pytest.mark.asyncio
async def test_sdk_caller_cancellation_during_teardown_grace_is_not_swallowed(
    mock_antigravity_agent, sdk_provider
):
    """If the caller is cancelled while a timed-out session is still tearing down,
    the cancellation must reach the caller. Swallowing it would turn a cancelled
    request into a normal timeout error and let a cancelled batch carry on."""
    provider = sdk_provider()
    provider.CLEANUP_GRACE_TIMEOUT = 1.0
    mock_antigravity_agent.side_effect = _StuckAgent

    task = asyncio.create_task(provider.complete("hi", timeout=0.2))
    await asyncio.sleep(0.5)  # request timeout fired; teardown grace is running
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    # Let the stuck teardown finish so nothing outlives the test.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while provider._abandoned_teardowns and loop.time() < deadline:
        await asyncio.sleep(0.1)
    assert not provider._abandoned_teardowns


@pytest.mark.asyncio
async def test_cli_windows_cleanup_leaves_the_pid_alone_once_process_is_reaped():
    """After taskkill fails and the process is then reaped, its pid may already
    belong to an unrelated process, so the psutil fallback must not touch it."""
    import types

    provider = AntigravityCLIProvider(model="gemini-3.5-flash")

    process = AsyncMock()
    process.pid = 12345
    process.returncode = None

    def _exit_while_waiting():
        process.returncode = 0
        return 0

    process.wait = AsyncMock(side_effect=_exit_while_waiting)

    psutil_pids: list[int] = []
    fake_psutil = types.ModuleType("psutil")
    fake_psutil.Error = Exception
    fake_psutil.Process = lambda pid: psutil_pids.append(pid)

    taskkill_result = MagicMock()
    taskkill_result.returncode = 1  # taskkill fails -> the psutil fallback is eligible
    taskkill_result.stderr = b""

    with (
        patch(
            "chunkhound.providers.llm.antigravity_cli_provider.sys.platform",
            "win32",
        ),
        patch("shutil.which", return_value="taskkill"),
        patch("subprocess.run", return_value=taskkill_result),
        patch.dict(sys.modules, {"psutil": fake_psutil}),
    ):
        await provider._kill_process_tree(process)

    assert psutil_pids == []
