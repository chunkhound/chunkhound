"""Unit tests for the Antigravity CLI provider (``agy`` subprocess transport)."""

import asyncio
import json
import os
import signal
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from chunkhound.interfaces.llm_provider import PROVIDER_MANAGED_OUTPUT, LLMResponse
from chunkhound.providers.llm.antigravity_cli_provider import AntigravityCLIProvider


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
    fallback_path = "/usr/local/bin/antigravity"

    with patch(
        "shutil.which",
        side_effect={"agy": None, "antigravity": fallback_path}.get,
    ):
        provider = AntigravityCLIProvider(model="gemini-3.5-flash")
        result = await provider.complete("CLI prompt")

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello from fallback CLI!"
    mock_subprocess.assert_called_once()
    # The provider makes the resolved path absolute (see the next test), and on
    # Windows that also normalizes the POSIX-looking stub to a drive path.
    assert mock_subprocess.call_args.args[0] == os.path.abspath(fallback_path)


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


def _output_limit_provider(mock_subprocess):
    """Build a CLI provider and install its transport mock.

    Returns the provider and the logger path used for output-limit warnings.
    """
    provider = AntigravityCLIProvider(model="gemini-3.5-flash")
    mock_process = AsyncMock()
    mock_process.pid = 12345
    mock_process.returncode = 0
    mock_process.communicate.return_value = (
        json.dumps({"status": "SUCCESS", "response": "ok"}).encode(),
        b"",
    )
    mock_subprocess.return_value = mock_process
    logger_path = "chunkhound.providers.llm.antigravity_cli_provider.logger.warning"
    return provider, logger_path


@pytest.mark.asyncio
async def test_numeric_output_limit_warning_says_it_is_ignored(mock_subprocess):
    provider, logger_path = _output_limit_provider(mock_subprocess)

    with patch(logger_path) as mock_warn:
        await provider.complete("prompt", max_completion_tokens=512)

    mock_warn.assert_called_once()
    message = mock_warn.call_args.args[0]
    assert "max_completion_tokens" in message
    assert "512" in message
    assert "ignored" in message


@pytest.mark.asyncio
async def test_provider_managed_output_request_logs_no_limit_warning(mock_subprocess):
    provider, logger_path = _output_limit_provider(mock_subprocess)
    provider.configure_synthesis_output_limit_policy(
        output_limits_enabled=False, fallback_tokens=64_000
    )

    with patch(logger_path) as mock_warn:
        result = await provider.complete(
            "hi", max_completion_tokens=PROVIDER_MANAGED_OUTPUT
        )

    assert result.content == "ok"
    mock_warn.assert_not_called()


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
