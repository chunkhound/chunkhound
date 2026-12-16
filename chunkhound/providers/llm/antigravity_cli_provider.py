import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from loguru import logger

from chunkhound.interfaces.llm_provider import (
    OutputLimitCapability,
    OutputLimitMetadata,
)
from chunkhound.providers.llm.base_cli_provider import (
    BaseCLIProvider,
    build_cli_argv,
    resolve_cli_binary,
    terminate_cli_process,
)
from chunkhound.utils.text_sanitization import sanitize_error_text
from chunkhound.utils.windows_constants import get_utf8_env


class AntigravityCLIProvider(BaseCLIProvider):
    """CLI provider wrapping the agy / antigravity command.

    Concurrency is inherited from ``BaseCLIProvider`` (3) and should stay above
    1: ``agy`` carries a large fixed system prompt (~19k input tokens even for a
    one-line prompt), so at concurrency 1 one research run took ~7 minutes —
    long enough for callers to give up before the answer arrived.
    """

    # Delay before re-spawning after an attempt that exited 0 without a usable
    # payload. Shaped like one of the repo's async retry delays
    # (e.g. utils/fetchurl.py), with a lower cap because these are local
    # subprocess spawns. Deterministic delay keeps the retry path cheap and
    # reproducible to test.
    RETRY_BACKOFF_BASE_SECONDS = 0.5
    RETRY_BACKOFF_MAX_SECONDS = 4.0

    def _get_provider_name(self) -> str:
        return "antigravity-cli"

    @property
    def output_limit_metadata(self) -> OutputLimitMetadata:
        """The CLI is never given an output cap, so omitting one is always valid."""
        return OutputLimitMetadata(omission=OutputLimitCapability.SUPPORTED)

    @staticmethod
    def _resolve_binary() -> str:
        """Absolute path to ``agy``, falling back to ``antigravity``.

        Uses the shared PATHEXT-aware resolver, then makes the result absolute:
        ``shutil.which`` can return a cwd-relative path when PATH has a relative
        entry, and the subprocess runs with a different ``cwd`` (its sandbox).

        Raises:
            RuntimeError: If neither binary is installed. ``BaseCLIProvider``
                re-raises ``RuntimeError`` unchanged, so this message reaches
                the user.
        """
        for name in ("agy", "antigravity"):
            try:
                return os.path.abspath(resolve_cli_binary(name))
            except FileNotFoundError:
                continue
        raise RuntimeError(
            "Antigravity CLI binary ('agy' or 'antigravity') not found. "
            "Ensure it is installed and configured in your system PATH."
        )

    async def _run_cli_command(
        self,
        prompt: str,
        system: str | None = None,
        max_completion_tokens: int | None = None,
        timeout: int | None = None,
    ) -> str:
        """Run the CLI and return its output.

        The CLI can exit 0 with an empty payload when the backend transiently
        refuses a request, so such an attempt is re-spawned up to ``max_retries``
        times. A non-SUCCESS JSON envelope status is a definitive failure and is
        raised immediately; a non-zero exit, timeout, or missing binary also
        fails on the first attempt.

        A timeout applies to each attempt, so the worst case is
        ``max_retries * timeout`` plus backoff.

        Returns the payload, or "" when no attempt produced usable content;
        ``BaseCLIProvider.complete()`` owns the user-facing error for that case.
        """
        self._warn_ignored_output_limit(
            max_completion_tokens,
            "Antigravity CLI does not support limiting output tokens via "
            "max_completion_tokens.",
        )

        request_timeout = timeout if timeout is not None else self._timeout

        # Resolved before the try block below, so the in-loop
        # `except FileNotFoundError` handler cannot cover a missing binary.
        binary_path = self._resolve_binary()

        merged_prompt = self._merge_prompts(prompt, system)

        # The prompt goes via stdin, never the --print flag. agy v1.1.1 made
        # flag-supplied prompts stop reading stdin and made --print/-p consume
        # the next argv token, so --print would both leak the prompt into
        # process listings and swallow the next flag (e.g. --model). Without it,
        # agy auto-detects the piped non-TTY stdin and reads the prompt headless,
        # keeping source snippets, paths, and secrets out of argv/``ps`` and
        # avoiding ARG_MAX limits, like the other CLI providers.
        flags = [
            "--sandbox",
            # Indexed source content routinely starts with '/' (paths, comments).
            # Without this flag agy would expand such a prompt as a slash command
            # or skill instead of sending it to the model.
            "--disable-slash-commands",
            # JSON print mode returns {"status": ..., "response": ...}, which
            # separates "the model produced nothing" from "the run failed" —
            # text mode collapses both into empty stdout. The literal "json" must
            # stay adjacent: --output-format consumes the next argv token, the
            # same hazard documented for --print above.
            "--output-format",
            "json",
        ]
        if self._model:
            flags.extend(["--model", self._model])
        # build_cli_argv wraps Windows ``.cmd`` shims (a direct CreateProcess of
        # one raises WinError 193); every flag must go through it, not after it.
        cmd = build_cli_argv(binary_path, *flags)

        # Allowlist, not inherit: prevents credentials and plugin hijacking.
        # Windows yields upper-case keys from os.environ (CPython upper-cases
        # them), so the system keys must be upper-case here too.
        safe_keys = {
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "USERPROFILE",
            "TERM",
            "SHELL",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "LC_MESSAGES",
            "SYSTEMROOT",
            "SYSTEMDRIVE",
            "COMSPEC",
            "PATHEXT",
            "WINDIR",
            "APPDATA",
            "LOCALAPPDATA",
            # agy is a Go binary: it needs the standard proxy/CA variables
            # (incl. AGY_CA_CERTS) to reach corporate networks. Lower-case
            # spellings matter on POSIX; Node/Python-only CA variables stay out.
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "no_proxy",
            "all_proxy",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "AGY_CA_CERTS",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_CACHE_HOME",
        }
        base_env = get_utf8_env({k: v for k, v in os.environ.items() if k in safe_keys})

        # HOME/USERPROFILE/APPDATA/LOCALAPPDATA are intentionally preserved (a
        # documented sandboxing tradeoff) because the CLI needs them to locate
        # its authentication credentials.

        # Only the binary and flags are logged; the prompt is delivered via
        # stdin, is never logged (it can carry source snippets, paths, or
        # secrets), and is summarized by length.
        logger.debug(
            f"Executing CLI command: {' '.join(cmd)} "
            f"(prompt via stdin: {len(merged_prompt)} chars) in sandboxed mode"
        )

        # max_retries counts total attempts, matching the sibling CLI providers.
        # Clamped to at least one so a misconfigured 0 still runs the CLI once
        # instead of silently reporting an empty response without spawning it.
        attempts = max(1, self._max_retries)
        for attempt in range(attempts):
            if attempt > 0:
                await asyncio.sleep(
                    min(
                        self.RETRY_BACKOFF_MAX_SECONDS,
                        self.RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)),
                    )
                )

            # No except clause by design: a retryable outcome is signalled by
            # the returned stdout, never by an exception. Non-retryable failures
            # (non-zero exit, timeout, missing binary, cancellation) propagate.
            stdout_text, stderr_text = await self._run_cli_attempt(
                cmd, merged_prompt, base_env, request_timeout
            )
            content, status = self._parse_cli_output(stdout_text)
            if status is not None and status.strip().upper() != "SUCCESS":
                # A JSON envelope status is authoritative: retrying a quota,
                # auth, or other terminal failure only multiplies the wait.
                raise RuntimeError(
                    "Antigravity CLI reported status "
                    f"{sanitize_error_text(status)[:80]!r}"
                )
            if content.strip():
                return content

            self._log_unusable_attempt(
                attempt, attempts, stdout_text, status, stderr_text
            )

        # "" lets the existing empty-response check in BaseCLIProvider raise its
        # curated, prompt-free error, identical to the single-attempt behaviour.
        return ""

    def _parse_cli_output(self, stdout_text: str) -> tuple[str, str | None]:
        """Split the CLI's JSON print-mode envelope into (content, status).

        Non-envelope stdout is returned verbatim with a None status, so CLI builds
        that ignore --output-format still work. Cannot raise: it runs outside the
        attempt's try block so a parse failure is never rewrapped into a
        RuntimeError carrying model output. ``content`` is returned verbatim
        (never stripped).
        """
        try:
            envelope = json.loads(stdout_text)
        except json.JSONDecodeError:
            return stdout_text, None

        if not isinstance(envelope, dict):
            return stdout_text, None

        response = envelope.get("response")
        status = envelope.get("status")
        return (
            response if isinstance(response, str) else "",
            status if isinstance(status, str) else None,
        )

    def _log_unusable_attempt(
        self,
        attempt: int,
        attempts: int,
        stdout_text: str,
        status: str | None,
        stderr_text: str,
    ) -> None:
        """Debug-log why an exit-0 attempt yielded nothing usable.

        Debug level and stderr only: raw CLI output can echo the piped prompt,
        source snippets, and paths, and stdout carries model output — neither
        belongs in a default-level log or a raised message.
        """
        if not stdout_text.strip():
            detail = "empty stdout"
        elif status is not None:
            detail = f"status={status!r}"
        else:
            detail = "no usable response in output"
        logger.debug(
            f"Antigravity CLI attempt {attempt + 1}/{attempts} "
            f"returned no usable content ({detail})"
        )

        raw_err = stderr_text.strip()
        if raw_err:
            logger.debug(f"Antigravity CLI stderr: {sanitize_error_text(raw_err)}")

    async def _run_cli_attempt(
        self,
        cmd: list[str],
        merged_prompt: str,
        base_env: dict[str, str],
        request_timeout: int,
    ) -> tuple[str, str]:
        """Spawn the CLI once and return its decoded (stdout, stderr).

        Each attempt owns its sandbox temp dir and process-tree cleanup, keeping
        create/remove and spawn/reap paired in one scope so a retry never
        inherits a previous attempt's working directory or unreaped descendants.

        Raises:
            RuntimeError: If the CLI is missing, exits non-zero, or times out.
        """
        env = dict(base_env)
        process = None
        captured_process_pid: int | None = None
        temp_dir = tempfile.mkdtemp(prefix="chunkhound-antigravity-")

        # TMPDIR/TMP/TEMP are excluded from the allowlist above. Point them at
        # temp_dir so the CLI (or a descendant) writing via tempfile.* stays
        # inside the sandbox dir that cleanup removes, instead of surviving in
        # the inherited system/user temp location.
        env["TMPDIR"] = temp_dir
        env["TMP"] = temp_dir
        env["TEMP"] = temp_dir

        try:
            # Neutral CWD prevents local config scans.
            if sys.platform == "win32":
                create_new_process_group = getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    cwd=temp_dir,
                    creationflags=create_new_process_group,
                )
            else:
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    cwd=temp_dir,
                    start_new_session=True,
                )

            if sys.platform != "win32":
                captured_process_pid = process.pid

            # Wait for completion. The prompt is written to stdin (agy reads the
            # piped, non-TTY stdin as the prompt when no prompt flag is given);
            # communicate() writes it, closes stdin (EOF), and drains stdout/stderr.
            stdout, stderr = await asyncio.wait_for(
                process.communicate(input=merged_prompt.encode("utf-8")),
                timeout=request_timeout,
            )

            # Keep raw CLI output OUT of user-facing errors and default-level
            # logs. It can echo the piped prompt, source snippets, and file
            # paths, and sanitize_error_text() only redacts token-shaped
            # secrets. Decode stderr only (never stdout, which carries model
            # output), surface it at debug for troubleshooting, and raise a
            # curated exit-code-only message.
            stderr_text = (stderr or b"").decode("utf-8", errors="ignore")

            if process.returncode != 0:
                raw_err = stderr_text.strip()
                if raw_err:
                    logger.debug(
                        f"Antigravity CLI stderr: {sanitize_error_text(raw_err)}"
                    )
                hint = ""
                if any(
                    marker in raw_err.lower()
                    for marker in self.UNSUPPORTED_FLAG_MARKERS
                ):
                    hint = (
                        "Antigravity CLI 1.1.9 or newer is required; "
                        "run `agy update`."
                    )
                message = (
                    f"Antigravity CLI command failed "
                    f"(exit code {process.returncode})"
                )
                if hint:
                    message = f"{message}. {hint}"
                logger.error(message)
                raise RuntimeError(message)

            return stdout.decode("utf-8", errors="ignore"), stderr_text

        except FileNotFoundError as fnf:
            logger.error(f"Antigravity CLI binary not found: {fnf}")
            raise RuntimeError(
                "Antigravity CLI binary ('agy' or 'antigravity') not found. "
                "Ensure it is installed and configured in your system PATH."
            ) from fnf
        except TimeoutError as te:
            logger.error(f"Antigravity CLI command timed out after {request_timeout}s")
            raise RuntimeError(
                f"Antigravity CLI command timed out after {request_timeout}s"
            ) from te
        except Exception as e:
            if not isinstance(e, RuntimeError):
                logger.error(f"Antigravity CLI execution failed: {e}")
                raise RuntimeError(f"Antigravity CLI execution failed: {e}") from e
            raise
        finally:
            try:
                # Run process-tree cleanup regardless of exit code. If ``agy``
                # exited (0 or nonzero) but left a background descendant alive,
                # the process group is still live and must be reaped; guarding on
                # ``returncode is None`` would skip that orphan. On the normal
                # success path the Unix group kill hits an empty group and the
                # ``ProcessLookupError`` is swallowed, so this is a no-op.
                if process is not None:
                    await asyncio.shield(
                        terminate_cli_process(
                            process,
                            pgid=captured_process_pid,
                            reap_orphans_after_exit=True,
                        )
                    )
            finally:
                # Runs even if the shielded await above re-raises CancelledError
                # (cancellation during process-tree teardown), so the per-attempt
                # temp working directory is never leaked. rmtree with ignore_errors=True
                # is synchronous and cannot itself raise.
                shutil.rmtree(temp_dir, ignore_errors=True)

    async def health_check(self) -> dict[str, Any]:
        """Override the base check so the literal 4096 default stays quiet."""
        try:
            response = await self.complete(
                "Say 'OK'",
                max_completion_tokens=4096,
                timeout=self.HEALTH_CHECK_TIMEOUT,
            )
            return {
                "status": "healthy",
                "provider": self.name,
                "model": self._model,
                "test_response": response.content[:50],
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "provider": self.name,
                "error": str(e),
            }
