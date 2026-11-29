import asyncio
import json
import os
import shutil
import signal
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
)
from chunkhound.utils.text_sanitization import sanitize_error_text
from chunkhound.utils.windows_constants import get_utf8_env


class AntigravityCLIProvider(BaseCLIProvider):
    """CLI LLM provider wrapping the agy / antigravity CLI command.

    Synthesis concurrency is inherited from ``BaseCLIProvider`` (3) and should
    stay above 1: ``agy`` is an agent CLI that carries a large fixed system
    prompt (~19k input tokens even for a one-line prompt), so a research run
    issues dozens of multi-second spawns. At concurrency 1 a single run took ~7
    minutes, long enough for callers to give up before the answer arrived.
    """

    # Delay before re-spawning after an attempt that exited 0 without a usable
    # payload. Shaped like the repo's only other async retry delay
    # (utils/fetchurl.py), with a lower cap because these are local subprocess
    # spawns. Deterministic delay keeps the retry path cheap and reproducible to
    # test.
    RETRY_BACKOFF_BASE_SECONDS = 0.5
    RETRY_BACKOFF_MAX_SECONDS = 4.0

    def _get_provider_name(self) -> str:
        """Get the provider name."""
        return "antigravity-cli"

    @property
    def output_limit_metadata(self) -> OutputLimitMetadata:
        """The CLI is never given an output cap, so omitting one is always valid."""
        return OutputLimitMetadata(omission=OutputLimitCapability.SUPPORTED)

    @staticmethod
    def _resolve_binary() -> str:
        """Absolute path to ``agy``, falling back to ``antigravity``.

        Uses the shared resolver (PATHEXT-aware, so Windows ``.cmd`` shims are
        found). ``shutil.which`` may return a path relative to the current
        directory when PATH has a relative entry; the subprocess runs with a
        different ``cwd`` (its sandbox dir), so the path is made absolute here.

        Raises:
            RuntimeError: If neither binary is installed. Raised directly with
                actionable guidance; ``BaseCLIProvider.complete()`` re-raises
                ``RuntimeError`` unchanged so the user sees this message.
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
        """Run CLI command and return output.

        The CLI can exit 0 with an empty or non-SUCCESS payload when the backend
        transiently refuses a request, so an attempt that produces no usable
        content is re-spawned up to ``max_retries`` times. A non-zero exit, a
        timeout, or a missing binary is not transient and still fails on the
        first attempt.

        Args:
            prompt: User prompt
            system: Optional system prompt
            max_completion_tokens: Maximum tokens to generate.
                Note: Unsupported by the underlying CLI and ignored.
            timeout: Optional timeout override

        Returns:
            The response payload from the CLI, or an empty string when no
            attempt produced usable content — BaseCLIProvider.complete() owns
            the user-facing error for that case.

        Raises:
            RuntimeError: If CLI command fails
        """
        if max_completion_tokens is not None and max_completion_tokens != 4096:
            logger.warning(
                "Antigravity CLI does not support limiting output tokens "
                "via max_completion_tokens. "
                f"Requested limit of {max_completion_tokens} is ignored."
            )

        request_timeout = timeout if timeout is not None else self._timeout

        # Resolved before the try block below, so the in-loop
        # `except FileNotFoundError` handler cannot cover a missing binary.
        binary_path = self._resolve_binary()

        # Merge system prompt if provided
        merged_prompt = self._merge_prompts(prompt, system)

        # Build CLI command. The prompt is delivered via stdin and NOT via the
        # --print flag. agy v1.1.1 changed print-mode input handling: when a
        # prompt is supplied through a flag it "no longer reads stdin" (changelog
        # 1.1.1), and --print/-p consume the following argv token as their value.
        # So including --print here both (a) leaks the prompt into process
        # listings and (b) makes agy swallow the next flag (e.g. --model) as the
        # prompt. Omitting --print lets agy auto-detect the piped, non-TTY stdin
        # and run headless, reading the prompt from stdin — keeping source
        # snippets, paths, and secrets out of argv/`ps` and avoiding ARG_MAX
        # limits, consistent with the other CLI providers.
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

        # Clone and sanitize environment variables to prevent credentials
        # or plugin hijacking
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
            "SystemRoot",
            "SystemDrive",
            "ComSpec",
            "PATHEXT",
            "WINDIR",
            "APPDATA",
            "LOCALAPPDATA",
        }
        base_env = get_utf8_env({k: v for k, v in os.environ.items() if k in safe_keys})

        # Note: We intentionally preserve HOME, USERPROFILE, APPDATA, and
        # LOCALAPPDATA rather than redirecting them to the temp directory. While
        # this exposes user-level configuration to the CLI (a documented
        # sandboxing tradeoff), it is strictly required for the CLI to locate its
        # authentication credentials.

        # The prompt is delivered via stdin, so it is not part of cmd and cannot
        # leak through this log. Only the binary and flags are logged; the prompt
        # is never logged (it can carry source snippets, paths, or secrets from
        # the user's workspace) and is summarized by length.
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

            # This loop deliberately has no except clause: a retryable outcome is
            # signalled by the returned stdout, never by an exception. Every
            # non-retryable failure raised by an attempt (non-zero exit, timeout,
            # missing binary, cancellation) passes straight through unchanged.
            stdout_text, stderr_text = await self._run_cli_attempt(
                cmd, merged_prompt, base_env, request_timeout
            )
            content, status = self._parse_cli_output(stdout_text)
            if content.strip() and (
                status is None or status.strip().upper() == "SUCCESS"
            ):
                return content

            self._log_unusable_attempt(
                attempt, attempts, stdout_text, status, stderr_text
            )

        # No attempt produced usable content. Returning "" lets the existing
        # empty-response check in BaseCLIProvider.complete() /
        # complete_structured() raise its curated, prompt-free error, keeping the
        # user-facing message identical to the single-attempt behaviour.
        return ""

    def _parse_cli_output(self, stdout_text: str) -> tuple[str, str | None]:
        """Split the CLI's JSON print-mode envelope into (content, status).

        Stdout that is not a JSON object is passed through verbatim with a None
        status, so a CLI build that ignores --output-format still works. Cannot
        raise: this runs outside the attempt's try block precisely so a parsing
        failure can never be rewrapped into a RuntimeError carrying model output.

        Args:
            stdout_text: Decoded stdout from one CLI attempt

        Returns:
            (content, status) where content is the envelope's response field
            verbatim (never stripped), or the raw stdout when it is not an
            envelope, and status is the envelope's status field when present.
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
        """Record why an exit-0 attempt yielded nothing usable.

        Debug level only, and stderr only. The CLI's raw output can echo the
        piped prompt, source snippets, and workspace paths, and stdout carries
        model output — neither belongs in a default-level log or in any raised
        message.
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

        Each attempt owns its own sandbox temp directory and its own process-tree
        cleanup, so the create/remove and spawn/reap invariants stay paired
        inside a single scope and a retry never inherits a previous attempt's
        working directory or its not-yet-reaped descendants.

        Raises:
            RuntimeError: If the CLI is missing, exits non-zero, or times out
        """
        env = dict(base_env)
        process = None
        captured_process_pid: int | None = None
        temp_dir = tempfile.mkdtemp(prefix="chunkhound-antigravity-")

        # Scope the child's temp-file APIs to the per-attempt temp dir. TMPDIR/TMP/
        # TEMP are omitted from the env allowlist above, so without this the CLI
        # (or a descendant) writing via tempfile.* would land in the inherited
        # system/user temp location and survive the final rmtree(temp_dir).
        # Pointing them at temp_dir keeps those writes inside the sandbox dir
        # that cleanup removes.
        env["TMPDIR"] = temp_dir
        env["TMP"] = temp_dir
        env["TEMP"] = temp_dir

        try:
            # Create subprocess with neutral CWD to prevent local config scans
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
                logger.error(
                    f"Antigravity CLI command failed (exit code {process.returncode})"
                )
                raise RuntimeError(
                    f"Antigravity CLI command failed (exit code {process.returncode})"
                )

            return stdout.decode("utf-8", errors="ignore"), stderr_text

        except FileNotFoundError as fnf:
            logger.error(f"Antigravity CLI binary not found: {fnf}")
            raise RuntimeError(
                "Antigravity CLI binary ('agy' or 'antigravity') not found. "
                "Ensure it is installed and configured in your system PATH."
            ) from fnf
        except asyncio.TimeoutError as te:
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
                        self._kill_process_tree(
                            process, pgid=captured_process_pid, env=env
                        )
                    )
            finally:
                # Runs even if the shielded await above re-raises CancelledError
                # (cancellation during process-tree teardown), so the per-attempt
                # temp working directory is never leaked. rmtree with ignore_errors=True
                # is synchronous and cannot itself raise.
                shutil.rmtree(temp_dir, ignore_errors=True)

    async def _kill_process_tree(
        self,
        process: asyncio.subprocess.Process,
        *,
        pgid: int | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        """Terminate an antigravity subprocess and its descendants."""
        if sys.platform == "win32":
            # No process group / job object is captured on Windows, so cleanup
            # targets ``process.pid`` directly. Once the process has exited its
            # PID may be reused, so reaping by PID after exit could kill an
            # unrelated tree. Only reap while the process is still running
            # (cancellation/timeout); orphan-after-clean-exit reaping is a
            # documented Unix-only capability here.
            if process.returncode is not None:
                return
            taskkill_success = False
            try:
                taskkill_path = shutil.which("taskkill") or "taskkill"
                res = await asyncio.to_thread(
                    subprocess.run,
                    [taskkill_path, "/T", "/PID", str(process.pid), "/F"],
                    capture_output=True,
                    check=False,
                    timeout=10,
                    env=env,
                )
                if res.returncode != 0:
                    logger.warning(
                        "Windows taskkill exited with code "
                        f"{res.returncode}: "
                        f"{res.stderr.decode('utf-8', errors='ignore')}"
                    )
                else:
                    taskkill_success = True
            except (FileNotFoundError, subprocess.SubprocessError, OSError) as e:
                logger.debug(
                    f"Windows taskkill failed during Antigravity CLI cleanup: {e}"
                )

            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except (asyncio.TimeoutError, ProcessLookupError):
                pass

            # Only reach for the pid when the process is still ours: once it has
            # exited and been reaped the pid can belong to an unrelated process.
            if not taskkill_success and process.returncode is None:
                try:
                    import psutil

                    try:
                        parent = psutil.Process(process.pid)
                        for child in parent.children(recursive=True):
                            try:
                                child.kill()
                            except (psutil.Error, OSError):
                                pass
                        parent.kill()
                    except (psutil.Error, OSError) as e:
                        # Best-effort reaping must never raise: this runs in the
                        # caller's ``finally``, where an escaping exception (e.g.
                        # ``psutil.AccessDenied``) would replace the curated
                        # timeout/cancel error the user should see.
                        logger.debug(
                            f"Windows psutil cleanup failed (best-effort): {e}"
                        )
                except ImportError:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except (asyncio.TimeoutError, ProcessLookupError):
                    pass
            return

        process_group_id = pgid if pgid is not None else process.pid
        if isinstance(process_group_id, (int, float)) and process_group_id <= 1:
            logger.warning(
                f"Invalid process group ID for termination: {process_group_id}. "
                "Skipping group kill."
            )
            try:
                process.kill()
            except ProcessLookupError:
                pass
            return

        try:
            os.killpg(process_group_id, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except (asyncio.TimeoutError, ProcessLookupError):
            pass

        try:
            os.killpg(process_group_id, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except (asyncio.TimeoutError, ProcessLookupError):
            pass

    async def health_check(self) -> dict[str, Any]:
        """Perform health check by attempting a simple completion.

        This overrides the base class implementation to avoid triggering the
        max_completion_tokens warning.
        """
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
