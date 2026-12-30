"""Single-flight readiness for database providers.

A provider opens its database once, however many callers ask for it at the same
time. Callers that arrive while an open is running wait for that attempt and get
its result. A failed attempt is not cached: the next caller starts a new one.
"""

import asyncio
import contextvars
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass

from chunkhound.utils.text_sanitization import sanitize_error_text

_URL = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s]+")


@dataclass(frozen=True)
class Failure:
    """A failed attempt's exception chain, kept without exceptions or frames.

    Waiting callers each get an exception rebuilt from this record. Keeping the
    original would keep its traceback, and the traceback's frames can hold the
    connection that failed to open, and with it the database file.
    """

    kind: type[BaseException]
    message: str
    cause: tuple["Failure", ...] = ()

    @classmethod
    def capture(
        cls, error: BaseException, seen: frozenset[int] = frozenset()
    ) -> "Failure":
        """Record an exception chain with URLs and secrets redacted."""
        if id(error) in seen:
            return cls(type(error), "exception cause cycle")
        seen = seen | {id(error)}
        text = sanitize_error_text(_URL.sub("[redacted URL]", str(error)))
        links = []
        for linked in (error.__cause__, error.__context__):
            if linked is not None and id(linked) not in seen:
                links.append(cls.capture(linked, seen))
                seen = seen | {id(linked)}
        return cls(type(error), text, tuple(links))

    def exception(self) -> BaseException:
        """Rebuild an exception of the recorded type where that is safe."""
        from chunkhound.core.exceptions import DatabaseError

        result: BaseException
        if issubclass(self.kind, DatabaseError):
            result = DatabaseError(operation="database readiness", reason=self.message)
        elif self.kind is KeyboardInterrupt or self.kind is SystemExit:
            result = self.kind(self.message)
        elif any(
            self.kind.__init__ is plain.__init__ and self.kind.__new__ is plain.__new__
            for plain in (
                BaseException,
                Exception,
                RuntimeError,
                ValueError,
                TypeError,
                OSError,
                TimeoutError,
                LookupError,
                AssertionError,
            )
        ):
            # Only exceptions that take a single message are rebuilt as their own
            # type. Subclasses that inherit one of these constructors qualify, so
            # callers can still catch DatabaseCompactionInProgressError, the rest
            # of the DatabaseTemporarilyUnavailableError family, or duckdb.Error.
            # A custom constructor might read the message as something else.
            try:
                result = self.kind(self.message)
            except Exception:
                result = RuntimeError(f"{self.kind.__name__}: {self.message}")
        else:
            result = RuntimeError(f"{self.kind.__name__}: {self.message}")
        if self.cause:
            result.__cause__ = self.cause[0].exception()
        return result


_owner: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "database_readiness_owner", default=None
)


@contextmanager
def readiness_owner(provider: object) -> Iterator[None]:
    """Mark the provider whose open is running in this context."""
    token = _owner.set(provider)
    try:
        yield
    finally:
        _owner.reset(token)


def owns_readiness(provider: object) -> bool:
    """Whether this context is running the provider's open.

    Work done during the open, such as the executor's sampled compaction check,
    must not wait for the open to finish.
    """
    return _owner.get() is provider


@dataclass
class ReadinessAttempt:
    """One open shared by every caller that joined it."""

    completion: Future[Failure | None]


class Readiness:
    """Readiness of one provider: ready, being opened, or not ready."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inflight: ReadinessAttempt | None = None
        self.ready = False

    def claim(self, force: bool) -> tuple[ReadinessAttempt, bool] | None:
        """Join the running attempt, start one, or return None if ready.

        The flag says whether the caller started the attempt and must run it.
        ``force`` starts an attempt even when the provider is ready.
        """
        with self.lock:
            if self.inflight is not None:
                return self.inflight, False
            if self.ready and not force:
                return None
            self.inflight = ReadinessAttempt(Future())
            return self.inflight, True

    def reset(self) -> None:
        """Mark the provider not ready, so the next caller opens it again."""
        with self.lock:
            self.ready = False

    def run(self, attempt: ReadinessAttempt, transition: Callable[[], None]) -> None:
        """Run the open and hand its outcome to every caller waiting on it."""
        outcome: Failure | None = None
        try:
            transition()
        except BaseException as error:
            outcome = Failure.capture(error)
        with self.lock:
            self.ready = outcome is None
            self.inflight = None
            attempt.completion.set_result(outcome)

    @staticmethod
    def deliver(outcome: Failure | None) -> None:
        """Raise the attempt's failure, if it failed."""
        if outcome is not None:
            error = outcome.exception()
            raise error from error.__cause__

    def wait(
        self, claim: tuple[ReadinessAttempt, bool], transition: Callable[[], None]
    ) -> None:
        """Block until the attempt finishes; the caller that started it runs it."""
        attempt, owner = claim
        if owner:
            # Run the open in the caller's context, so it can see it owns the open.
            contextvars.copy_context().run(self.run, attempt, transition)
        self.deliver(attempt.completion.result())

    async def wait_async(
        self, claim: tuple[ReadinessAttempt, bool], transition: Callable[[], None]
    ) -> None:
        """Await the attempt without blocking the event loop."""
        attempt, owner = claim
        if owner:
            context = contextvars.copy_context()
            # The executor future is not kept: run() turns every exception into
            # the attempt's outcome, so it never finishes with an error.
            asyncio.get_running_loop().run_in_executor(
                None, context.run, self.run, attempt, transition
            )
        # A cancelled caller stops waiting; the open itself runs to completion
        # for the other callers.
        outcome = await asyncio.shield(asyncio.wrap_future(attempt.completion))
        self.deliver(outcome)
