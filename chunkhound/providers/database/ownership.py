"""Ownership of a database through the native cross-process leases.

Every ChunkHound user of a database holds a shared lease on it, taken on the
``<database path>.chunkhound.lock`` file next to the database. Shared leases
never block each other. A hub install takes the exclusive install lease, which
succeeds only while no shared lease is held and refuses new ones meanwhile, so
a database is never replaced while something has it open.

The lock file is created on first use, so opening a database needs a writable
folder even when the database is opened read-only (#580).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType

from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound_native import (
    DatabaseBusyError,
    DatabaseLease,
    InstallLease,
    acquire_database_lease,
)


class DatabaseInstallInProgressError(DatabaseTemporarilyUnavailableError):
    """A hub install or replacement holds the database; wait and retry."""


class DatabaseOwnership:
    """Hold a native lease until ``close()``; usable as a context manager."""

    def __init__(self, handle: DatabaseLease | InstallLease) -> None:
        self._handle = handle

    def assert_covers(self, path: Path | str) -> None:
        """Raise unless this ownership covers the database at ``path``."""
        self._handle.assert_covers(str(path))

    def close(self) -> None:
        """Release the lease. Close the database's connections first."""
        self._handle.close()

    def __enter__(self) -> "DatabaseOwnership":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def acquire_database_ownership(path: Path | str) -> DatabaseOwnership:
    """Take a shared lease on the database at ``path``.

    Raises ``DatabaseInstallInProgressError``, naming the path, while a hub
    install or replacement holds the database.
    """
    try:
        return DatabaseOwnership(acquire_database_lease(str(path)))
    except DatabaseBusyError:
        raise DatabaseInstallInProgressError(
            f"Database {path} is being installed or replaced by a hub pull; "
            "wait for it to finish, then retry"
        ) from None


@contextmanager
def ownership_scope(
    path: Path | str, ownership: DatabaseOwnership | None = None
) -> Iterator[DatabaseOwnership | None]:
    """Use ``ownership`` if given, else hold a shared lease for the scope.

    An in-memory database has no file to coordinate, so it yields None.
    """
    if ownership is not None:
        ownership.assert_covers(path)
        yield ownership
    elif str(path) == ":memory:":
        yield None
    else:
        with acquire_database_ownership(path) as acquired:
            yield acquired
