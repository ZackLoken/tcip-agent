"""Files written atomically by path, and the lock a root's database is created under.

A blob is a file its owning module addresses by path. Every write takes the path's lock across
threads and processes, compares an expected version derived from the stored bytes, stages the new
bytes in a flushed temp file beside the path and renames it into place, so a failure leaves the
previous bytes.
"""

from __future__ import annotations

import hashlib
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tcip_store.errors import (
    BackendUnavailableError,
    BadKeyError,
    NotFoundError,
    StoreBusyError,
    VersionConflictError,
)
from tcip_store.model import (
    REQUIRED,
    Key,
    Version,
    Versioned,
    canonical_path,
    refuse_inside_transaction,
)

if TYPE_CHECKING:
    from tcip_store.model import _Required

_TEMP_SUFFIX = ".tmp"
_LOCK_SUFFIX = ".lock"

DATABASE_FILENAME = "store.db"
"""The database file a root's records and logs live in, under the root's ``.tcip`` directory."""

DATABASE_LOG = f"{DATABASE_FILENAME}-wal"
"""The write-ahead log SQLite keeps beside a root's database, holding commits not yet in it."""

_DATABASE_SIDECARS = {
    DATABASE_LOG: "write-ahead log",
    f"{DATABASE_FILENAME}-shm": "shared-memory index",
}
"""The files SQLite keeps beside a root's database, by name, each with what it is."""

DEFAULT_LOCK_TIMEOUT_S = 30.0


def creation_temp_name(destination: str, token: str) -> str:
    """Return the name a file is built under before it is installed at ``destination``.

    The name is hidden and temp-suffixed.
    """
    return f".{destination}.{token}{_TEMP_SUFFIX}"


def require_absolute_root(root: str) -> Path:
    """Return the root as a path; ``BadKeyError`` for a relative one."""
    directory = Path(root)
    if not directory.is_absolute():
        raise BadKeyError(
            f"root {root!r} is not an absolute path: a relative root resolves against "
            "whatever directory the process happens to be in"
        )
    return directory


_registry_guard = threading.Lock()
_thread_locks: dict[str, threading.RLock] = {}
_file_locks: dict[str, Any] = {}


def _filelock_classes() -> tuple[Any, Any]:
    """Return the lock class and its timeout error, or refuse naming what is missing."""
    try:
        from filelock import FileLock, Timeout
    except ImportError as exc:
        raise BackendUnavailableError(
            "the store needs the filelock package for cross-process exclusion and will not "
            "run without it"
        ) from exc
    return FileLock, Timeout


def _locks_for(canonical: str, lock_path: str) -> tuple[threading.RLock, Any]:
    """Return the one lock pair for a canonical path in this process.

    One ``FileLock`` instance per path with the library's default thread-local counting: counted
    same-thread re-entry, and a second thread blocks.
    """
    file_lock_cls, _ = _filelock_classes()
    with _registry_guard:
        thread_lock = _thread_locks.get(canonical)
        if thread_lock is None:
            thread_lock = threading.RLock()
            _thread_locks[canonical] = thread_lock
        file_lock = _file_locks.get(canonical)
        if file_lock is None:
            file_lock = file_lock_cls(lock_path)
            _file_locks[canonical] = file_lock
        return thread_lock, file_lock


def lock_file_for(path: Path | str) -> Path:
    """Return the lock-file path beside the data file at ``path``."""
    return Path(str(path) + _LOCK_SUFFIX)


@contextmanager
def path_lock(
    path: Path | str, *, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S
) -> Generator[None]:
    """Hold this process's one lock pair for a filesystem path, across threads and processes.

    The parent directory must already exist: the lock file lands beside the data file. Raises
    ``filelock``'s own ``Timeout`` when the wait runs out.
    """
    _, timeout_error = _filelock_classes()
    target = Path(path)
    lock_file = str(lock_file_for(target))
    thread_lock, file_lock = _locks_for(canonical_path(target), lock_file)
    if not thread_lock.acquire(timeout=max(0.0, timeout_s)):
        raise timeout_error(lock_file)
    try:
        file_lock.acquire(timeout=max(0.0, timeout_s))
        try:
            yield
        finally:
            file_lock.release()
    finally:
        thread_lock.release()


def remove_lock_file(path: Path | str) -> None:
    """Remove the lock file beside ``path``, taking no lock; absence is not an error."""
    lock_file_for(path).unlink(missing_ok=True)


@contextmanager
def transient_path_lock(
    path: Path | str, *, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S
) -> Generator[None]:
    """Hold ``path``'s lock (:func:`path_lock`), then remove its lock file once it is released.

    The file is removed whether the block returns or raises. A wait that runs out raises
    ``filelock``'s own ``Timeout`` and removes nothing, since the file is then another holder's.
    """
    held = False
    try:
        with path_lock(path, timeout_s=timeout_s):
            held = True
            yield
    finally:
        if held:
            remove_lock_file(path)


def database_file(root: str) -> Path:
    """Return where a root's database sits, whether or not one exists."""
    return require_absolute_root(root) / ".tcip" / DATABASE_FILENAME


def database_roots(tree: Path) -> list[Path]:
    """Return every root at or under the absolute ``tree`` whose database exists, sorted."""
    return sorted(
        db.parent.parent
        for db in tree.rglob(DATABASE_FILENAME)
        if db == database_file(str(db.parent.parent))
    )


@contextmanager
def transition_lock(
    root: str, *, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S
) -> Generator[None]:
    """Hold the lock a root's database is created under.

    Creating the root's ``.tcip`` directory is its first act.
    """
    db_path = database_file(root)
    ensure_parent(db_path)
    with path_lock(db_path, timeout_s=timeout_s):
        yield


def fsync_directory(directory: Path) -> None:
    """Flush a directory entry so a rename or a created directory survives power loss.

    POSIX only.
    """
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _version_of(data: bytes) -> Version:
    return Version(hashlib.sha256(data).hexdigest())


def ensure_parent(path: Path) -> list[Path]:
    """Create ``path``'s parent directory one level at a time and return the levels made.

    Every directory entry it created is flushed. The return is the levels this call's own
    ``mkdir`` made, outermost first; a level another writer made meanwhile is not among them, and
    a level that exists as a file raises ``FileExistsError``.
    """
    parent = path.parent
    missing = list(
        takewhile(lambda level: not level.is_dir(), [parent, *parent.parents])
    )
    if not missing:
        return []
    created: list[Path] = []
    for level in reversed(missing):
        try:
            level.mkdir()
        except FileExistsError:
            if not level.is_dir():
                raise
        else:
            created.append(level)
    for directory in [missing[-1].parent, *created]:
        fsync_directory(directory)
    return created


def _stage_bytes(path: Path, data: bytes) -> str:
    """Write ``data`` to a flushed temp file beside ``path`` and return the temp file's path."""
    fd, temp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=_TEMP_SUFFIX
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        _remove_quietly(temp)
        raise
    return temp


def _apply_staged(temp: str, path: Path) -> None:
    """Make one staged temp file the file at ``path`` and flush the rename.

    A rename that fails removes its staging file.
    """
    try:
        retry_while_denied(
            lambda: os.replace(temp, path), DEFAULT_LOCK_TIMEOUT_S
        )
    except BaseException:
        _remove_quietly(temp)
        raise
    fsync_directory(path.parent)


def _remove_entry(path: Path) -> None:
    path.unlink(missing_ok=True)
    fsync_directory(path.parent)


def _read_bytes(path: Path) -> bytes | None:
    """Return the file's bytes, or None when it is absent."""

    def read() -> bytes | None:
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    return retry_while_denied(read, DEFAULT_LOCK_TIMEOUT_S)


@contextmanager
def _locked(path: Path) -> Generator[None]:
    """Hold ``path``'s lock (:func:`path_lock`).

    Raises ``StoreBusyError`` naming the path and the time it measured once the wait runs out.
    """
    _, timeout_error = _filelock_classes()
    ensure_parent(path)
    started = time.monotonic()
    try:
        with path_lock(path):
            yield
    except timeout_error:
        raise StoreBusyError(str(path), time.monotonic() - started) from None


def require_version(
    entry: Key | str, data: bytes | None, expect: Version
) -> None:
    """Refuse when the stored bytes are not the version ``expect`` names.

    ``data`` is the stored bytes, ``None`` for an absent entry; the refusal is a
    ``VersionConflictError`` naming ``entry``.
    """
    current = Version.ABSENT if data is None else _version_of(data)
    if current != expect:
        raise VersionConflictError(entry, expect, current)


def versioned[T](
    data: bytes | None,
    default: T | _Required,
    decode: Callable[[bytes], T],
    absent: str,
) -> Versioned:
    """Return stored bytes ``data`` as their decoded value (``decode``) and their version.

    For an absent entry (``data`` ``None``), ``default`` paired with ``Version.ABSENT``;
    ``NotFoundError`` stating ``absent`` when no default was given.
    """
    if data is not None:
        return Versioned(decode(data), _version_of(data))
    if default is REQUIRED:
        raise NotFoundError(
            f"{absent}. Pass default= if absence is meaningful to this caller"
        )
    return Versioned(default, Version.ABSENT)


def read_blob_versioned(
    path: Path, *, default: bytes | None | _Required = REQUIRED
) -> Versioned:
    """Read a file's bytes and their version together (:func:`versioned`)."""
    return versioned(
        _read_bytes(path), default, bytes, f"{path} does not exist"
    )


def put_blob(
    path: Path, data: bytes, *, expect: Version | None = None
) -> Version:
    """Write a file whole, atomically, and return the version derived from its bytes.

    ``expect`` compares against the stored version re-read under the path's lock: a mismatch
    raises ``VersionConflictError`` with nothing written. ``Version.ABSENT`` writes only if no file
    exists; ``None`` is an unconditional write under the lock. Refuses (``TransactionMisuseError``)
    inside an open transaction.
    """
    refuse_inside_transaction("put_blob")
    with _locked(path):
        if expect is not None:
            require_version(str(path), _read_bytes(path), expect)
        _apply_staged(_stage_bytes(path, data), path)
    return _version_of(data)


def delete_blob(path: Path, *, expect: Version | None = None) -> None:
    """Remove a file under its lock; absence is not an error.

    Refuses (``TransactionMisuseError``) inside an open transaction. ``expect``, when given, is
    compared against the stored version re-read under the lock: a mismatch raises
    ``VersionConflictError`` with nothing removed.
    """
    refuse_inside_transaction("delete_blob")
    with _locked(path):
        if expect is not None:
            require_version(str(path), _read_bytes(path), expect)
        _remove_entry(path)


def is_bookkeeping(name: str) -> bool:
    """Return whether a filename is the store's own artifact rather than data.

    The store's own artifacts are a lock file, a temp file or one of the database's WAL sidecars.
    """
    return (
        name in _DATABASE_SIDECARS
        or name.endswith(_LOCK_SUFFIX)
        or (name.startswith(".") and name.endswith(_TEMP_SUFFIX))
    )


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


SHARING_VIOLATION = 32
"""Windows' ``ERROR_SHARING_VIOLATION``: the file is open through a handle whose sharing mode
conflicts with the access asked for, a conflict that may last only until that handle closes."""


def is_sharing_violation(exc: PermissionError) -> bool:
    """Return whether ``exc`` is a Windows sharing violation (:data:`SHARING_VIOLATION`)."""
    return getattr(exc, "winerror", None) == SHARING_VIOLATION


def retry_while_denied[T](
    action: Callable[[], T],
    budget_s: float,
    *,
    denied: Callable[[PermissionError], bool] = lambda exc: True,
) -> T:
    """Run a filesystem action a conflicting handle may deny for a while, retrying denials.

    A ``PermissionError`` that ``denied`` accepts (by default every one) is retried after a
    jittered wait capped at the time left of ``budget_s`` from the first attempt; the denial is
    raised instead when the clock, read once the wait ends, has reached that deadline, so no
    attempt starts after it. Any other error raises at once.
    """
    deadline = time.monotonic() + budget_s
    while True:
        try:
            return action()
        except PermissionError as exc:
            if not denied(exc):
                raise
            time.sleep(
                min(
                    random.uniform(0.005, 0.05),
                    max(0.0, deadline - time.monotonic()),
                )
            )
            if time.monotonic() >= deadline:
                raise
