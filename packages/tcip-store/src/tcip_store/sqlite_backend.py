"""The store: a root's records and log entries in one WAL database, ``<root>/.tcip/store.db``.

Creation builds the database under a unique temp name in rollback-journal mode, commits, puts it
in WAL, closes, fsyncs and installs it with a no-clobber primitive, all under the root's transition
lock, so the file's existence marks a complete WAL database; a creation refuses a root where its
log or shared-memory index was left without the database. Every open verifies the schema and
full synchronous before a single row is read, and changes nothing on disk. No connection on a
published database checkpoints when it closes, so its log stays beside it after every exit. One
writer at a time per root; in WAL the store's own writer never blocks a reader. A root a backend
held that then fails as a lost drive leaves it is refused, with every root under it, until it is
released or the process restarts.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from tcip_store.errors import (
    BackendUnavailableError,
    DatabaseRefusedError,
    DecodeError,
    StoreBusyError,
    StoreError,
    StoreLostError,
    TransactionMisuseError,
)
from tcip_store.file_backend import (
    _DATABASE_SIDECARS,
    DEFAULT_LOCK_TIMEOUT_S,
    _filelock_classes,
    _remove_quietly,
    _version_of,
    creation_temp_name,
    database_file,
    fsync_directory,
    require_version,
    transition_lock,
    versioned,
)
from tcip_store.model import (
    REQUIRED,
    Key,
    LogPage,
    Version,
    Versioned,
    canonical_path,
)
from tcip_store.values import decode_value, encode_log_line, encode_record

if TYPE_CHECKING:
    from pydantic import JsonValue

    from tcip_store.model import ReadDefault

SCHEMA_DDL = """
create table if not exists records (
    store text not null,
    parts text not null,
    value blob not null,
    primary key (store, parts)
);

create table if not exists log_entries (
    id    integer primary key autoincrement,
    store text not null,
    parts text not null,
    entry blob not null
);
create index if not exists log_entries_by_key on log_entries (store, parts, id);
"""

_FULL = 2
"""What ``pragma synchronous`` reports at FULL."""


def encode_parts(parts: tuple[str, ...]) -> str:
    """Return the one JSON spelling (ASCII, no whitespace) of a key's parts in the database."""
    return json.dumps(list(parts), ensure_ascii=True, separators=(",", ":"))


def decode_parts(text: str) -> tuple[str, ...]:
    """Return the parts a stored spelling names."""
    return tuple(json.loads(text))


def _schema_of(conn: sqlite3.Connection) -> tuple[tuple[str, str, str], ...]:
    """Return every schema object a database holds, its stored sql whitespace-normalized.

    The normalized sql compares against the DDL executed afresh.
    """
    rows = conn.execute(
        "select type, name, sql from sqlite_master order by type, name"
    ).fetchall()
    return tuple(
        (kind, name, " ".join((sql or "").split())) for kind, name, sql in rows
    )


_reference_lock = threading.Lock()
_reference: tuple[tuple[str, str, str], ...] | None = None


def reference_schema() -> tuple[tuple[str, str, str], ...]:
    """Return the schema the DDL produces, read back out of a database that ran it."""
    global _reference
    with _reference_lock:
        if _reference is None:
            conn = sqlite3.connect(":memory:")
            try:
                conn.executescript(SCHEMA_DDL)
                _reference = _schema_of(conn)
            finally:
                conn.close()
        return _reference


def _fsync_path(path: Path) -> None:
    """Flush one file's bytes and metadata to the device, through a read-write handle.

    Windows flushes only a handle with write access.
    """
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _install_without_clobbering(temp: Path, destination: Path) -> None:
    """Publish the built database, refusing rather than replacing an existing one.

    The primitive is ``os.rename`` on Windows, a hard link then an unlink on POSIX.
    """
    if os.name == "nt":
        os.rename(temp, destination)
    else:
        os.link(temp, destination)
        os.unlink(temp)


def _primary_code(exc: sqlite3.Error) -> int | None:
    """Return a driver error's primary result code, the low eight bits of the extended one.

    None when the driver attached no code.
    """
    code = getattr(exc, "sqlite_errorcode", None)
    return None if code is None else code & 0xFF


def contended(exc: sqlite3.Error) -> bool:
    """Return whether a driver error is another connection's lock, ``SQLITE_BUSY``.

    An error the driver attached no code to is not contention.
    """
    return _primary_code(exc) == sqlite3.SQLITE_BUSY


_LOST_CODES = frozenset({sqlite3.SQLITE_IOERR, sqlite3.SQLITE_NOTADB})
"""The primary codes that mark a held root lost: the driver's I/O family, raised by a connection
whose volume went away, and not-a-database, raised by an open after a volume's return."""

_GONE = "its database file is gone"
"""What was seen at a held root whose database file is no longer there."""


def _at_or_under(path: str, root: str) -> bool:
    """Return whether the canonical ``path`` is the canonical ``root`` or a path under it."""
    return path == root or path.startswith(os.path.join(root, ""))


def _seen_at(database: Path) -> str | None:
    """Return None when the file ``database`` is there, else what a look for it saw.

    What was seen is :data:`_GONE`, or the error the look raised.
    """
    try:
        return None if database.is_file() else _GONE
    except OSError as exc:
        return str(exc)


def _driver_error(exc: BaseException) -> sqlite3.Error | None:
    """Return the driver error ``exc`` is, or the one this layer's refusal carries as its cause."""
    if isinstance(exc, sqlite3.Error):
        return exc
    if isinstance(exc, DatabaseRefusedError) and isinstance(
        exc.__cause__, sqlite3.Error
    ):
        return exc.__cause__
    return None


def verify_identity(conn: sqlite3.Connection, db_path: Path) -> None:
    """Refuse (``DatabaseRefusedError``) a database that is not this module's, before a row is read.

    Refused are a file whose schema read the driver refuses, carrying the driver's error, and one
    whose schema is not this module's DDL. Another connection's lock (:func:`contended`) met by
    the schema read is raised as the driver raised it.
    """
    try:
        found = _schema_of(conn)
    except sqlite3.DatabaseError as exc:
        if contended(exc):
            raise
        raise DatabaseRefusedError(
            f"the database at {db_path} could not complete this store's identity check: {exc}"
        ) from exc
    expected = reference_schema()
    if found == expected:
        return
    found_objects = {(kind, name) for kind, name, _ in found}
    expected_objects = {(kind, name) for kind, name, _ in expected}
    missing = sorted(expected_objects - found_objects)
    extra = sorted(found_objects - expected_objects)
    changed = sorted(
        name
        for kind, name, sql in found
        if (kind, name) in expected_objects
        and sql != next(s for k, n, s in expected if (k, n) == (kind, name))
    )
    raise DatabaseRefusedError(
        f"{db_path} does not carry this store's schema: missing {missing}, "
        f"unexpected {extra}, differently defined {changed}. A database this store did not "
        "build is never half-read"
    )


def _set_wal(conn: sqlite3.Connection) -> str:
    """Put one connection's database into WAL, returning the mode it reports afterwards.

    Only safe under the transition lock: changing the journal mode does not wait on a busy
    database.
    """
    return str(conn.execute("pragma journal_mode = wal").fetchone()[0]).lower()


def _refuse_rollback_journal(db_path: Path, mode: str) -> None:
    if mode != "wal":
        raise BackendUnavailableError(
            f"{db_path} would not take WAL journal mode and reported {mode!r}: a "
            "rollback-journal database blocks every reader behind the writer"
        )


class ConnectArgs(TypedDict, total=False):
    """The keywords :func:`connect_published` passes on to ``sqlite3.connect``."""

    timeout: float
    isolation_level: None
    check_same_thread: bool
    factory: type[sqlite3.Connection]


def database_uri(db_path: Path, mode: str) -> str:
    """Return the SQLite ``file:`` URI that opens the database at the absolute ``db_path``.

    The path is percent-quoted and the authority is empty, so a UNC host stays in the path.
    ``mode`` is SQLite's open mode (``ro``, ``rw``, ``rwc``).
    """
    uri = db_path.as_uri()
    if not uri.startswith("file:///"):
        uri = uri.replace("file://", "file:////", 1)
    return f"{uri}?mode={mode}"


def connect_published(
    db_path: Path, **connect_args: Unpack[ConnectArgs]
) -> sqlite3.Connection:
    """Connect to a published database so that no close of the connection checkpoints.

    ``db_path`` is absolute and names a file that exists: a missing one raises the driver's
    ``sqlite3.OperationalError`` (``SQLITE_CANTOPEN``) and no file is created. ``connect_args`` are
    passed to ``sqlite3.connect``. SQLite's no-checkpoint-on-close setting is turned on and read
    back before any statement runs, so a close leaves the log and its shared-memory index as they
    are. Refuses (``BackendUnavailableError``, the connection closed) when turning the setting on
    raises, the driver's error as its cause, or it reads back off.
    """
    conn = sqlite3.connect(
        database_uri(db_path, "rw"), uri=True, **connect_args
    )
    refused = (
        f"{db_path} would not take SQLite's no-checkpoint-on-close setting, so a close of this "
        "connection could checkpoint its log into the database file"
    )
    try:
        try:
            option = sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE
            conn.setconfig(option, True)
            on = conn.getconfig(option)
        except Exception as exc:
            raise BackendUnavailableError(f"{refused}: {exc}") from exc
        if not on:
            raise BackendUnavailableError(
                f"{refused}: it reads back off once turned on"
            )
    except BaseException:
        conn.close()
        raise
    return conn


def open_verified(db_path: Path, timeout_s: float) -> sqlite3.Connection:
    """Open a published database, verify its schema, and set the connection to full synchronous.

    The connection is made by :func:`connect_published`. The database is opened in whatever
    journal mode it holds, its statements waiting up to ``timeout_s`` on another connection's
    lock, the identity check's schema read first among them.
    """
    conn = connect_published(
        db_path,
        timeout=timeout_s,
        isolation_level=None,
        check_same_thread=False,
    )
    try:
        verify_identity(conn, db_path)
        conn.execute("pragma synchronous = FULL")
        level = conn.execute("pragma synchronous").fetchone()[0]
        if level != _FULL:
            raise BackendUnavailableError(
                f"{db_path} reports synchronous={level} after it was set to FULL, so a "
                "committed write's durability is not what this store declares"
            )
    except BaseException:
        conn.close()
        raise
    return conn


def copy_database(source: Path, destination: Path) -> None:
    """Write a consistent copy of the database at ``source`` to ``destination``.

    The copy goes through SQLite's own backup, whatever another connection is committing
    meanwhile. The source is connected through :func:`connect_published`, so its log is left as
    it was, and a missing source raises the driver's error with nothing created; the copy is
    closed by SQLite's default close, so it is one complete file.
    """
    src = connect_published(source)
    try:
        dst = sqlite3.connect(str(destination))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def _encoded(
    key: Key, encode: Callable[[Any], bytes], value: JsonValue
) -> bytes:
    """Return ``value`` through ``encode``.

    Raises a ``StoreError`` naming the entry and what would not encode.
    """
    try:
        return encode(value)
    except (TypeError, ValueError) as exc:
        raise StoreError(
            f"{key.store}{list(key.parts)} under {key.root} does not encode: {exc}. "
            f"The value is a {type(value).__name__}; convert what it holds to a JSON type "
            "at the writer."
        ) from exc


def _decoded(key: Key, data: bytes) -> JsonValue:
    """Return a stored entry's value; ``DecodeError`` naming the entry when it will not decode."""
    try:
        return decode_value(data)
    except ValueError as exc:
        raise DecodeError(
            f"{key.store}{list(key.parts)} under {key.root} exists but does not decode: {exc}"
        ) from exc


def _versioned(
    key: Key, data: bytes | None, default: ReadDefault
) -> Versioned:
    """Return a stored record as :func:`~tcip_store.file_backend.versioned` answers it.

    Its bytes are decoded through :func:`_decoded`.
    """
    return versioned(
        data,
        default,
        lambda stored: _decoded(key, stored),
        f"{key.store}{list(key.parts)} has no record under {key.root}",
    )


class SqliteBackend:
    """The store over one SQLite database per root, one connection per process, thread and root.

    It keeps the roots it has held a connection on and those it has marked lost, so a held root
    that fails as a lost drive leaves it is refused (``StoreLostError``) with every root under it,
    never answered as empty or built anew, until the root is released or the process restarts.
    """

    def __init__(
        self, *, lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S
    ) -> None:
        """Take the lock wait in seconds; ``BackendUnavailableError`` without ``filelock``."""
        _, timeout_error = _filelock_classes()
        self.lock_timeout_s = lock_timeout_s
        self._timeout_error = timeout_error
        self._connections: dict[tuple[int, int, str], sqlite3.Connection] = {}
        self._guard = threading.Lock()
        # How many operations are using or opening each slot right now; a release waits on it.
        self._busy: Counter[tuple[int, int, str]] = Counter()
        self._idle = threading.Condition(self._guard)
        # Each canonical root a connection was registered on, with its database path.
        self._held: dict[str, Path] = {}
        # Each held root marked lost, with its database path and the first thing seen there.
        self._lost: dict[str, tuple[Path, str]] = {}

    def close(self) -> None:
        """Close every connection this backend opened; the roots it held and marked stay."""
        with self._guard:
            for conn in self._connections.values():
                conn.close()
            self._connections.clear()

    def release(self, root: str) -> None:
        """Close every connection this backend holds on the canonical ``root`` or a root under it.

        Connections close on every thread, once every operation using or opening one of them has
        returned; those roots are no longer held, and their marks are forgotten. Every other
        root's connections stay open and in use, and its mark stays.
        """
        with self._idle:
            self._idle.wait_for(
                lambda: not any(_at_or_under(s[2], root) for s in self._busy)
            )
            for slot in [
                s for s in self._connections if _at_or_under(s[2], root)
            ]:
                self._connections.pop(slot).close()
            for held in [h for h in self._held if _at_or_under(h, root)]:
                del self._held[held]
            for marked in [m for m in self._lost if _at_or_under(m, root)]:
                del self._lost[marked]

    # ── a lost store ────────────────────────────────────────────────────────────

    def _lost_refusal(self, root: str) -> StoreLostError | None:
        """Return the refusal of the canonical ``root`` when a mark covers it, else None.

        A mark covers its own root and every root under it. Called under the guard.
        """
        for marked, (database, seen) in self._lost.items():
            if _at_or_under(root, marked):
                return StoreLostError(database, seen)
        return None

    def _refuse_if_lost(self, root: str) -> None:
        """Raise ``StoreLostError`` when a mark covers the canonical ``root``."""
        with self._guard:
            lost = self._lost_refusal(root)
        if lost is not None:
            raise lost

    def _lose(self, root: str, seen: str) -> None:
        """Mark the canonical ``root`` lost with ``seen`` when it is held.

        A root already marked keeps the first thing seen there.
        """
        with self._guard:
            if root in self._held:
                self._lost.setdefault(root, (self._held[root], seen))

    def _classified(
        self, root: str, exc: BaseException
    ) -> StoreLostError | None:
        """Mark the canonical ``root`` on a lost driver error, and return its refusal if covered.

        The driver error is ``exc`` or the one this layer's refusal carries as its cause
        (:func:`_driver_error`); its primary code in :data:`_LOST_CODES` marks a held root.
        """
        driver = _driver_error(exc)
        with self._guard:
            if (
                driver is not None
                and _primary_code(driver) in _LOST_CODES
                and root in self._held
            ):
                self._lost.setdefault(root, (self._held[root], str(driver)))
            return self._lost_refusal(root)

    def _lose_above(self, root: str) -> None:
        """Mark each held root above the canonical ``root`` whose database is gone or unexamined.

        Raises ``StoreLostError`` when a mark then covers ``root``.
        """
        with self._guard:
            above = {
                held: database
                for held, database in self._held.items()
                if held != root and _at_or_under(root, held)
            }
        for held, database in above.items():
            seen = _seen_at(database)
            if seen is not None:
                self._lose(held, seen)
        self._refuse_if_lost(root)

    # ── database lifecycle ──────────────────────────────────────────────────────

    @contextmanager
    def _connection(
        self,
        root: str,
        keys: tuple[Key, ...] = (),
        timeout_s: float | None = None,
        *,
        create: bool,
    ) -> Generator[sqlite3.Connection | None]:
        """Yield this process, thread and root's connection, held in use until the block returns.

        While held or being opened, :meth:`release` waits for it. With no database at ``root``, a
        write (``create``) builds one and a read is answered with None, unless ``root`` is held or
        lies under a held root whose database is gone. A root a mark covers is refused
        (``StoreLostError``) before any connection is used, and a failure that marks it is refused
        the same way before the block's count is lowered. The connection waits up to
        ``timeout_s`` on another connection's lock, the backend's ``lock_timeout_s`` when None.

        One connection per (pid, thread, root): a forked worker never reuses the parent's handles,
        and a write on one thread never joins another thread's read.
        """
        timeout = self.lock_timeout_s if timeout_s is None else timeout_s
        db_path = database_file(root)
        held_root = canonical_path(root)
        slot = (os.getpid(), threading.get_ident(), held_root)
        with self._guard:
            lost = self._lost_refusal(held_root)
            if lost is not None:
                raise lost
            conn = self._connections.get(slot)
            self._busy[slot] += 1
        try:
            if conn is None:
                conn = self._opened(
                    db_path, root, held_root, keys, timeout, create=create
                )
                if conn is None:
                    yield None
                    return
                with self._guard:
                    self._connections[slot] = conn
                    self._held.setdefault(held_root, db_path)
            else:
                conn.execute(
                    f"pragma busy_timeout = {int(max(0.0, timeout) * 1000)}"
                )
            yield conn
        except (sqlite3.Error, DatabaseRefusedError) as exc:
            lost = self._classified(held_root, exc)
            if lost is not None:
                raise lost from exc
            raise
        finally:
            with self._idle:
                self._busy[slot] -= 1
                if not self._busy[slot]:
                    del self._busy[slot]
                self._idle.notify_all()

    def _opened(
        self,
        db_path: Path,
        root: str,
        held_root: str,
        keys: tuple[Key, ...],
        timeout_s: float,
        *,
        create: bool,
    ) -> sqlite3.Connection | None:
        """Open ``root``'s database, building it first for a write (``create``) when it is absent.

        ``held_root`` is ``root``'s canonical spelling. Answers None for a read finding no
        database. A held root whose database is gone, or whose look raises, is marked and
        refused (``StoreLostError``), as is a root under a held root whose database is gone; a
        look that raises on a root not held refuses as ``DatabaseRefusedError``. A held root's
        open the driver cannot make (``SQLITE_CANTOPEN``) looks again for the file.
        """
        try:
            present = db_path.is_file()
        except OSError as exc:
            self._lose(held_root, str(exc))
            self._refuse_if_lost(held_root)
            raise DatabaseRefusedError(
                f"{db_path} cannot be examined: {exc}"
            ) from exc
        if not present:
            self._lose(held_root, _GONE)
            self._lose_above(held_root)
            if not create:
                return None
            self._publish(db_path, root, keys, timeout_s)
        try:
            return open_verified(db_path, timeout_s)
        except sqlite3.OperationalError as exc:
            if _primary_code(exc) == sqlite3.SQLITE_CANTOPEN:
                with self._guard:
                    held = held_root in self._held
                seen = _seen_at(db_path) if held else None
                if seen is not None:
                    self._lose(held_root, seen)
                    self._refuse_if_lost(held_root)
            raise

    def _publish(
        self,
        db_path: Path,
        root: str,
        keys: tuple[Key, ...],
        timeout_s: float,
    ) -> None:
        """Build a database beside its destination and install it atomically and exclusively.

        The transition lock is held across the existence re-check, the build and the install, so
        two creators serialize and the loser opens the winner's database. With no database there,
        a root this backend holds by then is marked and refused (``StoreLostError``), and on a root
        it does not hold a log or shared-memory index left at the destination's sidecar names
        refuses (``DatabaseRefusedError`` naming each), with nothing built or removed.
        """
        started = time.monotonic()
        try:
            held = transition_lock(root, timeout_s=timeout_s)
            held.__enter__()
        except self._timeout_error:
            raise StoreBusyError(keys[0], time.monotonic() - started) from None
        try:
            held_root = canonical_path(root)
            with self._guard:
                registered = held_root in self._held
            if db_path.is_file():
                return
            if registered:
                self._lose(held_root, _GONE)
                self._refuse_if_lost(held_root)
            left = [
                f"{path} (its {what})"
                for name, what in _DATABASE_SIDECARS.items()
                if (path := db_path.with_name(name)).exists()
            ]
            if left:
                raise DatabaseRefusedError(
                    f"{db_path} is absent, and beside it is {' and '.join(left)}: a file a "
                    "store keeps beside its database was left there without the database, so "
                    "no new store is made over it"
                )
            temp = db_path.parent / creation_temp_name(
                db_path.name, uuid.uuid4().hex
            )
            try:
                self._build(temp)
                conn = sqlite3.connect(str(temp), isolation_level=None)
                try:
                    _refuse_rollback_journal(db_path, _set_wal(conn))
                finally:
                    conn.close()
                _fsync_path(temp)
                _install_without_clobbering(temp, db_path)
            except BaseException:
                _remove_quietly(str(temp))
                raise
            _fsync_path(db_path)
            fsync_directory(db_path.parent)
        finally:
            held.__exit__(None, None, None)

    def _build(self, temp: Path) -> None:
        """Apply the DDL to a fresh rollback-journal (not WAL) database and close it."""
        conn = sqlite3.connect(str(temp), isolation_level=None)
        try:
            mode = conn.execute("pragma journal_mode = delete").fetchone()[0]
            if str(mode).lower() != "delete":
                raise BackendUnavailableError(
                    f"a database being created would not take rollback-journal mode and "
                    f"reported {mode!r}, so the file installed could not hold its own commits"
                )
            conn.executescript(SCHEMA_DDL)
        finally:
            conn.close()

    # ── error mapping ───────────────────────────────────────────────────────────

    @contextmanager
    def _mapped(self, blocked_on: Key | str) -> Generator[None]:
        """Turn a driver error raised inside into this layer's own refusal.

        ``blocked_on`` is the first key the call named, or the root a call naming no key lists.
        A driver error that marks its root (:meth:`_classified`), or meets a root a mark covers,
        raises ``StoreLostError``; contention (:func:`contended`) raises ``StoreBusyError`` naming
        it; any other driver error raises ``DatabaseRefusedError`` naming its root.
        """
        started = time.monotonic()
        root = blocked_on if isinstance(blocked_on, str) else blocked_on.root
        try:
            yield
        except sqlite3.Error as exc:
            lost = self._classified(canonical_path(root), exc)
            if lost is not None:
                raise lost from exc
            if contended(exc):
                raise StoreBusyError(
                    blocked_on, time.monotonic() - started
                ) from exc
            raise DatabaseRefusedError(
                f"the store database under {root} refused the operation: {exc}"
            ) from exc

    # ── writes ──────────────────────────────────────────────────────────────────

    @contextmanager
    def _write(
        self, keys: tuple[Key, ...], *, timeout_s: float | None = None
    ) -> Generator[sqlite3.Connection]:
        """Hold one ``begin immediate`` transaction over the single root a call names.

        The write lock is taken up front rather than upgraded from a read. A failure inside rolls
        back through the error mapping; a refused rollback is noted on the failure, which is what
        raises.
        """
        with ExitStack() as held:
            with self._mapped(keys[0]):
                conn = held.enter_context(
                    self._connection(
                        keys[0].root, keys, timeout_s, create=True
                    )
                )
                assert conn is not None
            with self._mapped(keys[0]):
                conn.execute("begin immediate")
            try:
                with self._mapped(keys[0]):
                    yield conn
                    conn.execute("commit")
            except BaseException as failed:
                if conn.in_transaction:
                    try:
                        with self._mapped(keys[0]):
                            conn.execute("rollback")
                    except StoreError as unrolled:
                        failed.add_note(
                            f"its rollback was refused too: {unrolled}"
                        )
                raise

    def _put(self, conn: sqlite3.Connection, key: Key, data: bytes) -> None:
        conn.execute(
            "insert into records (store, parts, value) values (?, ?, ?) "
            "on conflict(store, parts) do update set value = excluded.value",
            (key.store, encode_parts(key.parts), data),
        )

    def _drop(self, conn: sqlite3.Connection, key: Key) -> bool:
        return (
            conn.execute(
                "delete from records where store = ? and parts = ?",
                (key.store, encode_parts(key.parts)),
            ).rowcount
            > 0
        )

    def _append(self, conn: sqlite3.Connection, key: Key, data: bytes) -> None:
        conn.execute(
            "insert into log_entries (store, parts, entry) values (?, ?, ?)",
            (key.store, encode_parts(key.parts), data),
        )

    def _stored(self, conn: sqlite3.Connection, key: Key) -> bytes | None:
        row = conn.execute(
            "select value from records where store = ? and parts = ?",
            (key.store, encode_parts(key.parts)),
        ).fetchone()
        return None if row is None else row[0]

    # ── records ─────────────────────────────────────────────────────────────────

    def read_versioned(
        self, key: Key, *, default: ReadDefault = REQUIRED
    ) -> Versioned:
        """Return a record and its version read together, without creating a database.

        Absence answers ``default`` at ``Version.ABSENT`` or raises ``NotFoundError``.
        """
        data = None
        with (
            self._mapped(key),
            self._connection(key.root, create=False) as conn,
        ):
            if conn is not None:
                data = self._stored(conn, key)
        return _versioned(key, data, default)

    def exists(self, key: Key) -> bool:
        """Return whether the record exists, without decoding it."""
        with (
            self._mapped(key),
            self._connection(key.root, create=False) as conn,
        ):
            return conn is not None and self._stored(conn, key) is not None

    def replace(
        self, key: Key, value: JsonValue, *, expect: Version | None = None
    ) -> Version:
        """Replace one record whole in one write transaction and return its new version.

        ``expect``, when given, is compared against the stored version inside the write: a
        mismatch raises ``VersionConflictError`` with nothing written.
        """
        data = _encoded(key, encode_record, value)
        with self._write((key,)) as conn:
            if expect is not None:
                require_version(key, self._stored(conn, key), expect)
            self._put(conn, key, data)
        return _version_of(data)

    def delete(self, key: Key, *, expect: Version | None = None) -> bool:
        """Remove one record in one write transaction and return whether one was there.

        ``expect``, when given, is compared against the stored version inside the write: a
        mismatch raises ``VersionConflictError`` with nothing dropped.
        """
        with self._write((key,)) as conn:
            if expect is not None:
                require_version(key, self._stored(conn, key), expect)
            return self._drop(conn, key)

    @contextmanager
    def transaction(
        self, keys: Sequence[Key], *, timeout_s: float | None = None
    ) -> Generator[Txn]:
        """Yield a :class:`Txn` over ``keys`` inside one write transaction on the first key's root.

        A clean exit commits every change at once and an exception rolls back every one.
        """
        with self._write(tuple(keys), timeout_s=timeout_s) as conn:
            yield Txn(self, conn, tuple(keys))

    def keys(
        self, store: str, root: str, prefix: tuple[str, ...] = ()
    ) -> list[Key]:
        """Return every key in ``store`` under ``root`` whose parts begin with ``prefix``, sorted.

        The keys are record and log keys, sorted by their parts; a root with no database answers
        an empty list.
        """
        with self._mapped(root), self._connection(root, create=False) as conn:
            if conn is None:
                return []
            rows = conn.execute(
                "select parts from records where store = ? "
                "union select parts from log_entries where store = ?",
                (store, store),
            ).fetchall()
        found = [
            Key(store, root, parts)
            for parts in (decode_parts(text) for (text,) in rows)
            if parts[: len(prefix)] == tuple(prefix)
        ]
        return sorted(found, key=lambda k: k.parts)

    def stores(self, root: str) -> list[str]:
        """Return every store name ``root``'s database holds a record or log entry under, sorted."""
        with self._mapped(root), self._connection(root, create=False) as conn:
            if conn is None:
                return []
            rows = conn.execute(
                "select store from records union select store from log_entries order by 1"
            ).fetchall()
        return [store for (store,) in rows]

    # ── logs ────────────────────────────────────────────────────────────────────

    def append(self, key: Key, record: dict[str, JsonValue]) -> None:
        """Append one entry to a log in its own write transaction."""
        data = _encoded(key, encode_log_line, record)
        with self._write((key,)) as conn:
            self._append(conn, key, data)

    def read_log(self, key: Key, *, after: str | None = None) -> LogPage:
        """Return the entries committed after the cursor, in commit order.

        The cursor is the last returned row's id, which autoincrement never reuses; an entry that
        will not decode as the JSON object :meth:`append` writes is reported through ``corrupt``.
        """
        start = int(after) if after else 0
        with (
            self._mapped(key),
            self._connection(key.root, create=False) as conn,
        ):
            if conn is None:
                return LogPage(records=[], cursor=str(start))
            rows = conn.execute(
                "select id, entry from log_entries where store = ? and parts = ? and id > ? "
                "order by id",
                (key.store, encode_parts(key.parts), start),
            ).fetchall()
        records: list[dict[str, JsonValue]] = []
        corrupt: list[int] = []
        cursor = start
        for position, (row_id, entry) in enumerate(rows):
            try:
                value = _decoded(key, entry)
            except DecodeError:
                value = None
            if isinstance(value, dict):
                records.append(value)
            else:
                corrupt.append(position)
            cursor = row_id
        return LogPage(
            records=records, cursor=str(cursor), corrupt=tuple(corrupt)
        )

    def clear_log(self, key: Key) -> int:
        """Delete every committed entry of this log, returning how many there were."""
        with self._write((key,)) as conn:
            return conn.execute(
                "delete from log_entries where store = ? and parts = ?",
                (key.store, encode_parts(key.parts)),
            ).rowcount


class Txn:
    """A transaction's handle over the keys it names.

    Reads and writes land inside one commit, a read seeing this transaction's own writes. A key
    the transaction does not name is refused.
    """

    def __init__(
        self,
        backend: SqliteBackend,
        conn: sqlite3.Connection,
        keys: tuple[Key, ...],
    ) -> None:
        """Take the backend, the connection whose transaction is open, and the keys it holds."""
        self._backend = backend
        self._conn = conn
        self._keys = keys

    def _held(self, key: Key) -> None:
        if key not in self._keys:
            raise TransactionMisuseError(
                f"{key.store}{list(key.parts)} is not held by this transaction: name every key "
                "the body touches in transaction(...)"
            )

    def read_versioned(
        self, key: Key, *, default: ReadDefault = REQUIRED
    ) -> Versioned:
        """Return one of the transaction's records and its version.

        Absence answers ``default`` at ``Version.ABSENT`` or raises ``NotFoundError``.
        """
        self._held(key)
        return _versioned(key, self._backend._stored(self._conn, key), default)

    def read(self, key: Key, *, default: ReadDefault = REQUIRED) -> JsonValue:
        """Return one of the transaction's records (:meth:`read_versioned`'s value)."""
        return self.read_versioned(key, default=default).value

    def write(self, key: Key, value: JsonValue) -> Version:
        """Replace one of the transaction's records whole, returning its new version."""
        self._held(key)
        data = _encoded(key, encode_record, value)
        self._backend._put(self._conn, key, data)
        return _version_of(data)

    def delete(self, key: Key) -> None:
        """Remove one of the transaction's records."""
        self._held(key)
        self._backend._drop(self._conn, key)

    def append(self, key: Key, record: dict[str, JsonValue]) -> None:
        """Append one entry to one of the transaction's logs."""
        self._held(key)
        self._backend._append(
            self._conn, key, _encoded(key, encode_log_line, record)
        )
