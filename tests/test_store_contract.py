"""The storage seam's contract, through the ``store`` fixture.

Isolation cases run across real OS processes, and also against a weakened backend
(``TCIP_STORE_CONTRACT_IGNORES_EXPECT=1``, or ``TCIP_STORE_CONTRACT_COMMITS_EACH_WRITE=1`` for
the crash case) where they fail.
"""

from __future__ import annotations

import functools
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest

import tcip_store as ts
from tcip_annotation import verdicts
from tcip_mcp import delivery, traits
from tcip_store.file_backend import (
    _DATABASE_SIDECARS,
    DATABASE_FILENAME,
    DEFAULT_LOCK_TIMEOUT_S,
    database_file,
    path_lock,
)
from tcip_store.sqlite_backend import (
    SqliteBackend,
    open_verified,
)
from tests._busy_store_fixtures import (
    GAVE_UP_WITHIN_S,
    SHORT_WAIT_S,
    held_by_another_connection,
    waiting,
)
from tests._record_damage_fixtures import (
    UNDECODABLE,
    connected,
    damage_log_entry,
    damage_record,
    released_into_rollback_journal,
    unopenable_database,
)
from tests._store_worker import (
    CAS,
    LOG,
    LWW,
    NESTED,
    STRICT,
    blob_path,
    make_backend,
    wait_for,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pydantic import JsonValue

_WORKER = Path(__file__).with_name("_store_worker.py")


@dataclass
class Harness:
    """The bound backend and the root its keys hang off."""

    backend: SqliteBackend
    root: Path
    procs: list[subprocess.Popen] = field(default_factory=list)

    def key(self, store: str, *parts: str) -> ts.Key:
        return ts.Key(store, str(self.root), tuple(parts))

    def spawn(self, *args: object) -> subprocess.Popen:
        proc = subprocess.Popen(
            [sys.executable, str(_WORKER), *[str(a) for a in args]],
            env=_child_env(),
        )
        self.procs.append(proc)
        return proc


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    package_src = str(Path(ts.__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = package_src + (
        os.pathsep + existing if existing else ""
    )
    return env


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Harness]:
    backend = make_backend()
    ts.bind(backend)
    harness = Harness(backend=backend, root=tmp_path)
    try:
        yield harness
    finally:
        for proc in harness.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
        ts.unbind()


# ── process lifecycle ───────────────────────────────────────────────────────────


def test_release_root_releases_that_root_so_it_can_be_renamed_and_keeps_every_other(
    store: Harness,
) -> None:
    """``release_root`` releases one root so it can be renamed, and keeps another root open.

    The released root, renamed, reads back its record; on Windows the other root still refuses
    a rename, and it reads back its own record.
    """
    key = store.key(LWW, "before-close")
    other_root = store.root.parent / f"{store.root.name}-other"
    other_root.mkdir()
    other = ts.Key(key.store, str(other_root), key.parts)
    ts.replace(key, {"n": 1})
    ts.replace(other, {"n": 2})
    assert ts.read(key) == {"n": 1} and ts.read(other) == {"n": 2}

    moved = store.root.parent / f"{store.root.name}-moved"
    denies_an_open_root = os.name == "nt"
    if denies_an_open_root:
        with pytest.raises(OSError):
            os.rename(str(store.root), str(moved))

    ts.release_root(store.root)

    os.rename(str(store.root), str(moved))
    moved_key = ts.Key(key.store, str(moved), key.parts)
    assert ts.read(moved_key) == {"n": 1}
    if denies_an_open_root:
        with pytest.raises(OSError):
            os.rename(
                str(other_root),
                str(other_root.parent / f"{other_root.name}-moved"),
            )
    assert ts.read(other) == {"n": 2}


class _ObservedIdle:
    """A condition that delegates to ``condition`` and sets ``blocked`` once a waiter must wait.

    ``blocked`` is set when a predicate given to :meth:`wait_for` first answers false.
    """

    def __init__(self, condition: threading.Condition) -> None:
        self.condition = condition
        self.blocked = threading.Event()

    def __enter__(self) -> bool:
        return self.condition.__enter__()

    def __exit__(self, *exc: object) -> None:
        self.condition.__exit__(*exc)

    def notify_all(self) -> None:
        self.condition.notify_all()

    def wait_for(
        self, predicate: Callable[[], bool], timeout: float | None = None
    ) -> bool:
        def observed() -> bool:
            ready = predicate()
            if not ready:
                self.blocked.set()
            return ready

        return self.condition.wait_for(observed, timeout)


def test_release_root_waits_for_an_operation_in_flight_on_that_root(
    store: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``release_root`` waits for a transaction in flight on that root.

    A release issued while another thread is inside a transaction on the root is observed
    waiting on the backend's idle condition before the transaction finishes, and once it
    returns the transaction's commit is what the root holds.
    """
    key = store.key(LWW, "in-flight")
    ts.replace(key, {"n": 1})
    idle = _ObservedIdle(store.backend._idle)  # noqa: SLF001 - the wait is the subject
    monkeypatch.setattr(store.backend, "_idle", idle)
    inside, finish = threading.Event(), threading.Event()
    seen: list[object] = []

    def hold() -> None:
        with ts.transaction(key) as txn:
            inside.set()
            finish.wait(30)
            txn.write(key, {"n": 2})

    def release() -> None:
        ts.release_root(store.root)
        seen.append(ts.read(key))

    worker = threading.Thread(target=hold)
    worker.start()
    assert inside.wait(30)
    releaser = threading.Thread(target=release)
    releaser.start()
    blocked = idle.blocked.wait(30)
    finish.set()
    worker.join(30)
    releaser.join(30)
    assert blocked, (
        "the release did not wait while a transaction on the root was open"
    )
    assert seen == [{"n": 2}]


# ── the database's own creation ─────────────────────────────────────────────────


def _journal_mode(db: Path) -> str:
    """Return the journal mode a database reports, read without changing it."""
    from tcip_store.sqlite_backend import database_uri

    conn = sqlite3.connect(database_uri(db, "ro"), uri=True)
    try:
        return str(conn.execute("pragma journal_mode").fetchone()[0]).lower()
    finally:
        conn.close()


def test_the_first_write_publishes_a_database_already_in_wal(
    store: Harness,
) -> None:
    """After the first write and a release, the database file reports WAL mode."""
    ts.replace(store.key(LWW, "first"), {"n": 1})
    ts.release_root(store.root)

    assert _journal_mode(database_file(str(store.root))) == "wal"


def test_a_creation_that_fails_before_wal_installs_no_database(
    store: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A creation whose database will not take WAL installs nothing, and the next write publishes.

    The first write raises what putting the built database in WAL raised and leaves no database
    at the root; once WAL is taken again, the next write publishes a database in WAL and leaves
    nothing of the file it was built under, its WAL sidecars included.
    """
    from tcip_store import sqlite_backend

    def refused(conn: sqlite3.Connection) -> str:
        raise RuntimeError("WAL refused")

    taken = sqlite_backend._set_wal
    monkeypatch.setattr(sqlite_backend, "_set_wal", refused)
    with pytest.raises(RuntimeError, match="WAL refused"):
        ts.replace(store.key(LWW, "first"), {"n": 1})
    assert not database_file(str(store.root)).exists()

    monkeypatch.setattr(sqlite_backend, "_set_wal", taken)
    ts.replace(store.key(LWW, "first"), {"n": 1})
    ts.release_root(store.root)
    db = database_file(str(store.root))
    assert not [
        p for p in db.parent.iterdir() if p.name.startswith(f".{db.name}.")
    ]
    assert _journal_mode(db) == "wal"


def test_an_opener_arriving_beside_another_connection_still_gets_a_usable_database(
    store: Harness,
) -> None:
    """An opener arriving beside another connection gets a usable WAL database.

    A second connection is open when an opener arrives, and the opener's connection reports WAL.
    """
    ts.replace(store.key(LWW, "first"), {"n": 1})
    ts.release_root(store.root)
    db_path = database_file(str(store.root))
    bystander = connected(store.root)
    try:
        bystander.execute("select count(*) from records").fetchone()
        conn = open_verified(db_path, store.backend.lock_timeout_s)
        try:
            assert (
                str(conn.execute("pragma journal_mode").fetchone()[0]).lower()
                == "wal"
            )
        finally:
            conn.close()
    finally:
        bystander.close()


def test_every_connection_commits_at_full_synchronous(store: Harness) -> None:
    """The connection a write commits on runs at FULL synchronous."""
    ts.replace(store.key(LWW, "durable"), {"n": 1})
    with store.backend._connection(str(store.root), create=False) as conn:  # noqa: SLF001
        assert conn.execute("pragma synchronous").fetchone()[0] == 2


def test_a_read_of_a_root_with_no_database_answers_absence_and_creates_none(
    store: Harness,
) -> None:
    """A read, a key listing and a log read of an unwritten root answer absence, creating no db."""
    key = store.key(LWW, "never-written")

    assert ts.read(key, default=None) is None
    assert ts.keys(LWW, str(store.root)) == []
    assert ts.read_log(store.key(LOG, "never-appended")).records == []
    assert not database_file(str(store.root)).exists()


# ── a close never checkpoints ───────────────────────────────────────────────────


def _written(root: Path) -> dict[ts.Key, JsonValue]:
    """Write three records under ``root`` through the store and return each value by its key."""
    written: dict[ts.Key, JsonValue] = {
        ts.Key(LWW, str(root), (f"record-{n}",)): {"n": n} for n in range(3)
    }
    for key, value in written.items():
        ts.replace(key, value)
    return written


def test_closing_a_backend_leaves_its_log_and_a_new_backend_reads_every_record(
    store: Harness,
) -> None:
    """A backend's close of a root's only connection leaves the log beside the database as it was.

    A backend bound afterwards reads every record written before the close.
    """
    from tcip_store.file_backend import DATABASE_LOG

    written = _written(store.root)
    log = database_file(str(store.root)).with_name(DATABASE_LOG)
    before = log.read_bytes()
    assert before

    store.backend.close()

    assert log.is_file() and log.read_bytes() == before
    ts.bind(make_backend())
    assert {key: ts.read(key) for key in written} == written


def _held_connections(backend: SqliteBackend) -> list[sqlite3.Connection]:
    held = list(backend._connections.values())
    assert held
    return held


def test_binding_a_second_backend_closes_the_first_and_the_second_reads_its_record(
    store: Harness,
) -> None:
    """``bind`` closes the backend it replaces, and the new backend reads what the old wrote."""
    key = store.key(LWW, "replaced")
    ts.replace(key, {"n": 1})
    held = _held_connections(store.backend)

    ts.bind(make_backend())

    for conn in held:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("select 1")
    assert ts.read(key) == {"n": 1}


def test_unbinding_closes_the_backend_it_drops(store: Harness) -> None:
    """``unbind`` closes the bound backend's connections."""
    ts.replace(store.key(LWW, "dropped"), {"n": 1})
    held = _held_connections(store.backend)

    ts.unbind()

    for conn in held:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("select 1")


def test_binding_the_backend_already_bound_closes_nothing(
    store: Harness,
) -> None:
    """``bind`` of the bound backend leaves its connections open and its records readable."""
    key = store.key(LWW, "rebound")
    ts.replace(key, {"n": 1})
    held = _held_connections(store.backend)

    ts.bind(store.backend)

    for conn in held:
        conn.execute("select 1")
    assert ts.read(key) == {"n": 1}


def test_a_bind_whose_backend_cannot_be_built_leaves_the_bound_backend_open(
    store: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``bind`` refused as backend unavailable closes nothing and keeps the backend bound."""
    key = store.key(LWW, "kept")
    ts.replace(key, {"n": 1})
    held = _held_connections(store.backend)

    monkeypatch.setitem(sys.modules, "filelock", None)
    with pytest.raises(ts.BackendUnavailableError):
        ts.bind()
    monkeypatch.undo()

    for conn in held:
        conn.execute("select 1")
    assert ts.read(key) == {"n": 1}


def test_the_store_s_backup_leaves_its_source_s_log_as_it_was(
    store: Harness,
) -> None:
    """``copy_database`` copies a closed store whole and leaves the source's log byte for byte."""
    from tcip_store.file_backend import DATABASE_LOG
    from tcip_store.sqlite_backend import copy_database

    written = _written(store.root)
    store.backend.close()
    source = database_file(str(store.root))
    log = source.with_name(DATABASE_LOG)
    assert log.is_file()
    before = log.read_bytes()
    copied_root = store.root.parent / f"{store.root.name}-copy"
    destination = database_file(str(copied_root))
    destination.parent.mkdir(parents=True)

    copy_database(source, destination)

    assert log.is_file() and log.read_bytes() == before
    copied = {
        ts.Key(key.store, str(copied_root), key.parts): value
        for key, value in written.items()
    }
    assert {key: ts.read(key) for key in copied} == copied


def test_no_database_is_published_beside_the_files_a_store_left_without_one(
    store: Harness,
) -> None:
    """A write to a root whose database alone is gone is refused, naming the database and its log.

    Nothing is built and the log's bytes are as they were.
    """
    from tcip_store.file_backend import DATABASE_LOG

    key = next(iter(_written(store.root)))
    ts.release_root(store.root)
    db = database_file(str(store.root))
    log = db.with_name(DATABASE_LOG)
    db.unlink()
    assert log.is_file()
    before = log.read_bytes()

    with pytest.raises(ts.DatabaseRefusedError) as refused:
        ts.replace(key, {"n": 9})

    message = str(refused.value)
    assert str(db) in message and str(log) in message
    assert not db.exists()
    assert log.read_bytes() == before


@pytest.mark.parametrize("kept", sorted(_DATABASE_SIDECARS))
def test_either_file_a_store_keeps_beside_its_database_refuses_a_publish_alone(
    store: Harness, kept: str
) -> None:
    """A sidecar left alone where a database is gone refuses a write, naming that file alone.

    The refusal says what the file is, and names no other sidecar's kind.
    """
    key = next(iter(_written(store.root)))
    ts.release_root(store.root)
    db = database_file(str(store.root))
    db.unlink()
    for name in _DATABASE_SIDECARS:
        if name != kept:
            db.with_name(name).unlink()
    assert db.with_name(kept).is_file()

    with pytest.raises(ts.DatabaseRefusedError) as refused:
        ts.replace(key, {"n": 9})

    message = str(refused.value)
    kind = _DATABASE_SIDECARS[kept]
    assert str(db.with_name(kept)) in message and kind in message
    assert not [
        other
        for other in _DATABASE_SIDECARS.values()
        if other != kind and other in message
    ]
    assert not db.exists()


class _PausedCreator(SqliteBackend):
    """A backend whose creation on the thread ``paused``, having found no database, waits.

    That thread sets ``arrived`` and waits for ``go`` before its lock; a creation on any other
    thread goes straight through.
    """

    def __init__(self, paused: threading.Thread) -> None:
        super().__init__()
        self.paused = paused
        self.arrived = threading.Event()
        self.go = threading.Event()

    def _publish(
        self,
        db_path: Path,
        root: str,
        keys: tuple[ts.Key, ...],
        timeout_s: float,
    ) -> None:
        if threading.current_thread() is self.paused:
            self.arrived.set()
            assert self.go.wait(30)
        super()._publish(db_path, root, keys, timeout_s)


def test_a_second_creator_opens_the_first_s_database_beside_its_sidecars(
    store: Harness,
) -> None:
    """A creator that finds the first creator's database under the lock writes into it.

    The first creator's log and shared-memory index are beside the database at that look.
    """
    key = store.key(LWW, "second")
    outcome: list[object] = []

    def create() -> None:
        try:
            outcome.append(second.replace(key, {"by": "second"}))
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=create)
    second = _PausedCreator(worker)
    worker.start()
    try:
        assert second.arrived.wait(30)
        ts.replace(store.key(LWW, "first"), {"by": "first"})
        db = database_file(str(store.root))
        assert [
            db.with_name(name).is_file() for name in _DATABASE_SIDECARS
        ] == [True] * len(_DATABASE_SIDECARS)
    finally:
        second.go.set()
        worker.join(30)
        second.close()

    assert [type(found) for found in outcome] == [ts.Version]
    assert ts.read(key) == {"by": "second"}


def test_a_release_waits_for_an_open_under_way_on_that_root(
    store: Harness,
) -> None:
    """``release_root`` does not return while a write on the root is still opening it.

    The write, on a root with no database, pauses in its creation; the release from another
    thread is still waiting while it is paused, and returns once the write has finished.
    """
    key = store.key(LWW, "opening")
    outcome: list[object] = []
    writer = threading.Thread(
        target=lambda: outcome.append(ts.replace(key, {"n": 1}))
    )
    paused = _PausedCreator(writer)
    ts.bind(paused)
    releaser = threading.Thread(target=ts.release_root, args=(store.root,))
    writer.start()
    try:
        assert paused.arrived.wait(30)
        releaser.start()
        releaser.join(1.0)
        waited = releaser.is_alive()
    finally:
        paused.go.set()
        writer.join(30)
        if releaser.ident is not None:
            releaser.join(30)

    assert waited, (
        "the release returned while a write was still opening the root"
    )
    assert [type(found) for found in outcome] == [ts.Version]


def test_a_creation_decided_before_another_thread_held_the_root_publishes_nothing(
    store: Harness,
) -> None:
    """A write that found no database, then waited while another thread held the root, is refused.

    The other thread's write publishes and opens the root; the backend is closed and the
    database and both sidecars removed. The first write, let go, is refused under the root's
    lock as a lost store, and no database is built.
    """
    from tests._record_damage_fixtures import assert_lost, remove_database

    key = store.key(LWW, "decided")
    outcome: list[object] = []

    def create() -> None:
        try:
            outcome.append(ts.replace(key, {"by": "first"}))
        except BaseException as exc:
            outcome.append(exc)

    first = threading.Thread(target=create)
    paused = _PausedCreator(first)
    ts.bind(paused)
    first.start()
    try:
        assert paused.arrived.wait(30)
        ts.replace(store.key(LWW, "second"), {"by": "second"})
        paused.close()
        database = remove_database(store.root)
    finally:
        paused.go.set()
        first.join(30)

    (answer,) = outcome
    assert isinstance(answer, BaseException), answer
    assert_lost(answer, database)
    assert not database.exists()


class _VanishingPublish(SqliteBackend):
    """A backend whose creation removes the database it built before the first open."""

    def _publish(
        self,
        db_path: Path,
        root: str,
        keys: tuple[ts.Key, ...],
        timeout_s: float,
    ) -> None:
        super()._publish(db_path, root, keys, timeout_s)
        db_path.unlink()


def test_an_open_of_a_database_that_vanished_is_refused_and_leaves_no_file(
    store: Harness,
) -> None:
    """A write whose database is gone at the open is refused with the driver's cannot-open error.

    The refusal carries the driver's ``SQLITE_CANTOPEN`` error as its cause, and nothing is left
    at the database path.
    """
    ts.bind(_VanishingPublish())
    db = database_file(str(store.root))

    with pytest.raises(ts.DatabaseRefusedError) as refused:
        ts.replace(store.key(LWW, "vanished"), {"n": 1})

    assert not db.exists()
    assert "unable to open database file" in str(refused.value)
    cause = refused.value.__cause__
    assert isinstance(cause, sqlite3.OperationalError)
    assert cause.sqlite_errorcode & 0xFF == sqlite3.SQLITE_CANTOPEN


def _round_trips(root: Path) -> None:
    """Write three records under ``root``, release it, and read each back through a fresh open."""
    written = _written(root)
    ts.release_root(root)
    assert {key: ts.read(key) for key in written} == written


def test_a_store_at_a_path_holding_a_space_a_percent_and_a_hash_round_trips(
    store: Harness,
) -> None:
    """A root whose name holds characters a URI reserves writes and reads back."""
    root = store.root / "a b%c#d"
    root.mkdir()

    _round_trips(root)


@pytest.mark.skipif(
    os.name == "nt", reason="a Windows path cannot hold a question mark"
)
def test_a_store_at_a_path_holding_a_question_mark_round_trips(
    store: Harness,
) -> None:
    """A root whose name holds ``?`` writes and reads back."""
    root = store.root / "what?"
    root.mkdir()

    _round_trips(root)


@pytest.mark.skipif(
    os.name != "nt", reason="a UNC path exists on Windows alone"
)
def test_a_store_reached_through_a_unc_path_round_trips(
    store: Harness,
) -> None:
    """A root reached through the host's own administrative share writes and reads back.

    Skipped when the host exposes no administrative share for the root's drive.
    """
    share = Path(f"//localhost/{store.root.drive[0]}$")
    root = share / store.root.relative_to(store.root.anchor)
    if not root.is_dir():
        pytest.skip(
            f"{share} is not reachable, so this host exposes no administrative share for "
            f"{store.root.drive}"
        )

    _round_trips(root)


def _refusing_setting(
    refusal: str, made: list[sqlite3.Connection]
) -> type[sqlite3.Connection]:
    """Return a connection class on which the no-checkpoint setting will not hold.

    ``refusal`` is ``raises`` (turning the setting on raises the driver's error) or ``reads back
    off``. Every connection the class is asked to turn the setting on for is appended to ``made``.
    """

    class Refusing(sqlite3.Connection):
        def setconfig(self, op: int, enable: bool = True, /) -> bool:
            made.append(self)
            if refusal == "raises":
                raise sqlite3.OperationalError("the setting is refused")
            return super().setconfig(op, enable)

        def getconfig(self, op: int, /) -> bool:
            return refusal != "reads back off" and super().getconfig(op)

    return Refusing


@pytest.mark.parametrize("refusal", ["raises", "reads back off"])
def test_a_connection_whose_close_could_checkpoint_is_refused_as_unavailable(
    store: Harness, refusal: str
) -> None:
    """A connection on which the no-checkpoint setting will not hold is closed and refused.

    The setting raising refuses with the driver's error as the cause; reading back off refuses
    too. Each refusal names the database.
    """
    from tcip_store.sqlite_backend import connect_published

    ts.replace(store.key(LWW, "published"), {"n": 1})
    ts.release_root(store.root)
    db = database_file(str(store.root))
    made: list[sqlite3.Connection] = []

    with pytest.raises(ts.BackendUnavailableError) as refused:
        connect_published(db, factory=_refusing_setting(refusal, made))

    assert str(db) in str(refused.value)
    if refusal == "raises":
        assert isinstance(refused.value.__cause__, sqlite3.OperationalError)
    (conn,) = made
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("select 1")


@pytest.mark.parametrize("refusal", ["raises", "reads back off"])
def test_a_store_read_meets_an_unheld_no_checkpoint_setting_as_backend_unavailable(
    store: Harness, refusal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read whose connection will not hold the no-checkpoint setting is refused as unavailable.

    The caller receives ``BackendUnavailableError`` naming the database, never the refused
    database a driver error inside the read would map to.
    """
    from tcip_store import sqlite_backend

    key = store.key(LWW, "published")
    ts.replace(key, {"n": 1})
    ts.release_root(store.root)
    made: list[sqlite3.Connection] = []
    monkeypatch.setattr(
        sqlite_backend,
        "connect_published",
        functools.partial(
            sqlite_backend.connect_published,
            factory=_refusing_setting(refusal, made),
        ),
    )

    with pytest.raises(ts.StoreError) as refused:
        ts.read(key)

    assert type(refused.value) is ts.BackendUnavailableError
    assert str(database_file(str(store.root))) in str(refused.value)


# ── atomicity ───────────────────────────────────────────────────────────────────


def test_replace_round_trips_and_the_version_tracks_the_content(
    store: Harness,
) -> None:
    key = store.key(LWW, "round-trip")
    first = ts.replace(key, {"n": 1})
    assert ts.read(key) == {"n": 1}
    assert ts.read_versioned(key).version == first

    second = ts.replace(key, {"n": 2})
    assert second != first
    assert ts.read(key) == {"n": 2}


def test_a_concurrent_rewriter_is_never_observed_half_written(
    store: Harness,
) -> None:
    key = store.key(LWW, "large")
    ts.replace(key, {"tag": "a", "pad": "a" * 20000})
    writer = store.spawn("rewrite", store.root, "large", 60, 20000)

    seen = set()
    while writer.poll() is None:
        value = ts.read(key)
        assert isinstance(value, dict)
        tag = value["tag"]
        assert isinstance(tag, str)
        assert value["pad"] == tag * 20000
        seen.add(tag)
        time.sleep(0.001)
    assert writer.wait(timeout=60) == 0
    assert seen <= {"a", "b"}


def test_a_failed_encode_leaves_the_previous_value_and_no_artifact(
    store: Harness,
) -> None:
    key = store.key(STRICT, "encodable")
    ts.replace(key, {"n": 1})

    with pytest.raises(ts.StoreError):
        ts.replace(key, {"n": float("nan")})

    assert ts.read(key) == {"n": 1}
    assert ts.keys(STRICT, str(store.root)) == [key]


# ── isolation across real OS processes ──────────────────────────────────────────


def test_a_stale_writer_cannot_clobber_a_committed_transaction(
    store: Harness,
) -> None:
    """A stale compare-and-set writer is refused after another process's transaction commits.

    The writer read before the holder's transaction committed; it waits for the holder, answers
    ``VersionConflictError`` and leaves the holder's value in place.
    """
    key = store.key(CAS, "contended")
    ts.replace(key, {"who": "seed"}, expect=ts.Version.ABSENT)
    ready_reader = store.root / "reader.ready"
    ready_holder = store.root / "holder.ready"
    go = store.root / "go"
    result = store.root / "result.json"

    writer = store.spawn(
        "write-after",
        store.root,
        CAS,
        "contended",
        "cas",
        "outsider",
        ready_reader,
        go,
        result,
    )
    wait_for(ready_reader)
    holder = store.spawn(
        "hold-transaction",
        store.root,
        CAS,
        "contended",
        "insider",
        1.5,
        ready_holder,
    )
    wait_for(ready_holder)
    go.write_text("go", encoding="utf-8")

    assert holder.wait(timeout=60) == 0
    assert writer.wait(timeout=60) == 0
    outcome = json.loads(result.read_text(encoding="utf-8"))
    assert outcome["outcome"] == "VersionConflictError"
    assert outcome["waited_s"] >= 1.0
    assert ts.read(key) == {"who": "insider"}


def test_an_unconditional_writer_waits_for_a_transaction_and_then_wins(
    store: Harness,
) -> None:
    """An unconditional writer waits for another process's transaction, then lands."""
    key = store.key(LWW, "contended")
    ts.replace(key, {"who": "seed"})
    ready_writer = store.root / "writer.ready"
    ready_holder = store.root / "holder.ready"
    go = store.root / "go"
    result = store.root / "result.json"

    writer = store.spawn(
        "write-after",
        store.root,
        LWW,
        "contended",
        "unconditional",
        "outsider",
        ready_writer,
        go,
        result,
    )
    wait_for(ready_writer)
    holder = store.spawn(
        "hold-transaction",
        store.root,
        LWW,
        "contended",
        "insider",
        1.5,
        ready_holder,
    )
    wait_for(ready_holder)
    go.write_text("go", encoding="utf-8")

    assert holder.wait(timeout=60) == 0
    assert writer.wait(timeout=60) == 0
    outcome = json.loads(result.read_text(encoding="utf-8"))
    assert outcome["outcome"] == "written"
    assert outcome["waited_s"] >= 1.0
    assert ts.read(key) == {"who": "outsider"}


def test_transactions_serialize_a_read_modify_write_across_processes(
    store: Harness,
) -> None:
    key = store.key(CAS, "counter")
    workers = [
        store.spawn("increment", store.root, "counter", 12) for _ in range(4)
    ]
    for worker in workers:
        assert worker.wait(timeout=120) == 0

    assert ts.read(key) == {"n": 48}


def test_two_processes_naming_the_same_keys_in_opposite_orders_both_finish(
    store: Harness,
) -> None:
    forward = store.spawn("two-keys", store.root, "alpha", "beta", 25)
    backward = store.spawn("two-keys", store.root, "beta", "alpha", 25)
    assert forward.wait(timeout=60) == 0
    assert backward.wait(timeout=60) == 0


def test_two_processes_writing_from_one_version_produce_one_winner_and_one_conflict(
    store: Harness,
) -> None:
    key = store.key(CAS, "compare-and-set")
    ts.replace(key, {"who": "seed"}, expect=ts.Version.ABSENT)
    go = store.root / "go"
    contenders = []
    for name in ("first", "second"):
        ready = store.root / f"{name}.ready"
        result = store.root / f"{name}.json"
        proc = store.spawn(
            "write-after",
            store.root,
            CAS,
            "compare-and-set",
            "cas",
            name,
            ready,
            go,
            result,
        )
        wait_for(ready)
        contenders.append((proc, result))
    go.write_text("go", encoding="utf-8")

    outcomes = []
    for proc, result in contenders:
        assert proc.wait(timeout=60) == 0
        outcomes.append(
            json.loads(result.read_text(encoding="utf-8"))["outcome"]
        )
    assert sorted(outcomes) == ["VersionConflictError", "written"]
    written = ts.read(key)
    assert isinstance(written, dict)
    assert written["who"] in ("first", "second")


def test_create_only_writes_once(store: Harness) -> None:
    key = store.key(LWW, "created-once")
    ts.replace(key, {"n": 1}, expect=ts.Version.ABSENT)

    with pytest.raises(ts.VersionConflictError):
        ts.replace(key, {"n": 2}, expect=ts.Version.ABSENT)
    assert ts.read(key) == {"n": 1}


def test_an_identical_rewrite_leaves_a_held_token_valid(
    store: Harness,
) -> None:
    key = store.key(CAS, "unchanged")
    held = ts.replace(key, {"n": 1}, expect=ts.Version.ABSENT)

    rewritten = ts.replace(key, {"n": 1}, expect=held)
    assert rewritten == held
    assert ts.replace(key, {"n": 2}, expect=held) != held


def test_a_record_delete_from_a_current_token_lands_and_a_stale_one_is_refused(
    store: Harness,
) -> None:
    key = store.key(CAS, "conditional-delete")
    held = ts.replace(key, {"n": 1}, expect=ts.Version.ABSENT)
    moved = ts.replace(key, {"n": 2}, expect=held)

    with pytest.raises(ts.VersionConflictError) as raised:
        ts.delete(key, expect=held)
    assert raised.value.actual == moved
    assert ts.read(key) == {"n": 2}

    ts.delete(key, expect=moved)
    assert ts.read(key, default=None) is None


def test_a_crash_mid_transaction_leaves_the_old_records_and_wedges_no_successor(
    store: Harness,
) -> None:
    """A crash mid-transaction leaves the old records and does not strand the next writer.

    A process killed after its transaction's first write executed, before the commit, leaves
    both records as they were, and the lock it held does not strand the next writer.
    """
    first = store.key(LWW, "alpha")
    second = store.key(LWW, "beta")
    with ts.transaction(first, second) as txn:
        txn.write(first, {"who": "old"})
        txn.write(second, {"who": "old"})
    marker = store.root / "staged.marker"
    proc = store.spawn(
        "pause-before-commit", store.root, "alpha", "beta", marker, 30
    )
    wait_for(marker, timeout_s=60)
    proc.kill()
    proc.wait(timeout=30)

    assert ts.read(first) == ts.read(second) == {"who": "old"}

    with ts.transaction(first, second, timeout_s=10) as txn:
        txn.write(first, {"who": "successor"})
        txn.write(second, {"who": "successor"})
    assert ts.read(first) == ts.read(second) == {"who": "successor"}


# ── one transaction over records and logs ───────────────────────────────────────


def test_a_transaction_over_a_record_and_a_log_commits_both_or_neither(
    store: Harness,
) -> None:
    """A transaction over a record and a log commits both or neither.

    A raise inside the body leaves the record and the log as they were; a clean exit lands
    the write and its appends together.
    """
    record = store.key(LWW, "decided")
    log = store.key(LOG, "decisions")
    ts.replace(record, {"n": 0})

    with pytest.raises(RuntimeError):
        with ts.transaction(record, log) as txn:
            txn.write(record, {"n": 1})
            txn.append(log, {"i": 1})
            raise RuntimeError("the caller found a conflict")
    assert ts.read(record) == {"n": 0}
    assert ts.read_log(log).records == []

    with ts.transaction(record, log) as txn:
        txn.write(record, {"n": 1})
        txn.append(log, {"i": 1})
        txn.append(log, {"i": 2})
    assert ts.read(record) == {"n": 1}
    assert [entry["i"] for entry in ts.read_log(log).records] == [1, 2]


def _record_verdicts(key: ts.Key, decided: list[verdicts.Verdict]) -> None:
    """Append ``decided`` to the shard ``key`` names, in a transaction of its own."""
    with ts.transaction(key) as txn:
        verdicts.record_verdicts(txn, key, decided)


def test_a_module_level_write_inside_a_transaction_is_refused_and_lands_outside_it(
    store: Harness,
) -> None:
    """A module-level write inside a transaction is refused, and lands outside it.

    Inside a transaction a module-level append refuses, naming the transaction's own operations,
    and a module-level log clear refuses; the transaction's own record write lands, and an
    append outside the transaction lands as the log's one entry.
    """
    record = store.key(LWW, "under-transaction")
    log = store.key(LOG, "appended-to")

    with ts.transaction(record) as txn:
        with pytest.raises(ts.TransactionMisuseError) as raised:
            ts.append(log, {"i": "inside"})
        assert "transaction's own" in str(raised.value)
        with pytest.raises(ts.TransactionMisuseError):
            ts.clear_log(log)
        txn.write(record, {"n": 1})

    ts.append(log, {"i": "outside"})
    assert [entry["i"] for entry in ts.read_log(log).records] == ["outside"]
    assert ts.read(record) == {"n": 1}


# ── append durability ───────────────────────────────────────────────────────────


def test_concurrent_appenders_lose_no_entry_and_interleave_none(
    store: Harness,
) -> None:
    key = store.key(LOG, "audit")
    workers = [
        store.spawn("append", store.root, "audit", f"proc{n}", 25)
        for n in range(3)
    ]
    for worker in workers:
        assert worker.wait(timeout=120) == 0

    page = ts.read_log(key)
    assert len(page.records) == 75
    assert page.corrupt == ()
    for tag in ("proc0", "proc1", "proc2"):
        assert sorted(
            i
            for r in page.records
            if r["tag"] == tag and isinstance(i := r["i"], int)
        ) == list(range(25))


def test_an_append_is_readable_by_another_process_once_it_returns(
    store: Harness,
) -> None:
    key = store.key(LOG, "handoff")
    for i in range(3):
        ts.append(key, {"i": i})
    result = store.root / "count.json"

    reader = store.spawn("count-log", store.root, "handoff", result)
    assert reader.wait(timeout=60) == 0
    assert json.loads(result.read_text(encoding="utf-8")) == {"records": 3}


def test_a_killed_appender_leaves_every_acknowledged_entry_in_order(
    store: Harness,
) -> None:
    key = store.key(LOG, "killed")
    ready = store.root / "appending.ready"
    proc = store.spawn("append-until-killed", store.root, "killed", ready)
    wait_for(ready, timeout_s=60)
    time.sleep(0.3)
    proc.kill()
    proc.wait(timeout=30)

    page = ts.read_log(key)
    assert page.corrupt == ()
    assert [r["i"] for r in page.records] == list(range(len(page.records)))
    assert len(page.records) >= 1


def test_a_cursor_resumes_with_no_gap_and_no_repeat(store: Harness) -> None:
    key = store.key(LOG, "streamed")
    for i in range(3):
        ts.append(key, {"i": i})
    first = ts.read_log(key)
    assert [r["i"] for r in first.records] == [0, 1, 2]

    assert ts.read_log(key, after=first.cursor).records == []
    for i in range(3, 5):
        ts.append(key, {"i": i})
    second = ts.read_log(key, after=first.cursor)
    assert [r["i"] for r in second.records] == [3, 4]
    assert [
        r["i"] for r in ts.read_log(key, after=second.cursor).records
    ] == []


def test_a_cursor_returns_every_entry_once_while_appenders_are_still_writing(
    store: Harness,
) -> None:
    """Reading a log by cursor while two processes append returns every entry exactly once."""
    key = store.key(LOG, "streamed-live")
    workers = [
        store.spawn("append", store.root, "streamed-live", f"proc{n}", 20)
        for n in range(2)
    ]

    seen: list[tuple[str, int]] = []
    cursor = None
    deadline = time.monotonic() + 120
    while len(seen) < 40:
        assert time.monotonic() < deadline, (
            f"only {len(seen)} of 40 entries arrived"
        )
        page = ts.read_log(key, after=cursor)
        seen.extend((r["tag"], r["i"]) for r in page.records)
        assert page.corrupt == ()
        cursor = page.cursor
    for worker in workers:
        assert worker.wait(timeout=120) == 0

    assert ts.read_log(key, after=cursor).records == []
    assert len(set(seen)) == 40
    for tag in ("proc0", "proc1"):
        assert sorted(i for name, i in seen if name == tag) == list(range(20))


def test_a_damaged_entry_is_reported_and_the_rest_still_read(
    store: Harness,
) -> None:
    """``corrupt`` names a damaged entry's position; the others decode and the cursor moves on."""
    key = store.key(LOG, "damaged")
    for i in range(3):
        ts.append(key, {"i": i})

    damage_log_entry(key, 1, b'{"i": bro')
    page = ts.read_log(key)
    assert [r["i"] for r in page.records] == [0, 2]
    assert page.corrupt == (1,)

    ts.append(key, {"i": 3})
    resumed = ts.read_log(key, after=page.cursor)
    assert [r["i"] for r in resumed.records] == [3]
    assert resumed.corrupt == ()


# ── clearing a log ──────────────────────────────────────────────────────────────


def test_clear_log_removes_every_entry_and_reports_how_many_there_were(
    store: Harness,
) -> None:
    key = store.key(LOG, "history")
    for i in range(4):
        ts.append(key, {"i": i})

    removed = ts.clear_log(key)

    assert removed == 4
    assert ts.read_log(key).records == []
    ts.append(key, {"i": "after"})
    assert [r["i"] for r in ts.read_log(key).records] == ["after"]


def test_clear_log_on_a_log_with_no_entries_removes_nothing(
    store: Harness,
) -> None:
    key = store.key(LOG, "never-appended")

    assert ts.clear_log(key) == 0
    assert ts.read_log(key).records == []


def test_a_cursor_taken_before_a_clear_reads_only_what_was_appended_after(
    store: Harness,
) -> None:
    """Replaying a cursor held across a clear returns exactly the entries appended since it."""
    key = store.key(LOG, "cleared-and-resumed")
    for i in range(3):
        ts.append(key, {"i": i})
    before = ts.read_log(key)
    assert [r["i"] for r in before.records] == [0, 1, 2]

    ts.clear_log(key)
    ts.append(key, {"i": "after"})

    resumed = ts.read_log(key, after=before.cursor)
    assert [r["i"] for r in resumed.records] == ["after"]
    assert resumed.corrupt == ()


# ── refusals, each with the call it must still admit ────────────────────────────


def test_every_operation_refuses_before_a_backend_is_bound(
    store: Harness,
) -> None:
    key = store.key(LWW, "unbound")
    ts.unbind()

    with pytest.raises(ts.StoreNotBoundError) as raised:
        ts.read(key, default=None)
    assert "entry point" in str(raised.value)
    with pytest.raises(ts.StoreNotBoundError):
        ts.replace(key, {"n": 1})

    ts.bind(store.backend)
    ts.replace(key, {"n": 1})
    assert ts.read(key) == {"n": 1}


def test_a_key_with_no_root_or_an_empty_store_or_part_refuses_and_a_whole_one_is_admitted(
    store: Harness,
) -> None:
    with pytest.raises(ts.BadKeyError):
        ts.Key(LWW, "", ("x",))
    with pytest.raises(ts.BadKeyError):
        ts.Key("", str(store.root), ("a",))
    with pytest.raises(ts.BadKeyError):
        ts.Key(NESTED, str(store.root), ("group", ""))

    ts.replace(store.key(NESTED, "group", "name"), {"n": 1})
    assert ts.read(store.key(NESTED, "group", "name")) == {"n": 1}


def test_absence_and_corruption_are_different_answers(store: Harness) -> None:
    """An absent record and a corrupt one are different answers.

    A record that will not decode raises ``DecodeError`` with a ``default`` stated; an absent one
    raises ``NotFoundError`` naming ``default=`` when none is stated and answers it when one is.
    """
    key = store.key(LWW, "sometimes-there")
    with pytest.raises(ts.NotFoundError) as raised:
        ts.read(key)
    assert "default=" in str(raised.value)
    assert ts.read(key, default={"fallback": True}) == {"fallback": True}

    ts.replace(key, {"n": 1})
    assert ts.read(key) == {"n": 1}
    damage_record(key, UNDECODABLE)
    with pytest.raises(ts.DecodeError):
        ts.read(key, default={"fallback": True})


def test_a_relative_root_is_refused_before_it_resolves_against_a_working_directory(
    store: Harness,
) -> None:
    """A relative root is refused by read, replace, exists and keys; an absolute root is admitted.

    Under a relative root each of the four raises ``BadKeyError``, the read and the listing
    naming an absolute root; under an absolute root ``replace``, ``read`` and ``keys`` write,
    read back and list the key.
    """
    relative_root = "not/an/absolute/root"
    relative = ts.Key(LWW, relative_root, ("x",))

    with pytest.raises(ts.BadKeyError) as reading:
        ts.read(relative, default=None)
    assert "absolute" in str(reading.value)
    with pytest.raises(ts.BadKeyError):
        ts.replace(relative, {"n": 1})
    with pytest.raises(ts.BadKeyError):
        ts.exists(relative)
    with pytest.raises(ts.BadKeyError) as enumerating:
        ts.keys(LWW, relative_root)
    assert "absolute" in str(enumerating.value)

    absolute = store.key(LWW, "absolute")
    ts.replace(absolute, {"n": 1})
    assert ts.read(absolute) == {"n": 1}
    assert ts.keys(LWW, str(store.root)) == [absolute]


def test_a_key_part_carrying_non_ascii_or_a_separator_round_trips(
    store: Harness,
) -> None:
    """Parts are opaque identity, not path segments a backend may reinterpret."""
    key = store.key(NESTED, "grüne/reihe", "ü_2")
    held = ts.replace(key, {"note": "ü"})

    assert ts.read(key) == {"note": "ü"}
    assert ts.read_versioned(key).version == held
    assert ts.read(store.key(NESTED, "grüne", "reihe"), default=None) is None


def test_a_key_part_carrying_non_ascii_or_a_separator_is_stored_under_one_spelling(
    store: Harness,
) -> None:
    """A key's parts are stored as ASCII-escaped compact JSON."""
    key = store.key(NESTED, "grüne/reihe", "ü_2")
    ts.replace(key, {"n": 1})

    conn = connected(store.root)
    try:
        stored = [
            row[0]
            for row in conn.execute(
                "select parts from records where store = ?", (NESTED,)
            )
        ]
    finally:
        conn.close()
    assert stored == ['["gr\\u00fcne/reihe","\\u00fc_2"]']
    assert ts.keys(NESTED, str(store.root)) == [key]


def test_keys_answer_every_record_and_log_of_a_store_under_a_prefix(
    store: Harness,
) -> None:
    assert ts.keys(NESTED, str(store.root)) == []
    ts.replace(store.key(NESTED, "g1", "a"), {"n": 1})
    ts.replace(store.key(NESTED, "g1", "b"), {"n": 2})
    ts.replace(store.key(NESTED, "g2", "c"), {"n": 3})
    ts.append(store.key(LOG, "g1"), {"n": 4})

    assert ts.keys(NESTED, str(store.root), ("g1",)) == [
        store.key(NESTED, "g1", "a"),
        store.key(NESTED, "g1", "b"),
    ]
    assert ts.keys(LOG, str(store.root)) == [store.key(LOG, "g1")]
    assert ts.stores(str(store.root)) == sorted([NESTED, LOG])


def test_a_committed_record_is_readable_by_another_process(
    store: Harness,
) -> None:
    key = store.key(LWW, "handed-over")
    ts.replace(key, {"n": 7})
    result = store.root / "handed-over.json"

    reader = store.spawn("read-record", store.root, LWW, "handed-over", result)
    assert reader.wait(timeout=60) == 0
    assert json.loads(result.read_text(encoding="utf-8")) == {
        "value": {"n": 7}
    }


def test_a_transaction_refuses_every_form_that_would_escape_it(
    store: Harness,
) -> None:
    first = store.key(LWW, "alpha")
    second = store.key(LWW, "beta")
    unheld = store.key(LWW, "gamma")

    with ts.transaction(first, second) as txn:
        with pytest.raises(ts.TransactionMisuseError) as nested:
            with ts.transaction(first):
                pass
        assert "transaction(a, b)" in str(nested.value)
        with pytest.raises(ts.TransactionMisuseError) as outside_write:
            ts.replace(first, {"n": 1})
        assert "transaction's own" in str(outside_write.value)
        with pytest.raises(ts.TransactionMisuseError):
            txn.read(unheld)
        txn.write(first, {"n": 1})
        txn.write(second, {"n": 2})

    assert ts.read(first) == {"n": 1}
    assert ts.read(second) == {"n": 2}


def test_a_transaction_refuses_two_roots_and_admits_two_spellings_of_one(
    store: Harness,
) -> None:
    """A transaction refuses keys from two roots and admits two spellings of one.

    Keys from two roots refuse naming both roots, and nothing is written; two spellings of one
    directory are one root.
    """
    elsewhere = store.root / "elsewhere"
    elsewhere.mkdir()
    here = store.key(LWW, "here")
    there = ts.Key(LWW, str(elsewhere), ("there",))

    with pytest.raises(ts.TransactionMisuseError) as raised:
        with ts.transaction(here, there):
            pass
    assert ts.canonical_path(store.root) in str(raised.value)
    assert ts.canonical_path(elsewhere) in str(raised.value)
    assert ts.read(here, default=None) is None

    detour = store.root / "detour"
    detour.mkdir()
    spelled_around = ts.Key(LWW, str(detour / ".."), ("beta",))
    with ts.transaction(store.key(LWW, "alpha"), spelled_around) as txn:
        txn.write(store.key(LWW, "alpha"), {"n": 1})
        txn.write(spelled_around, {"n": 2})

    assert ts.read(store.key(LWW, "alpha")) == {"n": 1}
    assert ts.read(store.key(LWW, "beta")) == {"n": 2}


def test_two_spellings_of_one_root_address_one_database(
    store: Harness,
) -> None:
    """Two spellings of one root share one connection slot and one database."""
    detour = store.root / "detour"
    detour.mkdir()
    spelled_around = ts.Key(LWW, str(detour / ".."), ("shared",))

    ts.replace(store.key(LWW, "shared"), {"n": 1})
    assert ts.read(spelled_around) == {"n": 1}
    ts.replace(
        spelled_around,
        {"n": 2},
        expect=ts.read_versioned(spelled_around).version,
    )
    assert ts.read(store.key(LWW, "shared")) == {"n": 2}

    slots = list(store.backend._connections)
    assert len(slots) == 1
    assert slots[0][2] == ts.canonical_path(str(store.root))
    assert slots[0][2] == ts.canonical_path(str(detour / ".."))
    assert list(store.root.rglob(DATABASE_FILENAME)) == [
        store.root / ".tcip" / DATABASE_FILENAME
    ]


def test_traits_shares_the_state_database_rather_than_gaining_its_own(
    store: Harness,
) -> None:
    """The ``traits`` store writes into the project's one state database.

    Writing a ``traits`` record beside a ``delivery_events`` record leaves exactly one database
    under the project's state root.
    """
    ts.replace(
        traits.trait_key(store.root, "bud_opening"),
        {"n": 1},
        expect=ts.Version.ABSENT,
    )
    ts.replace(
        delivery.delivery_event_key(store.root, "e1"), {"event_id": "e1"}
    )

    databases = sorted(store.root.rglob(DATABASE_FILENAME))
    assert databases == [
        store.root / ".tcip" / "state" / ".tcip" / DATABASE_FILENAME
    ]


def test_a_backend_refuses_to_exist_without_cross_process_locking(
    store: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "filelock", None)
    with pytest.raises(ts.BackendUnavailableError) as raised:
        SqliteBackend()
    assert "filelock" in str(raised.value)

    monkeypatch.undo()
    SqliteBackend().close()


def test_a_contended_key_is_named_and_released_when_its_holder_dies(
    store: Harness,
) -> None:
    key = store.key(LWW, "orphanable")
    ready = store.root / "holder.ready"
    holder = store.spawn("hold-lock", store.root, "orphanable", ready)
    wait_for(ready, timeout_s=60)

    with pytest.raises(ts.StoreBusyError) as raised:
        with ts.transaction(key, timeout_s=0.3):
            pass
    assert "orphanable" in str(raised.value)
    assert raised.value.blocked_on == key
    assert ts.read(key, default=None) is None

    holder.kill()
    holder.wait(timeout=30)
    with ts.transaction(key, timeout_s=10) as txn:
        txn.write(key, {"who": "successor"})
    assert ts.read(key) == {"who": "successor"}


def test_a_version_read_before_a_transaction_committed_is_refused_afterwards(
    store: Harness,
) -> None:
    key = store.key(CAS, "moved-under-us")
    ts.replace(key, {"who": "seed"}, expect=ts.Version.ABSENT)
    stale = ts.read_versioned(key).version
    ready = store.root / "holder.ready"

    holder = store.spawn(
        "hold-transaction",
        store.root,
        CAS,
        "moved-under-us",
        "insider",
        0.1,
        ready,
    )
    assert holder.wait(timeout=60) == 0

    with pytest.raises(ts.VersionConflictError) as raised:
        ts.replace(key, {"who": "outsider"}, expect=stale)
    assert raised.value.actual == ts.read_versioned(key).version
    assert ts.read(key) == {"who": "insider"}


def test_a_transaction_reads_its_own_write_and_shows_it_to_nobody_else(
    store: Harness,
) -> None:
    key = store.key(LWW, "staged")
    ts.replace(key, {"n": 1})
    result = store.root / "seen.json"

    with ts.transaction(key) as txn:
        txn.write(key, {"n": 2})
        assert txn.read(key) == {"n": 2}
        reader = store.spawn("read-record", store.root, LWW, "staged", result)
        assert reader.wait(timeout=60) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {
            "value": {"n": 1}
        }

    assert ts.read(key) == {"n": 2}


# ── the two spellings ───────────────────────────────────────────────────────────


def test_the_record_and_log_spellings_write_the_bytes_this_test_spells_out() -> (
    None
):
    golden = {"b": {"nested": True}, "a": "ü", "ratio": 0.5, "absent": None}

    assert ts.encode_record(golden) == (
        b"{\n"
        b'  "b": {\n'
        b'    "nested": true\n'
        b"  },\n"
        b'  "a": "\xc3\xbc",\n'
        b'  "ratio": 0.5,\n'
        b'  "absent": null\n'
        b"}\n"
    )
    assert ts.encode_log_line({"epoch": 1, "loss": 0.5, "note": "ü"}) == (
        b'{"epoch": 1, "loss": 0.5, "note": "\xc3\xbc"}'
    )
    assert ts.decode_value(ts.encode_record(golden)) == golden
    assert ts.encode_record("a text value") == b'"a text value"\n'


@pytest.mark.parametrize(
    "value",
    [MappingProxyType({"a": 1}), range(3)],
    ids=["mapping_not_a_dict", "sequence_not_a_list"],
)
def test_a_container_json_dumps_does_not_encode_is_refused_naming_its_type(
    store: Harness, value: object
) -> None:
    """A mapping that is not a dict or a sequence that is not a list is refused by name."""
    key = store.key(LWW, "container")

    with pytest.raises(
        ts.StoreError, match=f"The value is a {type(value).__name__};"
    ):
        ts.replace(key, value)
    assert not ts.exists(key)


def test_a_non_finite_number_is_refused_rather_than_written_as_a_word_json_has_no_type_for(
    store: Harness,
) -> None:
    """A NaN is refused; its ``stored_number`` form stores."""
    key = store.key(LWW, "measurement")

    with pytest.raises(ts.StoreError):
        ts.replace(key, {"score": float("nan")})

    ts.replace(key, ts.stored_number("score", float("nan")))
    assert ts.read(key) == {"score": None, "score_state": "nan"}


def test_a_value_the_writer_refuses_names_its_place_and_no_library_release(
    store: Harness,
) -> None:
    """The writer's refusal of a non-finite number names where it sits and how to store it.

    The message carries the position of the refused number and ``stored_number``, and no
    documentation link naming the validation library's release.
    """
    key = store.key(LWW, "measurement")

    with pytest.raises(ts.StoreError) as refused:
        ts.replace(key, {"scores": [1.0, float("inf")]})

    message = str(refused.value)
    assert "errors.pydantic.dev" not in message
    assert "scores" in message and "stored_number" in message


def test_a_value_with_a_non_string_key_is_refused_rather_than_merged_with_its_spelling(
    store: Harness,
) -> None:
    """A value keyed by both ``1`` and ``"1"`` is refused by the record and the log writer.

    Neither writer stores anything, and the string-keyed value alone stores.
    """
    record = store.key(LWW, "keyed")
    log = store.key(LOG, "keyed")
    mixed: dict = {1: "number", "1": "string"}

    with pytest.raises(ts.StoreError):
        ts.replace(record, mixed)
    with pytest.raises(ts.StoreError):
        ts.append(log, mixed)
    assert ts.read(record, default=None) is None
    assert ts.read_log(log).records == []

    ts.replace(record, {"1": "string"})
    assert ts.read(record) == {"1": "string"}


# ── one transaction at a time, over records and logs or over files ─────────────


def test_a_file_write_inside_a_record_transaction_refuses_and_lands_outside_it(
    store: Harness,
) -> None:
    """A file write inside a record transaction is refused, and lands outside it.

    A file write inside a record transaction refuses, the record keeps its prior value and no
    file is written; the same write outside lands its bytes.
    """
    record = store.key(LWW, "beside-a-file")
    path = blob_path(store.root, "beside-a-record")
    ts.replace(record, {"n": 0})

    with pytest.raises(ts.TransactionMisuseError):
        with ts.transaction(record) as txn:
            txn.write(record, {"n": 1})
            ts.put_blob(path, b"new")
    assert ts.read(record) == {"n": 0}
    assert not path.exists()

    ts.put_blob(path, b"new")
    assert path.read_bytes() == b"new"


def test_a_file_that_is_not_a_database_at_the_database_s_path_refuses_naming_it(
    store: Harness,
) -> None:
    """A non-database file holding the database's name refuses a read, naming the file.

    The refusal is the identity check's, carrying the driver's own error.
    """
    with unopenable_database(store.root) as path:
        with pytest.raises(ts.DatabaseRefusedError) as raised:
            ts.read(store.key(LWW, "anything"), default=None)
    message = str(raised.value)
    assert "could not complete this store's identity check" in message
    assert str(path) in message
    assert str(raised.value.__cause__) in message


def test_a_file_that_is_not_a_database_refuses_a_transaction_as_the_same_error(
    store: Harness,
) -> None:
    """A transaction opened over a non-database file raises the error a plain read raises."""
    key = store.key(LWW, "anything")

    with unopenable_database(store.root):
        with pytest.raises(ts.DatabaseRefusedError) as in_transaction:
            with ts.transaction(key):
                pass
        with pytest.raises(ts.DatabaseRefusedError) as read:
            ts.read(key, default=None)

    assert str(in_transaction.value) == str(read.value)


def test_a_file_that_is_not_a_database_reads_raw_as_an_unreadable_refusal(
    store: Harness,
) -> None:
    """The reader refuses a non-database file at the database's path as ``Unreadable``.

    The refusal carries the store's sentence behind the caller's place.
    """
    key = store.key(LWW, "anything")

    with unopenable_database(store.root):
        with pytest.raises(ts.ReadRefusedError) as refused:
            ts.read_raw(
                ts.read, key, "the record this test reads", default=None
            )

    served = refused.value.served
    assert served.where == "the record this test reads"
    assert served.refusal.kind == "unreadable"
    assert (
        "could not complete this store's identity check"
        in served.refusal.message
    )


def test_a_transaction_misuse_raised_inside_the_reader_escapes_as_itself(
    store: Harness,
) -> None:
    """A transaction read of a key the transaction does not hold is a programming error.

    The reader lets it escape rather than serving it as a data refusal.
    """
    held = store.key(LWW, "held")
    other = store.key(LWW, "other")

    with ts.transaction(held) as txn:
        with pytest.raises(ts.TransactionMisuseError):
            ts.read_raw(txn.read, other, "the record this test reads")


def test_a_relative_root_raised_inside_the_reader_escapes_as_a_bad_key(
    store: Harness,
) -> None:
    """A read of a key whose root is relative is a programming error, not a data refusal."""
    relative = ts.Key(LWW, "not/absolute", ("anything",))

    with pytest.raises(ts.BadKeyError):
        ts.read_raw(ts.read, relative, "the record this test reads")


def test_a_write_the_driver_refuses_for_a_read_only_database_raises_database_refused(
    store: Harness,
) -> None:
    """A driver error that is not contention, a write to a read-only database file, is refused."""
    key = store.key(LWW, "anything")
    ts.replace(key, {"written": 1})
    ts.release_root(str(store.root))
    path = database_file(str(store.root))
    path.chmod(stat.S_IREAD)

    try:
        with pytest.raises(ts.StoreError) as refused:
            ts.replace(key, {"written": 2})
    finally:
        ts.release_root(str(store.root))
        path.chmod(stat.S_IREAD | stat.S_IWRITE)

    assert str(refused.value).startswith(
        f"the store database under {key.root} refused the operation: "
    )
    assert type(refused.value) is ts.DatabaseRefusedError


# ── another connection's lock ───────────────────────────────────────────────────

_LONG_WAIT_S = 10.0
"""A lock wait a brief hold (:data:`_BRIEF_HOLD_S`) clears well inside."""

_BRIEF_HOLD_S = 0.3
"""How long a lock that clears inside the wait is held."""

_TIMER_SLACK_S = 0.05
"""How much earlier than its timeout a timed lock wait may end, provisional: on the Windows
machine this was written on, a 0.5 s wait ended 2 to 15 ms after its timeout over 20 trials,
never before, and 50 ms allows a coarser timer elsewhere."""


@contextmanager
def _waiting(store: Harness, lock_timeout_s: float) -> Iterator[None]:
    """Bind a backend that waits ``lock_timeout_s`` on a lock, binding ``store``'s again after."""
    try:
        with waiting(lock_timeout_s):
            yield
    finally:
        ts.bind(store.backend)


def _served_as_busy(refused: ts.ReadRefusedError) -> ts.StoreBusyError:
    """Return the busy refusal a reader served as ``Unreadable``, its sentence carried whole."""
    busy = refused.__cause__
    assert isinstance(busy, ts.StoreBusyError)
    assert refused.served.refusal.kind == "unreadable"
    assert refused.served.refusal.message == str(busy)
    return busy


def test_a_lock_met_at_open_refuses_a_read_as_busy_after_the_backend_s_wait(
    store: Harness,
) -> None:
    """A database another connection holds refuses a fresh read as busy, naming the key.

    The read gives up after the backend's own wait rather than the driver's default, and the
    reader serves the same busy sentence as ``Unreadable``.
    """
    key = store.key(LWW, "held-at-open")
    ts.replace(key, {"n": 1})
    ts.release_root(store.root)

    with (
        _waiting(store, SHORT_WAIT_S),
        held_by_another_connection(store.root),
    ):
        with pytest.raises(ts.StoreBusyError) as busy:
            ts.read(key)
        with pytest.raises(ts.ReadRefusedError) as refused:
            ts.read_raw(ts.read, key, "the record this test reads")

    assert busy.value.blocked_on == key
    assert SHORT_WAIT_S <= busy.value.waited_s < GAVE_UP_WITHIN_S
    assert busy.value.waited_s != SHORT_WAIT_S
    assert refused.value.served.where == "the record this test reads"
    assert _served_as_busy(refused.value).blocked_on == key


def test_a_lock_met_at_open_refuses_a_listing_as_busy_naming_the_root(
    store: Harness,
) -> None:
    """A database another connection holds refuses ``keys`` and ``stores`` as busy, by root."""
    ts.replace(store.key(LWW, "listed"), {"n": 1})
    ts.release_root(store.root)
    root = str(store.root)

    with (
        _waiting(store, SHORT_WAIT_S),
        held_by_another_connection(store.root),
    ):
        with pytest.raises(ts.StoreBusyError) as listing:
            ts.keys(LWW, root)
        with pytest.raises(ts.StoreBusyError) as naming:
            ts.stores(root)

    assert listing.value.blocked_on == root
    assert naming.value.blocked_on == root


def test_a_lock_met_on_a_cached_connection_is_served_by_the_reader(
    store: Harness,
) -> None:
    """A lock met by a read on a connection already open waits the backend's wait, then refuses.

    The read raises ``StoreBusyError`` naming the key, the reader serves it as ``Unreadable``,
    and a listing raises it naming the root.
    """
    key = store.key(LWW, "held-mid-read")
    ts.replace(key, {"n": 1})
    released_into_rollback_journal(store.root)
    root = str(store.root)

    with _waiting(store, SHORT_WAIT_S):
        assert ts.read(key) == {"n": 1}
        with held_by_another_connection(store.root):
            with pytest.raises(ts.StoreBusyError) as busy:
                ts.read(key)
            with pytest.raises(ts.ReadRefusedError) as refused:
                ts.read_raw(ts.read, key, "the record this test reads")
            with pytest.raises(ts.StoreBusyError) as listing:
                ts.keys(LWW, root)

    assert busy.value.blocked_on == key
    assert SHORT_WAIT_S <= busy.value.waited_s < GAVE_UP_WITHIN_S
    assert _served_as_busy(refused.value).blocked_on == key
    assert listing.value.blocked_on == root


def test_a_read_after_a_write_that_waited_nothing_outlasts_a_lock_that_clears_in_time(
    store: Harness,
) -> None:
    """A read on the connection a write used waits the backend's wait, not the write's.

    After a transaction that would wait nothing, a read meeting a lock that clears inside the
    backend's wait returns the record, and the lock is never reported.
    """
    key = store.key(LWW, "after-a-write")
    ts.replace(key, {"n": 1})
    released_into_rollback_journal(store.root)

    with _waiting(store, _LONG_WAIT_S):
        with ts.transaction(key, timeout_s=0.0) as txn:
            txn.write(key, {"n": 2})
        with held_by_another_connection(store.root) as holder:
            clears = threading.Timer(_BRIEF_HOLD_S, holder.close)
            clears.start()
            try:
                assert ts.read(key) == {"n": 2}
            finally:
                clears.join(30)


def test_a_write_on_a_connection_a_read_opened_waits_its_own_timeout(
    store: Harness,
) -> None:
    """A transaction on a cached connection waits the timeout it names, not the backend's.

    Under a backend that waits nothing, a read caches the connection; a transaction naming a
    long wait then outlasts another thread's brief write transaction and lands.
    """
    key = store.key(LWW, "write-after-a-read")
    ts.replace(key, {"who": "seed"})
    ts.release_root(store.root)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with ts.transaction(key, timeout_s=30) as txn:
            txn.write(key, {"who": "holder"})
            held.set()
            release.wait(30)

    with _waiting(store, 0.0):
        assert ts.read(key) == {"who": "seed"}
        holder = threading.Thread(target=hold)
        clears = threading.Timer(_BRIEF_HOLD_S, release.set)
        holder.start()
        try:
            assert held.wait(30)
            clears.start()
            with ts.transaction(key, timeout_s=_LONG_WAIT_S) as txn:
                txn.write(key, {"who": "waiter"})
        finally:
            clears.cancel()
            release.set()
            holder.join(30)
        assert ts.read(key) == {"who": "waiter"}


def test_a_file_lock_refusal_reports_the_time_it_measured(
    store: Harness,
) -> None:
    """A file write that gives up on another holder's lock reports the time it measured.

    The holder makes the write wait the whole default on the path's thread lock, so the time is
    the default to within timer slack, is not the default itself, and is no longer than the write
    took.
    """
    path = blob_path(store.root, "held")
    path.parent.mkdir(parents=True)
    taken, finish = threading.Event(), threading.Event()

    def hold() -> None:
        with path_lock(path):
            taken.set()
            finish.wait(4 * DEFAULT_LOCK_TIMEOUT_S)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert taken.wait(30)
        started = time.monotonic()
        with pytest.raises(ts.StoreBusyError) as busy:
            ts.put_blob(path, b"refused")
        took = time.monotonic() - started
    finally:
        finish.set()
        holder.join(30)

    assert busy.value.blocked_on == str(path)
    assert busy.value.waited_s != DEFAULT_LOCK_TIMEOUT_S
    assert (
        DEFAULT_LOCK_TIMEOUT_S - _TIMER_SLACK_S <= busy.value.waited_s <= took
    )
    assert not path.exists()


@pytest.mark.parametrize("journal_mode", ["wal", "delete"])
def test_a_fresh_process_reads_while_another_process_holds_the_write_transaction(
    store: Harness, journal_mode: str
) -> None:
    """A new process's read returns the record while another process holds a write transaction.

    It does so in WAL, as the store builds the database, and in rollback-journal mode.
    """
    ts.replace(store.key(LWW, "seed"), {"who": "writer"})
    if journal_mode == "delete":
        released_into_rollback_journal(store.root)
    else:
        ts.release_root(store.root)
    ready = store.root / "holder.ready"
    holder = store.spawn(
        "hold-transaction", store.root, LWW, "held", "holder", 120, ready
    )
    wait_for(ready, timeout_s=60)
    result = store.root / "seen.json"

    reader = store.spawn("read-record", store.root, LWW, "seed", result)

    assert reader.wait(timeout=60) == 0
    assert holder.poll() is None
    assert json.loads(result.read_text(encoding="utf-8")) == {
        "value": {"who": "writer"}
    }


def test_enumerating_review_verdicts_answers_identities_that_read_back(
    store: Harness,
) -> None:
    """Enumerating review verdicts answers shard keys that read back.

    ``keys`` answers the shard's own key, which reads the shard back, though its names carry
    separators.
    """
    key = verdicts.verdict_key(store.root, "live/2026-03-04", "a/b")
    decided = verdicts.Verdict(
        proposal=0,
        action="accepted",
        by="user:ü",
        at="2026-03-04T12:00:00+00:00",
    )
    _record_verdicts(key, [decided])

    assert ts.keys(verdicts.REVIEW_VERDICTS_STORE, str(store.root)) == [key]
    assert verdicts.read_verdicts(key) == [decided]


def test_a_cleared_log_enumerates_as_absent(store: Harness) -> None:
    """A cleared log enumerates as absent.

    A log that holds entries is enumerated once, however many it holds, and one cleared of
    them is not enumerated at all.
    """
    kept = verdicts.verdict_key(store.root, "live/2026-03-04", "a")
    cleared = verdicts.verdict_key(store.root, "live/2026-03-04", "b")
    decided = verdicts.Verdict(
        proposal=0,
        action="rejected",
        by="user:ü",
        at="2026-03-04T12:00:00+00:00",
    )
    _record_verdicts(kept, [decided, decided])
    _record_verdicts(cleared, [decided])

    ts.clear_log(cleared)

    assert ts.keys(verdicts.REVIEW_VERDICTS_STORE, str(store.root)) == [kept]


# ── files written by path ───────────────────────────────────────────────────────


def test_a_blob_read_carries_the_token_its_own_bytes_produce(
    store: Harness,
) -> None:
    path = blob_path(store.root, "tokened")
    assert (
        ts.read_blob_versioned(path, default=b"").version == ts.Version.ABSENT
    )

    written = ts.put_blob(path, b"first")
    stored = ts.read_blob_versioned(path)
    assert stored.value == b"first"
    assert stored.version == written
    with pytest.raises(ts.NotFoundError) as absent:
        ts.read_blob_versioned(blob_path(store.root, "never-written"))
    assert "default=" in str(absent.value)


def test_a_blob_write_from_a_current_token_lands_and_a_stale_one_is_refused(
    store: Harness,
) -> None:
    path = blob_path(store.root, "compare-and-set")
    held = ts.put_blob(path, b"first", expect=ts.Version.ABSENT)
    moved = ts.put_blob(path, b"second", expect=held)

    with pytest.raises(ts.VersionConflictError) as raised:
        ts.put_blob(path, b"third", expect=held)
    assert raised.value.actual == moved
    assert path.read_bytes() == b"second"

    assert ts.put_blob(path, b"fourth", expect=moved) != moved
    assert path.read_bytes() == b"fourth"


def test_a_create_only_blob_write_refuses_an_existing_blob_and_keeps_its_bytes(
    store: Harness,
) -> None:
    path = blob_path(store.root, "captured-once")
    ts.put_blob(path, b"pristine", expect=ts.Version.ABSENT)

    with pytest.raises(ts.VersionConflictError):
        ts.put_blob(path, b"overwritten", expect=ts.Version.ABSENT)
    assert path.read_bytes() == b"pristine"

    ts.put_blob(path, b"unconditional")
    assert path.read_bytes() == b"unconditional"


def test_a_blob_delete_from_a_current_token_lands_and_a_stale_one_is_refused(
    store: Harness,
) -> None:
    path = blob_path(store.root, "conditional-delete")
    held = ts.put_blob(path, b"first", expect=ts.Version.ABSENT)
    moved = ts.put_blob(path, b"second", expect=held)

    with pytest.raises(ts.VersionConflictError) as raised:
        ts.delete_blob(path, expect=held)
    assert raised.value.actual == moved
    assert path.read_bytes() == b"second"

    ts.delete_blob(path, expect=moved)
    assert not path.exists()


def test_two_processes_writing_a_blob_from_one_token_produce_one_winner_and_one_conflict(
    store: Harness,
) -> None:
    path = blob_path(store.root, "contested")
    ts.put_blob(path, b"seed", expect=ts.Version.ABSENT)
    go = store.root / "blob.go"
    contenders = []
    for name in ("first", "second"):
        ready = store.root / f"blob-{name}.ready"
        result = store.root / f"blob-{name}.json"
        proc = store.spawn(
            "write-blob-after",
            store.root,
            "contested",
            "cas",
            name,
            ready,
            go,
            result,
        )
        wait_for(ready)
        contenders.append((proc, result))
    go.write_text("go", encoding="utf-8")

    outcomes = []
    for proc, result in contenders:
        assert proc.wait(timeout=60) == 0
        outcomes.append(
            json.loads(result.read_text(encoding="utf-8"))["outcome"]
        )
    assert sorted(outcomes) == ["VersionConflictError", "written"]
    assert path.read_bytes() in (b"first", b"second")


def test_diagnosing_a_rollback_journal_database_changes_and_locks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``diagnose_project`` reads a database in rollback-journal mode as it is.

    The project's database, its connections released, is put in rollback-journal mode, as a
    writer other than this store would leave it. Diagnosing it through a client's handshake
    takes no transition lock, leaves the file's bytes and its journal mode as they were, and
    leaves no ``-wal`` or ``-shm`` beside it.
    """
    from tcip_mcp.server import binding_for
    from tcip_store import sqlite_backend
    from tests._producer_fixtures import label_image, write_image
    from tests.test_doctor import _answered, _layout_project, _messages

    date = "2026-03-04"
    root, images = _layout_project(tmp_path, date)
    label_image(
        write_image(images / "IMG_E.JPG", (32, 32)),
        [],
        32,
        32,
    )
    bound = binding_for(root)
    released_into_rollback_journal(root)
    db = database_file(str(root))
    held: list[str] = []
    real_lock = sqlite_backend.transition_lock

    def counted(root: str, **kwargs: float) -> object:
        held.append(root)
        return real_lock(root, **kwargs)

    monkeypatch.setattr(sqlite_backend, "transition_lock", counted)
    before = db.read_bytes()

    assert _messages(_answered(bound), "IMG_E")
    ts.release_root(root)

    assert held == []
    assert db.read_bytes() == before
    assert _journal_mode(db) == "delete"
    assert not [
        name for name in _DATABASE_SIDECARS if db.with_name(name).exists()
    ]


# ── a lock file that does not outlive its lock ──────────────────────────────────────────────


def test_a_transient_path_lock_leaves_no_lock_file_once_released(
    tmp_path: Path,
) -> None:
    """A transient path lock's files are the store's own while it is held, and none is after."""
    with ts.transient_path_lock(tmp_path / "staged"):
        held = [p.name for p in tmp_path.iterdir()]

    assert held and all(ts.is_bookkeeping(name) for name in held)
    assert list(tmp_path.iterdir()) == []


def test_a_transient_path_lock_whose_block_raises_leaves_no_lock_file(
    tmp_path: Path,
) -> None:
    """A transient path lock whose block raises passes the error on and leaves no lock file."""

    class BlockFailedError(Exception):
        pass

    with pytest.raises(BlockFailedError):
        with ts.transient_path_lock(tmp_path / "staged"):
            raise BlockFailedError

    assert list(tmp_path.iterdir()) == []


def test_a_transient_path_lock_whose_wait_runs_out_leaves_the_holders_lock_file(
    tmp_path: Path,
) -> None:
    """A transient path lock that cannot take a held lock raises and leaves the holder's file.

    The holder is a separately constructed ``FileLock``, as another process's hold would be; the
    wait raises ``filelock``'s ``Timeout`` and the directory is as the holder left it.
    """
    import filelock

    from tcip_store.file_backend import lock_file_for

    path = tmp_path / "staged"
    holder = filelock.FileLock(str(lock_file_for(path)))
    holder.acquire()
    try:
        held = sorted(p.name for p in tmp_path.iterdir())
        with pytest.raises(filelock.Timeout):
            with ts.transient_path_lock(path, timeout_s=0):
                pass
        after = sorted(p.name for p in tmp_path.iterdir())
    finally:
        holder.release()

    assert after == held != []


def test_removing_a_written_files_lock_file_leaves_the_file_alone(
    tmp_path: Path,
) -> None:
    """Removing the lock file of a file ``put_blob`` wrote leaves that file alone, bytes intact."""
    path = tmp_path / "written.bin"
    ts.put_blob(path, b"bytes")

    ts.remove_lock_file(path)

    assert [p.name for p in tmp_path.iterdir()] == ["written.bin"]
    assert path.read_bytes() == b"bytes"
