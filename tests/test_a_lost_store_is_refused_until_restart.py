"""A store this process held that then fails as a lost drive leaves it is refused in one sentence.

Every test goes through the store's own calls on a backend bound through ``tcip_store.bind``. A
lost volume has no producer here, so a held root's files are removed or overwritten after the
backend's ``close``, with no release; the refusal is then the one ``StoreLostError`` sentence,
never an empty answer and never a database built anew.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
from typing import TYPE_CHECKING

import pytest

import tcip_store as ts
from tcip_store.file_backend import (
    _DATABASE_SIDECARS,
    DATABASE_FILENAME,
    DATABASE_LOG,
    database_file,
)
from tcip_store.sqlite_backend import SqliteBackend
from tests._record_damage_fixtures import (
    assert_lost,
    overwrite_database,
    overwrite_database_header,
    remove_database,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

STORE = "lost"


@pytest.fixture
def backend() -> Iterator[SqliteBackend]:
    """Bind a fresh backend for the test and unbind it after."""
    bound = ts.bind(SqliteBackend())
    try:
        yield bound
    finally:
        ts.unbind()


def _key(root: Path, *parts: str) -> ts.Key:
    return ts.Key(STORE, str(root), parts or ("record",))


def _held(root: Path) -> ts.Key:
    """Write one record under ``root`` through the bound backend, so it holds ``root``."""
    key = _key(root)
    ts.replace(key, {"n": 1})
    assert ts.read(key) == {"n": 1}
    return key


def _lost(backend: SqliteBackend, root: Path) -> Path:
    """Hold ``root``, close the backend and remove the database and both files beside it."""
    _held(root)
    backend.close()
    return remove_database(root)


def _within_one_transaction(key: ts.Key) -> object:
    with ts.transaction(key) as txn:
        return txn.read(key, default=None)


OPERATIONS: dict[str, Callable[[ts.Key], object]] = {
    "read": lambda key: ts.read(key, default=None),
    "exists": ts.exists,
    "keys": lambda key: ts.keys(STORE, key.root),
    "stores": lambda key: ts.stores(key.root),
    "read_log": lambda key: ts.read_log(key).records,
    "write": lambda key: ts.replace(key, {"n": 2}),
    "transaction": _within_one_transaction,
}
"""Every operation that reaches a root's database, each from one key."""


@pytest.mark.parametrize("operation", sorted(OPERATIONS))
def test_every_operation_on_a_held_root_whose_files_are_gone_is_refused_and_builds_nothing(
    backend: SqliteBackend, tmp_path: Path, operation: str
) -> None:
    """A held root whose database and both sidecars were removed refuses each operation.

    The refusal names the database and tells the person to reconnect and restart; nothing is
    built, not even the ``.tcip`` directory the removal took.
    """
    root = tmp_path / "held"
    database = _lost(backend, root)
    shutil.rmtree(database.parent)

    with pytest.raises(ts.StoreError) as refused:
        OPERATIONS[operation](_key(root))

    assert_lost(refused.value, database)
    assert not database.parent.exists()


def test_a_held_root_whose_log_outlived_its_database_is_refused(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A held root whose database is gone with its log left beside it refuses a read."""
    root = tmp_path / "held"
    _held(root)
    backend.close()
    database = remove_database(root, keep=(DATABASE_LOG,))

    with pytest.raises(ts.StoreError) as refused:
        ts.read(_key(root), default=None)

    assert_lost(refused.value, database)
    assert "its database file is gone" in str(refused.value)
    assert not database.exists()


def test_a_lost_root_stays_refused_once_its_files_are_put_back(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A root refused as lost stays refused after a copy of its files taken before is put back."""
    root = tmp_path / "held"
    key = _held(root)
    backend.close()
    database = database_file(str(root))
    kept = tmp_path / "kept"
    shutil.copytree(database.parent, kept)
    remove_database(root)
    with pytest.raises(ts.StoreError):
        ts.read(key)

    for copied in kept.iterdir():
        shutil.copy2(copied, database.parent / copied.name)

    for operation in OPERATIONS.values():
        with pytest.raises(ts.StoreError) as refused:
            operation(key)
        assert_lost(refused.value, database)


def test_a_mark_refuses_the_roots_under_it_and_none_beside_or_above(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A root under a lost root is refused; a root beside it and the root above it still answer."""
    root = tmp_path / "held"
    database = _lost(backend, root)
    with pytest.raises(ts.StoreError):
        ts.read(_key(root))

    with pytest.raises(ts.StoreError) as refused:
        ts.read(_key(root / "under"), default=None)
    assert_lost(refused.value, database)

    assert ts.read(_key(tmp_path / "beside"), default=None) is None
    assert ts.read(_key(tmp_path), default=None) is None
    ts.replace(_key(tmp_path / "beside"), {"n": 1})
    assert ts.read(_key(tmp_path / "beside")) == {"n": 1}


def test_a_root_under_a_held_root_whose_database_is_gone_is_refused_and_marks_it(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A root never opened, under a held root whose database is gone, is refused, not empty.

    The held root above it is marked by that look, so its own next read is refused too.
    """
    root = tmp_path / "held"
    database = _lost(backend, root)

    with pytest.raises(ts.StoreError) as refused:
        ts.keys(STORE, str(root / "state"))
    assert_lost(refused.value, database)

    with pytest.raises(ts.StoreError) as again:
        ts.read(_key(root), default=None)
    assert_lost(again.value, database)
    assert not database.exists()


class _FailingRead(SqliteBackend):
    """A backend whose next record read raises ``failure`` once, when one is set.

    The error is built by hand: issue 664's virtual-disk and physical-drive runs are the evidence
    that a removed volume raises the driver's I/O family on a held connection.
    """

    def __init__(self) -> None:
        super().__init__()
        self.failure: sqlite3.Error | None = None

    def _stored(self, conn: sqlite3.Connection, key: ts.Key) -> bytes | None:
        failure, self.failure = self.failure, None
        if failure is not None:
            raise failure
        return super()._stored(conn, key)


@pytest.mark.parametrize(
    ("code", "name"),
    [(8714, "SQLITE_IOERR_IN_PAGE"), (266, "SQLITE_IOERR_READ")],
)
def test_an_i_o_error_on_a_held_root_marks_it_and_every_later_operation_is_refused(
    tmp_path: Path, code: int, name: str
) -> None:
    """A driver error of the I/O family on a held root's read is refused as a lost store.

    The error is injected by hand (``_FailingRead``) with the extended code a removed volume
    raised on a held connection: 8714, the in-page read error, on the virtual disks, and 266, the
    read error, on the physical drive. The store's own files are untouched, so every later
    operation, refused, would otherwise read.
    """
    failing = ts.bind(_FailingRead())
    try:
        root = tmp_path / "held"
        key = _held(root)
        error = sqlite3.OperationalError("disk I/O error")
        error.sqlite_errorcode = code
        error.sqlite_errorname = name
        failing.failure = error

        with pytest.raises(ts.StoreError) as refused:
            ts.read(key)
        assert_lost(refused.value, database_file(str(root)))
        assert "(disk I/O error)" in str(refused.value)

        for operation in OPERATIONS.values():
            with pytest.raises(ts.StoreError) as later:
                operation(key)
            assert_lost(later.value, database_file(str(root)))
    finally:
        ts.unbind()


def test_a_held_root_whose_database_was_overwritten_is_refused_and_stays_refused(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A held root whose database became bytes that are no database is refused as lost.

    The driver's own not-a-database error at the reopen is what was seen, and the root stays
    refused once its good files are put back.
    """
    root = tmp_path / "held"
    key = _held(root)
    backend.close()
    database = database_file(str(root))
    kept = tmp_path / "kept"
    shutil.copytree(database.parent, kept)
    overwrite_database(root)

    with pytest.raises(ts.StoreError) as refused:
        ts.read(key)
    assert_lost(refused.value, database)
    assert "(file is not a database)" in str(refused.value)

    for name in (DATABASE_FILENAME, *_DATABASE_SIDECARS):
        shutil.copy2(kept / name, database.parent / name)
    with pytest.raises(ts.StoreError) as still:
        ts.read(key)
    assert_lost(still.value, database)


def test_a_thread_holding_a_connection_is_refused_once_another_thread_marks_the_root(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A thread with its own open connection is refused after another thread's open marks it.

    The database's start is overwritten in place while the first thread's connection holds it;
    the second thread's open meets the driver's not-a-database error and marks the root, and the
    first thread's next read, which would answer through its existing connection, is refused.
    """
    root = tmp_path / "held"
    key = _key(root)
    opened, marked, done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    seen: list[object] = []

    def holder() -> None:
        ts.replace(key, {"n": 1})
        opened.set()
        assert marked.wait(30)
        try:
            seen.append(ts.read(key))
        except BaseException as exc:
            seen.append(exc)
        done.set()

    worker = threading.Thread(target=holder)
    worker.start()
    try:
        assert opened.wait(30)
        database = overwrite_database_header(root)
        with pytest.raises(ts.StoreError) as refused:
            ts.read(key)
        assert_lost(refused.value, database)
    finally:
        marked.set()
        worker.join(30)

    assert done.is_set()
    (answer,) = seen
    assert isinstance(answer, BaseException), answer
    assert_lost(answer, database)


def test_a_release_forgets_the_marks_under_it_and_keeps_every_other(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """``release_root`` forgets a lost root under it; an unrelated lost root stays refused.

    The released root, whose files are gone, then reads as empty and takes a new database.
    """
    released = tmp_path / "released" / "held"
    unrelated = tmp_path / "unrelated"
    _held(released)
    _held(unrelated)
    backend.close()
    remove_database(released)
    unrelated_database = remove_database(unrelated)
    for root in (released, unrelated):
        with pytest.raises(ts.StoreError):
            ts.read(_key(root), default=None)

    ts.release_root(tmp_path / "released")

    assert ts.read(_key(released), default=None) is None
    ts.replace(_key(released), {"n": 2})
    assert ts.read(_key(released)) == {"n": 2}
    with pytest.raises(ts.StoreError) as refused:
        ts.read(_key(unrelated), default=None)
    assert_lost(refused.value, unrelated_database)


def test_a_mark_set_in_one_backend_leaves_another_backend_unmarked(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A lost root is refused by the backend that held it and not by another backend."""
    root = tmp_path / "held"
    database = _lost(backend, root)
    with pytest.raises(ts.StoreError) as refused:
        ts.read(_key(root), default=None)
    assert_lost(refused.value, database)

    other = SqliteBackend()
    try:
        assert other.read_versioned(_key(root), default=None).value is None
    finally:
        other.close()


def test_a_store_opened_again_through_bind_reads_and_writes_as_before(
    tmp_path: Path,
) -> None:
    """A legitimate open still succeeds: a held root whose files are there reads after close.

    It reads through a reopened connection, through a thread's existing connection, and in a
    newly bound backend; a first write on a root never held and on a new root under a held root
    each publish.
    """
    root = tmp_path / "held"
    first = ts.bind()
    try:
        key = _held(root)
        assert ts.read(key) == {"n": 1}
        first.close()
        assert ts.read(key) == {"n": 1}
        ts.replace(key, {"n": 2})
        ts.bind()
        assert ts.read(key) == {"n": 2}
        ts.replace(_key(tmp_path / "never-held"), {"n": 3})
        ts.replace(_key(root / "under"), {"n": 4})
        assert ts.read(_key(tmp_path / "never-held")) == {"n": 3}
        assert ts.read(_key(root / "under")) == {"n": 4}
    finally:
        ts.unbind()


def test_a_released_root_whose_files_are_removed_takes_a_new_database_and_is_held_again(
    backend: SqliteBackend, tmp_path: Path
) -> None:
    """A root released before its files are removed is written afresh, then held again.

    Once its next write has opened it, a removal without a release is refused as lost.
    """
    root = tmp_path / "held"
    _held(root)
    ts.release_root(root)
    remove_database(root)

    ts.replace(_key(root), {"n": 5})
    assert ts.read(_key(root)) == {"n": 5}

    backend.close()
    database = remove_database(root)
    with pytest.raises(ts.StoreError) as refused:
        ts.read(_key(root), default=None)
    assert_lost(refused.value, database)
