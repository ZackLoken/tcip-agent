"""Every refusal the storage seam raises, a refused read's apart (:mod:`tcip_store.refusal`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from tcip_store.model import Key, Version


class StoreError(Exception):
    """Base for every refusal this layer raises."""


class StoreNotBoundError(StoreError):
    """No backend is bound in this process."""


class BadKeyError(StoreError):
    """The key names no root or carries an empty part."""


class NotFoundError(StoreError):
    """A required read found no entry."""


class DecodeError(StoreError):
    """The entry exists but its bytes do not decode. Distinct from ``NotFoundError``."""


class DatabaseRefusedError(StoreError):
    """A root's database will not open or answer.

    It is a file that could not complete this store's identity check, one whose schema is not
    this store's, a root where a file a database keeps beside it was left without the database,
    or an operation the driver or the file system refused.
    """


class StoreLostError(StoreError):
    """A store this process opened failed as a lost drive leaves it, so the process refuses it.

    ``database`` is the failed store's database path and ``seen`` what was seen there: the
    driver's text, that the database file is gone, or the error a look for the file raised. The
    sentence tells the person to reconnect the drive and restart the program that reported it.
    """

    def __init__(self, database: Path, seen: str) -> None:
        """Take the failed store's database path and what was seen there."""
        super().__init__(
            f"{database} failed after this program opened it ({seen}); reconnect its drive "
            "if it was removed, then restart the TCIP program that reported this."
        )
        self.database = database
        self.seen = seen


class BackendUnavailableError(StoreError):
    """The backend cannot provide a guarantee it must declare, so it refuses to exist."""


class TransactionMisuseError(StoreError):
    """A transaction was misused.

    It was nested, named no key, spanned two roots, or was bypassed by a write inside it.
    """


class VersionConflictError(StoreError):
    """The stored version is not the one the caller expected, so nothing was written."""

    def __init__(
        self, entry: Key | str, expected: Version, actual: Version
    ) -> None:
        """Take the entry, a key or a file path, and the expected and found versions."""
        named = (
            entry
            if isinstance(entry, str)
            else f"{entry.store}{list(entry.parts)}"
        )
        super().__init__(
            f"{named} changed since it was read: expected version "
            f"{expected.token or '(absent)'}, found {actual.token or '(absent)'}. "
            "Re-read it and reapply the change; nothing was written."
        )
        self.entry = entry
        self.expected = expected
        self.actual = actual


class StoreBusyError(StoreError):
    """Another holder kept a lock the operation needed, and the operation gave up.

    ``blocked_on`` names the first key, the root or the file the refused call named;
    ``waited_s`` is how long the operation ran before it gave up, its lock wait included.
    """

    def __init__(self, blocked_on: Key | str, waited_s: float) -> None:
        """Take the key, root or file the call named and the seconds it ran before giving up."""
        named = (
            blocked_on
            if isinstance(blocked_on, str)
            else f"{blocked_on.store}{list(blocked_on.parts)}"
        )
        super().__init__(
            f"{named} was busy: another holder kept its lock, and the operation gave up "
            f"after {waited_s:.1f}s."
        )
        self.blocked_on = blocked_on
        self.waited_s = waited_s
