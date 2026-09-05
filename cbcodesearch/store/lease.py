"""TTL leases for sync and DDL. [spec §6.2, P6]

**P6: leases, not locks; TTL, not liveness.** A lease that expires under a still-running
holder is safe here because the work it guards is idempotent: content-addressed inserts,
CAS-guarded manifest deletes, insert-before-delete ordering. The worst a doubled window
costs is duplicated effort. Any design in which an expired lease can cause damage has
smuggled a correctness dependency into the lease and must be fixed at that layer, never
by making the lease "safer".

So this module has no fencing tokens, no lock revocation, no liveness detection. It is a
stampede control, and deliberately weak.

Two properties beyond mutual exclusion:

- **Expiry is computed server-side.** Couchbase applies the TTL, so lease safety does not
  depend on two machines agreeing about the time; that is what makes leases usable across
  a laptop and a CI runner.
- **The holder publishes progress into the lease document.** A server that skips a sync
  can report "a sync is in progress on host X, started 40 s ago, 312/1204 files" rather
  than pretending nothing is happening. Coalescing, not queueing: the cheapest correct
  answer to "the same repo is open in three windows".
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from . import keys as k
from .couchbase import CouchbaseStore, process_identity
from .schema import Lease, utc_now

log = logging.getLogger(__name__)

#: How long a lease survives without a heartbeat. Long enough that a slow batch does not
#: lose it, short enough that a crashed holder does not block the next sync for long.
DEFAULT_TTL_SECONDS = 600

#: Renewal interval. Well inside the TTL so a couple of missed beats are survivable.
DEFAULT_HEARTBEAT_SECONDS = 30

#: When a holder has missed this many seconds of heartbeats, the next server to want the
#: lease takes it rather than waiting out the TTL. Three missed beats: a slow batch keeps
#: its lease, a killed process does not keep it for another eight minutes.
#:
#: `status` has always drawn the line here and said "likely dead". The trouble was that
#: only the report believed it: `index` waited for the full TTL, so a user watched a
#: codebase sit behind a lease held by a pid that `status` itself called dead, with no way
#: to clear it. One threshold, so the report and the decision cannot disagree.
STALE_AFTER_SECONDS = 3 * DEFAULT_HEARTBEAT_SECONDS


class LeaseHeld(Exception):
    """Someone else holds it. Carries their document, because the useful thing to do is
    report who and how far along, not to retry."""

    def __init__(self, key: str, holder: Lease | None) -> None:
        who = f"{holder.holder} on {holder.host}" if holder else "another server"
        super().__init__(f"{key} is held by {who}")
        self.key = key
        self.holder = holder


@dataclass(slots=True)
class LeaseHandle:
    """A lease this process owns. Not a lock; see the module docstring."""

    store: CouchbaseStore
    collection: str
    key: str
    lease: Lease
    ttl_seconds: int
    cas: int = 0

    async def heartbeat(self, *, stage: str | None = None, files_done: int | None = None,
                        files_total: int | None = None) -> bool:
        """Renew the TTL and publish progress, in one write.

        Returns False when the lease is no longer ours: expired and taken by someone else,
        or released out of band. The caller need not stop, since the work is idempotent and
        a lost lease means at worst duplicated effort. Log it loudly, though: it usually
        means a batch ran longer than the TTL.
        """
        from couchbase.exceptions import CasMismatchException, DocumentNotFoundException

        if stage is not None:
            self.lease.stage = stage
        if files_done is not None:
            self.lease.files_done = files_done
        if files_total is not None:
            self.lease.files_total = files_total
        self.lease.heartbeat_at = utc_now()

        from couchbase.options import ReplaceOptions

        collection = await self.store.collection(self.collection)
        try:
            result = await collection.replace(
                self.key, self.lease.to_document(),
                ReplaceOptions(cas=self.cas, expiry=timedelta(seconds=self.ttl_seconds)))
        except (CasMismatchException, DocumentNotFoundException):
            log.warning("lease %s is no longer ours (expired or stolen); work continues, "
                        "since it is idempotent", self.key)
            return False
        self.cas = result.cas
        return True

    async def release(self) -> None:
        """Give it up. Called on completion, on abort, and on SIGTERM/SIGINT (§8.8): a
        stranded lease costs the next server up to a full TTL of politeness."""
        from couchbase.exceptions import CasMismatchException, DocumentNotFoundException
        from couchbase.options import RemoveOptions

        collection = await self.store.collection(self.collection)
        try:
            await collection.remove(self.key, RemoveOptions(cas=self.cas))
        except DocumentNotFoundException:
            pass  # already expired; nothing to give up
        except CasMismatchException:
            # Someone else's lease now. Deleting it would hand a third server a lease the
            # second one thinks it holds.
            log.warning("not releasing %s: it belongs to someone else now", self.key)


class LeaseManager:
    """Acquire, heartbeat and release the sync and DDL leases of one collection."""

    def __init__(self, store: CouchbaseStore, collection: str,
                 ttl_seconds: int = DEFAULT_TTL_SECONDS) -> None:
        self.store = store
        self.collection = collection
        self.ttl_seconds = ttl_seconds
        self.identity = process_identity()

    async def read(self, key: str) -> Lease | None:
        """Who holds it, if anyone. For honest status, not for deciding."""
        from couchbase.exceptions import DocumentNotFoundException

        collection = await self.store.collection(self.collection)
        try:
            result = await collection.get(key)
        except DocumentNotFoundException:
            return None
        return Lease.from_document(result.content_as[dict])

    async def acquire(self, key: str = k.SYNC_LEASE_KEY, *, stage: str = "starting",
                      files_total: int = 0) -> LeaseHandle:
        """`insert` with a TTL, or take over from a holder that has stopped heartbeating.

        Insert is still the whole mechanism for the ordinary case: it is atomic, so two
        servers cannot both win and no read-then-write race exists. `DocumentExists` used
        to end it there, which meant a killed process kept its codebase to itself for the
        rest of the TTL while a live server sat next to it with nothing to do.

        So a lease whose heartbeat has stopped (P6: the TTL outlives a dead holder by
        design) is taken over with a CAS replace, which keeps the "exactly one winner"
        property the insert had: whoever's replace lands first owns it, and the loser sees
        `CasMismatch` and reports the new holder.
        """
        from couchbase.exceptions import DocumentExistsException
        from couchbase.options import InsertOptions

        lease = Lease(holder=self.identity, host=socket.gethostname(),
                      pid=_pid_of(self.identity), stage=stage, files_total=files_total)
        collection = await self.store.collection(self.collection)
        for _ in range(2):  # the second pass is for a lease that expired mid-decision
            try:
                result = await collection.insert(
                    key, lease.to_document(),
                    InsertOptions(expiry=timedelta(seconds=self.ttl_seconds)))
            except DocumentExistsException:
                taken = await self._take_over(collection, key, lease)
                if taken is not None:
                    return taken
                held = await self.read(key)
                if held is None:
                    continue  # it expired while we looked; the insert can win now
                raise LeaseHeld(key, held) from None
            return LeaseHandle(self.store, self.collection, key, lease, self.ttl_seconds,
                               result.cas)
        raise LeaseHeld(key, await self.read(key))

    async def _take_over(self, collection, key: str, lease: Lease) -> LeaseHandle | None:
        """Steal the lease if its holder has gone quiet, else None.

        Quiet is measured from the holder's own last heartbeat, not from anything this
        process knows, so every server draws the same line at the same moment. The CAS is
        what makes it safe: a holder that is merely slow renews its lease and moves the
        CAS on, and this replace fails rather than cutting in front of live work.
        """
        from couchbase.exceptions import (
            CasMismatchException,
            DocumentNotFoundException,
        )
        from couchbase.options import ReplaceOptions

        try:
            found = await collection.get(key)
        except DocumentNotFoundException:
            return None
        held = Lease.from_document(found.content_as[dict])
        age = age_seconds(held)
        if age <= STALE_AFTER_SECONDS:
            return None
        try:
            result = await collection.replace(
                key, lease.to_document(),
                ReplaceOptions(cas=found.cas, expiry=timedelta(seconds=self.ttl_seconds)))
        except (CasMismatchException, DocumentNotFoundException):
            # Someone else took it, or it expired: either way it is not ours, and the
            # caller reports whoever has it now.
            return None
        log.info("took over %s from %s (pid %s), silent for %.0fs", key, held.holder,
                 held.pid, age)
        return LeaseHandle(self.store, self.collection, key, lease, self.ttl_seconds,
                           result.cas)

    @contextlib.asynccontextmanager
    async def hold(self, key: str = k.SYNC_LEASE_KEY, *, stage: str = "starting",
                   files_total: int = 0,
                   heartbeat_seconds: int = DEFAULT_HEARTBEAT_SECONDS):
        """Hold a lease for the duration of a block, heartbeating in the background.

        Released on the way out whatever happens, including cancellation: the path most
        easily got wrong, where a killed session strands state.
        """
        handle = await self.acquire(key, stage=stage, files_total=files_total)

        async def beat() -> None:
            while True:
                await asyncio.sleep(heartbeat_seconds)
                await handle.heartbeat()

        beating = asyncio.create_task(beat())
        try:
            yield handle
        finally:
            beating.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beating
            await handle.release()


def _pid_of(identity: str) -> int:
    try:
        return int(identity.split("@", 1)[0])
    except ValueError:  # pragma: no cover - identity always starts with a pid
        return 0


def age_seconds(lease: Lease) -> float:
    """How long ago the holder last heartbeated.

    The heartbeat is written on the holder's clock and read on ours, so this is rough, and
    it is deliberately *not* the thing that makes a takeover safe: a clock skewed far
    enough would call a working holder stale. What makes it safe is the CAS on the replace.
    A holder alive enough to matter is heartbeating, every beat moves the CAS, and the
    takeover loses. This figure only decides when it is worth trying.

    Expiry remains Couchbase's job (P6); this shortens the wait, it does not replace it.
    An unreadable timestamp reads as 0, so the answer to "is this holder gone" is no.
    """
    try:
        # 3.11's fromisoformat parses the trailing Z directly.
        beat = datetime.fromisoformat(lease.heartbeat_at)
    except (ValueError, AttributeError):
        return 0.0
    return max(0.0, (datetime.now(UTC) - beat).total_seconds())


async def wait_until_free(manager: LeaseManager, key: str, timeout: float,
                          poll: float = 0.5) -> bool:
    """Poll until the lease clears. For tests and for `index`'s coalescing, which waits on
    the in-flight run rather than starting a second one."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await manager.read(key) is None:
            return True
        await asyncio.sleep(poll)
    return False
