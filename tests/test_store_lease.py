"""TTL leases, live (spec §6.2, P6).

The gate asks for two things a unit test cannot give: a second acquirer that is refused
and can read the holder's progress, and an expiry where the holder stops heartbeating.
Both use real documents and a real server-side TTL, which is the point: P6's safety
argument rests on expiry being computed by Couchbase, not by either client's clock.

TTLs are seconds long so the suite stays quick; the shipped default is 600 s.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.lease import (
    DEFAULT_HEARTBEAT_SECONDS,
    DEFAULT_TTL_SECONDS,
    LeaseHeld,
    LeaseManager,
    age_seconds,
    wait_until_free,
)
from tests.conftest import live_settings


@pytest.fixture
async def leased(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    return LeaseManager(store, temp_collection_name, ttl_seconds=4)


async def wait_until_held(manager: LeaseManager, key: str, timeout: float,
                          poll: float = 0.05) -> bool:
    """Poll until the lease exists. The inverse of `wait_until_free`, for tests that need
    to act *while* a lease is held."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await manager.read(key) is not None:
            return True
        await asyncio.sleep(poll)
    return False


async def second_server(collection: str, ttl_seconds: int = 4):
    """A manager with its own connection and its own identity: a different server."""
    settings = live_settings()
    if settings is None:
        pytest.skip("no .env.local with local settings")
    other = CouchbaseStore(settings)
    await other.open()
    return other, LeaseManager(other, collection, ttl_seconds=ttl_seconds)


# -- acquire / refuse ------------------------------------------------------------------


async def test_acquire_then_release(leased):
    handle = await leased.acquire(stage="scanning", files_total=1204)
    assert handle.key == k.SYNC_LEASE_KEY
    assert handle.cas != 0

    held = await leased.read(k.SYNC_LEASE_KEY)
    assert held.holder == leased.identity
    assert held.stage == "scanning" and held.files_total == 1204

    await handle.release()
    assert await leased.read(k.SYNC_LEASE_KEY) is None


async def test_a_second_server_is_refused_and_can_see_who_holds_it(leased):
    """§6.2's actual requirement: the skipping server reports *"a sync is in progress on
    host X, 312/1204 files"* instead of pretending nothing is happening."""
    mine = await leased.acquire(stage="embedding", files_total=1204)
    await mine.heartbeat(files_done=312)

    other_store, other = await second_server(leased.collection)
    try:
        with pytest.raises(LeaseHeld) as excinfo:
            await other.acquire()

        holder = excinfo.value.holder
        assert holder is not None, "the refusal must carry the holder's document"
        assert holder.holder == leased.identity
        assert holder.host and holder.stage == "embedding"
        assert (holder.files_done, holder.files_total) == (312, 1204)
        assert holder.holder != other.identity
        assert age_seconds(holder) < 60
    finally:
        await mine.release()
        await other_store.close()


async def test_the_loser_can_acquire_once_the_holder_releases(leased):
    mine = await leased.acquire()
    other_store, other = await second_server(leased.collection)
    try:
        with pytest.raises(LeaseHeld):
            await other.acquire()
        await mine.release()

        theirs = await other.acquire()
        assert (await other.read(k.SYNC_LEASE_KEY)).holder == other.identity
        await theirs.release()
    finally:
        await other_store.close()


async def test_only_one_of_many_concurrent_acquirers_wins(leased):
    """`insert` is atomic, so there is no read-then-write race to get wrong."""
    async def attempt():
        try:
            return await leased.acquire()
        except LeaseHeld:
            return None

    results = await asyncio.gather(*[attempt() for _ in range(6)])
    winners = [handle for handle in results if handle is not None]
    assert len(winners) == 1
    await winners[0].release()


async def test_sync_and_ddl_leases_are_independent(leased):
    """A DDL operation and a sync must not block each other: they guard different things
    (§6.2), and one lease for both would serialise a rebuild behind a full re-index."""
    sync = await leased.acquire(k.SYNC_LEASE_KEY)
    ddl = await leased.acquire(k.DDL_LEASE_KEY)
    assert sync.cas != ddl.cas
    await sync.release()
    await ddl.release()


# -- heartbeat -------------------------------------------------------------------------


async def test_heartbeat_publishes_progress_and_extends_the_ttl(leased):
    handle = await leased.acquire(stage="scanning", files_total=100)
    first_cas = handle.cas

    assert await handle.heartbeat(stage="embedding", files_done=40) is True
    assert handle.cas != first_cas, "a heartbeat is a real write, and moves the CAS"

    published = await leased.read(k.SYNC_LEASE_KEY)
    assert published.stage == "embedding"
    assert published.files_done == 40
    # >=, not >: timestamps are millisecond-resolution and an immediate heartbeat lands in
    # the same millisecond as the acquire. Nothing orders leases by these (that is what the
    # CAS is for), so they only have to be non-decreasing.
    assert published.heartbeat_at >= published.started_at

    await handle.release()


async def test_a_heartbeat_keeps_the_lease_past_its_ttl(leased):
    """The TTL is a deadline on *silence*, not on the work."""
    handle = await leased.acquire()
    deadline = time.monotonic() + leased.ttl_seconds + 2
    while time.monotonic() < deadline:
        await asyncio.sleep(1)
        assert await handle.heartbeat() is True

    assert await leased.read(k.SYNC_LEASE_KEY) is not None
    await handle.release()


async def test_a_heartbeat_after_the_lease_is_lost_reports_it(leased):
    """A batch that ran longer than the TTL loses the lease. The work is idempotent, so
    this is a warning rather than an abort, but it must not be silent."""
    handle = await leased.acquire()

    other_store, other = await second_server(leased.collection)
    try:
        assert await wait_until_free(leased, k.SYNC_LEASE_KEY,
                                     timeout=leased.ttl_seconds + 5), "lease never expired"
        stolen = await other.acquire()

        assert await handle.heartbeat() is False, "the old holder must learn it lost it"
        assert (await leased.read(k.SYNC_LEASE_KEY)).holder == other.identity
        await stolen.release()
    finally:
        await other_store.close()


# -- expiry (P6) -----------------------------------------------------------------------


async def test_a_lease_expires_when_the_holder_stops_heartbeating(leased):
    """The crash path. Expiry is computed server-side, so it does not depend on the two
    machines agreeing about the time, which is what makes leases usable across a laptop
    and a CI runner."""
    await leased.acquire()  # deliberately never released, never heartbeated
    assert await leased.read(k.SYNC_LEASE_KEY) is not None

    started = time.monotonic()
    freed = await wait_until_free(leased, k.SYNC_LEASE_KEY, timeout=leased.ttl_seconds + 6)
    elapsed = time.monotonic() - started

    assert freed, f"the lease did not expire within {leased.ttl_seconds + 6}s"
    assert elapsed >= leased.ttl_seconds - 1, (
        f"expired after {elapsed:.1f}s, before its {leased.ttl_seconds}s TTL")
    print(f"\nlease expired {elapsed:.1f}s after acquire (TTL {leased.ttl_seconds}s)")


async def test_the_next_server_takes_over_after_a_crash(leased):
    """What the expiry is *for*: a crashed holder must not block syncing forever."""
    await leased.acquire(stage="embedding")  # "crash": no release, no heartbeat

    other_store, other = await second_server(leased.collection)
    try:
        assert await wait_until_free(leased, k.SYNC_LEASE_KEY, timeout=leased.ttl_seconds + 6)
        taken = await other.acquire(stage="scanning")
        assert (await other.read(k.SYNC_LEASE_KEY)).holder == other.identity
        await taken.release()
    finally:
        await other_store.close()


async def test_a_silent_holder_is_taken_over_without_waiting_out_the_ttl(leased,
                                                                          monkeypatch):
    """The wait that made this unusable: `status` called a holder likely dead after three
    missed heartbeats, and `index` still refused to touch it for the rest of the ten-minute
    TTL. A user watched a codebase sit behind a pid the report itself called dead, with
    nothing to do about it.
    """
    monkeypatch.setattr("cbcodesearch.store.lease.STALE_AFTER_SECONDS", 0.5)
    await leased.acquire(stage="embedding")  # "crash": no release, no heartbeat
    await asyncio.sleep(0.6)

    other_store, other = await second_server(leased.collection)
    try:
        taken = await other.acquire(stage="scanning")
        assert (await other.read(k.SYNC_LEASE_KEY)).holder == other.identity
        assert taken.cas
        await taken.release()
    finally:
        await other_store.close()


async def test_a_holder_that_is_still_beating_keeps_its_lease(leased, monkeypatch):
    """The other half, and the one that matters: the takeover must not cut in front of
    live work. A slow batch heartbeats, every beat moves the CAS, and the replace loses."""
    monkeypatch.setattr("cbcodesearch.store.lease.STALE_AFTER_SECONDS", 0.5)
    handle = await leased.acquire(stage="embedding")
    await asyncio.sleep(0.6)
    await handle.heartbeat(stage="embedding")  # a slow but living holder

    other_store, other = await second_server(leased.collection)
    try:
        with pytest.raises(LeaseHeld) as excinfo:
            await other.acquire()
        assert excinfo.value.holder.holder == leased.identity
    finally:
        await other_store.close()
        await handle.release()


async def test_only_one_of_several_takeovers_wins(leased, monkeypatch):
    """Three servers finding the same dead holder at the same moment is the ordinary case
    with several editor windows open. The CAS is what keeps it to one winner, the same
    property the insert gave the uncontended path."""
    monkeypatch.setattr("cbcodesearch.store.lease.STALE_AFTER_SECONDS", 0.5)
    await leased.acquire(stage="embedding")
    await asyncio.sleep(0.6)

    servers = [await second_server(leased.collection) for _ in range(3)]
    try:
        outcomes = await asyncio.gather(
            *(manager.acquire() for _, manager in servers), return_exceptions=True)
        winners = [o for o in outcomes if not isinstance(o, BaseException)]
        assert len(winners) == 1, f"{len(winners)} servers took the same lease"
        assert all(isinstance(o, LeaseHeld) for o in outcomes if o not in winners)
        await winners[0].release()
    finally:
        for store_, _ in servers:
            await store_.close()


async def test_releasing_someone_elses_lease_is_refused(leased):
    """After an expiry the key may be held by a third party; a late release from the old
    holder would hand a fourth server a lease the third one believes it holds."""
    handle = await leased.acquire()

    other_store, other = await second_server(leased.collection)
    try:
        assert await wait_until_free(leased, k.SYNC_LEASE_KEY, timeout=leased.ttl_seconds + 6)
        theirs = await other.acquire()

        await handle.release()  # the old holder, arriving late
        still_there = await leased.read(k.SYNC_LEASE_KEY)
        assert still_there is not None, "the new holder's lease was deleted"
        assert still_there.holder == other.identity
        await theirs.release()
    finally:
        await other_store.close()


# -- hold(): the context manager -------------------------------------------------------


async def test_hold_releases_on_the_way_out(leased):
    async with leased.hold(stage="scanning") as handle:
        assert await leased.read(k.SYNC_LEASE_KEY) is not None
        await handle.heartbeat(files_done=5)
    assert await leased.read(k.SYNC_LEASE_KEY) is None


async def test_hold_releases_when_the_body_raises(leased):
    """An abort must not strand the lease: §8.8 records that a stranded lease costs the
    next server a full TTL of politeness."""
    with pytest.raises(ZeroDivisionError):
        async with leased.hold():
            raise ZeroDivisionError
    assert await leased.read(k.SYNC_LEASE_KEY) is None


async def test_hold_releases_on_cancellation(leased):
    """The harness kills the server when the session closes (P-INV-2), which arrives as
    cancellation: the path most easily got wrong."""
    async def work():
        async with leased.hold():
            await asyncio.sleep(60)

    task = asyncio.create_task(work())
    # Wait for the lease to actually exist rather than sleeping a guessed interval: the
    # first acquire pays a management round trip, and a fixed sleep raced it about one run
    # in five.
    assert await wait_until_held(leased, k.SYNC_LEASE_KEY, timeout=10)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await leased.read(k.SYNC_LEASE_KEY) is None


async def test_hold_heartbeats_in_the_background(leased):
    """Otherwise a sync longer than the TTL loses its lease while working perfectly."""
    async with leased.hold(heartbeat_seconds=1) as handle:
        assert await wait_until_held(leased, k.SYNC_LEASE_KEY, timeout=10)
        first = (await leased.read(k.SYNC_LEASE_KEY)).heartbeat_at
        await asyncio.sleep(2.5)
        later = await leased.read(k.SYNC_LEASE_KEY)
        assert later is not None, "the lease expired despite the background heartbeat"
        assert later.heartbeat_at > first
        assert later.holder == handle.lease.holder, "still ours, not re-acquired"


# -- shipped defaults ------------------------------------------------------------------


def test_the_heartbeat_interval_is_well_inside_the_ttl():
    """A couple of missed beats must be survivable; a heartbeat close to the TTL would
    make an ordinary scheduling hiccup look like a crash."""
    assert DEFAULT_HEARTBEAT_SECONDS * 4 <= DEFAULT_TTL_SECONDS
