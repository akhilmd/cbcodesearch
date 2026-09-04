"""The root list, the coalescer and the cadence (spec §6.2, §6.3, P15, step 6.4).

Not "does the loop sleep" but the three decisions the module makes:

- **which** codebases this server is responsible for, in particular that a folder removed
  from the workspace stops being synced (a union would keep every folder ever opened);
- **who** may run a sync: the in-process job and the cluster-wide lease, neither of which
  may turn "someone else is doing it" into an error;
- **when**: jitter that actually spreads, and a backoff that actually backs off.

The lease is faked rather than mocked away: the interesting behaviour is what the
Coordinator does when acquiring it *fails*, and that only shows up if something can fail.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar

import pytest

from cbcodesearch.config import Settings
from cbcodesearch.pipeline.scheduler import (
    BASE_BACKOFF_SECONDS,
    MAX_BACKOFF_SECONDS,
    Coordinator,
    RootList,
    Run,
    Scheduler,
    path_of,
    sync_all,
)
from cbcodesearch.pipeline.sync import SyncResult
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import NotIndexed, StoreError
from cbcodesearch.store.lease import LeaseHeld
from cbcodesearch.store.schema import Lease


def settings(**overrides) -> Settings:
    base = {"connection_string": "couchbase://localhost", "sync_interval_seconds": 300,
            "sync_jitter": 0.2}
    return Settings(**{**base, **overrides})


# -- the root list (P15) -------------------------------------------------------------------


def test_a_file_uri_becomes_a_path():
    assert path_of("file:///Users/x/repo") == __import__("pathlib").Path("/Users/x/repo")


def test_a_percent_encoded_uri_is_decoded():
    """Clients encode spaces; a root called "my repo" must not be dropped or mangled."""
    assert str(path_of("file:///Users/x/my%20repo")) == "/Users/x/my repo"


def test_a_non_file_uri_is_dropped_rather_than_guessed_at():
    """The protocol allows other schemes. A root this server cannot scan is not a root.

    `vscode-vfs:` is the one that matters and the one a host-based check alone would
    miss: it carries no host, so its path looks exactly like a local absolute path, and
    treating it as one would have this server scanning `/repo` on the wrong machine."""
    assert path_of("https://example.com/repo") is None
    assert path_of("file://otherhost/repo") is None
    assert path_of("vscode-vfs:///repo") is None


def test_the_env_fallback_is_used_until_the_client_speaks(tmp_path):
    roots = RootList(settings(roots_raw=str(tmp_path)))
    assert roots.current() == (tmp_path.resolve(),)
    assert roots.source == "CBCODESEARCH_ROOTS"


def test_the_client_roots_replace_the_env_fallback(tmp_path):
    """Not a union: a client that advertises roots is authoritative about the workspace,
    and CBCODESEARCH_ROOTS is what you set when it does not."""
    other = tmp_path / "other"
    other.mkdir()
    roots = RootList(settings(roots_raw=str(tmp_path)))
    roots.from_client([other.as_uri()])

    assert roots.current() == (other.resolve(),)
    assert roots.source == "the MCP client's workspace roots"


def test_a_folder_removed_from_the_workspace_stops_being_synced(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(), second.mkdir()
    roots = RootList(settings())
    roots.from_client([first.as_uri(), second.as_uri()])

    changed = roots.from_client([first.as_uri()])

    assert changed and roots.current() == (first.resolve(),)


def test_an_unchanged_roots_list_reports_no_change(tmp_path):
    """The scheduler is woken on a change; a client that re-sends the same list on every
    tool call must not wake it every time."""
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    assert roots.from_client([tmp_path.as_uri()]) is False


def test_the_first_answer_from_a_client_is_a_change_even_when_it_is_empty(tmp_path):
    """An empty list from a capable client means 'no folders open', which is different
    from 'no capability', and it has to displace the env fallback."""
    roots = RootList(settings(roots_raw=str(tmp_path)))
    assert roots.from_client([]) is True
    assert roots.current() == ()


def test_an_explicitly_indexed_path_joins_the_list(tmp_path):
    """P15: someone asked for that one by name, so it is synced even though the client
    does not have it open."""
    other = tmp_path / "other"
    other.mkdir()
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    roots.remember(other)

    assert set(roots.current()) == {tmp_path.resolve(), other.resolve()}
    roots.from_client([])
    assert roots.current() == (other.resolve(),), "an explicit path survives a roots change"


def test_the_same_path_is_not_listed_twice(tmp_path):
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri(), tmp_path.as_uri()])
    roots.remember(tmp_path)
    assert roots.current() == (tmp_path.resolve(),)


def test_an_empty_list_describes_both_remedies():
    assert "CBCODESEARCH_ROOTS" in RootList(settings()).describe()


# -- the coordinator: one run per codebase -------------------------------------------------


class FakeLeaseManager:
    """Records acquisitions. `held_by` makes the next acquire lose the race."""

    held_by: Lease | None = None
    acquired: ClassVar[list[str]] = []
    released: ClassVar[list[str]] = []

    def __init__(self, store, collection, ttl_seconds=600):
        self.collection = collection

    #: The last lease document a run held, so a test can read what the heartbeat would
    #: have published to every other server (§6.2).
    published: Lease | None = None

    def hold(self, key="__lease:sync__", *, stage="starting", files_total=0,
             heartbeat_seconds=30):
        manager = self

        class Held:
            async def __aenter__(self):
                if FakeLeaseManager.held_by is not None:
                    raise LeaseHeld(key, FakeLeaseManager.held_by)
                FakeLeaseManager.acquired.append(manager.collection)
                self.lease = Lease(holder="me", stage=stage)
                FakeLeaseManager.published = self.lease
                return self

            async def __aexit__(self, *exc):
                FakeLeaseManager.released.append(manager.collection)
                return False

        return Held()


@pytest.fixture(autouse=True)
def _fake_lease(monkeypatch):
    monkeypatch.setattr("cbcodesearch.pipeline.scheduler.LeaseManager", FakeLeaseManager)
    FakeLeaseManager.held_by = None
    FakeLeaseManager.acquired = []
    FakeLeaseManager.released = []
    FakeLeaseManager.published = None


class _Store:
    """A store stub with just enough surface for the coordinator's index path:
    `create_collection` is called before the lease (see FakeCreatingStore's tests for
    the case where it matters on its own)."""

    async def create_collection(self, name):
        return True


async def _clients():
    """The shared `(store, embedder)` a Coordinator awaits per run."""
    return _Store(), object()


def coordinator(sync, index=None, **kwargs) -> Coordinator:
    return Coordinator(settings(**kwargs), clients=_clients, sync=sync,
                       index=index or indexer())


def indexer(*, delay: float = 0.0, raises: Exception | None = None,
            calls: list | None = None):
    """A stand-in for the bulk index path, reporting progress the way it really does:
    chunks and embeddings, not only files."""
    async def run(path, config, *, rebuild=False, store=None, embedder=None,
                  on_progress=None):
        if calls is not None:
            calls.append((str(path), rebuild))
        if on_progress is not None:
            from cbcodesearch.pipeline.indexer import IndexProgress
            on_progress(IndexProgress(stage="indexing", files_done=2, files_total=8,
                                      chunks_seen=40, embedded=25))
        if delay:
            await asyncio.sleep(delay)
        if raises is not None:
            raise raises
        from cbcodesearch.pipeline.indexer import IndexResult
        return IndexResult(codebase_path=str(path), collection="code_x", dimension=4,
                           fingerprint="cfg:test", stored=40)

    return run


def syncer(*, delay: float = 0.0, raises: Exception | None = None, calls: list | None = None):
    async def run(path, config, *, rehash=False, store=None, embedder=None,
                  on_progress=None):
        if calls is not None:
            calls.append((str(path), rehash))
        if on_progress is not None:
            from cbcodesearch.pipeline.indexer import IndexProgress
            on_progress(IndexProgress(stage="reconciling", files_done=3, files_total=9))
        if delay:
            await asyncio.sleep(delay)
        if raises is not None:
            raise raises
        return SyncResult(codebase_path=str(path), collection="code_x")

    return run


async def test_a_sync_runs_and_reports_its_result(tmp_path):
    calls = []
    run = await coordinator(syncer(calls=calls)).sync(tmp_path)

    assert run.ran and run.result.codebase_path == str(tmp_path.resolve())
    assert calls == [(str(tmp_path.resolve()), False)]
    assert FakeLeaseManager.acquired and FakeLeaseManager.released


async def test_a_second_request_for_a_running_codebase_joins_it_immediately(tmp_path):
    """§6.3: a timer tick during a manual sync is a no-op, not a second pass, and it
    answers in milliseconds rather than waiting out the run it joined."""
    calls = []
    coord = coordinator(syncer(delay=0.2, calls=calls))

    first = asyncio.ensure_future(coord.sync(tmp_path))
    await asyncio.sleep(0.05)
    second = await coord.sync(tmp_path)

    assert second.joined and not second.ran
    assert second.duration_seconds < 0.1, "the second caller waited for the first"
    assert (await first).ran
    assert len(calls) == 1, "the codebase was synced twice"


async def test_the_joined_caller_is_told_how_far_along_the_run_is(tmp_path):
    coord = coordinator(syncer(delay=0.2))
    first = asyncio.ensure_future(coord.sync(tmp_path))
    await asyncio.sleep(0.05)

    second = await coord.sync(tmp_path)

    assert second.progress is not None
    assert "3/9 files" in second.summary()
    assert "already in progress in this server" in second.summary()
    await first


async def test_two_different_codebases_do_not_block_each_other(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(), second.mkdir()
    calls = []
    coord = coordinator(syncer(calls=calls))

    await asyncio.gather(coord.sync(first), coord.sync(second))

    assert len(calls) == 2


async def test_a_finished_run_frees_the_codebase_for_the_next_one(tmp_path):
    calls = []
    coord = coordinator(syncer(calls=calls))
    await coord.sync(tmp_path)
    await coord.sync(tmp_path)
    assert len(calls) == 2


async def test_finished_runs_are_forgotten_rather_than_accumulated(tmp_path):
    """A server lives for weeks and a multi-root workspace ticks every five minutes:
    bookkeeping that is only ever added to is a leak, even when it happens to stay
    correct because finished tasks are also checked for `done()`."""
    coord = coordinator(syncer())
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        await coord.sync(tmp_path / name)

    assert coord._running == {}
    assert coord._progress == {}


async def test_progress_is_published_into_the_lease_for_other_servers_to_read(tmp_path):
    """§6.2: the heartbeat carries progress, so a server that *skips* this sync can say
    "312/1204 files on host X" rather than pretending nothing is happening. Without this
    the lease is only mutual exclusion, and every skipping server goes silent."""
    await coordinator(syncer()).sync(tmp_path)

    lease = FakeLeaseManager.published
    assert lease is not None
    assert (lease.stage, lease.files_done, lease.files_total) == ("reconciling", 3, 9)


async def test_another_process_holding_the_lease_is_reported_not_raised(tmp_path):
    """The whole point of §6.2: a server that skips says who is doing the work and how
    far along, rather than pretending nothing is happening or failing."""
    FakeLeaseManager.held_by = Lease(holder="123@other", host="laptop", pid=123,
                                     stage="reconciling", files_done=312,
                                     files_total=1204)
    calls = []

    run = await coordinator(syncer(calls=calls)).sync(tmp_path)

    assert not run.ran and run.holder is not None
    assert calls == [], "we synced anyway while another server held the lease"
    assert "already in progress on laptop" in run.summary()
    assert "312/1204 files" in run.summary()


async def test_a_real_failure_still_propagates(tmp_path):
    """'Someone else is doing it' is an outcome; an unreachable cluster is not, and a
    caller has to be able to tell them apart."""
    with pytest.raises(StoreError):
        await coordinator(syncer(raises=StoreError("cluster down"))).sync(tmp_path)


async def test_a_failed_run_does_not_wedge_the_codebase(tmp_path):
    coord = coordinator(syncer(raises=StoreError("transient")))
    with pytest.raises(StoreError):
        await coord.sync(tmp_path)

    assert coord.in_flight(tmp_path) is None
    with pytest.raises(StoreError):
        await coord.sync(tmp_path)


# -- sync over several roots ---------------------------------------------------------------


async def test_refresh_covers_every_root_in_order(tmp_path):
    roots = []
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        roots.append(tmp_path / name)
    calls = []

    report = await sync_all(coordinator(syncer(calls=calls)), roots)

    assert [path for path, _ in calls] == [str(r.resolve()) for r in roots]
    assert len(report.runs) == 3


async def test_one_unindexed_root_does_not_hide_the_others(tmp_path):
    """A multi-root workspace where one folder was never indexed must still sync the
    rest, and say which one needs attention."""
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir(), bad.mkdir()

    async def run(path, config, **kwargs):
        if str(path) == str(bad.resolve()):
            raise NotIndexed(str(path))
        return SyncResult(codebase_path=str(path), collection="code_x")

    report = await sync_all(coordinator(run), [bad, good])

    assert len(report.runs) == 1
    assert report.unindexed == [str(bad)]
    assert "not indexed yet" in report.text()


async def test_rehash_reaches_the_sync(tmp_path):
    calls = []
    await sync_all(coordinator(syncer(calls=calls)), [tmp_path], rehash=True)
    assert calls == [(str(tmp_path.resolve()), True)]


async def test_refreshing_nothing_says_so_rather_than_returning_an_empty_string():
    assert (await sync_all(coordinator(syncer()), [])).text() == "nothing to sync"


# -- the cadence ---------------------------------------------------------------------------


def scheduler(roots: RootList, sync=None, **kwargs) -> Scheduler:
    coord = coordinator(sync or syncer(), **kwargs)
    return Scheduler(coord, roots, settings(**kwargs))


def test_the_delay_is_the_interval_with_jitter_around_it(tmp_path):
    sched = scheduler(RootList(settings()), sync_interval_seconds=300, sync_jitter=0.2)
    delays = {round(sched.delay(), 3) for _ in range(50)}

    assert len(delays) > 40, "the jitter is not actually random"
    assert all(240 <= d <= 360 for d in delays)


def test_zero_jitter_is_exactly_the_interval():
    sched = scheduler(RootList(settings()), sync_interval_seconds=120, sync_jitter=0.0)
    assert sched.delay() == 120.0


def test_a_zero_interval_disables_the_timer_entirely():
    """For anyone who wants sync only when they ask for it."""
    assert scheduler(RootList(settings()), sync_interval_seconds=0).enabled is False


async def test_a_disabled_scheduler_starts_no_task():
    sched = scheduler(RootList(settings()), sync_interval_seconds=0)
    await sched.start()
    assert sched._task is None
    await sched.stop()


def test_failures_back_off_by_doubling_and_stop_at_the_cap():
    sched = scheduler(RootList(settings()), sync_jitter=0.0)
    seen = []
    for failures in range(1, 12):
        sched.failures = failures
        seen.append(sched.delay())

    assert seen[0] == BASE_BACKOFF_SECONDS
    assert seen[1] == BASE_BACKOFF_SECONDS * 2
    assert seen == sorted(seen)
    assert seen[-1] == MAX_BACKOFF_SECONDS


async def test_a_tick_syncs_every_root(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    roots = RootList(settings())
    roots.from_client([(tmp_path / "a").as_uri(), (tmp_path / "b").as_uri()])
    calls = []
    sched = scheduler(roots, syncer(calls=calls))

    runs = await sched.tick()

    assert len(runs) == 2 and len(calls) == 2
    assert sched.failures == 0


async def test_a_tick_with_no_roots_syncs_nothing(tmp_path):
    """No workspace roots, no CBCODESEARCH_ROOTS, and nothing indexed either: there is
    genuinely nothing to do, and the tick must do it without raising."""
    calls: list = []
    coord = Coordinator(settings(), clients=_clients, sync=syncer(calls=calls))
    sched = Scheduler(coord, RootList(settings()), settings())

    assert await sched.tick() == []
    assert calls == []


async def test_the_sync_list_falls_back_to_what_is_indexed(tmp_path, monkeypatch):
    """The roots capability is deprecated (SEP-2577), so a client is free not to offer
    it. Without this fallback the timer would run against an empty list forever, every
    index silently going stale while nothing reports a problem."""
    from cbcodesearch.store.schema import Meta

    async def indexed(_store):
        return [Meta(codebase_path=str(tmp_path), embedding={}, chunking={}, sparse={},
                     fingerprint="cfg:test")]

    monkeypatch.setattr("cbcodesearch.search.hybrid.indexed_codebases", indexed)
    calls: list = []
    coord = Coordinator(settings(), clients=_clients, sync=syncer(calls=calls))
    sched = Scheduler(coord, RootList(settings()), settings())

    runs = await sched.tick()

    assert len(runs) == 1
    assert calls == [(str(tmp_path.resolve()), False)]


async def test_the_client_roots_still_win_over_the_fallback(tmp_path, monkeypatch):
    """The fallback is a last resort: a workspace that dropped a folder must still stop
    syncing it, which is the whole point of P15's replace-not-merge rule."""
    from cbcodesearch.store.schema import Meta

    other = tmp_path / "indexed-but-not-open"
    other.mkdir()
    open_folder = tmp_path / "open-in-the-workspace"
    open_folder.mkdir()

    async def indexed(_store):
        return [Meta(codebase_path=str(other), embedding={}, chunking={}, sparse={},
                     fingerprint="cfg:test")]

    monkeypatch.setattr("cbcodesearch.search.hybrid.indexed_codebases", indexed)
    roots = RootList(settings())
    roots.from_client([open_folder.as_uri()])
    calls: list = []
    sched = Scheduler(Coordinator(settings(), clients=_clients, sync=syncer(calls=calls)),
                      roots, settings())

    await sched.tick()

    # The distinction has to be made by *path*: the fallback returning a different
    # codebase is the only thing that can tell precedence from coincidence.
    assert calls == [(str(open_folder.resolve()), False)]


async def test_a_tick_with_nothing_to_do_does_not_count_as_a_success():
    """A scheduler already backing off from a dead cluster must not have its backoff
    reset by a tick that did no work: that turns one outage into a retry every 300s."""
    sched = scheduler(RootList(settings()))
    sched.failures = 3

    await sched.tick()

    assert sched.failures == 3


async def test_a_failing_root_backs_the_scheduler_off_without_killing_it(tmp_path):
    """A scheduler that dies on a transient error stops syncing for the life of the
    process, and nobody finds out until a search comes back stale."""
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    sched = scheduler(roots, syncer(raises=StoreError("cluster down")),
                      sync_jitter=0.0)

    await sched.tick()
    assert sched.failures == 1
    await sched.tick()
    assert sched.failures == 2
    assert sched.delay() == BASE_BACKOFF_SECONDS * 2


async def test_an_unexpected_error_is_survived_too(tmp_path):
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    sched = scheduler(roots, syncer(raises=ValueError("something new")))

    await sched.tick()

    assert sched.failures == 1


async def test_a_successful_tick_clears_the_backoff(tmp_path):
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    sched = scheduler(roots, syncer(), sync_jitter=0.0)
    sched.failures = 4

    await sched.tick()

    assert sched.failures == 0
    assert sched.delay() == 300.0


async def test_a_root_that_was_never_indexed_is_skipped_not_retried(tmp_path):
    """Indexing it uninvited would spend an hour of someone's GPU on a decision the user
    has not made. It is skipped, logged once, and does not count as a failure."""
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    sched = scheduler(roots, syncer(raises=NotIndexed(str(tmp_path))))

    await sched.tick()
    await sched.tick()

    assert sched.failures == 0
    assert sched._unindexed == {str(tmp_path.resolve())}


async def test_the_loop_ticks_and_can_be_woken_early(tmp_path):
    """A folder added to the workspace should be indexed on the next tick, not up to a
    full interval later."""
    roots = RootList(settings())
    roots.from_client([tmp_path.as_uri()])
    calls = []
    sched = scheduler(roots, syncer(calls=calls), sync_interval_seconds=3600,
                      sync_jitter=0.0)

    await sched.start()
    try:
        sched.wake()
        for _ in range(100):
            await asyncio.sleep(0.01)
            if calls:
                break
    finally:
        await sched.stop()

    assert calls, "waking the scheduler did not bring the tick forward"


async def test_stopping_a_scheduler_that_never_started_is_fine():
    await scheduler(RootList(settings())).stop()


# -- reporting -----------------------------------------------------------------------------


def test_a_run_that_happened_reports_the_sync_summary():
    result = SyncResult(codebase_path="/repo", collection="code_x", files_scanned=4)
    assert "nothing changed" in Run(path="/repo", result=result).summary()


def test_a_joined_run_with_no_progress_yet_still_says_something():
    assert "already in progress" in Run(path="/repo", joined=True).summary()


# -- the index path: background, coalesced, and answerable (step 7.0) ----------------------


async def test_a_first_index_returns_before_it_finishes(tmp_path):
    """§7.1: a first index is minutes to hours of embedding, so the tool must not hold
    an agent's call open for it. The run is reported as started, not as done."""
    calls: list = []
    coord = coordinator(syncer(), indexer(delay=0.2, calls=calls))

    run = await coord.index(tmp_path)

    assert run.background and not run.ran
    assert "in the background" in run.summary()
    assert run.duration_seconds < 0.2, "it waited for the work"
    await asyncio.sleep(0.3)
    assert calls == [(str(tmp_path.resolve()), False)], "the work still happened"


async def test_the_finished_index_is_remembered_for_status(tmp_path):
    """A background run has no caller to return to, so its outcome has to be kept
    somewhere `status` can find it."""
    coord = coordinator(syncer(), indexer())

    await coord.index(tmp_path)
    await asyncio.sleep(0.05)

    last = coord.last_run(tmp_path)
    assert last is not None and last.ran and not last.error


async def test_a_background_index_that_fails_is_not_lost(tmp_path):
    """The failure that matters most: nothing awaits this task, so without capture the
    exception is collected in silence and the user is left with an empty index and no
    explanation."""
    coord = coordinator(syncer(), indexer(raises=RuntimeError("ollama is down")))

    await coord.index(tmp_path)
    await asyncio.sleep(0.05)

    last = coord.last_run(tmp_path)
    assert last is not None and "ollama is down" in last.error


async def test_a_timer_tick_during_a_first_index_joins_it(tmp_path):
    """One `_running` map for both operations. Keyed separately, a sync would run
    *alongside* the index and the two would fight over the same manifests."""
    sync_calls: list = []
    coord = coordinator(syncer(calls=sync_calls), indexer(delay=0.2))

    await coord.index(tmp_path)
    run = await coord.sync(tmp_path)

    assert run.joined and not run.ran
    assert sync_calls == [], "we synced on top of a running index"
    await asyncio.sleep(0.3)


async def test_the_index_publishes_chunk_progress_into_the_lease(tmp_path):
    """Files alone under-report: embedding is the slow part, so a skipping server must
    be able to say how many chunks have actually been vectorised (§6.2)."""
    coord = coordinator(syncer(), indexer())

    await coord.index(tmp_path)
    await asyncio.sleep(0.05)

    published = FakeLeaseManager.published
    assert published is not None
    assert (published.chunks_seen, published.embedded) == (40, 25)
    assert published.stage == "indexing"


async def test_indexing_releases_the_path_when_it_finishes(tmp_path):
    """Without the release a completed index would look forever like a run in flight,
    and every later call would join a task that is already done."""
    coord = coordinator(syncer(), indexer())

    await coord.index(tmp_path)
    await asyncio.sleep(0.05)

    assert coord.in_flight(tmp_path) is None
    second = await coord.index(tmp_path)
    assert second.background and not second.joined


# -- creating the collection before the lease (found by the live MCP rehearsal) ------------


async def _pair(store):
    return store, object()


class FakeCreatingStore:
    """A first index has no collection yet, and `LeaseManager.acquire` needs one to write
    its document into. `sync` never hits this: it only runs on an already-indexed codebase.
    `created` records whether this ran before the lease."""

    def __init__(self, *, fails: Exception | None = None):
        self.fails = fails
        self.created: list[str] = []

    async def create_collection(self, name):
        if self.fails:
            raise self.fails
        self.created.append(name)
        return True


async def test_the_collection_is_created_before_the_lease_is_attempted(tmp_path):
    """The live bug: `index()` handed straight to `_run`, whose lease tried to write into a
    collection that did not exist yet. Every first index failed instantly with
    'collection ... does not exist', indistinguishable from never having tried."""
    from cbcodesearch.store import keys as k

    store = FakeCreatingStore()
    coord = Coordinator(settings(), clients=lambda: _pair(store), sync=syncer(),
                        index=indexer())

    run = await coord.index(tmp_path)

    assert store.created == [k.collection_name(tmp_path)]
    assert run.background and not run.error


async def test_a_collection_that_cannot_be_created_fails_the_run_not_the_caller(tmp_path):
    """The one failure this step must not paper over: if the store is unreachable, `status`
    needs something to report, not a run that vanishes without a trace."""
    store = FakeCreatingStore(fails=RuntimeError("could not reach the bucket"))
    coord = Coordinator(settings(), clients=lambda: _pair(store), sync=syncer(),
                        index=indexer())

    run = await coord.index(tmp_path)

    assert not run.background and "could not reach the bucket" in run.error


# -- one first index at a time (§6) ------------------------------------------------------


async def test_a_whole_workspace_indexes_one_codebase_at_a_time(tmp_path):
    """Six roots arrive as one `index` call, and embedding is the binding constraint: run
    them together against one Ollama and they merely queue inside it, so nothing is
    searchable until the end and a server that exits strands six half-built indexes
    instead of one. Measured live: six concurrent builds sat at 256 chunks each for
    minutes. The CLI has always run them in order; this is the tool doing the same.
    """
    started: list[str] = []

    async def one_at_a_time(path, config, *, rebuild=False, store=None, embedder=None,
                            on_progress=None):
        started.append(str(path))
        await asyncio.sleep(0.02)
        from cbcodesearch.pipeline.indexer import IndexResult
        return IndexResult(codebase_path=str(path), collection="code_x", dimension=4,
                           fingerprint="cfg:test", stored=1)

    roots = [tmp_path / name for name in ("one", "two", "three")]
    for root in roots:
        root.mkdir()
    coord = Coordinator(settings(), clients=_clients, sync=syncer(),
                        index=one_at_a_time)

    runs = [await coord.index(root) for root in roots]

    assert all(run.background for run in runs)
    assert [run.queued_behind for run in runs] == [0, 1, 2]

    await asyncio.sleep(0.005)
    # Only the first has begun; the other two are still on the queue.
    assert len(started) == 1
    assert len(coord.queued()) == 2

    await asyncio.sleep(0.2)
    assert [str(k.resolve_root(root)) for root in roots] == started


async def test_asking_twice_before_its_turn_queues_it_once(tmp_path):
    """A second `index` for a codebase already waiting is the same job, not a second one."""
    coord = Coordinator(settings(), clients=_clients, sync=syncer(),
                        index=indexer(delay=0.05))

    first = await coord.index(tmp_path / "a")
    (tmp_path / "a").mkdir()
    again = await coord.index(tmp_path / "a")

    assert first.background and again.joined
    assert coord.queued().count(str(k.resolve_root(tmp_path / "a"))) <= 1


async def test_a_failed_first_index_does_not_strand_the_queue_behind_it(tmp_path):
    """The five codebases behind a broken one still deserve their turn, and `status` still
    needs the failure: `_remember` keeps it, the queue keeps going."""
    calls: list = []
    boom = RuntimeError("ollama went away")

    async def fail_first(path, config, *, rebuild=False, store=None, embedder=None,
                         on_progress=None):
        calls.append(str(path))
        if len(calls) == 1:
            raise boom
        from cbcodesearch.pipeline.indexer import IndexResult
        return IndexResult(codebase_path=str(path), collection="code_x", dimension=4,
                           fingerprint="cfg:test", stored=1)

    coord = Coordinator(settings(), clients=_clients, sync=syncer(), index=fail_first)

    await coord.index(tmp_path / "bad")
    await coord.index(tmp_path / "good")
    await asyncio.sleep(0.2)

    assert len(calls) == 2
    assert "ollama went away" in (coord.last_run(tmp_path / "bad").error or "")
    assert coord.last_run(tmp_path / "good").error == ""


async def test_syncing_a_codebase_with_no_collection_reports_it_as_not_indexed(
        store, tmp_path, monkeypatch):
    """The other half of the same bug, and why it needs both a live store and a real lease.

    `_index_one` calls `sync` on every root speculatively and reads `NotIndexed` as "build
    this one instead". But `_run` takes the sync lease before the run reads `__meta__`, and
    the lease writes into the collection a never-indexed codebase does not have, so the
    real store raised `CollectionNotFound` from underneath the gate meant to answer this.
    Nothing caught it, and every first index through the MCP tool failed.

    Neither fake in this module can see that: `FakeLeaseManager` is autouse, so the lease
    never touches a collection, and `FakeCreatingStore` states the assumption that was
    wrong ("`sync` never hits this: it only runs on an already-indexed codebase"). So this
    one test puts the real `LeaseManager` back and runs it against the cluster.
    """
    from cbcodesearch.store.lease import LeaseManager

    monkeypatch.setattr("cbcodesearch.pipeline.scheduler.LeaseManager", LeaseManager)
    coord = Coordinator(store.settings, clients=lambda: _pair(store), sync=syncer())

    with pytest.raises(NotIndexed):
        await coord.sync(tmp_path)
