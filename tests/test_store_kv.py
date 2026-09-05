"""KV batches, sub-document retag and the prefix scan, live (spec §4, P-INV-8/9/10).

Every test runs against the real cluster, because the behaviours that matter are the
SDK's: which exception a duplicate insert raises, whether a scan sees a write that just
landed, what a sub-doc mutation leaves untouched.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import KV_CONCURRENCY, CollectionNotFound, StoreError
from cbcodesearch.store.schema import Chunk


def chunk_doc(path: str, content: str, start: int = 1, end: int = 5) -> tuple[str, dict]:
    chunk = Chunk(relative_path=path, start_line=start, end_line=end, content=content,
                  content_hash=k.chunk_hash(path, content), language="go",
                  dense_vector=[0.1, 0.2], sparse_vector=[[7], [1.0]])
    return k.chunk_key(path, content), chunk.to_document()


@pytest.fixture
async def collection(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    return temp_collection_name


# -- insert: DocumentExists is a skip (P-INV-8) ----------------------------------------


async def test_insert_many_stores_and_reports(store, collection):
    documents = dict([chunk_doc("a.go", "one"), chunk_doc("a.go", "two")])
    result = await store.insert_many(collection, documents)

    assert sorted(result.stored) == sorted(documents)
    assert result.skipped == [] and result.failed == {}
    assert result.ok

    fetched = await store.get_many(collection, documents)
    assert len(fetched) == 2
    assert {d["content"] for d in fetched.values()} == {"one", "two"}


async def test_reinserting_the_same_content_is_a_skip_not_an_error(store, collection):
    """P-INV-8. The key is derived from the content, so an existing key already holds the
    bytes we were about to write, which is what makes re-indexing an unchanged tree nearly
    free."""
    documents = dict([chunk_doc("a.go", "one")])
    await store.insert_many(collection, documents)

    again = await store.insert_many(collection, documents)
    assert again.skipped == list(documents)
    assert again.stored == []
    assert again.ok, "a skip must not read as a failure"


async def test_a_partially_new_batch_reports_both_halves(store, collection):
    """The mixed case is the normal one during an incremental sync, and the counts are
    what the churn numbers are built from."""
    first = dict([chunk_doc("a.go", "one")])
    await store.insert_many(collection, first)

    mixed = dict([chunk_doc("a.go", "one"), chunk_doc("a.go", "two"),
                  chunk_doc("b.go", "three")])
    result = await store.insert_many(collection, mixed)

    assert len(result.skipped) == 1 and len(result.stored) == 2
    assert set(result.skipped) == set(first)


async def test_insert_into_a_missing_collection_is_typed(store):
    with pytest.raises(CollectionNotFound):
        await store.insert_many("code_absent_9999", dict([chunk_doc("a.go", "x")]))


# -- replace: the revector path (P12) --------------------------------------------------


async def test_replace_many_updates_in_place(store, collection):
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    revectored = dict(document, dense_vector=[0.9, 0.9], contentHash="different")
    result = await store.replace_many(collection, {key: revectored})
    assert result.stored == [key] and result.ok

    stored = (await store.get_many(collection, [key]))[key]
    assert stored["dense_vector"] == [0.9, 0.9]
    assert stored["contentHash"] == "different"


async def test_replacing_something_gone_is_reported_not_created(store, collection):
    """A revector of a document that no longer exists means the reconcile's view is
    stale; silently creating it would paper over that and resurrect deleted content."""
    key, document = chunk_doc("a.go", "one")
    result = await store.replace_many(collection, {key: document})

    assert result.missing == [key]
    assert result.stored == []
    assert await store.get_many(collection, [key]) == {}, "nothing should have been created"


# -- remove ----------------------------------------------------------------------------


async def test_remove_many_and_the_already_gone_case(store, collection):
    documents = dict([chunk_doc("a.go", "one"), chunk_doc("a.go", "two")])
    await store.insert_many(collection, documents)

    removed = await store.remove_many(collection, documents)
    assert sorted(removed.stored) == sorted(documents)
    assert await store.get_many(collection, documents) == {}

    again = await store.remove_many(collection, documents)
    assert sorted(again.missing) == sorted(documents)
    assert again.ok, "re-driving a delete after a crash must not fail the sync"


# -- retag: sub-document writes (P10) --------------------------------------------------


async def test_retag_moves_spans_without_touching_content_or_vectors(store, collection):
    """P10: a chunk that moved must not be re-embedded or re-keyed, nor keep stale line
    numbers; every result below an edit would point at the wrong lines and drift further
    with each edit."""
    key, document = chunk_doc("a.go", "one", start=10, end=20)
    await store.insert_many(collection, {key: document})

    result = await store.retag_many(collection, {key: (110, 120, [[110, 120], [200, 210]])})
    assert result.stored == [key] and result.ok

    stored = (await store.get_many(collection, [key]))[key]
    assert (stored["startLine"], stored["endLine"]) == (110, 120)
    assert stored["occurrences"] == [[110, 120], [200, 210]]

    # everything that defines identity or costs an embedding is untouched
    assert stored["content"] == document["content"]
    assert stored["contentHash"] == document["contentHash"]
    assert stored["dense_vector"] == document["dense_vector"]
    assert stored["sparse_vector"] == document["sparse_vector"]


async def test_retagging_a_missing_chunk_is_reported(store, collection):
    key, _ = chunk_doc("a.go", "one")
    result = await store.retag_many(collection, {key: (1, 2, [[1, 2]])})
    assert result.missing == [key]


async def test_lookup_spans_reads_without_pulling_vectors_back(store, collection):
    """The reconcile compares spans for thousands of chunks; fetching whole documents to
    read two integers would pull every vector over the wire with them."""
    key, document = chunk_doc("a.go", "one", start=10, end=20)
    await store.insert_many(collection, {key: document})

    spans = await store.lookup_spans(collection, [key, "c::dead::beef"])
    assert spans == {key: (10, 20)}, "a missing key is omitted, not an error"


# -- prefix scan: the authority (P-INV-9, P3) ------------------------------------------


async def test_the_prefix_scan_returns_exactly_one_files_chunks(store, collection):
    a_keys = {k.chunk_key("a.go", body) for body in ("one", "two", "three")}
    b_keys = {k.chunk_key("b.go", body) for body in ("four", "five")}
    documents = {}
    for path, bodies in (("a.go", ("one", "two", "three")), ("b.go", ("four", "five"))):
        for body in bodies:
            key, document = chunk_doc(path, body)
            documents[key] = document
    await store.insert_many(collection, documents)

    assert set(await store.scan_file_chunk_keys(collection, "a.go")) == a_keys
    assert set(await store.scan_file_chunk_keys(collection, "b.go")) == b_keys
    assert set(await store.scan_all_chunk_keys(collection)) == a_keys | b_keys


async def test_an_empty_prefix_scan_is_empty_not_an_error(store, collection):
    """The first sync of a file scans before anything exists, so this is the common
    case, not an edge one."""
    assert await store.scan_file_chunk_keys(collection, "never/written.go") == []


async def test_the_scan_does_not_return_system_documents(store, collection):
    """`__meta__` and friends must never look like chunks: they carry no vectors and would
    break every consumer downstream."""
    await store.ensure_meta(collection, "/repo")
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    keys = await store.scan_all_chunk_keys(collection)
    assert keys == [key]
    assert not any(k.is_system_key(key) for key in keys)


async def test_the_scan_sees_a_delete_immediately(store, collection):
    """The scan is the authority because it reads the data rather than an index that can
    lag: a stale read during a delete would strand orphans nothing ever lists again."""
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})
    assert await store.scan_file_chunk_keys(collection, "a.go") == [key]

    await store.remove_many(collection, [key])
    assert await store.scan_file_chunk_keys(collection, "a.go") == []


async def test_scan_on_a_missing_collection_is_typed(store):
    with pytest.raises(CollectionNotFound):
        await store.scan_all_chunk_keys("code_absent_9999")


# -- batching, since the async SDK has no multi-ops (P-INV-35) -------------------------


def test_the_async_sdk_really_has_no_multi_operations():
    """P-INV-35, asserted so a future SDK that adds them is noticed rather than left
    unused: our batches are bounded `gather`s only because there is no alternative."""
    from acouchbase.collection import Collection as AsyncCollection
    from couchbase.collection import Collection as SyncCollection

    assert not [n for n in dir(AsyncCollection) if n.endswith("_multi")]
    assert "insert_multi" in dir(SyncCollection), "the sync client does have them"


async def test_a_batch_stores_everything_at_any_concurrency(store, collection):
    """Correctness across the concurrency dial; timings are informational only.

    Not a performance assertion: `assert batched < sequential` failed in isolation because
    the first timed run absorbs connection warm-up and the existence check (507 ms against
    42 ms), and only passed after earlier tests warmed the path. Tuned numbers are in
    `spikes/s12_kv_concurrency.py` (repeats, medians) and findings 2.5: inserts plateau
    near 6k/s from concurrency 4; KV is not the bottleneck.
    """
    documents = {}
    for i in range(200):
        key, document = chunk_doc("bench.go", f"body-{i}")
        documents[key] = document

    await store.insert_many(collection, documents)  # warm the path
    await store.remove_many(collection, documents)

    timings = {}
    for concurrency in (1, KV_CONCURRENCY):
        started = time.monotonic()
        result = await store.insert_many(collection, documents, concurrency=concurrency)
        timings[concurrency] = time.monotonic() - started

        assert len(result.stored) == 200, "every document, whatever the concurrency"
        assert result.ok
        assert len(await store.scan_file_chunk_keys(collection, "bench.go")) == 200
        await store.remove_many(collection, documents)

    print("\n200 inserts: " + ", ".join(
        f"concurrency={c} {t * 1000:.0f}ms ({200 / t:.0f}/s)" for c, t in timings.items()))


async def test_a_failed_key_does_not_hide_behind_a_successful_batch(store, collection):
    """`gather` with `return_exceptions` is easy to get wrong in the direction of
    swallowing everything; a batch must report per-key outcomes."""
    key, document = chunk_doc("a.go", "one")
    oversized = {"huge": {"blob": "x" * (21 * 1024 * 1024)}, key: document}

    result = await store.insert_many(collection, oversized)
    assert "huge" in result.failed
    assert key in result.stored, "the good key in the batch still landed"
    assert not result.ok
    with pytest.raises(StoreError, match="huge"):
        result.raise_for_failures()


async def test_batches_are_safe_to_run_concurrently(store, collection):
    """Two servers inserting overlapping content-addressed documents: every key ends up
    stored exactly once, and each caller sees a coherent stored/skipped split."""
    documents = {}
    for i in range(30):
        key, document = chunk_doc("shared.go", f"body-{i}")
        documents[key] = document

    results = await asyncio.gather(*[store.insert_many(collection, documents)
                                     for _ in range(3)])
    assert sum(len(r.stored) for r in results) == 30, "each key inserted exactly once"
    assert sum(len(r.skipped) for r in results) == 60
    assert all(r.ok for r in results)
    assert len(await store.scan_file_chunk_keys(collection, "shared.go")) == 30


# -- read-your-own-writes for the prefix scan (P3, P-INV-9) ----------------------------


async def test_a_scan_does_not_wait_on_a_consistency_it_cannot_bound(store, collection,
                                                                     monkeypatch):
    """The scan used to pass this process's mutation tokens as `consistent_with`, so it
    could not miss a document it had just written (a scan of 200 just-inserted keys
    returned 197 once in 3.2, while the suite was writing).

    It was removed because of what it costs when the requirement cannot be met, which is
    what a dropped and recreated bucket leaves behind: the scan waits forever, inside the
    C++ core, *holding the GIL*. Not just the event loop, the whole interpreter. Seen live
    twice as a server at 0.3% CPU with a 442 s stale heartbeat, an unanswerable `status`,
    and five queued codebases that never started. No timeout can rescue that, because the
    timeout needs the GIL too.

    What a lagging scan costs instead: re-inserting a chunk that is already there, which is
    free because chunks are content-addressed, and an orphan found by the next sweep rather
    than this pass. Both recoverable, which a frozen interpreter is not.
    """
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    handle = await store.collection(collection)
    captured = {}
    real_scan = handle.scan

    def capturing_scan(scan_type, options):
        captured["options"] = dict(options)
        return real_scan(scan_type, options)

    monkeypatch.setattr(handle, "scan", capturing_scan)
    assert await store.scan_file_chunk_keys(collection, "a.go") == [key]

    assert "consistent_with" not in captured["options"]
    assert captured["options"].get("timeout") is not None, "and it still has a deadline"


async def test_a_caller_can_still_opt_into_read_your_own_writes(store, collection,
                                                                monkeypatch):
    """The mechanism stays available for a caller that can prove its tokens are
    satisfiable; it is only the unconditional default that was dangerous."""
    from cbcodesearch.store.couchbase import _TRACKED

    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    handle = await store.collection(collection)
    captured = {}
    real_scan = handle.scan

    def capturing_scan(scan_type, options):
        captured["options"] = dict(options)
        return real_scan(scan_type, options)

    monkeypatch.setattr(handle, "scan", capturing_scan)
    await store.scan_file_chunk_keys(collection, "a.go", consistent_with=_TRACKED)

    state = captured["options"].get("consistent_with")
    assert state is not None and len(state._sv) > 0


async def test_an_explicit_none_also_sends_no_mutation_state(store, collection,
                                                             monkeypatch):
    """The explicit form of today's default, kept so the parameter keeps meaning what it
    says rather than being ignored."""
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    handle = await store.collection(collection)
    captured = {}
    real_scan = handle.scan

    def capturing_scan(scan_type, options):
        captured["options"] = dict(options)
        return real_scan(scan_type, options)

    monkeypatch.setattr(handle, "scan", capturing_scan)
    await store.scan_file_chunk_keys(collection, "a.go", consistent_with=None)

    assert "consistent_with" not in captured["options"]


async def test_a_scan_still_returns_everything_that_was_just_written(store, collection):
    """The black-box half: whatever the mechanism, the count has to be right."""
    documents = {}
    for i in range(300):
        key, document = chunk_doc("wide.go", f"body-{i}")
        documents[key] = document

    result = await store.insert_many(collection, documents)
    assert len(result.stored) == 300
    assert len(await store.scan_file_chunk_keys(collection, "wide.go")) == 300


async def test_writes_are_remembered_so_the_scan_can_ask_for_them(store, collection):
    assert store.mutation_state(collection) is None, "nothing written yet"

    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    assert store.mutation_state(collection) is not None


async def test_only_the_newest_token_per_partition_is_kept(store, collection):
    """`MutationState` holds a plain set, so handing it every write would grow without
    limit for the life of the server. One token per partition bounds it at the bucket's
    1,024 vbuckets however long a sync runs."""
    for round_number in range(4):
        documents = {}
        for i in range(50):
            key, document = chunk_doc("churn.go", f"round-{round_number}-body-{i}")
            documents[key] = document
        await store.insert_many(collection, documents)

    tracked = store._mutations[collection]
    assert 0 < len(tracked) <= 1024
    assert all(partition == token.partition_id for partition, token in tracked.items())


async def test_dropping_a_collection_forgets_what_we_wrote_to_it(store, temp_collection_name):
    """Tokens name sequence numbers in a vbucket; a recreated collection's are unrelated,
    and asking a scan to wait for them would wait for something that will never arrive."""
    await store.create_collection(temp_collection_name)
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(temp_collection_name, {key: document})
    assert store.mutation_state(temp_collection_name) is not None

    await store.drop_collection(temp_collection_name)
    assert store.mutation_state(temp_collection_name) is None


# -- the scan must not be started on the event loop -----------------------------------------


class _BlockingScan:
    """A scan whose `__aiter__` blocks the thread that calls it, as the SDK's really does.

    `acouchbase`'s `AsyncRangeScanRequest.__aiter__` is a plain method that calls into the
    C++ core and waits on a future. Rows come back through an executor afterwards, so this
    models the one part that is synchronous.
    """

    def __init__(self, ids, block_seconds: float) -> None:
        self.ids, self.block_seconds = ids, block_seconds
        self.aiter_thread = None

    def __aiter__(self):
        import threading
        self.aiter_thread = threading.current_thread()
        time.sleep(self.block_seconds)
        return self

    async def __anext__(self):
        if not self.ids:
            raise StopAsyncIteration
        return type("Row", (), {"id": self.ids.pop(0)})()


class _ScanningCollection:
    def __init__(self, scan_result) -> None:
        self.scan_result = scan_result

    def scan(self, scan_type, options):
        return self.scan_result


async def test_a_slow_scan_does_not_stop_the_rest_of_the_server(monkeypatch):
    """The live failure: a scan that did not come back froze the whole process. The submit
    is synchronous and ran on the event loop, so the lease heartbeat stopped, `status`
    stopped answering, and five queued codebases never started, while the server sat at
    0.3% CPU. A status report then called its own live holder likely dead.

    The assertion is not "the scan is fast" but "the loop kept running", which is the
    property that was actually lost.
    """
    import threading

    from cbcodesearch.config import load_settings
    from cbcodesearch.store.couchbase import CouchbaseStore

    scan = _BlockingScan(ids=["chunk::a", "chunk::b"], block_seconds=0.3)
    store = CouchbaseStore(load_settings(env_file=None))

    async def collection(_name):
        return _ScanningCollection(scan)

    monkeypatch.setattr(store, "collection", collection)
    monkeypatch.setattr(store, "mutation_state", lambda _name: None)

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beating = asyncio.ensure_future(heartbeat())
    try:
        keys = await store.scan_keys("code_x", "chunk::")
    finally:
        beating.cancel()

    assert keys == ["chunk::a", "chunk::b"]
    # The loop kept turning while the submit blocked: ~30 ticks in 0.3s, and zero is what
    # a blocked loop produces.
    assert ticks >= 5, f"the event loop was blocked for the whole scan ({ticks} ticks)"
    assert scan.aiter_thread != threading.main_thread()
