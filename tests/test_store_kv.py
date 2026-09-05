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


def _capture_queries(store, monkeypatch):
    """Route `store.query` through a recorder that returns nothing, for white-box asserts
    on what the enumeration asks the query service for."""
    captured = []

    async def recording_query(statement, **options):
        captured.append((statement, options))
        return []

    monkeypatch.setattr(store, "query", recording_query)
    return captured


async def test_the_enumeration_never_calls_the_kv_range_scan(store, collection, monkeypatch):
    """The deadlock had three ingredients, and this is the one we control: the SDK's
    `collection.scan` submits synchronously while holding the GIL, its IO thread needs the
    GIL to deliver any other in-flight response, and a busy server always has one in
    flight. Three servers froze at 0.3% CPU, heartbeats went stale under live holders,
    and `status` stopped answering, all inside one `handle_range_scan_op`.

    So the assertion is not on speed or on options. It is that the primitive is never
    reached: a `scan` that would explode is installed, and the enumeration still answers.
    """
    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    handle = await store.collection(collection)

    def forbidden_scan(*_args, **_kwargs):
        raise AssertionError("collection.scan() was called; that path deadlocks the interpreter")

    monkeypatch.setattr(handle, "scan", forbidden_scan)

    assert await store.scan_file_chunk_keys(collection, "a.go") == [key]
    assert await store.scan_all_chunk_keys(collection) == [key]


async def test_the_enumeration_is_a_bounded_key_range_at_request_plus(store, collection,
                                                                       monkeypatch):
    """What replaces P-INV-9's "read the data, not an index": a sargable `META().id` range,
    a server-enforced timeout, and REQUEST_PLUS so a delete is never read from an index
    that has not caught up. Every one of those is a property the KV scan could not give us
    without holding the GIL to get it."""
    from couchbase.n1ql import QueryScanConsistency

    captured = _capture_queries(store, monkeypatch)
    await store.scan_file_chunk_keys(collection, "a.go")

    (statement, options), = captured
    prefix = k.chunk_key_prefix("a.go")
    assert "META().id >= $lo AND META().id < $hi" in statement
    assert options["named_parameters"] == {"lo": prefix, "hi": prefix + "~"}
    assert options["scan_consistency"] is QueryScanConsistency.REQUEST_PLUS
    assert options["timeout"].total_seconds() > 0
    assert options["read_only"] is True
    assert "consistent_with" not in options


async def test_a_caller_can_still_opt_into_read_your_own_writes(store, collection,
                                                                monkeypatch):
    """The mechanism stays: `_TRACKED` hands this process's mutation tokens to the query
    service as AT_PLUS, which waits for exactly those writes and no others. Bounded by the
    server, unlike the KV scan's version of the same option."""
    from cbcodesearch.store.couchbase import _TRACKED

    key, document = chunk_doc("a.go", "one")
    await store.insert_many(collection, {key: document})

    captured = _capture_queries(store, monkeypatch)
    await store.scan_file_chunk_keys(collection, "a.go", consistent_with=_TRACKED)

    (_statement, options), = captured
    assert options["consistent_with"] is not None and len(options["consistent_with"]._sv) > 0
    assert "scan_consistency" not in options, "AT_PLUS and REQUEST_PLUS are exclusive"


async def test_an_explicit_none_reads_at_request_plus_too(store, collection, monkeypatch):
    """`None` means no *mutation-token* requirement; it does not mean an unbounded stale
    read. The default consistency is the floor either way."""
    from couchbase.n1ql import QueryScanConsistency

    captured = _capture_queries(store, monkeypatch)
    await store.scan_file_chunk_keys(collection, "a.go", consistent_with=None)

    (_statement, options), = captured
    assert "consistent_with" not in options
    assert options["scan_consistency"] is QueryScanConsistency.REQUEST_PLUS


async def test_the_enumeration_survives_concurrent_kv_traffic(store, collection):
    """The live shape of the deadlock: enumerate while other KV responses are landing.
    With the range scan this hung the process for good on the first unlucky interleaving;
    now the worst case is a query that takes its turn. Bounded here at well under the
    server timeout, so a regression reads as a failure, not a hang.

    Not deterministic against the old code (it needed the interleaving), which is why the
    `never_calls_the_kv_range_scan` test carries the guarantee; this one checks the
    replacement actually works under the conditions that killed its predecessor.
    """
    async def writer(round_number: int) -> None:
        documents = {}
        for i in range(40):
            key, document = chunk_doc(f"w{round_number}.go", f"body-{i}")
            documents[key] = document
        await store.insert_many(collection, documents)

    async def enumerate_repeatedly() -> int:
        total = 0
        for _ in range(12):
            total += len(await store.scan_all_chunk_keys(collection))
        return total

    results = await asyncio.wait_for(
        asyncio.gather(*(writer(n) for n in range(6)), enumerate_repeatedly()),
        timeout=30)

    assert results[-1] >= 0
    assert len(await store.scan_all_chunk_keys(collection)) == 6 * 40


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


