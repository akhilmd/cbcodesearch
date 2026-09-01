"""Corpus statistics: CAS deltas and the exact rebuild (spec §4.5, P13, R7).

The two tests the gate names are the two that matter: deltas from separate connections
must compose rather than clobber, and a rebuild must restore exactness after a
deliberately dropped delta, the crash P13 says cannot be prevented, only repaired.
"""

from __future__ import annotations

import asyncio

import pytest

from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore, StoreError
from cbcodesearch.store.schema import Chunk, Stats
from cbcodesearch.store.stats import (
    SHARD_THRESHOLD_BYTES,
    VALUE_LIMIT_BYTES,
    StatsContention,
    StatsStore,
    df_delta_for,
    document_size,
    sparse_index_keys,
)
from tests.conftest import live_settings


@pytest.fixture
async def stats(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    return StatsStore(store, temp_collection_name)


async def second_writer(collection: str) -> tuple[CouchbaseStore, StatsStore]:
    """A separate connection: a different server writing the same statistics."""
    settings = live_settings()
    if settings is None:
        pytest.skip("no .env.local with local settings")
    other = CouchbaseStore(settings)
    await other.open()
    return other, StatsStore(other, collection)


def chunk_doc(path: str, content: str, indices: list[int]) -> tuple[str, dict]:
    chunk = Chunk(relative_path=path, start_line=1, end_line=5, content=content,
                  content_hash=k.chunk_hash(path, content), language="go",
                  dense_vector=[0.1],
                  sparse_vector=[indices, [1.0] * len(indices)])
    return k.chunk_key(path, content), chunk.to_document()


# -- deltas ----------------------------------------------------------------------------


async def test_first_delta_creates_the_document(stats):
    assert (await stats.read()).document_count == 0

    written = await stats.apply_delta(3, {"7": 3, "9": 1})
    assert written.document_count == 3
    assert written.df == {"7": 3, "9": 1}
    assert (await stats.read()).df == {"7": 3, "9": 1}


async def test_deltas_accumulate(stats):
    await stats.apply_delta(2, {"7": 2})
    await stats.apply_delta(1, {"7": 1, "9": 1})

    current = await stats.read()
    assert current.document_count == 3
    assert current.df == {"7": 3, "9": 1}


async def test_negative_deltas_remove_terms_without_going_negative(stats):
    await stats.apply_delta(5, {"7": 5, "9": 2})
    await stats.apply_delta(-5, {"7": -5, "9": -9})

    current = await stats.read()
    assert current.document_count == 0
    assert current.df == {}, "terms reaching zero are dropped, never left negative"


async def test_two_writers_compose_rather_than_clobber(stats):
    """The gate's contention test. Separate connections, overlapping terms, all at once:
    a lost CAS must mean 'fold onto the winner's document', not 'overwrite it'."""
    other_store, other = await second_writer(stats.collection)
    try:
        await asyncio.gather(
            *[stats.apply_delta(1, {"shared": 1, "mine": 1}) for _ in range(10)],
            *[other.apply_delta(1, {"shared": 1, "theirs": 1}) for _ in range(10)],
        )
    finally:
        await other_store.close()

    final = await stats.read()
    assert final.document_count == 20, "every delta must be present exactly once"
    assert final.df == {"shared": 20, "mine": 10, "theirs": 10}


async def test_two_separate_processes_compose(stats):
    """The Phase 2 gate's contention test, with real processes.

    Two connections in one event loop share this process's existence cache, handle cache
    and identity. Only separate processes prove the delta path depends on none of that,
    which is the claim: the deployment is several MCP servers on one machine.
    """
    import sys
    from pathlib import Path

    worker = Path(__file__).resolve().parent / "stats_worker.py"
    processes = [
        await asyncio.create_subprocess_exec(
            sys.executable, str(worker), stats.collection, "10", f"p{index}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        for index in range(2)
    ]
    # and this process contends with both of them at the same time
    mine = asyncio.gather(*[stats.apply_delta(1, {"shared": 1, "mine": 1}) for _ in range(10)])

    try:
        await mine
    finally:
        for process in processes:
            _, errors = await asyncio.wait_for(process.communicate(), timeout=120)
            assert process.returncode == 0, f"worker failed: {errors.decode()[-2000:]}"

    final = await stats.read()
    assert final.document_count == 30, "every delta from all three processes, exactly once"
    assert final.df == {"shared": 30, "mine": 10, "p0": 10, "p1": 10}


async def test_concurrent_creation_of_the_document_composes(stats):
    """The race at the *first* write is the awkward one: two writers both find nothing
    and both try to insert."""
    other_store, other = await second_writer(stats.collection)
    try:
        await asyncio.gather(stats.apply_delta(1, {"a": 1}), other.apply_delta(1, {"b": 1}))
    finally:
        await other_store.close()

    final = await stats.read()
    assert final.document_count == 2
    assert final.df == {"a": 1, "b": 1}


async def test_a_writer_that_keeps_losing_gives_up_typed_and_loud(stats, monkeypatch):
    """Ten losses in a row is not 'busy', it is a symptom, so it must not be swallowed or
    retried forever.

    Contention is injected rather than raced for: a test that has to win a race to make an
    assertion will skip or flake on a quiet machine.
    """
    from couchbase.exceptions import CasMismatchException

    await stats.apply_delta(1, {"a": 1})
    collection = await stats.store.collection(stats.collection)
    attempts = {"n": 0}

    async def always_loses(*args, **kwargs):
        attempts["n"] += 1
        raise CasMismatchException("someone else got there first")

    monkeypatch.setattr(collection, "replace", always_loses)
    with pytest.raises(StatsContention, match="CAS"):
        await stats.apply_delta(1, {"a": 1}, attempts=4)
    assert attempts["n"] == 4, "every attempt should be used before giving up"


# -- exact rebuild (P13) ---------------------------------------------------------------


async def test_rebuild_restores_exactness_after_a_dropped_delta(store, stats):
    """The gate's rebuild test, modelling P13's actual crash: chunks are inserted and the
    process dies before folding their delta. The counts are then wrong, and no amount of
    further incrementing fixes them; only a rebuild does."""
    documents = dict([
        chunk_doc("a.go", "one", [7, 9]),
        chunk_doc("a.go", "two", [7, 11]),
        chunk_doc("b.go", "three", [9]),
    ])
    await store.insert_many(stats.collection, documents)

    # the delta for only two of the three chunks lands; the third is the lost one
    await stats.apply_delta(2, df_delta_for([["7", "9"], ["7", "11"]]))
    drifted = await stats.read()
    assert drifted.document_count == 2 and drifted.df == {"7": 2, "9": 1, "11": 1}

    rebuilt = await stats.rebuild()
    assert rebuilt.document_count == 3
    assert rebuilt.df == {"7": 2, "9": 2, "11": 1}
    assert rebuilt.rebuilt_at, "a rebuild records when it happened"
    assert (await stats.read()).df == rebuilt.df, "and is persisted"


async def test_rebuild_also_repairs_over_counting(store, stats):
    """The other drift direction: a self-healed deletion 'gives back' terms that were
    never added, so counts can be too high as well as too low."""
    key, document = chunk_doc("a.go", "one", [7])
    await store.insert_many(stats.collection, {key: document})
    await stats.apply_delta(9, {"7": 9, "ghost": 4})

    rebuilt = await stats.rebuild()
    assert rebuilt.document_count == 1
    assert rebuilt.df == {"7": 1}
    assert "ghost" not in rebuilt.df


async def test_rebuild_counts_documents_not_occurrences(store, stats):
    """df is *document* frequency. A term twice in one chunk counting twice would
    silently turn df into tf and quietly wreck every IDF."""
    key, document = chunk_doc("a.go", "one", [7, 7, 7])
    await store.insert_many(stats.collection, {key: document})

    rebuilt = await stats.rebuild()
    assert rebuilt.df == {"7": 1}


async def test_rebuild_of_an_empty_collection_is_empty(stats):
    rebuilt = await stats.rebuild()
    assert rebuilt.document_count == 0 and rebuilt.df == {}


async def test_rebuild_ignores_system_documents(store, stats):
    """`__meta__` and `__stats__` itself are in the collection and carry no vectors."""
    await store.ensure_meta(stats.collection, "/repo")
    key, document = chunk_doc("a.go", "one", [7])
    await store.insert_many(stats.collection, {key: document})
    await stats.apply_delta(1, {"7": 1})

    rebuilt = await stats.rebuild()
    assert rebuilt.document_count == 1


async def test_rebuild_pages_through_a_larger_corpus(store, stats):
    """Bounded memory matters at 130k chunks; the paging must not lose or double-count."""
    documents = {}
    for i in range(250):
        key, document = chunk_doc("big.go", f"body-{i}", [i % 20])
        documents[key] = document
    await store.insert_many(stats.collection, documents)

    rebuilt = await stats.rebuild(page=37)
    assert rebuilt.document_count == 250
    assert sum(rebuilt.df.values()) == 250
    assert len(rebuilt.df) == 20


# -- extraction and delta helpers ------------------------------------------------------


def test_sparse_index_keys_reads_the_stored_dimensions():
    _, document = chunk_doc("a.go", "one", [7, 9])
    assert sorted(sparse_index_keys(document)) == ["7", "9"]


def test_sparse_index_keys_tolerates_a_chunk_without_a_vector():
    """Chunks exist before they are embedded; a rebuild must not fall over on them."""
    assert list(sparse_index_keys({"type": "chunk"})) == []
    assert list(sparse_index_keys({"sparse_vector": None})) == []


def test_df_delta_counts_each_chunk_once_per_term():
    delta = df_delta_for([["a", "a", "b"], ["b"]])
    assert delta == {"a": 1, "b": 2}


def test_df_delta_can_be_negative_for_removals():
    assert df_delta_for([["a", "b"]], sign=-1) == {"a": -1, "b": -1}


# -- R7: the size guardrail ------------------------------------------------------------


def test_document_size_is_measured_not_estimated():
    small = Stats(document_count=1, df={"7": 1})
    large = Stats(document_count=1, df={str(i): i for i in range(10_000)})
    assert document_size(small) < document_size(large)
    assert document_size(large) > 50_000


async def test_a_stats_document_past_the_value_limit_is_refused(stats, monkeypatch):
    """R7. One document against a 20 MB cap: crossing it silently would make every
    subsequent write fail with a Couchbase error nobody could interpret."""
    import cbcodesearch.store.stats as stats_module

    monkeypatch.setattr(stats_module, "VALUE_LIMIT_BYTES", 2_000)
    with pytest.raises(StoreError, match="value limit"):
        await stats.apply_delta(1, {str(i): 1 for i in range(500)})


async def test_a_stats_document_past_the_shard_threshold_warns(stats, monkeypatch, caplog):
    import logging

    import cbcodesearch.store.stats as stats_module

    monkeypatch.setattr(stats_module, "SHARD_THRESHOLD_BYTES", 2_000)
    with caplog.at_level(logging.WARNING):
        await stats.apply_delta(1, {str(i): 1 for i in range(500)})
    assert "sharding threshold" in caplog.text
    assert "df::" in caplog.text, "the warning must name the documented remedy"


def test_the_thresholds_are_ordered_sensibly():
    assert SHARD_THRESHOLD_BYTES < VALUE_LIMIT_BYTES
