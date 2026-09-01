"""The churn-gated codebook rebuild (spec P14, §4.6, step 6.5).

Two halves. First, the gate as pure arithmetic, pinning two edges: a first index must not
trigger a rebuild, and neither must an emptied corpus (a `BUILD INDEX` with nothing to
train on is refused, so it would drop the indexes and fail to put them back).

Second, what the sync does with it. The interesting cases are failures: the gate must not
fire while the indexes are already broken, and a rebuild that dies after dropping must
leave a mark that repairs it, because the collection is unsearchable from that moment and
a quiet corpus would never call `ensure` again.
"""

from __future__ import annotations

import pytest
from sync_fakes import (
    FINGERPRINT,
    FakeEmbedder,
    FakeIndexManager,
    go_file,
    run,
    seed,
    store_for,
)

from cbcodesearch.pipeline import sync as sync_module
from cbcodesearch.pipeline.churn import (
    REBUILD_FACTOR,
    Churn,
    describe,
    due_for_rebuild,
)
from cbcodesearch.store import keys as k
from cbcodesearch.store.schema import SyncState


@pytest.fixture(autouse=True)
def _services(fake_sync_services):
    """Applies to the arithmetic half too, harmlessly: it only stubs what a sync uses."""


# -- the gate, as arithmetic ---------------------------------------------------------------


def test_the_total_is_every_kind_of_mutation():
    """Revectors count: a P12 replace moves a point in the space without changing the
    document count, so a count-based metric would miss it."""
    assert Churn(inserts=3, deletes=2, revectors=5).total == 10


def test_churn_accumulates_rather_than_replacing():
    assert Churn(1, 2, 3).plus(inserted=10, deleted=20, revectored=30) == Churn(11, 22, 33)


def test_a_churn_document_round_trips():
    churn = Churn(inserts=7, deletes=1, revectors=2)
    assert Churn.from_document(churn.to_document()) == churn


def test_a_missing_churn_document_reads_as_zero():
    assert Churn.from_document(None).total == 0
    assert Churn.from_document({}).total == 0


def test_a_first_index_does_not_trigger_a_rebuild():
    """One corpus inserted, and one is not more than five. This falls out of the
    arithmetic without a special case, which is why churn is measured against corpus
    size rather than a constant."""
    assert not due_for_rebuild(Churn(inserts=5000), corpus_size=5000)


def test_the_gate_opens_just_past_the_factor():
    assert not due_for_rebuild(Churn(inserts=5000), corpus_size=1000)
    assert due_for_rebuild(Churn(inserts=5001), corpus_size=1000)


def test_the_gate_is_proportional_not_absolute():
    """A 200-chunk repo and a 25k-chunk monorepo trigger after the same proportional
    change; drift comes from the corpus moving, not from its size."""
    small = Churn(inserts=int(200 * REBUILD_FACTOR) + 1)
    large = Churn(inserts=int(25_000 * REBUILD_FACTOR) + 1)
    assert due_for_rebuild(small, 200) and due_for_rebuild(large, 25_000)
    assert not due_for_rebuild(small, 25_000)


def test_an_empty_corpus_is_never_due():
    """Correctness, not optimisation: `BUILD INDEX` on a collection with nothing to train
    on is refused (P-INV-3), so a just-emptied corpus would drop its indexes and fail to
    rebuild them."""
    assert not due_for_rebuild(Churn(inserts=10_000), corpus_size=0)


def test_the_gate_can_be_disabled_by_a_zero_factor():
    assert not due_for_rebuild(Churn(inserts=10**9), corpus_size=1, factor=0)


def test_the_gate_describes_itself_in_numbers_a_user_can_act_on():
    text = describe(Churn(inserts=2500), corpus_size=1000)
    assert "2500 mutations" in text and "2.5×" in text and "5×" in text


# -- what the sync does with it ------------------------------------------------------------


@pytest.fixture
def churny(monkeypatch):
    """Make every corpus over-churned, so the gate fires on a three-file fixture instead
    of the tens of thousands of mutations it takes in production."""
    monkeypatch.setattr(sync_module, "due_for_rebuild",
                        lambda churn, size, **_: True)


async def test_an_ordinary_sync_does_not_rebuild_the_codebook(corpus):
    """The gate is lax on purpose (P14): 2.3× corpus growth measurably cost nothing, so
    ordinary work must never reach it."""
    store = store_for()
    await seed(corpus, store)

    (corpus / "main.go").write_text(go_file("main", "Run", "println(2)"))
    result = await run(corpus, store)

    assert FakeIndexManager.rebuilds == []
    assert not result.codebook_rebuilt


async def test_churn_past_the_threshold_rebuilds_exactly_once(corpus, churny):
    store = store_for()
    await seed(corpus, store)

    assert len(FakeIndexManager.rebuilds) == 1
    assert store.sync_state["churnSinceBuild"] == {"inserts": 0, "deletes": 0,
                                                   "revectors": 0}


async def test_the_rebuild_re_embeds_nothing(corpus, churny):
    """Why this is safe to trigger automatically: documents and vectors survive, only the
    index structure is retrained (s65)."""
    store = store_for()
    embedder = FakeEmbedder()
    await seed(corpus, store, embedder)
    chunks_before = dict(store.chunks())
    embedded_before = embedder.embedded

    (corpus / "main.go").write_text(go_file("main", "Run", "println(2)"))
    second = FakeEmbedder()
    result = await run(corpus, store, second)

    assert result.codebook_rebuilt == ("ix_dense", "ix_sparse")
    # Only the edited file's chunk was embedded; the rebuild itself embedded nothing.
    assert second.embedded == result.embedded
    assert len(store.chunks()) >= len(chunks_before) - 1
    assert embedded_before > 0


async def test_the_counter_is_zeroed_only_after_a_successful_rebuild(corpus, churny):
    """A rebuild that did not happen must not look like one that did, or the drift it was
    meant to correct is forgotten along with the failure."""
    store = store_for()
    FakeIndexManager.fail_rebuild = True

    await seed(corpus, store)

    assert FakeIndexManager.rebuilds, "the gate did not even try"
    assert store.sync_state["churnSinceBuild"]["inserts"] > 0


async def test_a_failed_rebuild_leaves_a_mark_for_the_next_sync_to_repair(corpus, churny):
    """It dropped the indexes and then failed, so the collection is unsearchable from
    that moment. Without the mark, a corpus that stops changing never calls `ensure`
    again and stays broken until someone re-indexes by hand."""
    store = store_for()
    FakeIndexManager.fail_rebuild = True
    result = await seed(corpus, store)

    assert result.rebuild_pending
    assert store.sync_state["rebuildPending"] is True
    assert "the next sync will repair it" in result.summary()


async def test_the_next_sync_repairs_it_even_though_nothing_changed(corpus, churny):
    """The repair path, and the only condition that makes an *idle* sync touch the index
    service at all."""
    store = store_for()
    FakeIndexManager.fail_rebuild = True
    await seed(corpus, store)
    assert store.sync_state["rebuildPending"] is True

    FakeIndexManager.fail_rebuild = False
    FakeIndexManager.calls = []
    result = await run(corpus, store)

    assert not result.changed, "nothing on disk moved; this must be an idle pass"
    assert FakeIndexManager.calls == [(store_collection(corpus), 4)]


def store_collection(root) -> str:
    return k.collection_name(k.resolve_root(root))


async def test_the_gate_does_not_fire_while_the_indexes_are_not_online(corpus, churny):
    """Dropping under a live searcher is the one operation that breaks readers (§6.2);
    doing it on top of an already-broken index state helps nobody."""
    store = store_for()
    FakeIndexManager.states_value = {"ix_dense": "building"}

    await seed(corpus, store)

    assert FakeIndexManager.rebuilds == []


async def test_an_idle_sync_never_reaches_the_gate(corpus, churny):
    """It cannot have crossed a threshold it did not move, and the check costs a
    `__stats__` read plus a `system:indexes` query."""
    store = store_for()
    await seed(corpus, store)
    FakeIndexManager.rebuilds = []

    result = await run(corpus, store)

    assert not result.changed
    assert FakeIndexManager.rebuilds == []


async def test_the_stored_churn_survives_a_pass_that_changed_nothing(corpus):
    """The gate is skipped on an idle pass, so the total must carry forward rather than
    be recomputed as zero from a result that did no work."""
    store = store_for()
    await seed(corpus, store)
    before = store.sync_state["churnSinceBuild"]

    await run(corpus, store)

    assert store.sync_state["churnSinceBuild"] == before


def test_the_sync_state_round_trips_the_pending_mark():
    state = SyncState(rebuild_pending=True)
    assert SyncState.from_document(state.to_document()).rebuild_pending is True


async def test_the_mark_survives_a_pass_that_only_patched_the_snapshot(corpus, churny):
    """The narrow path the full write does not cover. A full-hash pass can remove a
    manifest with no file behind it (P26), which counts as a change and reaches the gate,
    while the Merkle tree has not moved, so the snapshot is *patched*, not rewritten. The
    mark must be in the patch too, or a failed rebuild on that path is forgotten and the
    collection stays unsearchable."""
    store = store_for()
    await seed(corpus, store)
    # A manifest for a file the tree never knew about: what `build_index` plus a
    # deletion before the first sync leaves behind.
    store.documents[k.file_key("gone.go")] = {
        "type": "file", "relativePath": "gone.go", "fileHash": "x", "size": 0,
        "mtimeNs": 0, "chunkIds": [], "fingerprint": FINGERPRINT, "indexedAt": "",
        "indexerId": "", "generation": 0, "failures": 0}
    store.cas[k.file_key("gone.go")] = 1
    # ...and a chunk it owns, so removing it mutates the vector space rather than tidying
    # bookkeeping. That distinction is the definition of `changed`.
    orphan = k.chunk_key("gone.go", "func Gone() {}")
    store.documents[orphan] = {"type": "chunk", "relativePath": "gone.go",
                               "content": "func Gone() {}", "indexedAt": "2000-01-01"}
    store.cas[orphan] = 1
    store.log.clear()
    FakeIndexManager.fail_rebuild = True

    result = await run(corpus, store, rehash=True)

    assert result.manifests_removed == 1, "the pass did not reach the gate at all"
    assert f"patch:{k.SYNC_KEY}" in store.log, "this pass rewrote the tree after all"
    assert store.sync_state["rebuildPending"] is True


async def test_a_repaired_collection_clears_the_mark(corpus, churny):
    store = store_for()
    FakeIndexManager.fail_rebuild = True
    await seed(corpus, store)

    FakeIndexManager.fail_rebuild = False
    await run(corpus, store)

    assert store.sync_state["rebuildPending"] is False
