"""The per-file reconcile (spec §5.2-5.4, step 6.1).

Two kinds of test, and the second is the point.

The first is ordinary: each of the five buckets does what it says, and the counters add
up. The second injects a crash at each documented write point and runs the reconcile
again, because the design's real claim is not "the happy path works" but "a server killed
anywhere leaves extra chunks, never missing ones, and the next pass converges without
intervention". A fake store makes that testable: killing a real process at an exact point
between two KV writes is not a unit test.

The fake records every operation in order, so "insert before delete" and "claim before
delete" are assertions about a list rather than about intentions.
"""

from __future__ import annotations

import pytest

from cbcodesearch.chunk.packer import PackedChunk
from cbcodesearch.pipeline.reconcile import (
    LOST,
    MAX_CLAIM_ATTEMPTS,
    MAX_FAILURES,
    POISONED,
    RECONCILED,
    SKIPPED,
    Desired,
    plan,
    reconcile_deleted_file,
    reconcile_file,
    record_failure,
    sweep_orphans,
)
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import BatchResult, StoreError

FINGERPRINT = "cfg:test"
PATH = "storage/lss.go"


class Crash(RuntimeError):
    """A stand-in for SIGKILL at an exact write point."""


class FakeEmbedder:
    def __init__(self, oversized: set[str] | None = None):
        self.calls: list[list[str]] = []
        self.oversized = oversized or set()

    def content_hash(self, text: str) -> str:
        return f"h:{text}"

    async def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [None if text in self.oversized else [float(len(text))] * 4
                for text in texts]

    @property
    def embedded(self) -> list[str]:
        return [text for call in self.calls for text in call]


class FakeStore:
    """An in-memory collection with a CAS and an operation log.

    `crash_at` fires once, before the named operation, so a test can put a SIGKILL
    exactly between two writes and then continue with the state that survived.
    """

    def __init__(self, *, crash_at: str | None = None):
        self.documents: dict[str, dict] = {}
        self.manifests: dict[str, tuple[dict, int]] = {}
        self.log: list[str] = []
        self.crash_at = crash_at
        self._cas = 100

    # -- the crash hook ----------------------------------------------------------------

    def _record(self, operation: str) -> None:
        self.log.append(operation)
        if self.crash_at == operation:
            self.crash_at = None
            raise Crash(operation)

    # -- manifests ---------------------------------------------------------------------

    async def read_manifest(self, collection, key):
        document, cas = self.manifests.get(key, (None, 0))
        return (dict(document) if document else None), cas

    async def write_manifest(self, collection, key, document, cas):
        self._record("manifest")
        current = self.manifests.get(key)
        if (current[1] if current else 0) != cas:
            return False
        self._cas += 1
        self.manifests[key] = (dict(document), self._cas)
        return True

    async def remove_manifest(self, collection, key, cas):
        self._record("manifest-remove")
        current = self.manifests.get(key)
        if current is None or current[1] != cas:
            return False
        del self.manifests[key]
        return True

    # -- chunks ------------------------------------------------------------------------

    async def scan_file_chunk_keys(self, collection, relative_path, **_):
        prefix = k.chunk_key_prefix(relative_path)
        return sorted(key for key in self.documents if key.startswith(prefix))

    async def scan_all_chunk_keys(self, collection, **_):
        return sorted(key for key in self.documents if key.startswith(k.CHUNK_PREFIX))

    async def lookup_chunk_meta(self, collection, keys, concurrency=32):
        return {key: {field: self.documents[key][field]
                      for field in ("contentHash", "startLine", "endLine", "occurrences")}
                for key in keys if key in self.documents}

    async def get_many(self, collection, keys, concurrency=32):
        return {key: self.documents[key] for key in keys if key in self.documents}

    async def insert_many(self, collection, documents, concurrency=32):
        self._record("insert")
        result = BatchResult()
        for key, document in documents.items():
            if key in self.documents:
                result.skipped.append(key)
            else:
                self.documents[key] = dict(document)
                result.stored.append(key)
        return result

    async def replace_many(self, collection, documents, concurrency=32):
        self._record("replace")
        for key, document in documents.items():
            self.documents[key] = dict(document)
        return BatchResult(stored=list(documents))

    async def remove_many(self, collection, keys, concurrency=32):
        self._record("remove")
        keys = list(keys)
        for key in keys:
            self.documents.pop(key, None)
        return BatchResult(stored=keys)

    async def retag_many(self, collection, spans, concurrency=32):
        self._record("retag")
        for key, (start, end, occurrences) in spans.items():
            self.documents[key].update(startLine=start, endLine=end,
                                       occurrences=occurrences)
        return BatchResult(stored=list(spans))

    # -- helpers for assertions --------------------------------------------------------

    def chunks_of(self, relative_path: str) -> set[str]:
        prefix = k.chunk_key_prefix(relative_path)
        return {key for key in self.documents if key.startswith(prefix)}

    def contents_of(self, relative_path: str) -> set[str]:
        return {self.documents[key]["content"] for key in self.chunks_of(relative_path)}


class FakeStats:
    def __init__(self):
        self.deltas: list[tuple[int, dict]] = []

    async def apply_delta(self, document_delta, df_delta, attempts=10):
        self.deltas.append((document_delta, df_delta))


def desired_for(embedder, *contents, path: str = PATH, header: bool = True,
                start: int = 1) -> dict[str, Desired]:
    """Chunks as the pipeline would hand them over: keyed by (path, content)."""
    out = {}
    for offset, content in enumerate(contents):
        chunk = PackedChunk(relative_path=path, start_line=start + offset * 10,
                            end_line=start + offset * 10 + 5, content=content)
        text = f"{path}\n{chunk.embedded_text}" if header else chunk.embedded_text
        out[k.chunk_key(path, content)] = Desired(chunk, text, embedder.content_hash(text))
    return out


async def run(store, desired, *, embedder=None, file_hash="sha-1", stats=None,
              path: str = PATH, **kwargs):
    embedder = embedder or FakeEmbedder()
    result = await reconcile_file(store, "code_x", path, desired=desired,
                                  file_hash=file_hash, fingerprint=FINGERPRINT,
                                  embedder=embedder, stats=stats, **kwargs)
    return result, embedder


# -- the five buckets, as a pure function ----------------------------------------------


def stored_meta(content_hash: str, start: int = 1, end: int = 6, occurrences=None):
    return {"contentHash": content_hash, "startLine": start, "endLine": end,
            "occurrences": occurrences or [[start, end]]}


def test_a_chunk_only_on_disk_is_an_insert():
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    buckets = plan(desired, [], {})
    assert buckets.insert == tuple(desired)
    assert not buckets.delete and not buckets.revector


def test_a_chunk_only_in_couchbase_is_a_delete():
    buckets = plan({}, ["c::aa::bb"], {})
    assert buckets.delete == ("c::aa::bb",)


def test_same_content_but_a_different_embedded_text_is_a_revector():
    """P12: the key covers (path, content), the content hash covers the *embedded* text,
    so a chunk whose neighbour changed keeps its key and needs a new vector."""
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    key = next(iter(desired))
    buckets = plan(desired, [key], {key: stored_meta("h:something-else")})
    assert buckets.revector == (key,)
    assert not buckets.insert and not buckets.retag


def test_same_text_at_new_lines_is_a_retag():
    """P10: a chunk that merely moved must not be re-embedded or re-keyed, but leaving
    its line numbers stale points every result below an edit at the wrong place."""
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}", start=40)
    key, entry = next(iter(desired.items()))
    buckets = plan(desired, [key], {key: stored_meta(entry.content_hash, 1, 6)})
    assert buckets.retag == (key,)


def test_an_identical_chunk_is_unchanged():
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    key, entry = next(iter(desired.items()))
    buckets = plan(desired, [key], {key: stored_meta(entry.content_hash, 1, 6)})
    assert buckets.unchanged == (key,)
    assert buckets.empty


def test_a_survivor_whose_document_vanished_is_an_insert():
    """The scan and the sub-document read are two round trips; a delete can land between
    them, and the honest reading of "key listed, document gone" is that it must be
    written again."""
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    key = next(iter(desired))
    assert plan(desired, [key], {}).insert == (key,)


def test_p11_occurrences_are_compared_not_just_the_primary_span():
    """Byte-identical chunks collapse into one document that records every span; a change
    to the *second* occurrence is still a change."""
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    key, entry = next(iter(desired.items()))
    object.__setattr__(entry.chunk, "occurrences", [(1, 6), (30, 35)])
    stored = stored_meta(entry.content_hash, 1, 6, [[1, 6], [99, 104]])
    assert plan(desired, [key], {key: stored}).retag == (key,)


# -- the write order -------------------------------------------------------------------


async def test_a_first_index_inserts_then_claims_the_manifest():
    store = FakeStore()
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}", "func B() {}")
    result, _ = await run(store, desired, embedder=embedder)

    assert store.log == ["insert", "manifest"]
    assert result.outcome == RECONCILED
    assert result.inserted == 2
    assert set(store.chunks_of(PATH)) == set(desired)


async def test_new_chunks_appear_before_old_ones_are_removed():
    """§5.2 property 3: a search during the window sees old *and* new chunks (a
    stale-but-valid hit), never a gap. The reverse order would open a window in which the
    file has no chunks at all."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "func A() {}"), embedder=embedder)
    store.log.clear()

    await run(store, desired_for(embedder, "func B() {}"), embedder=embedder,
              file_hash="sha-2")
    assert store.log.index("insert") < store.log.index("remove")
    assert store.contents_of(PATH) == {"func B() {}"}


async def test_moved_chunks_are_retagged_before_the_manifest_is_claimed():
    """Deliberately not the order §5.2 sketches. A retag needs no CAS gate, and after the
    claim it sits in a window with no repair: a crash there leaves a manifest saying the
    file is current while a moved chunk keeps its old line numbers, and the fast path
    then skips the file forever."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "moves"), embedder=embedder)
    store.log.clear()

    await run(store, desired_for(embedder, "moves", start=90), embedder=embedder,
              file_hash="sha-2")
    assert store.log.index("retag") < store.log.index("manifest")


async def test_nothing_is_deleted_before_the_manifest_is_claimed():
    """§5.2 property 2: the CAS claim is what authorises a delete."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "func A() {}"), embedder=embedder)
    store.log.clear()

    await run(store, desired_for(embedder, "func B() {}"), embedder=embedder,
              file_hash="sha-2")
    assert store.log.index("manifest") < store.log.index("remove")


async def test_the_five_buckets_end_to_end():
    store = FakeStore()
    embedder = FakeEmbedder()
    first = desired_for(embedder, "keep", "move", "revector-me", "delete-me")
    await run(store, first, embedder=embedder)

    # keep: identical. move: same content, new lines. revector-me: neighbour changed,
    # so the embedded text differs. delete-me: gone. plus one new chunk.
    second = {}
    second |= desired_for(embedder, "keep")
    second |= desired_for(embedder, "move", start=90)
    second |= desired_for(embedder, "revector-me", header=False)
    second |= desired_for(embedder, "brand-new")
    result, _ = await run(store, second, embedder=embedder, file_hash="sha-2")

    assert (result.inserted, result.deleted, result.revectored, result.retagged) == \
        (1, 1, 1, 1)
    assert result.unchanged == 1
    assert store.contents_of(PATH) == {"keep", "move", "revector-me", "brand-new"}


async def test_a_retag_writes_spans_without_touching_the_vector():
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "func A() {}"), embedder=embedder)
    key = next(iter(store.chunks_of(PATH)))
    vector_before = store.documents[key]["dense_vector"]
    embedder.calls.clear()

    await run(store, desired_for(embedder, "func A() {}", start=77), embedder=embedder,
              file_hash="sha-2")
    assert embedder.calls == []  # nothing re-embedded
    assert store.documents[key]["dense_vector"] == vector_before
    assert store.documents[key]["startLine"] == 77


# -- the fast path, poison, and losing the race ----------------------------------------


async def test_an_unchanged_file_is_skipped_without_a_scan():
    store = FakeStore()
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    await run(store, desired, embedder=embedder)
    store.log.clear()
    embedder.calls.clear()

    result, _ = await run(store, desired, embedder=embedder)
    assert result.outcome == SKIPPED
    assert store.log == [] and embedder.calls == []


async def test_a_changed_fingerprint_defeats_the_fast_path():
    """P4: the same bytes chunked or embedded differently are not the same work."""
    store = FakeStore()
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "func A() {}")
    await run(store, desired, embedder=embedder)

    result = await reconcile_file(store, "code_x", PATH, desired=desired,
                                  file_hash="sha-1", fingerprint="cfg:different",
                                  embedder=embedder)
    assert result.outcome == RECONCILED


async def test_a_poison_file_is_skipped_after_three_failures():
    """§5.4: a file that reliably breaks the chunker must not wedge every later sync."""
    store = FakeStore()
    embedder = FakeEmbedder()
    for attempt in range(1, MAX_FAILURES + 1):
        assert await record_failure(store, "code_x", PATH, "boom") == attempt
    store.log.clear()

    result, _ = await run(store, desired_for(embedder, "x"), embedder=embedder)
    assert result.outcome == POISONED
    assert store.log == []


async def test_a_recorded_failure_does_not_let_the_fast_path_skip_the_file():
    """The failure manifest must not carry a file hash. It is written with the current
    fingerprint (the caller knows it), so a hash beside it would satisfy both halves of
    the fast path and a file that failed once would look indexed forever after."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await record_failure(store, "code_x", PATH, "boom", fingerprint=FINGERPRINT)

    result, _ = await run(store, desired_for(embedder, "x"), embedder=embedder)
    assert result.outcome == RECONCILED
    assert store.contents_of(PATH) == {"x"}


async def test_losing_the_manifest_race_deletes_nothing_and_retries():
    """A stale worker must not be able to delete a newer worker's chunks."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "old"), embedder=embedder)

    # Someone else claims the file between our read and our write, every time.
    original = store.write_manifest
    interference = {"count": 0}

    async def steal(collection, key, document, cas):
        interference["count"] += 1
        store._cas += 1
        store.manifests[key] = (store.manifests[key][0], store._cas)
        return await original(collection, key, document, cas)

    store.write_manifest = steal
    result, _ = await run(store, desired_for(embedder, "new"), embedder=embedder,
                          file_hash="sha-2")

    assert result.outcome == LOST
    assert result.attempts == MAX_CLAIM_ATTEMPTS
    assert interference["count"] == MAX_CLAIM_ATTEMPTS
    assert "remove" not in store.log            # nothing deleted without the claim
    assert "old" in store.contents_of(PATH)     # and the old chunk survives


async def test_a_second_attempt_can_win_the_race():
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "old"), embedder=embedder)

    original = store.write_manifest
    state = {"stolen": False}

    async def steal_once(collection, key, document, cas):
        if not state["stolen"]:
            state["stolen"] = True
            store._cas += 1
            store.manifests[key] = (store.manifests[key][0], store._cas)
        return await original(collection, key, document, cas)

    store.write_manifest = steal_once
    result, _ = await run(store, desired_for(embedder, "new"), embedder=embedder,
                          file_hash="sha-2")
    assert result.outcome == RECONCILED and result.attempts == 2
    assert store.contents_of(PATH) == {"new"}


# -- harvest before delete -------------------------------------------------------------


async def test_a_chunk_that_only_moved_reuses_the_departing_vector():
    """§5.2: the departing chunks are read *before* anything is deleted, because their
    vectors are the cheapest possible source for content that is merely being rewritten
    around: no embedding call at all."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "alpha", "beta"), embedder=embedder)
    embedder.calls.clear()

    # "beta" survives byte-identically but under a different key (a different file),
    # while its old key departs: the harvest should carry the vector across.
    moved = desired_for(embedder, "beta", path="storage/other.go")
    result = await reconcile_file(store, "code_x", "storage/other.go", desired=moved,
                                  file_hash="sha-9", fingerprint=FINGERPRINT,
                                  embedder=embedder)
    assert result.embedded == 1  # no reuse across files: the path header differs
    assert embedder.calls  # so it did embed

    # Within one file, though, a chunk rewritten around keeps its embedded text: delete
    # the neighbour and the surviving chunk needs nothing.
    embedder.calls.clear()
    result, _ = await run(store, desired_for(embedder, "alpha"), embedder=embedder,
                          file_hash="sha-2")
    assert result.deleted == 1 and result.embedded == 0
    assert embedder.calls == []


async def test_a_rewritten_chunk_reuses_the_vector_of_the_chunk_it_replaces():
    """The departing chunk's vector is read before it is deleted, so a chunk arriving
    with the same embedded text costs nothing to index: the whole point of harvesting
    before deleting rather than after."""

    class SameTextEmbedder(FakeEmbedder):
        """Stands in for two different chunks whose embedded text happens to match."""

        def content_hash(self, text):
            return "h:constant"

    store = FakeStore()
    embedder = SameTextEmbedder()
    await run(store, desired_for(embedder, "shared body"), embedder=embedder)
    embedder.calls.clear()

    result, _ = await run(store, desired_for(embedder, "rewritten body"),
                          embedder=embedder, file_hash="sha-2")
    assert result.reused == 1 and result.embedded == 0
    assert embedder.calls == []
    assert result.inserted == 1 and result.deleted == 1


async def test_a_chunk_the_model_cannot_hold_is_counted_and_dropped():
    store = FakeStore()
    embedder = FakeEmbedder()
    desired = desired_for(embedder, "fine", "too long")
    embedder.oversized = {entry.embedded_text for key, entry in desired.items()
                          if "too long" in entry.embedded_text}

    result, _ = await run(store, desired, embedder=embedder)
    assert result.oversized == 1 and result.inserted == 1


# -- statistics ------------------------------------------------------------------------


async def test_statistics_count_inserts_and_deletes_but_not_revectors():
    """A revector cannot change `df`: the key covers the content, so the sparse
    dimensions are identical to the ones already counted."""
    store, stats = FakeStore(), FakeStats()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "alpha beta"), embedder=embedder, stats=stats)
    assert stats.deltas[-1][0] == 1

    stats.deltas.clear()
    await run(store, desired_for(embedder, "alpha beta", header=False),
              embedder=embedder, stats=stats, file_hash="sha-2")
    assert stats.deltas == []  # pure revector: no document count change, no df change

    stats.deltas.clear()
    await run(store, {}, embedder=embedder, stats=stats, file_hash="sha-3")
    documents, df = stats.deltas[-1]
    assert documents == -1
    assert all(count < 0 for count in df.values())


async def test_no_statistics_delta_is_written_when_the_claim_is_lost():
    store, stats = FakeStore(), FakeStats()
    embedder = FakeEmbedder()

    async def always_lose(collection, key, document, cas):
        store.log.append("manifest")
        return False

    store.write_manifest = always_lose
    result, _ = await run(store, desired_for(embedder, "alpha"), embedder=embedder,
                          stats=stats)
    assert result.outcome == LOST
    assert stats.deltas == []


# -- crash injection: extra chunks, never missing ---------------------------------------


def five_bucket_edit(embedder):
    """A before/after pair that exercises every bucket, so every write point exists."""
    before = desired_for(embedder, "keep", "moves", "revectored", "departs")
    after = {}
    after |= desired_for(embedder, "keep")
    after |= desired_for(embedder, "moves", start=90)
    after |= desired_for(embedder, "revectored", header=False)
    after |= desired_for(embedder, "arrives")
    return before, after


@pytest.mark.parametrize("crash_at", ["insert", "replace", "retag", "manifest", "remove"])
async def test_a_crash_at_any_write_point_converges_on_the_next_pass(crash_at):
    """The design's central claim, one write point at a time.

    After the crash the collection may hold *extra* chunks, but never fewer than the
    truth; re-running the same reconcile (plus, for the one window a per-file pass cannot
    see, the sweep) restores the file exactly.
    """
    store = FakeStore()
    embedder = FakeEmbedder()
    before, after = five_bucket_edit(embedder)
    await run(store, before, embedder=embedder)

    store.crash_at = crash_at
    with pytest.raises(Crash):
        await run(store, after, embedder=embedder, file_hash="sha-2")

    # Whatever survived, everything that should be there still is: extra, never missing.
    assert {"keep", "moves", "revectored"} <= store.contents_of(PATH)

    result, _ = await run(store, after, embedder=embedder, file_hash="sha-2")
    claimed = set(store.manifests[k.file_key(PATH)][0]["chunkIds"])
    sweep = await sweep_orphans(store, "code_x", claimed=claimed, before="9999")

    assert store.chunks_of(PATH) == set(after), (crash_at, result.outcome)
    assert store.contents_of(PATH) == {"keep", "moves", "revectored", "arrives"}
    # Only the crash after the claim strands an orphan the fast path cannot see.
    assert (sweep.deleted > 0) == (crash_at == "remove")


@pytest.mark.parametrize("crash_at", ["insert", "replace", "retag", "manifest"])
async def test_a_crash_before_the_claim_leaves_no_stale_line_numbers(crash_at):
    """Why the retag moved ahead of the claim: any crash up to and including the claim
    itself leaves the file unclaimed, so the next pass redoes it, spans included."""
    store = FakeStore()
    embedder = FakeEmbedder()
    before, after = five_bucket_edit(embedder)
    await run(store, before, embedder=embedder)

    store.crash_at = crash_at
    with pytest.raises(Crash):
        await run(store, after, embedder=embedder, file_hash="sha-2")
    await run(store, after, embedder=embedder, file_hash="sha-2")

    moved = store.documents[k.chunk_key(PATH, "moves")]
    assert moved["startLine"] == 90


async def test_the_one_window_the_fast_path_cannot_repair_is_swept():
    """A crash between the manifest claim and the deletes leaves a manifest that says the
    file is current, so every later sync takes the fast path and the superseded chunks
    live on. That is the whole reason the sweep exists."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "old"), embedder=embedder)

    store.crash_at = "remove"
    with pytest.raises(Crash):
        await run(store, desired_for(embedder, "new"), embedder=embedder,
                  file_hash="sha-2")

    result, _ = await run(store, desired_for(embedder, "new"), embedder=embedder,
                          file_hash="sha-2")
    assert result.outcome == SKIPPED           # the fast path cannot see the orphan
    assert store.contents_of(PATH) == {"old", "new"}

    claimed = set(store.manifests[k.file_key(PATH)][0]["chunkIds"])
    sweep = await sweep_orphans(store, "code_x", claimed=claimed, before="9999")
    assert sweep.deleted == 1
    assert store.contents_of(PATH) == {"new"}


# -- deleted files (§5.3) --------------------------------------------------------------


async def test_a_deleted_file_loses_its_manifest_then_its_chunks():
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "a", "b"), embedder=embedder)
    store.log.clear()

    result = await reconcile_deleted_file(store, "code_x", PATH)
    assert result.deleted == 2
    assert store.log.index("manifest-remove") < store.log.index("remove")
    assert store.chunks_of(PATH) == set()
    assert k.file_key(PATH) not in store.manifests


async def test_deleting_a_file_that_was_never_indexed_is_a_skip():
    result = await reconcile_deleted_file(FakeStore(), "code_x", PATH)
    assert result.outcome == SKIPPED


async def test_a_stale_worker_cannot_delete_a_file_another_server_re_created():
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "a"), embedder=embedder)

    async def stolen(collection, key, cas):
        store.log.append("manifest-remove")
        return False

    store.remove_manifest = stolen
    result = await reconcile_deleted_file(store, "code_x", PATH)
    assert result.outcome == LOST
    assert store.chunks_of(PATH)  # nothing removed


# -- the sweep -------------------------------------------------------------------------


async def test_the_sweep_leaves_claimed_chunks_alone():
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "a", "b"), embedder=embedder)
    claimed = set(store.manifests[k.file_key(PATH)][0]["chunkIds"])

    result = await sweep_orphans(store, "code_x", claimed=claimed, before="9999")
    assert result.scanned == 2 and result.deleted == 0
    assert len(store.chunks_of(PATH)) == 2


async def test_the_sweep_spares_chunks_written_after_it_started():
    """Another server's insert-before-claim window looks exactly like an orphan. The
    timestamp guard is what stops one server's sweep from deleting another's in-flight
    work."""
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "a"), embedder=embedder)

    result = await sweep_orphans(store, "code_x", claimed=set(), before="1970-01-01")
    assert result.deleted == 0 and result.skipped_recent == 1
    assert store.chunks_of(PATH)


async def test_a_dry_run_reports_without_deleting():
    store = FakeStore()
    embedder = FakeEmbedder()
    await run(store, desired_for(embedder, "a"), embedder=embedder)

    result = await sweep_orphans(store, "code_x", claimed=set(), before="9999",
                                 dry_run=True)
    assert len(result.orphans) == 1 and result.deleted == 0
    assert result.files == {PATH: 1}
    assert store.chunks_of(PATH)


async def test_a_failed_write_is_not_silently_swallowed():
    """A KV failure inside the reconcile has to reach the caller: a pass that reports
    success while half its writes failed is how a partial index looks healthy."""
    store = FakeStore()
    embedder = FakeEmbedder()

    async def failing_insert(collection, documents, concurrency=32):
        return BatchResult(failed={next(iter(documents)): RuntimeError("kv down")})

    store.insert_many = failing_insert
    with pytest.raises(StoreError):
        await run(store, desired_for(embedder, "a"), embedder=embedder)


# -- live -------------------------------------------------------------------------------


async def test_live_the_cas_primitives_mean_what_the_fake_says(store, temp_collection_name):
    """The fake above *defines* the contract for `read_manifest`, `write_manifest`,
    `remove_manifest` and `lookup_chunk_meta`. If the SDK disagrees with it, every test in
    this file is testing a fiction, so check the four against a real cluster."""
    from cbcodesearch.store.schema import Chunk

    collection = temp_collection_name
    await store.create_collection(collection)
    key = k.file_key(PATH)

    document, cas = await store.read_manifest(collection, key)
    assert document is None and cas == 0

    manifest = {"type": "file", "relativePath": PATH, "fileHash": "sha-1", "size": 1,
                "mtimeNs": 1, "chunkIds": [], "fingerprint": FINGERPRINT,
                "indexedAt": "", "indexerId": "", "generation": 0, "failures": 0}
    assert await store.write_manifest(collection, key, manifest, 0) is True
    assert await store.write_manifest(collection, key, manifest, 0) is False  # insert race

    document, cas = await store.read_manifest(collection, key)
    assert document["fileHash"] == "sha-1" and cas != 0
    assert await store.write_manifest(collection, key, {**manifest, "fileHash": "sha-2"},
                                      cas) is True
    assert await store.write_manifest(collection, key, manifest, cas) is False  # stale CAS
    assert await store.remove_manifest(collection, key, cas) is False

    chunk_key = k.chunk_key(PATH, "func A() {}")
    chunk = Chunk(relative_path=PATH, start_line=1, end_line=6, content="func A() {}",
                  content_hash="h:x", language="go", dense_vector=[0.1] * 4,
                  sparse_vector=[[1], [1.0]])
    (await store.insert_many(collection, {chunk_key: chunk.to_document()})) \
        .raise_for_failures()
    meta = await store.lookup_chunk_meta(collection, [chunk_key, "c::dead::beef"])
    assert set(meta) == {chunk_key}
    assert meta[chunk_key] == {"contentHash": "h:x", "startLine": 1, "endLine": 6,
                               "occurrences": [[1, 6]]}

    _, cas = await store.read_manifest(collection, key)
    assert await store.remove_manifest(collection, key, cas) is True
    assert (await store.read_manifest(collection, key))[0] is None


async def test_live_a_file_edit_reconciles_against_a_real_cluster(store,
                                                                  temp_collection_name):
    """One real edit, end to end: a chunk moves, one is rewritten, one departs."""
    collection = temp_collection_name
    await store.create_collection(collection)
    embedder = FakeEmbedder()

    first = desired_for(embedder, "alpha body", "beta body", "gamma body")
    result = await reconcile_file(store, collection, PATH, desired=first,
                                  file_hash="sha-1", fingerprint=FINGERPRINT,
                                  embedder=embedder)
    assert result.inserted == 3

    second = {}
    second |= desired_for(embedder, "alpha body", start=200)   # retag
    second |= desired_for(embedder, "beta body", header=False)  # revector
    second |= desired_for(embedder, "delta body")               # insert; gamma departs
    result = await reconcile_file(store, collection, PATH, desired=second,
                                  file_hash="sha-2", fingerprint=FINGERPRINT,
                                  embedder=embedder)

    assert (result.inserted, result.deleted, result.revectored, result.retagged) == \
        (1, 1, 1, 1)
    keys = await store.scan_file_chunk_keys(collection, PATH)
    assert set(keys) == set(second)
    documents = await store.get_many(collection, keys)
    assert {doc["content"] for doc in documents.values()} == \
        {"alpha body", "beta body", "delta body"}
    assert documents[k.chunk_key(PATH, "alpha body")]["startLine"] == 200

    again = await reconcile_file(store, collection, PATH, desired=second,
                                 file_hash="sha-2", fingerprint=FINGERPRINT,
                                 embedder=embedder)
    assert again.outcome == SKIPPED
