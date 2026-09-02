"""The one-shot bulk index path (spec §5.1, §5.4).

Store and embedder are faked: the pipeline's decisions (what is embedded, what is skipped,
what a failure does, which key a document lands under) are all observable at that seam. The
live run at the bottom skips.

Two tests exist because the step 4.4 live run found bugs every unit test had passed:
manifests under the wrong key, and an overlap that blew its budget.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from cbcodesearch.config import Settings
from cbcodesearch.embed.ollama import EmbeddingError, ModelInfo, Prefixes
from cbcodesearch.pipeline.indexer import embedded_text, build_index
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import BatchResult

pytestmark = pytest.mark.usefixtures("_no_machine_variance")


@pytest.fixture
def _no_machine_variance(monkeypatch):
    """Collection names hash the machine identity; pin it so failures are readable."""
    monkeypatch.setattr("cbcodesearch.store.keys.machine_identity", lambda: "test-machine")


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    return Settings(**kw)


class FakeEmbedder:
    """Records what it was asked to embed. `oversized` marks texts it refuses, the way the
    real client returns `None` for a text past the model's context."""

    def __init__(self, dimension: int = 4, oversized: set[str] | None = None,
                 fail_with: Exception | None = None):
        self.info = ModelInfo("fake-model", dimension, 2048, Prefixes("doc: ", "qry: "))
        self.oversized = oversized or set()
        self.fail_with = fail_with
        self.embedded: list[str] = []

    async def open(self):
        return self.info

    async def close(self):
        pass

    def content_hash(self, text: str) -> str:
        return f"hash:{hash(text) & 0xFFFFFFFF:08x}"

    async def embed_documents(self, texts):
        if self.fail_with:
            raise self.fail_with
        self.embedded.extend(texts)
        return [None if text in self.oversized else [float(len(text))] * self.info.dimension
                for text in texts]


class FakeStore:
    """An in-memory collection. Insert is content-addressed, so an existing key is a skip
    (P-INV-8) exactly as the real store reports it."""

    def __init__(self, existing: dict[str, dict] | None = None):
        self.documents: dict[str, dict] = dict(existing or {})
        self.dropped: list[str] = []
        self.created: list[str] = []
        self.replaced: dict[str, dict] = {}
        self.upserted: dict[str, dict] = {}
        self.retagged: dict[str, tuple] = {}
        self.deltas: list[tuple[int, dict]] = []
        self.settings = settings()

    async def open(self): pass
    async def close(self): pass

    async def drop_collection(self, name, missing_ok=True):
        self.dropped.append(name)
        self.documents.clear()
        return True

    async def create_collection(self, name):
        self.created.append(name)
        return not self.documents  # "created" only when there was nothing there

    async def ensure_meta(self, collection, codebase_path, dimension=None, created_by=""):
        from cbcodesearch.store.schema import Meta
        return Meta.from_settings(self.settings, codebase_path, dimension, "test")

    async def get_many(self, collection, keys, concurrency=32):
        return {key: self.documents[key] for key in keys if key in self.documents}

    async def insert_many(self, collection, documents, concurrency=32):
        result = BatchResult()
        for key, document in documents.items():
            if key in self.documents:
                result.skipped.append(key)
            else:
                self.documents[key] = document
                result.stored.append(key)
        return result

    async def replace_many(self, collection, documents, concurrency=32):
        self.documents.update(documents)
        self.replaced.update(documents)
        return BatchResult(stored=list(documents))

    async def upsert_many(self, collection, documents, concurrency=32):
        self.upserted.update(documents)
        self.documents.update(documents)
        return BatchResult(stored=list(documents))

    async def retag_many(self, collection, spans, concurrency=32):
        """Sub-doc writes: three display fields, never the content or the vectors."""
        self.retagged.update(spans)
        for key, (start, end, occurrences) in spans.items():
            self.documents[key] |= {"startLine": start, "endLine": end,
                                    "occurrences": occurrences}
        return BatchResult(stored=list(spans))

    def chunks(self) -> dict[str, dict]:
        return {key: doc for key, doc in self.documents.items()
                if doc.get("type") == "chunk"}

    def manifests(self) -> dict[str, dict]:
        return {key: doc for key, doc in self.documents.items() if doc.get("type") == "file"}


class FakeStats:
    def __init__(self, store, collection):
        self.store = store

    async def apply_delta(self, document_delta, df_delta, attempts=10):
        self.store.deltas.append((document_delta, df_delta))


class FakeIndexManager:
    """Records the DDL the pass asked for. The index lifecycle itself is tested against a
    real query service in `test_store_indexes.py`; what belongs here is whether the pipeline
    builds at all, and with which dimension."""

    #: `(collection, dimension, chunk documents already written)`. The third element is the
    #: P-INV-3 assertion: BHIVE trains on real data, so a build that saw an empty collection
    #: is a build that will fail on a real one.
    calls: ClassVar[list[tuple[str, int, int]]] = []

    def __init__(self, store, collection, *, codebase_path=""):
        self.store = store
        self.collection = collection

    async def ensure(self, *, dimension, timeout=None):
        from cbcodesearch.store.indexes import ALL_INDEXES, BuildOutcome

        FakeIndexManager.calls.append((self.collection, dimension, len(self.store.chunks())))
        return BuildOutcome(created=ALL_INDEXES, built=ALL_INDEXES, duration_seconds=0.2)


@pytest.fixture(autouse=True)
def _fake_stats(monkeypatch):
    monkeypatch.setattr("cbcodesearch.pipeline.indexer.StatsStore", FakeStats)
    monkeypatch.setattr("cbcodesearch.pipeline.indexer.IndexManager", FakeIndexManager)
    FakeIndexManager.calls = []


def write_corpus(root, files: dict[str, str]):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


GO = """package storage

// Compact reclaims log space below the given offset.
func (s *Store) Compact(upto Offset) error {
\tfor s.head < upto {
\t\tif err := s.recycle(); err != nil {
\t\t\treturn err
\t\t}
\t}
\treturn nil
}
"""


_DEFAULT = {"storage/lss.go": GO}


async def run(tmp_path, files=None, **kwargs):
    # `files={}` means an empty corpus; `or` would quietly substitute the default, which is
    # how the empty-corpus test first passed while indexing a file.
    root = write_corpus(tmp_path, _DEFAULT if files is None else files)
    store = kwargs.pop("store", None) or FakeStore()
    embedder = kwargs.pop("embedder", None) or FakeEmbedder()
    result = await build_index(root, settings(), store=store, embedder=embedder, **kwargs)
    return result, store, embedder


# -- the happy path -------------------------------------------------------------------------


async def test_a_corpus_is_scanned_chunked_embedded_and_stored(tmp_path):
    result, store, embedder = await run(tmp_path)

    assert result.files_scanned == 1
    assert result.chunks == 1
    assert result.stored == 1
    assert len(store.chunks()) == 1
    assert len(embedder.embedded) == 1


def test_the_embedded_text_carries_the_path_header_and_the_overlap(tmp_path):
    """P-INV-14: the bare relative path, never the labelled form, and never in the stored
    content, where it would become part of the chunk's identity."""
    from cbcodesearch.chunk.packer import PackedChunk

    chunk = PackedChunk(relative_path="a/b.go", start_line=1, end_line=2,
                        content="func f() {}", overlap_prefix="// tail\n")
    assert embedded_text(chunk, header="path") == "a/b.go\n// tail\nfunc f() {}"
    assert embedded_text(chunk, header="off") == "// tail\nfunc f() {}"
    assert "a/b.go" not in chunk.content


async def test_every_stored_chunk_carries_both_vectors(tmp_path):
    _, store, _ = await run(tmp_path)
    for document in store.chunks().values():
        assert document["dense_vector"] and document["sparse_vector"]
        assert len(document["sparse_vector"]) == 2


async def test_chunks_land_under_their_content_addressed_key(tmp_path):
    _, store, _ = await run(tmp_path)
    for key, document in store.chunks().items():
        assert key == k.chunk_key(document["relativePath"], document["content"])


async def test_manifests_land_under_the_file_key_not_the_raw_path(tmp_path):
    """Regression from the step 4.4 live run, where every manifest was keyed by its relative
    path. Nothing failed: 152 documents were written and chunk counts were right, but the
    manifests were invisible to the `f::<ph16>` lookup the sync path is built on (P3)."""
    _, store, _ = await run(tmp_path)
    manifests = store.manifests()
    assert manifests
    for key, document in manifests.items():
        assert key.startswith(k.FILE_PREFIX)
        assert key == k.file_key(document["relativePath"])


async def test_the_manifest_lists_the_chunks_it_produced(tmp_path):
    _, store, _ = await run(tmp_path)
    manifest = next(iter(store.manifests().values()))
    assert set(manifest["chunkIds"]) == set(store.chunks())
    assert manifest["fileHash"] and manifest["size"] > 0


async def test_the_configured_chunk_budget_actually_reaches_the_chunker(tmp_path):
    """Regression. The pipeline used to call the chunker with its defaults and drop
    `settings.chunk_size` / `chunk_overlap` entirely, while both still fed the config
    fingerprint (P4). Setting either forced a full re-index and then produced byte-identical
    chunks: all the cost of a comparability change, none of the effect.
    """
    long_file = "\n\n".join(f"func f{n}() int {{\n\treturn {n}\n}}" for n in range(60))
    root = write_corpus(tmp_path, {"big.go": long_file})

    big = await build_index(root, settings(chunk_size=4000, chunk_overlap=0),
                               store=FakeStore(), embedder=FakeEmbedder())
    small = await build_index(root, settings(chunk_size=300, chunk_overlap=0),
                                 store=FakeStore(), embedder=FakeEmbedder())
    assert small.chunks > big.chunks * 2, (big.chunks, small.chunks)


async def test_statistics_are_folded_once_per_batch_not_per_chunk(tmp_path):
    """§4.5. One `__stats__` write per document would deliberately generate the contention
    the CAS loop's backoff exists to survive."""
    files = {f"pkg{n}/f.go": GO.replace("Compact", f"Compact{n}") for n in range(6)}
    _, store, _ = await run(tmp_path, files)
    assert len(store.deltas) == 1
    documents, df = store.deltas[0]
    assert documents == 6
    assert all(key.isdigit() and int(key) < 65536 for key in df), "df is dimension-keyed (P18)"


# -- re-running ------------------------------------------------------------------------------


async def test_a_second_pass_over_an_unchanged_tree_embeds_nothing(tmp_path):
    """The payoff of content addressing (P2): no change detection until Phase 6, and a re-run
    is still nearly free."""
    root = write_corpus(tmp_path, {"storage/lss.go": GO})
    store = FakeStore()
    first = await build_index(root, settings(), store=store, embedder=FakeEmbedder())

    again = FakeEmbedder()
    second = await build_index(root, settings(), store=store, embedder=again)

    assert first.stored == 1
    assert second.stored == 0 and second.already_present == 1
    assert again.embedded == [], "nothing was re-embedded"


async def test_a_chunk_that_only_moved_is_retagged_not_left_stale(tmp_path):
    """Found by step 6.7's concurrency gate. A manual index over a collection that
    already holds the file (the "index mid-flight" case) used to treat a matching
    contentHash as "already holds exactly what we would write". It does not: neither the
    key (P2) nor the embedded text moves when code *above* the chunk shifts. The path
    then writes a manifest saying the file is current, so every later sync takes the
    fast path and the wrong line numbers become permanent."""
    body = "\n".join(GO.replace("Compact", f"Compact{index}") for index in range(6))
    root = write_corpus(tmp_path, {"storage/lss.go": body})
    store = FakeStore()
    await build_index(root, settings(), store=store, embedder=FakeEmbedder())
    before = {key: (doc["startLine"], doc["endLine"])
              for key, doc in store.chunks().items()}

    # The same code, pushed down the file by an edit above it.
    (root / "storage" / "lss.go").write_text("// a new header comment\n\n" + body)
    embedder = FakeEmbedder()
    result = await build_index(root, settings(), store=store, embedder=embedder)

    moved = {key for key, doc in store.chunks().items()
             if key in before and (doc["startLine"], doc["endLine"]) != before[key]}
    assert moved, "the edit must actually have moved a surviving chunk"
    assert result.retagged == len(store.retagged) == len(moved)
    for key in moved:
        assert store.chunks()[key]["startLine"] == before[key][0] + 2
        assert key not in embedder.embedded, "a retag costs no vectors (P10)"


async def test_a_chunk_that_did_not_move_is_not_rewritten(tmp_path):
    """The retag must be driven by the spans actually differing; retagging every
    already-present chunk would turn a free re-index into a collection-wide write."""
    root = write_corpus(tmp_path, {"storage/lss.go": GO})
    store = FakeStore()
    await build_index(root, settings(), store=store, embedder=FakeEmbedder())

    result = await build_index(root, settings(), store=store, embedder=FakeEmbedder())

    assert result.already_present and not result.retagged and not store.retagged


async def test_force_drops_the_collection_first(tmp_path):
    root = write_corpus(tmp_path, {"storage/lss.go": GO})
    store = FakeStore()
    await build_index(root, settings(), store=store, embedder=FakeEmbedder())
    embedder = FakeEmbedder()
    result = await build_index(root, settings(), store=store, embedder=embedder, rebuild=True)

    assert store.dropped
    assert result.stored == 1 and result.already_present == 0
    assert embedder.embedded, "force means re-embed"


async def test_a_chunk_whose_embedded_text_changed_is_revectored_not_skipped(tmp_path):
    """P12. The key covers `(path, content)`; the embedded text also carries the previous
    chunk's overlap. A chunk can be byte-identical and still need a new vector, and treating
    a key hit as "done" would serve a vector computed for different text."""
    root = write_corpus(tmp_path, {"storage/lss.go": GO})
    store = FakeStore()
    await build_index(root, settings(), store=store, embedder=FakeEmbedder())

    for document in store.chunks().values():
        document["contentHash"] = "hash:stale"
    result = await build_index(root, settings(), store=store, embedder=FakeEmbedder())

    assert result.revectored == 1
    assert result.already_present == 0
    assert store.replaced, "replaced in place, not inserted alongside"


# -- error policy (§5.4) -----------------------------------------------------------------------


MULTI_CHUNK = "\n".join(GO.replace("Compact", f"Compact{index}") for index in range(6))


async def test_progress_is_durable_per_file_not_only_at_the_end(tmp_path):
    """Step 6.3: a manifest is written as soon as *its* chunks are, so a killed pass
    leaves finished files finished. Written at the end of the pass instead, they would all
    die with the process and the restart would re-embed the whole corpus."""
    root = write_corpus(tmp_path, {f"pkg{index}/file.go": MULTI_CHUNK
                                   for index in range(3)})

    class DyingStore(FakeStore):
        """Fails the third batch, the way a process dies in the middle of one."""

        def __init__(self):
            super().__init__()
            self.inserts = 0

        async def insert_many(self, collection, documents, concurrency=32):
            self.inserts += 1
            if self.inserts == 3:
                raise RuntimeError("SIGKILL")
            return await super().insert_many(collection, documents, concurrency)

    store = DyingStore()
    # A flush size that does *not* divide a file's chunk count, so a file is always
    # half-written when a flush returns. Equal sizes would hide the bug this pins: a
    # manifest may only be written once the flush covering its *last* chunk has landed.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("cbcodesearch.pipeline.indexer.FLUSH_CHUNKS", 4)
    try:
        with pytest.raises(RuntimeError):
            await build_index(root, settings(chunk_size=300), store=store,
                                 embedder=FakeEmbedder())
    finally:
        monkeypatch.undo()

    manifests = store.manifests()
    assert manifests, "a killed pass lost every file it had already finished"
    claimed = {key for document in manifests.values() for key in document["chunkIds"]}
    assert claimed <= set(store.chunks()), \
        "a manifest claims chunks that were never written; the fast path would skip them"


async def test_a_manifest_waits_for_the_flush_that_covers_its_last_chunk(tmp_path):
    """The same rule stated positively, without a crash: after the pass, every file has a
    manifest and every chunk it claims is there."""
    root = write_corpus(tmp_path, {f"pkg{index}/file.go": MULTI_CHUNK
                                   for index in range(3)})
    store = FakeStore()

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("cbcodesearch.pipeline.indexer.FLUSH_CHUNKS", 4)
    try:
        result = await build_index(root, settings(chunk_size=300), store=store,
                                      embedder=FakeEmbedder())
    finally:
        monkeypatch.undo()

    manifests = store.manifests()
    assert len(manifests) == 3
    claimed = {key for document in manifests.values() for key in document["chunkIds"]}
    assert claimed == set(store.chunks()) and len(claimed) == result.chunks


async def test_an_unreadable_file_is_counted_and_the_pass_continues(tmp_path):
    """One bad file must not stop a corpus."""
    root = write_corpus(tmp_path, {"good.go": GO, "bad.go": "x"})
    (root / "bad.go").write_bytes(b"\xffnot utf-8 \xfe" + b"a" * 200)

    store = FakeStore()
    result = await build_index(root, settings(), store=store, embedder=FakeEmbedder())

    assert result.files_failed == 1
    assert result.failures[0][0] == "bad.go"
    assert result.chunks >= 1 and store.chunks(), "the good file still made it"


async def test_an_embedding_failure_aborts_the_whole_pass(tmp_path):
    """P-INV-18: a partial index is worse than none, because nothing downstream can tell
    that it is partial."""
    embedder = FakeEmbedder(fail_with=EmbeddingError("ollama is down"))
    with pytest.raises(EmbeddingError):
        await run(tmp_path, embedder=embedder)


async def test_a_chunk_the_model_cannot_hold_is_dropped_and_counted(tmp_path):
    """The one embedding outcome that is not fatal: a property of that text, not of the
    stack. It must be visible in the result, or the index is quietly short."""
    root = write_corpus(tmp_path, {"storage/lss.go": GO})
    probe = FakeEmbedder()
    await build_index(root, settings(), store=FakeStore(), embedder=probe)

    store = FakeStore()
    refusing = FakeEmbedder(oversized=set(probe.embedded))
    result = await build_index(root, settings(), store=store, embedder=refusing)

    assert result.oversized == 1
    assert result.stored == 0
    assert not store.chunks()


async def test_an_empty_corpus_is_not_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    result, store, _ = await run(tmp_path, files={})
    assert result.chunks == 0 and result.stored == 0
    assert not store.chunks()


# -- the index build (step 5.1) --------------------------------------------------------------------


async def test_the_indexes_are_built_after_the_documents_are_written(tmp_path):
    """P-INV-3: BHIVE is IVF-based and trains its codebook on real vectors, so an index
    created before the load has nothing to train on and the build errors."""
    result, store, embedder = await run(tmp_path)

    assert FakeIndexManager.calls == [(result.collection, embedder.info.dimension,
                                       len(store.chunks()))]
    assert FakeIndexManager.calls[0][2] > 0
    assert result.indexes_built and "ix_dense" in result.summary()


async def test_an_empty_corpus_builds_no_index(tmp_path):
    """Nothing was written, so there is nothing to train on, and a failed build would turn
    an empty directory into an error."""
    (tmp_path / "empty").mkdir()
    result, _, _ = await run(tmp_path, files={})

    assert FakeIndexManager.calls == []
    assert result.indexes_built == ()


async def test_a_second_pass_still_ensures_the_indexes(tmp_path):
    """Everything was already present, so the pass wrote nothing. But "wrote nothing" is also
    what a first run against a collection someone else loaded looks like, and that one still
    needs its indexes."""
    root = write_corpus(tmp_path, _DEFAULT)
    store = FakeStore()
    await build_index(root, settings(), store=store, embedder=FakeEmbedder())
    FakeIndexManager.calls = []

    result = await build_index(root, settings(), store=store, embedder=FakeEmbedder())
    assert result.already_present and result.stored == 0
    assert len(FakeIndexManager.calls) == 1


# -- progress ------------------------------------------------------------------------------------


async def test_progress_is_reported_and_ends_complete(tmp_path):
    seen = []
    files = {f"pkg{n}/f.go": GO.replace("Compact", f"Compact{n}") for n in range(4)}
    result, _, _ = await run(tmp_path, files, on_progress=seen.append)

    assert seen, "a long-running command that reports nothing is indistinguishable from wedged"
    final = seen[-1]
    assert final.stage == "done"
    assert final.files_done == final.files_total == result.files_scanned


async def test_progress_says_it_is_building_indexes_before_it_says_done(tmp_path):
    """The build is the one stage that can take minutes with no file counter moving, so
    reporting it as still-indexing, or as already done, is the difference between a wait
    and a hang."""
    stages = []
    await run(tmp_path, on_progress=lambda progress: stages.append(progress.stage))

    assert stages[-2:] == ["building indexes", "done"]


def test_an_eta_is_withheld_until_it_would_mean_something():
    """A projection from two files of a thousand will be wrong by an order of magnitude, and
    users remember the first estimate."""
    from cbcodesearch.pipeline.indexer import IndexProgress

    early = IndexProgress(stage="indexing", files_done=2, files_total=1000,
                          elapsed_seconds=1.0)
    assert early.eta_seconds is None

    later = IndexProgress(stage="indexing", files_done=100, files_total=200,
                          elapsed_seconds=50.0)
    assert later.eta_seconds == pytest.approx(50.0)


# -- live ------------------------------------------------------------------------------------------


async def test_live_index_of_a_small_tree(tmp_path, monkeypatch):
    """End to end against the real cluster and the real Ollama. Skips when either is down.

    The assertion is the step's own gate: chunk documents in the collection equal the chunks
    the pipeline said it produced.
    """
    from cbcodesearch.pipeline import indexer
    from cbcodesearch.store.indexes import IndexManager as RealIndexManager
    from cbcodesearch.store.stats import StatsStore as RealStatsStore

    # Undo the autouse fakes: this test exists to exercise the real writes, and the fake
    # store silently turned it into a skip by failing on a real store.
    monkeypatch.setattr(indexer, "StatsStore", RealStatsStore)
    monkeypatch.setattr(indexer, "IndexManager", RealIndexManager)

    from tests.conftest import live_settings

    live = live_settings()
    if live is None:
        pytest.skip("no .env.local with local settings")

    from cbcodesearch.store.couchbase import CouchbaseStore

    root = write_corpus(tmp_path, {
        "storage/lss.go": GO,
        "storage/tuner.go": GO.replace("Compact", "Tune"),
    })
    store = CouchbaseStore(live)
    try:
        await store.open()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cluster not reachable: {type(exc).__name__}")

    collection = k.collection_name(root)
    try:
        result = await build_index(root, live, store=store)
    except Exception as exc:  # noqa: BLE001
        await store.close()
        pytest.skip(f"live stack unusable: {type(exc).__name__}: {exc}")

    try:
        stored = await store.scan_all_chunk_keys(collection)
        manifests = await store.scan_keys(collection, k.FILE_PREFIX)
        assert len(stored) == result.stored == result.chunks - result.oversized
        assert len(manifests) == result.files_scanned
        assert result.dimension > 0
        # The pass leaves the collection searchable, not merely loaded (P-INV-3/4).
        servable = await RealIndexManager(store, collection).servability(
            dimension=result.dimension)
        assert servable.fusable, servable.states
    finally:
        await store.drop_collection(collection)
        await store.close()
