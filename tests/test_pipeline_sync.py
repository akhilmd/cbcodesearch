"""The incremental sync (spec §5.1, §5.3, §4.6, step 6.3).

These run the *real* scan, tree-sitter chunker and Merkle diff against a temporary
directory, with only Couchbase and Ollama faked. The things most likely to be wrong are
the seams (does the diff hand the reconcile the right paths, does the manifest fast path
fire on a resumed pass, is a deletion the tree never saw still found), and a fake chunker
would hide every one of them.

The claims most of the file tests:

- an idle sync reads no file bytes and does not touch the embedder at all;
- a killed pass leaves durable per-file progress, so the next one converges without
  re-embedding what the first one finished;
- a deletion is found even when the Merkle snapshot never recorded the file (P26);
- the snapshot write is skipped when the tree did not move, and *not* skipped when a
  file was touched, because that new mtime is what stops the next sync re-reading it.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from cbcodesearch.config import Settings
from cbcodesearch.pipeline import sync as sync_module
from cbcodesearch.pipeline.sync import SyncResult, sync_codebase
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import BatchResult, NotIndexed
from cbcodesearch.store.schema import Meta

FINGERPRINT = "cfg:test"


def settings(**overrides) -> Settings:
    base = {"connection_string": "couchbase://localhost", "bucket": "cbcodesearch",
            "chunk_size": 400, "chunk_overlap": 0, "full_hash_every_n_syncs": 20}
    return Settings(**{**base, **overrides})


class Crash(RuntimeError):
    """A stand-in for SIGKILL at an exact point in the pass."""


class FakeEmbedder:
    """Counts what it was asked to embed: the number the whole design is minimising."""

    def __init__(self):
        self.calls: list[list[str]] = []
        self.opened = 0
        self.crash_after: int | None = None

    async def open(self):
        self.opened += 1
        return self.info

    @property
    def info(self):
        class Info:
            dimension = 4
        return Info()

    def content_hash(self, text: str) -> str:
        return f"h:{hash(text)}"

    async def embed_documents(self, texts):
        texts = list(texts)
        if self.crash_after is not None:
            if self.crash_after <= 0:
                raise Crash("embedder")
            self.crash_after -= 1
        self.calls.append(texts)
        return [[float(len(text))] * 4 for text in texts]

    @property
    def embedded(self) -> int:
        return sum(len(call) for call in self.calls)

    async def close(self):
        pass


class FakeStore:
    """One in-memory collection with a CAS, an operation log and a crash hook."""

    def __init__(self, *, meta: Meta | None = None):
        self.documents: dict[str, dict] = {}
        self.cas: dict[str, int] = {}
        self.log: list[str] = []
        self.crash_at: str | None = None
        self.meta = meta
        self._next_cas = 100
        self.settings = settings()

    # -- the crash hook ----------------------------------------------------------------

    def _record(self, operation: str) -> None:
        self.log.append(operation)
        if self.crash_at == operation:
            self.crash_at = None
            raise Crash(operation)

    def _store(self, key: str, document: dict) -> None:
        self._next_cas += 1
        self.documents[key] = dict(document)
        self.cas[key] = self._next_cas

    # -- meta --------------------------------------------------------------------------

    async def require_compatible_meta(self, collection, codebase_path, dimension=None):
        if self.meta is None:
            raise NotIndexed(codebase_path)
        return self.meta

    # -- single documents --------------------------------------------------------------

    async def read_document(self, collection, key):
        document = self.documents.get(key)
        return (dict(document) if document else None), self.cas.get(key, 0)

    async def write_document(self, collection, key, document, cas):
        self._record(f"write:{key}" if k.is_system_key(key) else "manifest")
        if self.cas.get(key, 0) != cas:
            return False
        self._store(key, document)
        return True

    async def patch_document(self, collection, key, fields):
        self._record(f"patch:{key}")
        if key not in self.documents:
            return False
        self.documents[key].update(fields)
        return True

    read_manifest = read_document
    write_manifest = write_document

    async def remove_manifest(self, collection, key, cas):
        self._record("manifest-remove")
        if self.cas.get(key, 0) != cas:
            return False
        del self.documents[key], self.cas[key]
        return True

    # -- batches -----------------------------------------------------------------------

    async def get_many(self, collection, keys, concurrency=32):
        return {key: dict(self.documents[key]) for key in keys if key in self.documents}

    async def insert_many(self, collection, documents, concurrency=32):
        self._record("insert")
        result = BatchResult()
        for key, document in documents.items():
            if key in self.documents:
                result.skipped.append(key)
            else:
                self._store(key, document)
                result.stored.append(key)
        return result

    async def replace_many(self, collection, documents, concurrency=32):
        self._record("replace")
        for key, document in documents.items():
            self._store(key, document)
        return BatchResult(stored=list(documents))

    async def upsert_many(self, collection, documents, concurrency=32):
        self._record("upsert")
        for key, document in documents.items():
            self._store(key, document)
        return BatchResult(stored=list(documents))

    async def remove_many(self, collection, keys, concurrency=32):
        self._record("remove")
        keys = list(keys)
        for key in keys:
            self.documents.pop(key, None)
            self.cas.pop(key, None)
        return BatchResult(stored=keys)

    async def retag_many(self, collection, spans, concurrency=32):
        self._record("retag")
        for key, (start, end, occurrences) in spans.items():
            self.documents[key].update(startLine=start, endLine=end,
                                       occurrences=occurrences)
        return BatchResult(stored=list(spans))

    async def lookup_chunk_meta(self, collection, keys, concurrency=32):
        return {key: {field: self.documents[key][field]
                      for field in ("contentHash", "startLine", "endLine", "occurrences")}
                for key in keys if key in self.documents}

    # -- scans -------------------------------------------------------------------------

    async def scan_keys(self, collection, prefix, **_):
        return sorted(key for key in self.documents if key.startswith(prefix))

    async def scan_file_chunk_keys(self, collection, relative_path, **_):
        return await self.scan_keys(collection, k.chunk_key_prefix(relative_path))

    async def scan_all_chunk_keys(self, collection, **_):
        return await self.scan_keys(collection, k.CHUNK_PREFIX)

    # -- assertions ---------------------------------------------------------------------

    def chunks(self) -> dict[str, dict]:
        return {key: document for key, document in self.documents.items()
                if key.startswith(k.CHUNK_PREFIX)}

    def manifests(self) -> dict[str, dict]:
        return {document["relativePath"]: document
                for key, document in self.documents.items()
                if key.startswith(k.FILE_PREFIX)}

    def chunks_of(self, relative_path: str) -> set[str]:
        prefix = k.chunk_key_prefix(relative_path)
        return {key for key in self.documents if key.startswith(prefix)}

    def contents_of(self, relative_path: str) -> set[str]:
        return {self.documents[key]["content"] for key in self.chunks_of(relative_path)}

    @property
    def sync_state(self) -> dict | None:
        return self.documents.get(k.SYNC_KEY)


class FakeStats:
    def __init__(self, store, collection):
        self.store = store

    async def apply_delta(self, document_delta, df_delta, attempts=10):
        return None


class FakeIndexManager:
    """Records the DDL a sync asked for. The lifecycle itself is tested against a real
    query service in `test_store_indexes.py`."""

    calls: ClassVar[list[tuple[str, int]]] = []

    def __init__(self, store, collection, *, codebase_path=""):
        self.collection = collection

    async def ensure(self, *, dimension, timeout=None):
        FakeIndexManager.calls.append((self.collection, dimension))

        class Outcome:
            built = ()
            duration_seconds = 0.0
        return Outcome()


@pytest.fixture(autouse=True)
def _fake_stats(monkeypatch):
    """`__stats__` has its own CAS-composition tests; here it would only be noise, and the
    index DDL needs a live query service to mean anything."""
    monkeypatch.setattr(sync_module, "StatsStore", FakeStats)
    monkeypatch.setattr(sync_module, "IndexManager", FakeIndexManager)
    FakeIndexManager.calls = []


def go_file(package: str, name: str, body: str) -> str:
    """Long enough to exceed MIN_CHUNK_CHARS, which a two-line function would not."""
    return (f"package {package}\n\n"
            f"// {name} is part of the fixture corpus for the sync tests. It exists to be\n"
            f"// long enough that the packer keeps it rather than dropping it as a\n"
            f"// degenerate chunk, and short enough to read in a failure message.\n"
            f"func {name}(input []byte) error {{\n"
            f"\t{body}\n"
            f"\treturn nil\n"
            f"}}\n")


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "lss.go").write_text(go_file("store", "Append", "_ = input"))
    (tmp_path / "store" / "page.go").write_text(go_file("store", "Split", "_ = input"))
    (tmp_path / "main.go").write_text(go_file("main", "Run", "println(1)"))
    return tmp_path


def store_for() -> FakeStore:
    return FakeStore(meta=Meta(codebase_path="/x", embedding={"dimension": 4},
                               chunking={}, sparse={}, fingerprint=FINGERPRINT))


async def run(root, store, embedder=None, *, config=None, **kwargs) -> SyncResult:
    embedder = embedder or FakeEmbedder()
    return await sync_codebase(root, config or settings(), store=store,
                               embedder=embedder, **kwargs)


async def seed(corpus, store, embedder=None, **kwargs) -> SyncResult:
    """A first sync over an empty collection: everything is an add."""
    return await run(corpus, store, embedder, **kwargs)


# -- the first pass ----------------------------------------------------------------------


async def test_the_first_sync_of_an_unindexed_codebase_writes_every_file(corpus):
    store = store_for()
    embedder = FakeEmbedder()
    result = await seed(corpus, store, embedder)

    assert result.files_scanned == 3
    assert result.files_added == 3
    assert result.files_reconciled == 3
    assert result.inserted == len(store.chunks()) > 0
    assert set(store.manifests()) == {"main.go", "store/lss.go", "store/page.go"}
    assert embedder.embedded == result.embedded == result.inserted


async def test_a_codebase_that_was_never_indexed_is_refused_before_anything_is_read(corpus):
    """P4/§5.4: no `__meta__` means no collection, and the remedy is `index`, not a sync
    that would write chunks into a collection with no configuration recorded."""
    store = FakeStore(meta=None)
    with pytest.raises(NotIndexed):
        await run(corpus, store)
    assert not store.documents


# -- the idle pass, which is the one that runs all day ------------------------------------


async def test_an_unchanged_codebase_reads_no_file_bytes_and_no_model(corpus):
    store = store_for()
    await seed(corpus, store)

    embedder = FakeEmbedder()
    result = await run(corpus, store, embedder)

    assert result.files_hashed == 0, "the Merkle short-circuit read a file for nothing"
    assert not result.changed
    assert embedder.opened == 0 and embedder.embedded == 0
    assert result.summary().startswith("nothing changed")


async def test_an_idle_sync_patches_the_counters_instead_of_rewriting_the_tree(corpus):
    """R7: the snapshot carries the whole Merkle tree, and rewriting megabytes every five
    minutes to bump an integer is the write this avoids."""
    store = store_for()
    await seed(corpus, store)
    store.log.clear()

    await run(corpus, store)

    assert f"patch:{k.SYNC_KEY}" in store.log
    assert f"write:{k.SYNC_KEY}" not in store.log


async def test_the_full_hash_counter_advances_on_every_pass(corpus):
    store = store_for()
    # The first sync has no snapshot to compare against, so it hashes everything and
    # leaves the counter at zero, the same state a full-hash pass leaves.
    await seed(corpus, store)
    assert store.sync_state["fullHashCounter"] == 0
    for expected in (1, 2, 3):
        await run(corpus, store)
        assert store.sync_state["fullHashCounter"] == expected


# -- changes ------------------------------------------------------------------------------


async def test_an_edited_file_is_the_only_one_reconciled(corpus):
    store = store_for()
    await seed(corpus, store)
    before = dict(store.chunks())

    (corpus / "main.go").write_text(go_file("main", "Run", "println(2)"))
    embedder = FakeEmbedder()
    result = await run(corpus, store, embedder)

    assert result.files_modified == 1 and result.files_added == 0
    assert result.files_hashed == 1, "files whose stat did not move were read anyway"
    assert result.inserted and result.deleted
    assert store.chunks_of("store/lss.go") == {key for key in before
                                               if key in store.chunks_of("store/lss.go")}
    assert "println(2)" in "".join(store.contents_of("main.go"))


async def test_a_new_file_is_added_without_touching_the_others(corpus):
    store = store_for()
    await seed(corpus, store)
    chunks_before = set(store.chunks())

    (corpus / "store" / "wal.go").write_text(go_file("store", "Flush", "_ = input"))
    result = await run(corpus, store)

    assert result.files_added == 1 and result.files_modified == 0
    assert set(store.chunks()) > chunks_before
    assert "store/wal.go" in store.manifests()


async def test_a_deleted_file_loses_its_chunks_and_its_manifest(corpus):
    store = store_for()
    await seed(corpus, store)

    (corpus / "store" / "page.go").unlink()
    result = await run(corpus, store)

    assert result.files_removed == 1
    assert result.deleted > 0
    assert not store.chunks_of("store/page.go")
    assert "store/page.go" not in store.manifests()


async def test_deleting_a_file_needs_no_embedder(corpus):
    """A pass that only removes should not require Ollama to be up at all."""
    store = store_for()
    await seed(corpus, store)

    (corpus / "main.go").unlink()
    embedder = FakeEmbedder()
    await run(corpus, store, embedder)

    assert embedder.opened == 0 and embedder.embedded == 0


async def test_a_rename_adds_before_it_removes(corpus):
    """§5.2's insert-before-delete, across files: a search in the window sees the file
    under both names, never under neither."""
    store = store_for()
    await seed(corpus, store)
    store.log.clear()

    (corpus / "main.go").rename(corpus / "cmd.go")
    result = await run(corpus, store)

    assert result.files_added == 1 and result.files_removed == 1
    assert store.chunks_of("cmd.go") and not store.chunks_of("main.go")
    assert store.log.index("insert") < store.log.index("manifest-remove")


async def test_a_file_restored_to_its_previous_bytes_reports_nothing(corpus):
    """P25: the tree hashes content, so a `cp -p`-style touch is read once, found equal,
    and reported as no change at all."""
    store = store_for()
    await seed(corpus, store)
    original = (corpus / "main.go").read_text()

    (corpus / "main.go").write_text("package main // briefly something else\n")
    (corpus / "main.go").write_text(original)
    result = await run(corpus, store)

    assert result.files_hashed == 1, "the touched file was not re-read"
    assert not result.changed


async def test_a_touched_file_persists_its_new_stat_so_the_next_sync_skips_it(corpus):
    """The root hash alone is not enough to decide the snapshot is current: if the new
    mtime is never written, the file is re-read on every sync from now on."""
    store = store_for()
    await seed(corpus, store)
    original = (corpus / "main.go").read_text()
    (corpus / "main.go").write_text("package main // briefly something else\n")
    (corpus / "main.go").write_text(original)

    await run(corpus, store)
    result = await run(corpus, store)

    assert result.files_hashed == 0


# -- the manifest fast path, and resumability ---------------------------------------------


async def test_a_file_the_diff_hands_over_but_the_manifest_already_covers_is_skipped(corpus):
    """The diff is an accelerator, not the authority. When the snapshot is lost, every
    file is 'added', and the manifest is what stops that becoming a re-embed."""
    store = store_for()
    await seed(corpus, store)
    del store.documents[k.SYNC_KEY]  # the snapshot is deleted; the manifests are not

    embedder = FakeEmbedder()
    result = await run(corpus, store, embedder)

    assert result.files_added == 3
    assert result.files_current == 3
    assert embedder.embedded == 0
    assert not result.changed


async def test_a_pass_killed_mid_way_leaves_the_finished_files_durable(corpus):
    """The resumability claim (§5.2, property 4), at unit scale: kill the pass during the
    second file's embedding, and the first file's manifest is still there afterwards."""
    store = store_for()
    embedder = FakeEmbedder()
    embedder.crash_after = 1  # one file's worth of chunks, then die

    with pytest.raises(Crash):
        await seed(corpus, store, embedder)

    assert len(store.manifests()) == 1, "a killed pass lost work it had finished"


async def test_the_restart_after_a_kill_converges_without_re_embedding(corpus):
    store = store_for()
    embedder = FakeEmbedder()
    embedder.crash_after = 1
    with pytest.raises(Crash):
        await seed(corpus, store, embedder)
    done = len(store.manifests())

    resumed = FakeEmbedder()
    result = await run(corpus, store, resumed)

    assert len(store.manifests()) == 3
    assert result.files_current == done, "a finished file was embedded a second time"
    assert resumed.embedded < embedder.embedded + resumed.embedded


async def test_a_kill_between_the_chunks_and_the_manifest_redoes_only_that_file(corpus):
    """The safe direction: chunks with no manifest are re-derived, and the content
    addressing means the second attempt writes nothing new."""
    store = store_for()
    await seed(corpus, store)
    (corpus / "main.go").write_text(go_file("main", "Run", "println(9)"))

    store.crash_at = "manifest"
    with pytest.raises(Crash):
        await run(corpus, store)

    result = await run(corpus, store)
    assert result.files_modified == 1
    assert "println(9)" in "".join(store.contents_of("main.go"))
    assert not any("println(1)" in content for content in store.contents_of("main.go"))


# -- P26: what the tree cannot see --------------------------------------------------------


async def test_a_deletion_the_snapshot_never_saw_is_found_by_the_full_hash_pass(corpus):
    """The case `build_index` leaves behind: it writes manifests but no Merkle tree, so a
    file deleted before the first sync is invisible to the diff forever."""
    store = store_for()
    await seed(corpus, store)
    del store.documents[k.SYNC_KEY]
    (corpus / "store" / "page.go").unlink()

    result = await run(corpus, store)

    assert result.full_hash, "a missing snapshot must force the manifest reconciliation"
    assert result.manifests_removed == 1
    assert "store/page.go" not in store.manifests()
    assert not store.chunks_of("store/page.go")


async def test_an_empty_scan_does_not_delete_the_whole_index(corpus):
    """An unmounted volume, a moved checkout or a failed enumerator all look like 'the
    corpus is empty'. Believing it would delete every manifest in one pass."""
    store = store_for()
    await seed(corpus, store)
    for path in corpus.rglob("*.go"):
        path.unlink()
    (corpus / "store").rmdir()

    result = await run(corpus, store, rehash=True)

    assert result.manifests_removed == 0
    assert len(store.manifests()) == 3


async def test_the_ordinary_pass_does_not_pay_for_the_manifest_reconciliation(corpus):
    store = store_for()
    await seed(corpus, store)
    (corpus / "store" / "page.go").unlink()

    result = await run(corpus, store, sweep=False)

    assert result.manifests_removed == 0
    assert result.files_removed == 1, "the tree still finds the common case for free"


async def test_the_full_hash_pass_sweeps_chunks_no_manifest_claims(corpus):
    """The crash window §5.2 cannot repair per-file: a manifest that says the file is
    current, over chunks that were superseded."""
    store = store_for()
    await seed(corpus, store)
    orphan = k.chunk_key("store/lss.go", "orphaned by a crash")
    store.documents[orphan] = {"type": "chunk", "relativePath": "store/lss.go",
                               "content": "orphaned by a crash", "indexedAt": "2000-01-01"}

    result = await run(corpus, store, rehash=True)

    assert result.orphans_swept == 1
    assert orphan not in store.documents


async def test_the_sweep_leaves_chunks_another_server_has_just_written(corpus):
    """A chunk younger than this pass may belong to another server's own
    insert-then-claim window; deleting it would be the one thing that loses data."""
    store = store_for()
    await seed(corpus, store)
    orphan = k.chunk_key("store/lss.go", "another server is mid-write")
    store.documents[orphan] = {"type": "chunk", "relativePath": "store/lss.go",
                               "content": "x", "indexedAt": "2999-01-01"}

    result = await run(corpus, store, rehash=True)

    assert result.orphans_swept == 0
    assert orphan in store.documents


# -- the full-hash sweep ------------------------------------------------------------------


async def test_rehash_ignores_the_stat_short_circuit(corpus):
    store = store_for()
    await seed(corpus, store)

    result = await run(corpus, store, rehash=True)

    assert result.files_hashed == 3
    assert result.full_hash and not result.changed


async def test_the_counter_reaches_its_limit_and_resets(corpus):
    """`FULL_HASH_EVERY_N_SYNCS` is the number of *cheap* syncs between full ones: the
    counter reaches the limit after N passes and the pass after that is the full one."""
    config = settings(full_hash_every_n_syncs=2)
    store = store_for()
    await seed(corpus, store, config=config)  # full by necessity: no snapshot to trust

    assert (await run(corpus, store, config=config)).full_hash is False
    assert (await run(corpus, store, config=config)).full_hash is False
    assert (await run(corpus, store, config=config)).full_hash is True
    assert store.sync_state["fullHashCounter"] == 0


async def test_a_content_change_that_preserves_size_and_mtime_is_caught_by_the_sweep(corpus):
    """The mtime hazard, and the reason `FULL_HASH_EVERY_N_SYNCS` exists at all."""
    store = store_for()
    await seed(corpus, store, config=settings(full_hash_every_n_syncs=2))
    target = corpus / "main.go"
    stat = target.stat()
    target.write_text(go_file("main", "Run", "println(7)"))
    import os
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    config = settings(full_hash_every_n_syncs=2)
    assert (await run(corpus, store, config=config)).changed is False
    assert (await run(corpus, store, config=config)).changed is False
    assert (await run(corpus, store, config=config)).changed is True, \
        "the full-hash sweep did not catch the edit the stat hid"
    assert "println(7)" in "".join(store.contents_of("main.go"))


# -- failures -----------------------------------------------------------------------------


async def test_an_unreadable_file_is_counted_against_its_manifest_and_the_pass_continues(
        corpus):
    store = store_for()
    (corpus / "store" / "binary.go").write_bytes(b"package store\n\xff\xfe invalid utf8")
    result = await run(corpus, store)

    assert result.files_failed == 1
    assert result.files_reconciled == 3, "one bad file stopped the corpus"
    assert store.manifests()["store/binary.go"]["failures"] == 1


async def test_a_file_that_keeps_failing_is_eventually_left_alone(corpus):
    """§5.4: three strikes and the file is not opened again. The counter lives in the
    manifest rather than in memory precisely because the process that trips over a poison
    file is rarely the one that trips over it next."""
    from cbcodesearch.pipeline.reconcile import MAX_FAILURES

    store = store_for()
    bad = corpus / "store" / "binary.go"
    for attempt in range(1, MAX_FAILURES + 1):
        # Each pass edits the file, because an *unchanged* bad file is not handed over by
        # the diff at all: the retry only happens when there is something new to try.
        bad.write_bytes(b"package store\n\xff\xfe invalid utf8 " + b"x" * attempt)
        result = await run(corpus, store)
        assert result.files_failed == 1
        assert store.manifests()["store/binary.go"]["failures"] == attempt

    bad.write_bytes(b"package store\n\xff\xfe still invalid, and now ignored")
    result = await run(corpus, store)

    assert result.files_poisoned == 1 and result.files_failed == 0
    assert store.manifests()["store/binary.go"]["failures"] == MAX_FAILURES


# -- the snapshot -------------------------------------------------------------------------


async def test_the_snapshot_records_the_tree_the_next_sync_compares_against(corpus):
    store = store_for()
    await seed(corpus, store)

    state = store.sync_state
    assert state["fileCount"] == 3
    assert state["rootHash"] and state["tree"]
    assert state["lastResult"]["added"] == 3


async def test_churn_accumulates_across_syncs_for_the_rebuild_gate(corpus):
    """P14's counter: inserts + deletes + revectors since the last codebook build."""
    store = store_for()
    await seed(corpus, store)
    first = store.sync_state["churnSinceBuild"]["inserts"]

    (corpus / "main.go").write_text(go_file("main", "Run", "println(4)"))
    await run(corpus, store)

    assert store.sync_state["churnSinceBuild"]["inserts"] > first
    assert store.sync_state["churnSinceBuild"]["deletes"] > 0


async def test_losing_the_snapshot_race_is_not_an_error(corpus):
    """It is an accelerator: another server's snapshot is as good as ours would be."""

    class RacingStore(FakeStore):
        async def write_document(self, collection, key, document, cas):
            if key == k.SYNC_KEY:  # another server got there between our read and this
                self._next_cas += 1
                self.cas[key] = self._next_cas
            return await super().write_document(collection, key, document, cas)

    store = RacingStore(meta=store_for().meta)
    await seed(corpus, store)
    (corpus / "main.go").write_text(go_file("main", "Run", "println(5)"))

    result = await run(corpus, store)

    assert result.changed, "losing the snapshot must not lose the reconcile"
    assert not result.snapshot_written


@pytest.fixture
def always_spill(monkeypatch):
    """Force every directory node into a side document, so the R7 path is exercised by a
    three-file corpus instead of the hundred thousand files it takes in production."""
    from cbcodesearch.scan import merkle

    original = merkle.to_documents
    monkeypatch.setattr(merkle, "to_documents",
                        lambda tree, **_: original(tree, max_inline=1))


async def test_the_side_documents_are_written_before_the_snapshot_that_names_them(
        corpus, always_spill):
    """R7's ordering: a crash between the two must leave unreferenced side documents
    (garbage), not a snapshot pointing at documents that do not exist (a wasted rescan)."""
    store = store_for()
    await seed(corpus, store)

    assert any(key.startswith(k.SYNC_TREE_PREFIX) for key in store.documents)
    assert store.log.index("upsert") < store.log.index(f"write:{k.SYNC_KEY}")


async def test_a_spilled_tree_is_read_back_on_the_next_sync(corpus, always_spill):
    store = store_for()
    await seed(corpus, store)

    result = await run(corpus, store)

    assert result.files_hashed == 0, "the spilled tree did not come back"


async def test_side_documents_the_new_tree_no_longer_names_are_deleted(
        corpus, always_spill):
    """And deleted *after* the snapshot that stopped referencing them: the other order
    leaves a live snapshot pointing at documents that are already gone."""
    store = store_for()
    await seed(corpus, store)
    before = {key for key in store.documents if key.startswith(k.SYNC_TREE_PREFIX)}

    for path in (corpus / "store").iterdir():
        path.unlink()
    (corpus / "store").rmdir()
    await run(corpus, store)

    after = {key for key in store.documents if key.startswith(k.SYNC_TREE_PREFIX)}
    assert after < before, "the tree shrank but its side documents did not"
    assert store.log.index(f"write:{k.SYNC_KEY}") < len(store.log) - 1


async def test_a_missing_side_document_costs_one_rescan_not_a_wrong_answer(
        corpus, always_spill):
    store = store_for()
    await seed(corpus, store)
    for key in [key for key in store.documents if key.startswith(k.SYNC_TREE_PREFIX)]:
        del store.documents[key]

    result = await run(corpus, store)

    assert result.files_hashed == 3, "a hole in the tree must force a rescan"
    assert result.files_current == 3, "and the manifests must still absorb it"


async def test_a_sync_that_writes_makes_sure_the_indexes_exist(corpus):
    """The hole a killed `build_index` leaves: its data converges here, and without this
    its collection stays unsearchable forever (P-INV-3)."""
    store = store_for()
    await seed(corpus, store)

    assert FakeIndexManager.calls == [(k.collection_name(corpus), 4)]


async def test_an_idle_sync_does_not_go_near_the_index_service(corpus):
    store = store_for()
    await seed(corpus, store)
    FakeIndexManager.calls = []

    await run(corpus, store)

    assert FakeIndexManager.calls == []


# -- reporting ----------------------------------------------------------------------------


async def test_the_reuse_rate_is_reported(corpus):
    """A chunk that merely moved returns its vector for free, with no call to the embedder."""
    store = store_for()
    await seed(corpus, store)

    # Insert a line above the function: the chunk's content is unchanged for one of the
    # two files, so its vector is harvested rather than recomputed.
    (corpus / "store" / "lss.go").write_text(
        "// a new leading comment\n" + go_file("store", "Append", "_ = input"))
    result = await run(corpus, store)

    assert 0.0 <= result.reuse_rate <= 1.0
    assert f"{result.reuse_rate:.0%}" in result.summary()


async def test_progress_is_reported_through_the_same_shape_the_indexer_uses(corpus):
    stages = []
    store = store_for()
    await seed(corpus, store)
    (corpus / "main.go").write_text(go_file("main", "Run", "println(6)"))

    # One mutable `IndexProgress` is handed out repeatedly, exactly as the indexer does
    # it, so a caller that wants history has to take one; hence the stage list.
    await run(corpus, store, on_progress=lambda progress: stages.append(progress.stage))

    assert stages[0] == "scanning"
    assert stages[-1] == "done"
    assert "reconciling" in stages
