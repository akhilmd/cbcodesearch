"""In-memory doubles for the sync pipeline, shared by the sync and churn tests.

Not a test module: pytest collects `test_*.py`, and these are the fakes those files use.
Kept out of `conftest.py` on purpose: only the fixtures live there, so it stays the place
people look for fixtures.
"""

from __future__ import annotations

from typing import ClassVar

from cbcodesearch.config import Settings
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
    """`__stats__` has its own CAS-composition tests. What matters here is the document
    count the churn gate reads (P14) and, since the sweep now recomputes it (P13), a
    `rebuild` that really recounts the store, so a drifted count can be seen healing.

    The count lives on the class because the real one lives in the collection: each sweep
    builds a fresh `StatsStore`, and a per-instance count would forget between passes.
    """

    document_count = 0
    rebuilds: ClassVar[int] = 0

    @classmethod
    def reset(cls) -> None:
        cls.document_count = 0
        cls.rebuilds = 0

    def __init__(self, store, collection):
        self.store = store

    async def apply_delta(self, document_delta, df_delta, attempts=10):
        return None

    async def read(self, *, with_cas: bool = False):
        return self

    async def rebuild(self, *_args, **_kwargs):
        type(self).document_count = len(self.store.chunks())
        type(self).rebuilds += 1
        return self


ONLINE_INDEXES = {name: "online" for name in ("ix_primary", "ix_dense", "ix_sparse")}


class FakeIndexManager:
    """Records the DDL a sync asked for. The lifecycle is tested against a real query
    service in `test_store_indexes.py`; this covers only *whether* the pipeline asked,
    and what it does when the answer is a failure."""

    calls: ClassVar[list[tuple[str, int]]] = []
    rebuilds: ClassVar[list[tuple[str, int]]] = []
    #: What `system:indexes` reports. Anything but all-online stops the churn gate.
    states_value: ClassVar[dict[str, str]] = dict(ONLINE_INDEXES)
    #: Make the next rebuild die *after* its drop, which is the dangerous window.
    fail_rebuild: bool = False

    def __init__(self, store, collection, *, codebase_path=""):
        self.collection = collection

    @classmethod
    def reset(cls) -> None:
        cls.calls = []
        cls.rebuilds = []
        cls.states_value = dict(ONLINE_INDEXES)
        cls.fail_rebuild = False

    async def states(self):
        return dict(FakeIndexManager.states_value)

    async def ensure(self, *, dimension, timeout=None):
        FakeIndexManager.calls.append((self.collection, dimension))

        states = dict(FakeIndexManager.states_value)

        class Outcome:
            built = ()
            duration_seconds = 0.0
            #: The real `BuildOutcome` reports the states it saw, and a sync records that
            #: an index is online so the next idle pass can skip this call. A fake that
            #: omitted it made every pass look like the indexes had never been confirmed.
            online = all(states.get(name) == "online"
                         for name in ("ix_dense", "ix_sparse"))
        return Outcome()

    async def rebuild(self, *, dimension, timeout=None):
        FakeIndexManager.rebuilds.append((self.collection, dimension))
        if FakeIndexManager.fail_rebuild:
            raise RuntimeError("BUILD INDEX failed")

        class Outcome:
            built = ("ix_dense", "ix_sparse")
            duration_seconds = 0.2
        return Outcome()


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
