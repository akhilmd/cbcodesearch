"""Document shapes and the schema version. [spec §4.2-4.6, §6.2]

Six document types live in a collection: `chunk`, `file` (the manifest), `meta`, `stats`,
`sync`, `lease`. Each is a dataclass with `to_document()` / `from_document()` so the
stored shape is defined in one place. Shapes built inline at write sites drift: a field
gets added to a writer and forgotten in a reader.

Two rules are structural rather than stylistic:

**Only chunks carry vectors.** `dense_vector` and `sparse_vector` appear on chunk
documents and nowhere else, so the BHIVE indexes cover exactly the right document set:
system documents are excluded by construction, not by a filter someone must remember.

**Reserved words are declared, not avoided.** `language` is a SQL++ reserved word
(P-INV-10) and is kept, because renaming it would make every stored document read oddly
forever. It is listed in `RESERVED_FIELDS` so the query builders backtick it, and a test
asserts that every reserved field name we write is in that list.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from ..config import SPARSE_HASH_SPACE, Settings, fingerprint_of

SCHEMA_VERSION = 1

CHUNK = "chunk"
FILE = "file"
META = "meta"
STATS = "stats"
SYNC = "sync"
LEASE = "lease"

#: Field names that are SQL++ reserved words (P-INV-10). Kept as names, backticked in every
#: statement that mentions them. `bucket`, `groups` and `hash` are reserved too and are
#: deliberately not used as field names (`fileHash`, not `hash`). Measured against 8.5.0,
#: where the reserved set among plausible field names is bucket, cluster, collection,
#: groups, hash, index, keyspace, language, namespace, role, scope, value, values, window.
#: Notably `type` is NOT reserved, though it looks like it should be; every document has one.
RESERVED_FIELDS = frozenset({"language"})

#: Vectors live only on chunk documents.
VECTOR_FIELDS = ("dense_vector", "sparse_vector")


def utc_now() -> str:
    """Timestamps are ISO-8601 UTC strings: readable in the Workbench, sortable as text,
    and free of the timezone ambiguity that makes two servers disagree.

    Filled in at construction, never inside `to_document()`. Serializing a value the object
    does not hold means the returned object disagrees with what was stored, and
    `to_document()` returns different bytes each call, so a caller comparing a document to
    itself finds a difference.
    """
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _drop_none(document: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in document.items() if value is not None}


@dataclass(slots=True)
class Chunk:
    """§4.2. Identity is `(relativePath, content)`; everything else is metadata (P2)."""

    relative_path: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    language: str
    file_extension: str = ""
    #: Every span where this exact content occurs in this file (P11). The first entry is the
    #: primary span. Identical content collapses to one document rather than getting an
    #: ordinal, which would put position back into identity.
    occurrences: list[list[int]] = field(default_factory=list)
    dense_vector: list[float] | None = None
    sparse_vector: list[list[float]] | None = None
    indexed_at: str = ""

    def __post_init__(self) -> None:
        if not self.occurrences:
            self.occurrences = [[self.start_line, self.end_line]]
        self.occurrences = [list(span) for span in self.occurrences]
        if list(self.occurrences[0]) != [self.start_line, self.end_line]:
            raise ValueError(
                "occurrences[0] must be the primary span "
                f"({self.start_line}, {self.end_line}), got {self.occurrences[0]}"
            )
        if not self.file_extension and "." in self.relative_path.rsplit("/", 1)[-1]:
            self.file_extension = "." + self.relative_path.rsplit(".", 1)[-1]
        if self.sparse_vector is not None:
            validate_sparse_vector(self.sparse_vector)
        self.indexed_at = self.indexed_at or utc_now()

    def to_document(self) -> dict[str, Any]:
        return _drop_none({
            "type": CHUNK,
            "relativePath": self.relative_path,
            "startLine": self.start_line,
            "endLine": self.end_line,
            "occurrences": self.occurrences,
            "fileExtension": self.file_extension,
            "content": self.content,
            "contentHash": self.content_hash,
            "language": self.language,
            "dense_vector": self.dense_vector,
            "sparse_vector": self.sparse_vector,
            "indexedAt": self.indexed_at,
        })

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Chunk:
        return cls(
            relative_path=document["relativePath"],
            start_line=document["startLine"],
            end_line=document["endLine"],
            content=document["content"],
            content_hash=document["contentHash"],
            language=document.get("language", ""),
            file_extension=document.get("fileExtension", ""),
            occurrences=document.get("occurrences") or [],
            dense_vector=document.get("dense_vector"),
            sparse_vector=document.get("sparse_vector"),
            indexed_at=document.get("indexedAt", ""),
        )

    def retagged(self, start_line: int, end_line: int,
                 occurrences: list[list[int]] | None = None) -> Chunk:
        """A copy with new display spans (P10): the fields a `mutate_in` retag writes.

        Content, and therefore identity, is untouched: a retag exists because a chunk that
        moved must not be re-embedded or re-keyed.
        """
        spans = occurrences if occurrences is not None else [[start_line, end_line]]
        return replace(self, start_line=start_line, end_line=end_line, occurrences=spans)


RETAG_FIELDS = ("startLine", "endLine", "occurrences")


def validate_sparse_vector(vector: Any) -> None:
    """`[[indices…],[values…]]` with indices inside the uint16 vocabulary (P-INV-11).

    Exceeding 65,536 panics the indexer (a server-side crash, not a rejected write), so it
    is checked before anything is sent.
    """
    if (not isinstance(vector, (list, tuple)) or len(vector) != 2
            or not all(isinstance(part, (list, tuple)) for part in vector)):
        raise ValueError("sparse vector must be [[indices], [values]]")
    indices, values = vector
    if len(indices) != len(values):
        raise ValueError(f"sparse vector has {len(indices)} indices and {len(values)} values")
    for index in indices:
        if not isinstance(index, int) or not 0 <= index < SPARSE_HASH_SPACE:
            raise ValueError(
                f"sparse index {index!r} is outside the uint16 vocabulary "
                f"[0, {SPARSE_HASH_SPACE}): this panics the indexer (P-INV-11)"
            )


@dataclass(slots=True)
class FileManifest:
    """§4.3. A fast path, never the authority: the authority is the prefix scan (P3)."""

    relative_path: str
    file_hash: str
    size: int
    mtime_ns: int
    chunk_ids: list[str] = field(default_factory=list)
    fingerprint: str = ""
    indexed_at: str = ""
    indexer_id: str = ""
    generation: int = 0
    failures: int = 0

    def __post_init__(self) -> None:
        self.indexed_at = self.indexed_at or utc_now()

    def to_document(self) -> dict[str, Any]:
        return {
            "type": FILE,
            "relativePath": self.relative_path,
            "fileHash": self.file_hash,
            "size": self.size,
            "mtimeNs": self.mtime_ns,
            "chunkIds": self.chunk_ids,
            "fingerprint": self.fingerprint,
            "indexedAt": self.indexed_at,
            "indexerId": self.indexer_id,
            "generation": self.generation,
            "failures": self.failures,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> FileManifest:
        return cls(
            relative_path=document["relativePath"],
            file_hash=document["fileHash"],
            size=document.get("size", 0),
            mtime_ns=document.get("mtimeNs", 0),
            chunk_ids=list(document.get("chunkIds") or []),
            fingerprint=document.get("fingerprint", ""),
            indexed_at=document.get("indexedAt", ""),
            indexer_id=document.get("indexerId", ""),
            generation=document.get("generation", 0),
            failures=document.get("failures", 0),
        )


@dataclass(slots=True)
class Meta:
    """§4.4. Written once with `insert`, so a creation race resolves itself: the loser
    reads the winner's document and validates against it (P4)."""

    codebase_path: str
    embedding: dict[str, Any]
    chunking: dict[str, Any]
    sparse: dict[str, Any]
    fingerprint: str
    schema_version: int = SCHEMA_VERSION
    created_at: str = ""
    created_by: str = ""
    #: Which machine this collection belongs to. Not part of the fingerprint (it does not
    #: change what a vector means) but part of collection identity, so recording it makes
    #: "whose collection is this?" answerable from the bucket alone. The identity is hashed
    #: rather than stored: it is a stable device identifier, and the hostname beside it is
    #: the part a human needs.
    machine: str = ""
    hostname: str = ""

    def __post_init__(self) -> None:
        self.created_at = self.created_at or utc_now()

    @classmethod
    def from_settings(cls, settings: Settings, codebase_path: str, dimension: int | None = None,
                      created_by: str = "") -> Meta:
        import socket

        from .keys import HASH_HEX, machine_identity, nfc

        payload = settings.meta_payload(dimension)
        machine = hashlib.sha256(machine_identity().encode("utf-8")).hexdigest()[:HASH_HEX]
        return cls(
            codebase_path=nfc(codebase_path),
            embedding=payload["embedding"],
            chunking=payload["chunking"],
            sparse=payload["sparse"],
            fingerprint=fingerprint_of(payload),
            created_by=created_by,
            machine=machine,
            hostname=socket.gethostname(),
        )

    def comparability_payload(self) -> dict[str, Any]:
        """The subset the fingerprint covers, shaped for `config.diff_payloads`, so a
        mismatch can name the differing field (P4)."""
        return {"embedding": self.embedding, "chunking": self.chunking, "sparse": self.sparse}

    def to_document(self) -> dict[str, Any]:
        return {
            "type": META,
            "schemaVersion": self.schema_version,
            "codebasePath": self.codebase_path,
            "createdAt": self.created_at,
            "createdBy": self.created_by,
            "machine": self.machine,
            "hostname": self.hostname,
            "embedding": self.embedding,
            "chunking": self.chunking,
            "sparse": self.sparse,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Meta:
        return cls(
            codebase_path=document["codebasePath"],
            embedding=document.get("embedding", {}),
            chunking=document.get("chunking", {}),
            sparse=document.get("sparse", {}),
            fingerprint=document.get("fingerprint", ""),
            schema_version=document.get("schemaVersion", 0),
            created_at=document.get("createdAt", ""),
            created_by=document.get("createdBy", ""),
            machine=document.get("machine", ""),
            hostname=document.get("hostname", ""),
        )


@dataclass(slots=True)
class Stats:
    """§4.5. Approximately maintained by CAS deltas, exactly rebuilt by the full-hash sweep
    (P13); exactness by increments is unachievable with multiple writers."""

    document_count: int = 0
    df: dict[str, int] = field(default_factory=dict)
    updated_at: str = ""
    rebuilt_at: str = ""

    def __post_init__(self) -> None:
        self.updated_at = self.updated_at or utc_now()

    def to_document(self) -> dict[str, Any]:
        return {
            "type": STATS,
            "documentCount": self.document_count,
            "df": self.df,
            "updatedAt": self.updated_at,
            "rebuiltAt": self.rebuilt_at,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Stats:
        return cls(
            document_count=document.get("documentCount", 0),
            df=dict(document.get("df") or {}),
            updated_at=document.get("updatedAt", ""),
            rebuilt_at=document.get("rebuiltAt", ""),
        )

    def fold(self, document_delta: int, df_delta: dict[str, int]) -> Stats:
        """Apply a batch delta. Composition makes the CAS retry loop correct: a loser
        re-reads the winner's document and folds the same delta onto it."""
        merged = dict(self.df)
        for term, delta in df_delta.items():
            total = merged.get(term, 0) + delta
            if total > 0:
                merged[term] = total
            else:
                merged.pop(term, None)
        return Stats(document_count=max(0, self.document_count + document_delta),
                     df=merged, rebuilt_at=self.rebuilt_at)


@dataclass(slots=True)
class SyncState:
    """§4.6. An accelerator: correctness never depends on it; losing it costs one full
    rescan."""

    root_hash: str = ""
    tree: dict[str, Any] = field(default_factory=dict)
    file_count: int = 0
    last_sync_at: str = ""
    last_sync_duration_ms: int = 0
    last_result: dict[str, Any] = field(default_factory=dict)
    full_hash_counter: int = 0
    churn_since_build: dict[str, int] = field(
        default_factory=lambda: {"inserts": 0, "deletes": 0, "revectors": 0})
    #: A churn-gated rebuild (P14) dropped the indexes and then failed to build them. The
    #: next sync repairs it whether or not that pass changes anything; without the mark, a
    #: quiet corpus would stay unsearchable until someone re-indexed it by hand.
    rebuild_pending: bool = False
    #: When the vector indexes were last built or retrained. Not derivable from the
    #: cluster (neither `system:indexes` nor the index service records a build time), so
    #: the pass that builds them is the only thing that can record it.
    indexes_built_at: str = ""
    #: When a pass last *saw* every index online, whether or not it built them. Separate
    #: from `indexes_built_at`, which answers "how old are these vectors": this one answers
    #: "do we still need to check", and it is what lets an idle sync skip the index service
    #: without letting a collection whose build never ran sit unsearchable forever.
    indexes_confirmed_at: str = ""

    def __post_init__(self) -> None:
        self.last_sync_at = self.last_sync_at or utc_now()

    def to_document(self) -> dict[str, Any]:
        return {
            "type": SYNC,
            "rootHash": self.root_hash,
            "tree": self.tree,
            "fileCount": self.file_count,
            "lastSyncAt": self.last_sync_at,
            "lastSyncDurationMs": self.last_sync_duration_ms,
            "lastResult": self.last_result,
            "fullHashCounter": self.full_hash_counter,
            "churnSinceBuild": self.churn_since_build,
            "rebuildPending": self.rebuild_pending,
            "indexesBuiltAt": self.indexes_built_at,
            "indexesConfirmedAt": self.indexes_confirmed_at,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> SyncState:
        return cls(
            root_hash=document.get("rootHash", ""),
            tree=dict(document.get("tree") or {}),
            file_count=document.get("fileCount", 0),
            last_sync_at=document.get("lastSyncAt", ""),
            last_sync_duration_ms=document.get("lastSyncDurationMs", 0),
            last_result=dict(document.get("lastResult") or {}),
            full_hash_counter=document.get("fullHashCounter", 0),
            churn_since_build=dict(document.get("churnSinceBuild")
                                   or {"inserts": 0, "deletes": 0, "revectors": 0}),
            rebuild_pending=bool(document.get("rebuildPending", False)),
            indexes_built_at=document.get("indexesBuiltAt", ""),
            indexes_confirmed_at=document.get("indexesConfirmedAt", ""),
        )


@dataclass(slots=True)
class Lease:
    """§6.2. Carries progress as well as ownership, so a server that skips a sync can still
    report who is doing it and how far along they are."""

    holder: str
    host: str = ""
    pid: int = 0
    started_at: str = ""
    heartbeat_at: str = ""
    stage: str = ""
    files_done: int = 0
    files_total: int = 0
    #: Embedding is the slow part of any pass, so files alone under-report progress: one
    #: huge file can be minutes of "nothing moving". These let a *skipping* server (and
    #: `status`) show vectorisation moving chunk by chunk.
    chunks_seen: int = 0
    embedded: int = 0

    def __post_init__(self) -> None:
        now = utc_now()
        self.started_at = self.started_at or now
        #: A heartbeat writes this explicitly on every renewal; the default only covers
        #: the initial acquire.
        self.heartbeat_at = self.heartbeat_at or now

    def to_document(self) -> dict[str, Any]:
        return {
            "type": LEASE,
            "holder": self.holder,
            "host": self.host,
            "pid": self.pid,
            "startedAt": self.started_at,
            "heartbeatAt": self.heartbeat_at,
            "stage": self.stage,
            "filesDone": self.files_done,
            "filesTotal": self.files_total,
            "chunksSeen": self.chunks_seen,
            "embedded": self.embedded,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Lease:
        return cls(
            holder=document["holder"],
            host=document.get("host", ""),
            pid=document.get("pid", 0),
            started_at=document.get("startedAt", ""),
            heartbeat_at=document.get("heartbeatAt", ""),
            stage=document.get("stage", ""),
            files_done=document.get("filesDone", 0),
            files_total=document.get("filesTotal", 0),
            chunks_seen=document.get("chunksSeen", 0),
            embedded=document.get("embedded", 0),
        )


#: Every field name these shapes write, for the reserved-word audit.
def document_field_names() -> set[str]:
    names: set[str] = set()
    samples = [
        Chunk(relative_path="a.go", start_line=1, end_line=2, content="x",
              content_hash="h", language="go", dense_vector=[0.0],
              sparse_vector=[[1], [1.0]]).to_document(),
        FileManifest(relative_path="a.go", file_hash="h", size=1, mtime_ns=1).to_document(),
        Meta(codebase_path="/x", embedding={}, chunking={}, sparse={},
             fingerprint="cfg:0").to_document(),
        Stats().to_document(),
        SyncState().to_document(),
        Lease(holder="h").to_document(),
    ]
    for document in samples:
        names.update(document)
    return names
