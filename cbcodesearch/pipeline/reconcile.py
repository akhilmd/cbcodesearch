"""The per-file reconcile: five buckets, one write order, one CAS. [spec §5.2, §5.4]

Every line of the ordering below is load-bearing. Given what a file *should* contain and
what Couchbase *actually* holds, the chunks sort into five buckets: **insert** (new),
**revector** (same content, different embedded text: P12), **retag** (same content, moved
lines: P10/P11), **delete** (gone), and **unchanged**. The writes happen in this order:

    1. insert new chunks          (content-addressed, so racing servers converge)
    2. replace revectored chunks  (derived bytes, no CAS needed: P12)
    3. retag moved chunks         (display metadata, deliberately before the claim)
    4. claim the manifest by CAS  (the gate: lose it and you delete nothing)
    5. delete departed chunks     (only after the claim)
    6. accumulate the stats delta (best effort: P13)

**Retag runs before the claim, not after** (correcting the order §5.2 sketches; from step
6.1's crash matrix). A retag needs no CAS gate: it writes display metadata to a chunk whose
content was just confirmed identical. After the claim it would sit in a window with no
repair: a server killed between the delete and the retag leaves a manifest saying the file
is current, so every later sync takes the fast path and the moved chunk keeps stale line
numbers. P-INV-2 says the harness kills servers routinely, so that window would be hit
often. Before the claim, the same crash leaves the manifest unclaimed and the next pass
redoes the whole file.

Three properties follow, and they answer "two servers at once" and "killed mid-way":

**Inserts cannot disagree.** A chunk's key derives from its own bytes, so two servers that
chunk the same revision write byte-identical documents; the loser's `insert` raises
`DocumentExists` and is skipped.

**Deletes are guarded.** A server may only delete after claiming the file's manifest with
the CAS it read *before* scanning. A stale worker (one that chunked an older revision)
loses that CAS, deletes nothing, re-reads, and either finds the file correct or redoes it
against current content. Without the gate a slow worker would delete chunks a fast one
just wrote.

**A crash leaves extra chunks, never missing ones.** Insert-before-delete means a search
during the window sees old *and* new chunks: stale-but-valid, never a gap. It also means
every crash window leaks orphans, and one (a crash after step 3, before step 4) leaves a
manifest saying the file is done, so the per-file fast path skips it forever. That is what
`sweep_orphans` is for: the collection-wide counterpart to this function, and the reason
the "self-healing, no GC job" claim in §5.2 holds.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..chunk.languages import language_for
from ..chunk.packer import PackedChunk
from ..sparse.bm25 import encode_tokens
from ..sparse.tokenizer import tokenize
from ..store import keys as k
from ..store.couchbase import CouchbaseStore
from ..store.schema import Chunk, FileManifest, utc_now
from ..store.stats import StatsStore, df_delta_for

log = logging.getLogger(__name__)

#: How many times to lose the manifest CAS before giving up on a file. Losing means
#: another server is reconciling the same file *right now*, so the work is being done
#: either way; after three attempts, leave it to the next sync rather than spin (§5.2).
MAX_CLAIM_ATTEMPTS = 3

#: A file that fails to read or parse this many times is skipped without being tried
#: again (§5.4). A poison file must not wedge every subsequent sync, which is exactly
#: what an unbounded retry of a reliably-crashing file would do.
MAX_FAILURES = 3

SKIPPED = "skipped"
RECONCILED = "reconciled"
LOST = "lost"
POISONED = "poisoned"


@dataclass(frozen=True)
class Desired:
    """One chunk as it should be: the chunk, the text that gets embedded, and the hash of
    that text. The hash covers the *embedded* text (path header and overlap included),
    which is why it can differ while the key (path + content) does not."""

    chunk: PackedChunk
    embedded_text: str
    content_hash: str

    @property
    def spans(self) -> list[list[int]]:
        """The spans as they will be *stored*, so a comparison against a stored document is
        apples to apples. `Chunk` fills an empty `occurrences` with the primary span; without
        the same fallback here every chunk from a packer that left it empty would look like
        a retag forever."""
        if self.chunk.occurrences:
            return [list(span) for span in self.chunk.occurrences]
        return [[self.chunk.start_line, self.chunk.end_line]]


@dataclass(frozen=True)
class Buckets:
    """The five buckets. Separate on purpose: collapsing revector into insert would
    re-key a chunk that has not changed identity, and collapsing retag into revector
    would re-embed a chunk whose text is identical."""

    insert: tuple[str, ...] = ()
    revector: tuple[str, ...] = ()
    retag: tuple[str, ...] = ()
    delete: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.insert or self.revector or self.retag or self.delete)


@dataclass
class ReconcileResult:
    relative_path: str
    outcome: str = RECONCILED
    inserted: int = 0
    deleted: int = 0
    revectored: int = 0
    retagged: int = 0
    unchanged: int = 0
    embedded: int = 0
    reused: int = 0
    oversized: int = 0
    attempts: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.deleted or self.revectored or self.retagged)


def plan(desired: Mapping[str, Desired], actual: Iterable[str],
         meta: Mapping[str, dict]) -> Buckets:
    """Sort one file's chunks into the five buckets. Pure: no I/O, no clock, no store.

    `actual` is the prefix scan, the authority on what the file owns (P3, P-INV-9), and
    `meta` is the sub-document read of the survivors. A survivor whose document vanished
    between the two reads is treated as an insert, because that is what it now is.
    """
    actual = set(actual)
    insert = set(desired) - actual
    delete = actual - set(desired)
    revector, retag, unchanged = set(), set(), set()

    for key in set(desired) & actual:
        stored = meta.get(key)
        if stored is None:
            insert.add(key)  # gone between the scan and the lookup
        elif stored.get("contentHash") != desired[key].content_hash:
            revector.add(key)  # P12: same content, different embedded text
        elif _spans_of(stored) != desired[key].spans:
            retag.add(key)  # P10/P11: same text, moved lines
        else:
            unchanged.add(key)

    return Buckets(insert=tuple(sorted(insert)), revector=tuple(sorted(revector)),
                   retag=tuple(sorted(retag)), delete=tuple(sorted(delete)),
                   unchanged=tuple(sorted(unchanged)))


def _spans_of(stored: Mapping) -> list[list[int]]:
    occurrences = stored.get("occurrences")
    if occurrences:
        return [list(span) for span in occurrences]
    return [[stored.get("startLine", 0), stored.get("endLine", 0)]]


def chunk_document(chunk: PackedChunk, content_hash: str, dense: list[float],
                   sparse: list[list[float]]) -> dict:
    """The stored shape of one chunk (§4.2)."""
    return Chunk(
        relative_path=chunk.relative_path,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        content=chunk.content,
        content_hash=content_hash,
        language=language_for(chunk.relative_path) or "",
        file_extension=Path(chunk.relative_path).suffix,
        occurrences=[list(span) for span in chunk.occurrences],
        dense_vector=dense,
        sparse_vector=sparse,
        indexed_at=utc_now(),
    ).to_document()


async def reconcile_file(store: CouchbaseStore, collection: str, relative_path: str, *,
                         desired: Mapping[str, Desired], file_hash: str,
                         fingerprint: str, embedder, size: int = 0, mtime_ns: int = 0,
                         stats: StatsStore | None = None, indexer_id: str = "",
                         generation: int = 0,
                         attempts: int = MAX_CLAIM_ATTEMPTS) -> ReconcileResult:
    """Make Couchbase agree with `desired` for one file, or explain why it did not."""
    result = ReconcileResult(relative_path=relative_path)
    manifest_key = k.file_key(relative_path)

    for attempt in range(1, attempts + 1):
        result.attempts = attempt
        document, cas = await store.read_manifest(collection, manifest_key)
        manifest = FileManifest.from_document(document) if document else None

        if manifest is not None and manifest.failures >= MAX_FAILURES:
            # §5.4: a file that reliably breaks the chunker is skipped rather than
            # retried on every sync forever.
            result.outcome = POISONED
            return result

        if (manifest is not None and manifest.file_hash == file_hash
                and manifest.fingerprint == fingerprint):
            result.outcome = SKIPPED
            result.unchanged = len(manifest.chunk_ids)
            return result

        actual = await store.scan_file_chunk_keys(collection, relative_path)
        meta = await store.lookup_chunk_meta(
            collection, [key for key in actual if key in desired])
        buckets = plan(desired, actual, meta)

        # Read the departing chunks *before* anything is deleted: their vectors are the
        # cheapest source for a chunk that merely moved between files or was rewritten
        # around (§5.2, harvest-before-delete).
        departing = await store.get_many(collection, buckets.delete) \
            if buckets.delete else {}

        documents, replacements, insert_terms = await _vectors(
            desired, buckets, departing, embedder, result)

        # 1. new chunks appear before old ones leave: a search in the window sees a
        #    stale-but-valid result, never a gap.
        if documents:
            outcome = await store.insert_many(collection, documents)
            outcome.raise_for_failures()
            result.inserted += len(outcome.stored)
            if outcome.skipped:
                # Another server wrote the identical document first. Its terms are
                # already counted in `__stats__`; counting them again would drift.
                skipped = set(outcome.skipped)
                insert_terms = {key: terms for key, terms in insert_terms.items()
                                if key not in skipped}
        # 2. revectored chunks are derived bytes: racing writers converge (P12).
        if replacements:
            (await store.replace_many(collection, replacements)).raise_for_failures()
            result.revectored += len(replacements)

        # 3. display metadata only: no vector traffic, no re-keying (P10). Before the
        #    claim on purpose; see the module docstring.
        if buckets.retag:
            spans = {key: (desired[key].chunk.start_line, desired[key].chunk.end_line,
                           desired[key].spans) for key in buckets.retag}
            (await store.retag_many(collection, spans)).raise_for_failures()
            result.retagged += len(buckets.retag)

        # 4. the gate. Everything below this line is only safe once we hold the file.
        claimed = await store.write_manifest(collection, manifest_key, _manifest_document(
            relative_path, file_hash, size, mtime_ns, sorted(desired), fingerprint,
            indexer_id, generation,
            failures=manifest.failures if manifest else 0), cas)
        if not claimed:
            log.debug("lost the manifest race for %s (attempt %d)", relative_path, attempt)
            continue

        # 5. now the deletes are authorised.
        if buckets.delete:
            (await store.remove_many(collection, buckets.delete)).raise_for_failures()
            result.deleted += len(buckets.delete)
        result.unchanged = len(buckets.unchanged)

        # 6. best effort, and only for work we actually own (P13). The full-hash sweep
        #    is what makes `__stats__` exact again.
        if stats is not None:
            await _apply_stats(stats, insert_terms, departing, buckets.delete)
        return result

    # Three losses in a row means another server is actively working this file; it is
    # being done, just not by us.
    result.outcome = LOST
    return result


async def _vectors(desired: Mapping[str, Desired], buckets: Buckets,
                   departing: Mapping[str, dict], embedder,
                   result: ReconcileResult) -> tuple[dict, dict, dict]:
    """Embed what must be embedded, reuse what the departing chunks already paid for.

    Only the *dense* vector is harvested. The sparse one is a pure function of the
    chunk's content and costs microseconds to recompute, so carrying it across adds a
    correctness question (is this really the same content?) to save nothing.
    """
    reuse = {doc.get("contentHash"): doc.get("dense_vector")
             for doc in departing.values() if doc.get("dense_vector")}

    needed = [*buckets.insert, *buckets.revector]
    pending = [key for key in needed if desired[key].content_hash not in reuse]
    vectors: dict[str, list[float] | None] = {
        key: reuse[desired[key].content_hash] for key in needed
        if desired[key].content_hash in reuse}
    result.reused += len(vectors)

    if pending:
        embedded = await embedder.embed_documents(
            [desired[key].embedded_text for key in pending])
        vectors.update(zip(pending, embedded, strict=True))

    documents: dict[str, dict] = {}
    replacements: dict[str, dict] = {}
    insert_terms: dict[str, list[str]] = {}
    for key in needed:
        dense = vectors.get(key)
        if dense is None:
            # The model could not hold this text; the client already said so. Dropping
            # one chunk is right, but it must be visible in the result.
            result.oversized += 1
            continue
        if desired[key].content_hash not in reuse:
            result.embedded += 1
        terms = tokenize(desired[key].chunk.content)
        document = chunk_document(desired[key].chunk, desired[key].content_hash, dense,
                                  encode_tokens(terms).as_pair())
        if key in buckets.revector:
            replacements[key] = document
        else:
            documents[key] = document
            insert_terms[key] = terms
    return documents, replacements, insert_terms


async def _apply_stats(stats: StatsStore, insert_terms: Mapping[str, list[str]],
                       departing: Mapping[str, dict], deleted: Sequence[str]) -> None:
    """One delta for the whole file: inserts add documents and df, deletes remove them.

    A revector changes neither: the chunk's key covers its content, so its sparse
    dimensions are identical to what was already counted.
    """
    added = [[str(index) for index in encode_tokens(terms).indices]
             for terms in insert_terms.values()]
    removed = [[str(index) for index in (departing[key].get("sparse_vector") or [[]])[0]]
               for key in deleted if key in departing]
    if not added and not removed:
        return
    delta = df_delta_for(added)
    for dimensions in removed:
        for dimension in set(dimensions):
            delta[dimension] = delta.get(dimension, 0) - 1
    await stats.apply_delta(len(added) - len(removed),
                            {term: count for term, count in delta.items() if count})


def _manifest_document(relative_path: str, file_hash: str, size: int, mtime_ns: int,
                       chunk_ids: Sequence[str], fingerprint: str, indexer_id: str,
                       generation: int, *, failures: int = 0) -> dict:
    return FileManifest(
        relative_path=relative_path, file_hash=file_hash, size=size, mtime_ns=mtime_ns,
        chunk_ids=list(chunk_ids), fingerprint=fingerprint, indexer_id=indexer_id,
        generation=generation, failures=failures,
    ).to_document()


async def record_failure(store: CouchbaseStore, collection: str, relative_path: str,
                         reason: str, *, fingerprint: str = "",
                         indexer_id: str = "") -> int:
    """Count one unreadable or unparseable file against its manifest (§5.4).

    The counter lives in the manifest, not in memory: the process that trips over a
    poison file is rarely the one that trips over it next, and a counter that resets on
    restart never reaches its limit.
    """
    manifest_key = k.file_key(relative_path)
    document, cas = await store.read_manifest(collection, manifest_key)
    manifest = FileManifest.from_document(document) if document else None
    failures = (manifest.failures if manifest else 0) + 1
    updated = _manifest_document(
        relative_path,
        # No file hash: the content is precisely what we could not read, and claiming a
        # hash here would let the fast path skip the file as though it had been indexed.
        "", manifest.size if manifest else 0, manifest.mtime_ns if manifest else 0,
        manifest.chunk_ids if manifest else [],
        fingerprint or (manifest.fingerprint if manifest else ""),
        indexer_id, manifest.generation if manifest else 0, failures=failures)
    if not await store.write_manifest(collection, manifest_key, updated, cas):
        log.debug("could not record failure for %s: manifest changed under us",
                  relative_path)
    log.warning("%s failed (%d/%d before it is skipped): %s",
                relative_path, failures, MAX_FAILURES, reason)
    return failures


async def reconcile_deleted_file(store: CouchbaseStore, collection: str,
                                 relative_path: str) -> ReconcileResult:
    """A file that is no longer on disk: drop its manifest, then its chunks (§5.3).

    The manifest goes **first**, under the same CAS gate the update path uses: a worker
    holding a stale CAS must not delete a file another server has just re-created. A
    crash between the two steps leaves chunks no manifest claims, which `sweep_orphans`
    collects; the reverse order would leave a manifest pointing at missing chunks, and
    every search hit through it would be a phantom.
    """
    result = ReconcileResult(relative_path=relative_path)
    manifest_key = k.file_key(relative_path)
    document, cas = await store.read_manifest(collection, manifest_key)
    if document is None:
        result.outcome = SKIPPED
        return result

    if not await store.remove_manifest(collection, manifest_key, cas):
        result.outcome = LOST
        return result

    chunks = await store.scan_file_chunk_keys(collection, relative_path)
    if chunks:
        (await store.remove_many(collection, chunks)).raise_for_failures()
        result.deleted = len(chunks)
    return result


@dataclass
class SweepResult:
    scanned: int = 0
    orphans: tuple[str, ...] = ()
    deleted: int = 0
    skipped_recent: int = 0
    files: dict[str, int] = field(default_factory=dict)


async def sweep_orphans(store: CouchbaseStore, collection: str, *,
                        claimed: Iterable[str], before: str,
                        dry_run: bool = False) -> SweepResult:
    """Delete chunks no manifest claims. The counterpart that makes §5.2 self-healing.

    Every crash window leaks chunks, and one cannot be repaired per-file: a server killed
    between claiming the manifest (step 3) and deleting (step 4) leaves a manifest saying
    the file is current, so the fast path skips it forever and its superseded chunks live
    on. One collection-wide scan finds all of them, cheaper than it sounds: a prefix scan
    costs ~60 ms fixed regardless of how many keys it returns.

    Two guards make this safe alongside other writers:

    - `claimed` is the union of every manifest's `chunkIds`, so a chunk is an orphan only
      if *no* file admits to owning it.
    - `before` excludes anything written recently: a chunk another server inserted but has
      not yet claimed (its own step 1→3 window) is younger than this pass and is left
      alone. Belt and braces: the sync lease (§6.2) already means one server reconciles a
      codebase at a time.
    """
    claimed = set(claimed)
    keys = await store.scan_all_chunk_keys(collection)
    candidates = [key for key in keys if key not in claimed]
    result = SweepResult(scanned=len(keys))
    if not candidates:
        return result

    documents = await store.get_many(collection, candidates)
    orphans = []
    for key in candidates:
        document = documents.get(key)
        if document is None:
            continue  # already gone
        if document.get("indexedAt", "") >= before:
            result.skipped_recent += 1
            continue
        orphans.append(key)
        path = document.get("relativePath", "?")
        result.files[path] = result.files.get(path, 0) + 1
    result.orphans = tuple(orphans)

    if orphans and not dry_run:
        (await store.remove_many(collection, orphans)).raise_for_failures()
        result.deleted = len(orphans)
        log.info("swept %d orphaned chunks from %s across %d files",
                 len(orphans), collection, len(result.files))
    return result
