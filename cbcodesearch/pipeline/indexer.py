"""One-shot bulk index: scan → chunk → embed → write. [spec §5.1, §5.4, P-INV-2]

Full pass only: no change detection or reconcile until Phase 6, so every file is chunked and
every chunk considered. Re-runs are still cheap via content addressing (P2): a chunk's key
derives from its text, so the second run finds its work done and skips it.

Four load-bearing decisions:

**It streams.** Chunks are flushed in slices. A 130k-chunk corpus held whole is ~325 MB of
text plus 400 MB of vectors before the first write, failing at the end of a two-hour run.
Slicing also makes the `__stats__` delta a per-batch write (§4.5).

**It yields between files.** py-tree-sitter holds the GIL (P-INV-28). Parsing is ~0.1% of the
cost, but without a yield in-flight embedding requests stall while a file is parsed.

**A key hit is free; a content-hash mismatch is not.** The key covers `(path, content)`; the
embedded text also carries the previous chunk's overlap and the path header. An unchanged
chunk whose neighbour changed keeps its key but needs a new vector (P12). Conflating the two
serves a vector computed for other text.

**Failure is per-file, except when it is not** (§5.4). An unreadable or unparsable file is
logged, counted and skipped. An embedding failure aborts the pass (P-INV-18): a partial index
is worse than none because nothing downstream can tell. The exception is a single chunk the
model cannot hold, which the embedding client reports as a skip.

The pass ends by building the vector indexes (§4.7). BHIVE trains on real data, so the indexes
cannot exist before the load (P-INV-3), and deferring them would leave the first search after
a first index with a loaded collection nothing can query.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..chunk.languages import language_for
from ..chunk.packer import PackedChunk, pack
from ..chunk.splitter import split
from ..config import Settings
from ..embed.ollama import OllamaEmbedder
from ..scan.walk import scan
from ..sparse.bm25 import encode_tokens
from ..sparse.tokenizer import tokenize
from ..store import keys as k
from ..store.couchbase import CouchbaseStore, process_identity
from ..store.indexes import IndexManager
from ..store.schema import Chunk, FileManifest, utc_now
from ..store.stats import StatsStore, df_delta_for

log = logging.getLogger(__name__)

#: Chunks buffered before a flush. Sized so the embedder can fill several batches at its
#: configured concurrency while bounding peak memory to a few hundred chunks. Not a tuning
#: knob that matters: embedding dominates by three orders of magnitude, and the KV write at
#: this size is ~40 ms.
FLUSH_CHUNKS = 256

#: Progress is reported at most this often, so a fast corpus does not spend its time
#: formatting lines nobody reads.
PROGRESS_INTERVAL_SECONDS = 1.0


@dataclass
class IndexProgress:
    """A snapshot handed to the caller's callback. Plain data on purpose: the MCP tool reports
    it as JSON and the CLI as a line, and neither should reach into the pipeline."""

    stage: str
    files_done: int = 0
    files_total: int = 0
    chunks_seen: int = 0
    chunks_written: int = 0
    embedded: int = 0
    reused: int = 0
    elapsed_seconds: float = 0.0

    @property
    def rate(self) -> float:
        """Chunks embedded per second, the only rate worth quoting: embedding is the binding
        constraint (~17.5/s measured, findings 0.7)."""
        return self.embedded / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    @property
    def eta_seconds(self) -> float | None:
        """Honest or absent. Files remaining is all we know, and only once enough of the
        corpus is done for the average to mean anything."""
        if self.files_done < 5 or self.files_done >= self.files_total:
            return None
        per_file = self.elapsed_seconds / self.files_done
        return per_file * (self.files_total - self.files_done)


@dataclass
class IndexResult:
    """What the pass did. Every count is separate on purpose: folding `skipped` into `stored`
    would make a re-index look like work, and into `failed` would make it look broken."""

    codebase_path: str
    collection: str
    dimension: int
    fingerprint: str
    files_scanned: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    chunks: int = 0
    embedded: int = 0
    reused: int = 0
    revectored: int = 0
    #: Chunks whose content was already correct but whose line numbers had moved (P10).
    #: Only ever non-zero when indexing over a collection that already holds the file.
    retagged: int = 0
    stored: int = 0
    already_present: int = 0
    oversized: int = 0
    duration_seconds: float = 0.0
    failures: list[tuple[str, str]] = field(default_factory=list)
    #: Index names this pass created and built (P-INV-3: after the load, never before).
    #: Empty on a re-index of a codebase whose indexes are already online.
    indexes_built: tuple[str, ...] = ()
    index_build_seconds: float = 0.0

    @property
    def rate(self) -> float:
        return self.embedded / self.duration_seconds if self.duration_seconds else 0.0

    def summary(self) -> str:
        parts = [
            f"{self.chunks} chunks from {self.files_scanned} files",
            f"{self.stored} stored",
        ]
        if self.already_present:
            parts.append(f"{self.already_present} already present")
        if self.reused:
            parts.append(f"{self.reused} vectors reused")
        if self.revectored:
            parts.append(f"{self.revectored} revectored")
        if self.retagged:
            parts.append(f"{self.retagged} retagged")
        if self.oversized:
            parts.append(f"{self.oversized} too long to embed")
        if self.files_failed:
            parts.append(f"{self.files_failed} files failed")
        if self.indexes_built:
            parts.append(f"built {', '.join(self.indexes_built)} "
                         f"in {self.index_build_seconds:.1f}s")
        return ", ".join(parts) + f" in {self.duration_seconds:.1f}s"


def embedded_text(chunk: PackedChunk, *, header: str) -> str:
    """What actually gets embedded (P-INV-14).

    The bare relative path goes in front (never the labelled `File: … | Language: …` form,
    which measured harmful), followed by the previous chunk's overlap tail. Both are excluded
    from the stored `content`, and therefore from the chunk's identity (P12).
    """
    return f"{chunk.relative_path}\n{chunk.embedded_text}" if header == "path" \
        else chunk.embedded_text


def file_chunks(root: Path, relative_path: str,
                settings: Settings) -> tuple[list[PackedChunk], bytes]:
    """Chunk one file. Raises on anything unreadable so the caller can count it (§5.4).

    The budget and overlap come from `settings`, not the chunker's defaults. They were once
    dropped here, which made `CBCODESEARCH_CHUNK_SIZE` and `CBCODESEARCH_CHUNK_OVERLAP` inert while still
    feeding the config fingerprint (P4): changing either forced a full re-index and then
    produced byte-identical chunks.
    """
    raw = (root / relative_path).read_bytes()
    text = raw.decode("utf-8")
    result = split(relative_path, text, max_chars=settings.chunk_size)
    return list(pack(relative_path, result.units, chunk_size=settings.chunk_size,
                     overlap=settings.chunk_overlap).chunks), raw


async def build_index(root: str | Path, settings: Settings, *, rebuild: bool = False,
                         on_progress: Callable[[IndexProgress], None] | None = None,
                         store: CouchbaseStore | None = None,
                         embedder: OllamaEmbedder | None = None) -> IndexResult:
    """Index a codebase from scratch, end to end.

    `store` and `embedder` may be supplied already open, which is how the MCP server shares
    one connection across codebases and how tests avoid a live stack.
    """
    started = time.monotonic()
    resolved = k.resolve_root(root)
    collection = k.collection_name(resolved)

    owns_store = store is None
    owns_embedder = embedder is None
    store = store or CouchbaseStore(settings)
    embedder = embedder or OllamaEmbedder(settings)
    try:
        if owns_store:
            await store.open()
        # Probed before anything is written: the dimension goes into `__meta__`, and a
        # model that cannot serve is a reason to touch nothing at all (P-INV-18).
        info = await embedder.open() if owns_embedder else embedder.info

        if rebuild:
            await store.drop_collection(collection)
        existed = not await store.create_collection(collection)
        meta = await store.ensure_meta(collection, str(resolved), info.dimension)

        result = IndexResult(codebase_path=str(resolved), collection=collection,
                             dimension=info.dimension, fingerprint=meta.fingerprint)
        progress = await _run(resolved, settings, store, embedder, collection, result,
                              probe_existing=existed and not rebuild,
                              on_progress=on_progress, started=started)

        def stage(name: str) -> None:
            if on_progress is not None:
                progress.stage = name
                progress.elapsed_seconds = time.monotonic() - started
                on_progress(progress)

        # Only now: BHIVE trains its codebook on real data, so an index created before the
        # load has nothing to train on (P-INV-3). Building here also means the first search
        # after a first index needs no separate step to become servable.
        if result.stored or result.already_present:
            stage("building indexes")
            outcome = await IndexManager(store, collection,
                                         codebase_path=str(resolved)).ensure(
                dimension=info.dimension)
            result.indexes_built = outcome.built
            result.index_build_seconds = outcome.duration_seconds
        stage("done")

        result.duration_seconds = time.monotonic() - started
        log.info("indexed %s into %s: %s", resolved, collection, result.summary())
        return result
    finally:
        if owns_embedder:
            await embedder.close()
        if owns_store:
            await store.close()


async def _run(root: Path, settings: Settings, store: CouchbaseStore,
               embedder: OllamaEmbedder, collection: str, result: IndexResult,
               *, probe_existing: bool,
               on_progress: Callable[[IndexProgress], None] | None,
               started: float) -> IndexProgress:
    stats = StatsStore(store, collection)
    scanned = scan(root, max_file_bytes=settings.max_file_bytes,
                   custom_patterns=settings.custom_ignore_patterns)
    result.files_scanned = len(scanned.files)
    result.files_skipped = sum(scanned.report.skipped.values())

    progress = IndexProgress(stage="indexing", files_total=len(scanned.files))
    last_report = 0.0

    def report(force_report: bool = False) -> None:
        nonlocal last_report
        if on_progress is None:
            return
        now = time.monotonic()
        if force_report or now - last_report >= PROGRESS_INTERVAL_SECONDS:
            progress.elapsed_seconds = now - started
            on_progress(progress)
            last_report = now

    buffer: list[tuple[PackedChunk, str]] = []
    # Manifests waiting for their chunks to be durable, as
    # `(key, document, chunks_flushed_before_this_file_is_complete)`. A manifest written
    # before its chunks would let a resumed pass take the fast path over a file whose
    # chunks were never stored, so it goes out only once the flush covering it has
    # returned. Step 6.3: this is what "progress is durable per file" (§5.2, property 4)
    # means, and what the sync's fast path reads after a SIGKILL.
    pending: list[tuple[str, dict, int]] = []
    buffered = flushed = 0

    for scanned_file in scanned.files:
        try:
            chunks, raw = file_chunks(root, scanned_file.relative_path, settings)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            # One bad file must not stop a corpus (§5.4). Counted, never silent.
            result.files_failed += 1
            result.failures.append((scanned_file.relative_path, f"{type(exc).__name__}: {exc}"))
            log.warning("skipping %s: %s", scanned_file.relative_path, exc)
            progress.files_done += 1
            continue

        for chunk in chunks:
            buffer.append((chunk, embedded_text(chunk, header=settings.chunk_header)))
        buffered += len(chunks)
        # Keyed `f::<ph16>`, never by the raw path: the manifest is looked up by key on the
        # sync path (P3), and a document under any other key is invisible to it.
        pending.append((k.file_key(scanned_file.relative_path),
                        _manifest(scanned_file.relative_path, raw, scanned_file, chunks,
                                  result.fingerprint),
                        buffered))
        result.chunks += len(chunks)
        progress.files_done += 1
        progress.chunks_seen = result.chunks

        while len(buffer) >= FLUSH_CHUNKS:
            await _flush(buffer[:FLUSH_CHUNKS], store, embedder, stats, collection,
                         result, probe_existing=probe_existing)
            del buffer[:FLUSH_CHUNKS]
            flushed += FLUSH_CHUNKS
            await _record_progress(store, collection, pending, flushed)
            progress.chunks_written = result.stored + result.already_present
            progress.embedded, progress.reused = result.embedded, result.reused
            report()

        # P-INV-28: parsing holds the GIL, so hand the loop back between files or nothing
        # else (including embedding requests in flight) can progress.
        await asyncio.sleep(0)

    if buffer:
        await _flush(buffer, store, embedder, stats, collection, result,
                     probe_existing=probe_existing)
        flushed = buffered
    await _record_progress(store, collection, pending, flushed)

    # Not "done": the DDL still has to run, and a caller told the pass had finished would
    # show a completed index while the collection was still unsearchable.
    progress.chunks_written = result.stored + result.already_present
    progress.embedded, progress.reused = result.embedded, result.reused
    report(force_report=True)
    return progress


async def _record_progress(store: CouchbaseStore, collection: str,
                           pending: list[tuple[str, dict, int]], flushed: int) -> None:
    """Write the manifests of every file whose chunks are now durable.

    `upsert`, not `insert`: on a re-index the manifest already exists with the previous
    run's file hash, and skipping the write would leave it claiming content this pass has
    just replaced, which the sync's fast path would then believe. A concurrent reconcile
    only loses its CAS and retries; nothing it guards is deleted from here.
    """
    ready: dict[str, dict] = {}
    for key, document, watermark in pending:
        if watermark > flushed:
            break  # ordered by watermark, so everything after this is still in flight
        ready[key] = document
    if not ready:
        return
    del pending[:len(ready)]
    (await store.upsert_many(collection, ready)).raise_for_failures()


def _manifest(relative_path: str, raw: bytes, scanned_file, chunks: Sequence[PackedChunk],
              fingerprint: str) -> dict:
    """The file manifest (§4.3). A fast path, never the authority (P3; the prefix scan is),
    written here so a Phase 6 sync recognises what this pass produced."""
    return FileManifest(
        relative_path=relative_path,
        file_hash=hashlib.sha256(raw).hexdigest(),
        size=scanned_file.size,
        mtime_ns=scanned_file.mtime_ns,
        chunk_ids=[k.chunk_key(relative_path, chunk.content) for chunk in chunks],
        fingerprint=fingerprint,
        indexed_at=utc_now(),
        indexer_id=process_identity(),
    ).to_document()


async def _flush(batch: Sequence[tuple[PackedChunk, str]], store: CouchbaseStore,
                 embedder: OllamaEmbedder, stats: StatsStore, collection: str,
                 result: IndexResult, *, probe_existing: bool) -> None:
    """Embed and write one slice: reuse what is already correct, embed the rest, insert."""
    wanted = {k.chunk_key(chunk.relative_path, chunk.content): (chunk, text)
              for chunk, text in batch}

    existing: dict[str, dict] = {}
    if probe_existing:
        existing = await store.get_many(collection, list(wanted))

    to_embed: list[str] = []
    pending: list[tuple[str, PackedChunk, str]] = []
    revector: set[str] = set()
    retag: dict[str, tuple[int, int, list]] = {}
    for key, (chunk, text) in wanted.items():
        content_hash = embedder.content_hash(text)
        stored = existing.get(key)
        if stored is not None:
            if stored.get("contentHash") == content_hash:
                # Same key and same embedded text: vectors and content are already right.
                # The *spans* need not be, since neither the key (P2) nor the embedded
                # text moves when code above the chunk shifts. This path then writes a
                # manifest saying the file is current, so every later sync takes the fast
                # path and stale line numbers become permanent. P10's retag is the same
                # answer the reconcile gives, for the same reason.
                occurrences = [list(span) for span in chunk.occurrences]
                if (stored.get("startLine"), stored.get("endLine"),
                        stored.get("occurrences")) != (chunk.start_line, chunk.end_line,
                                                       occurrences):
                    retag[key] = (chunk.start_line, chunk.end_line, occurrences)
                result.already_present += 1
                result.reused += 1
                continue
            # Same content, different embedded text: the neighbour supplying the overlap
            # changed. P12's revector.
            revector.add(key)
        pending.append((key, chunk, content_hash))
        to_embed.append(text)

    if retag:
        # Display metadata only: no vectors, no re-keying, and safe without a CAS gate
        # because the content hash it rests on was just confirmed (P24).
        (await store.retag_many(collection, retag)).raise_for_failures()
        result.retagged += len(retag)

    if not pending:
        return

    vectors = await embedder.embed_documents(to_embed)
    documents: dict[str, dict] = {}
    replacements: dict[str, dict] = {}
    written_terms: list[list[str]] = []
    for (key, chunk, content_hash), dense in zip(pending, vectors):
        if dense is None:
            # The model could not hold this text; the client already logged it. Dropping one
            # chunk is right, but it must be visible in the result.
            result.oversized += 1
            continue
        terms = tokenize(chunk.content)
        document = _chunk_document(chunk, content_hash, dense,
                                   encode_tokens(terms).as_pair())
        result.embedded += 1
        if key in revector:
            replacements[key] = document
            result.revectored += 1
        else:
            documents[key] = document
            written_terms.append(terms)

    if documents:
        outcome = await store.insert_many(collection, documents)
        outcome.raise_for_failures()
        result.stored += len(outcome.stored)
        result.already_present += len(outcome.skipped)
        if outcome.skipped:
            # Raced, or the probe was skipped on a fresh collection that was not fresh.
            # Their terms were counted when they were first written.
            skipped = set(outcome.skipped)
            written_terms = [terms for (key, _, _), terms
                             in zip(pending, written_terms) if key not in skipped]
    if replacements:
        (await store.replace_many(collection, replacements)).raise_for_failures()

    if written_terms:
        # One delta per batch, not per document (§4.5). `df` is keyed by sparse dimension
        # (P18), so the delta is built from the dimensions the chunks occupy.
        dimensions = [[str(index) for index in encode_tokens(terms).indices]
                      for terms in written_terms]
        await stats.apply_delta(len(written_terms), df_delta_for(dimensions))


def _chunk_document(chunk: PackedChunk, content_hash: str, dense: list[float],
                    sparse: list[list[float]]) -> dict:
    suffix = Path(chunk.relative_path).suffix
    return Chunk(
        relative_path=chunk.relative_path,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        content=chunk.content,
        content_hash=content_hash,
        language=language_for(chunk.relative_path) or "",
        file_extension=suffix,
        occurrences=[list(span) for span in chunk.occurrences],
        dense_vector=dense,
        sparse_vector=sparse,
        indexed_at=utc_now(),
    ).to_document()
