"""Incremental sync: scan → diff → reconcile → snapshot. [spec §5.1, §5.3, §4.6, §6.3]

This is the pass that runs on a timer. The bulk indexer (`indexer.py`) answers "make this
codebase searchable"; this answers "keep it that way for nothing". It runs every five
minutes forever, so its cost when nothing changed has to be approximately zero.

Three layers of avoidance get it there, each correct only because of the one under it:

**The Merkle root.** A scan producing the same root hash as the stored one means no file's
*content* changed, and the pass ends having read no file bytes (§4.6).

**The (size, mtime_ns) short-circuit.** When the root differs, only files whose stat moved
are read. The hazard (an edit that preserves both) is covered by a full hash every
`CBCODESEARCH_FULL_HASH_EVERY_N_SYNCS` passes, so drift self-corrects within ~100 minutes at the
defaults, immediately under `rehash`.

**The manifest fast path.** Even for a file the diff hands over, the reconcile skips it
when its stored manifest already records this exact content under this exact config. This
makes a *crashed* pass cheap to finish: the killed run's completed files are durable, so
the restart re-chunks them, finds the manifest current, and embeds nothing.

Two things deliberately do **not** come from the Merkle tree, because the tree is an
accelerator that may be missing (§4.6), and inferring deletions from a missing accelerator
would delete nothing rather than everything: silent, permanent drift.

**P26: the full-hash pass reconciles against the manifests, not just the tree.** Every
`FULL_HASH_EVERY_N_SYNCS` passes, the manifest keys are listed and compared with the keys
the scan implies. A manifest with no file behind it is a deletion the tree never saw (it
was indexed by `build_index`, which writes no tree; or the snapshot is missing; or a crash
landed between the two). The same pass then sweeps orphaned chunks, which needs the
manifests read anyway, so the expensive pass is expensive once and the cheap pass stays
cheap. The *common* case (a file deleted between two syncs) still comes from the tree at
no extra cost.

Changed files are reconciled **before** removed ones. A rename arrives as both, and doing
the add first keeps §5.2's insert-before-delete property across files as well as within
one: a search in the window sees the file under both names, never under neither.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings
from ..embed.ollama import OllamaEmbedder
from ..scan import merkle
from ..scan.walk import scan
from ..store import keys as k
from ..store.couchbase import CouchbaseStore, process_identity
from ..store.indexes import ALL_INDEXES, ONLINE, IndexManager
from ..store.schema import SyncState, utc_now
from ..store.stats import StatsStore
from .churn import ZERO, Churn, describe, due_for_rebuild
from .indexer import IndexProgress, embedded_text, file_chunks
from .reconcile import (
    LOST,
    MAX_FAILURES,
    POISONED,
    SKIPPED,
    Desired,
    reconcile_deleted_file,
    reconcile_file,
    record_failure,
    sweep_orphans,
)

log = logging.getLogger(__name__)

#: Progress is reported at most this often, so a sync of ten thousand unchanged files
#: does not spend its time formatting lines nobody reads.
PROGRESS_INTERVAL_SECONDS = 1.0


@dataclass
class SyncResult:
    """What one pass did and, as much as the counts, what it avoided."""

    codebase_path: str
    collection: str
    fingerprint: str = ""
    files_scanned: int = 0
    files_added: int = 0
    files_modified: int = 0
    files_removed: int = 0
    files_unchanged: int = 0
    #: Files whose bytes were read to compute a content hash. The number the Merkle tree
    #: exists to keep near zero.
    files_hashed: int = 0
    full_hash: bool = False
    #: The diff's own detection, captured after the empty-scan guard. Unlike
    #: `files_removed`, which also counts what the manifest sweep finds, these carry
    #: exactly what the scan decided: the thing a harness can hold against `git diff`.
    added_paths: tuple[str, ...] = ()
    modified_paths: tuple[str, ...] = ()
    removed_paths: tuple[str, ...] = ()
    files_reconciled: int = 0
    #: Handed over by the diff, then skipped by the manifest fast path: the shape a
    #: resumed pass takes.
    files_current: int = 0
    files_failed: int = 0
    files_poisoned: int = 0
    files_lost: int = 0
    inserted: int = 0
    deleted: int = 0
    revectored: int = 0
    retagged: int = 0
    embedded: int = 0
    reused: int = 0
    oversized: int = 0
    #: Full-hash pass only (P26).
    manifests_removed: int = 0
    orphans_swept: int = 0
    #: P13's other half: the full-hash sweep recomputes `__stats__` from the chunks that
    #: actually exist, so CAS-delta drift is bounded by one sweep interval instead of
    #: accumulating forever. `stats_corrected` is the `documentCount` error it found.
    stats_rebuilt: bool = False
    stats_corrected: int = 0
    #: Normally empty: the indexes exist by the time a sync runs. Non-empty when this pass
    #: finished what a killed `build_index` started (P-INV-3).
    indexes_built: tuple[str, ...] = ()
    #: This pass saw every vector index online, built here or already there. What lets the
    #: *next* idle sync skip the index service entirely.
    indexes_online: bool = False
    #: P14. Normally empty: the gate is lax enough that ordinary work never reaches it.
    codebook_rebuilt: tuple[str, ...] = ()
    rebuild_seconds: float = 0.0
    #: Mutations since the codebook was trained, *after* this pass; zero when this pass
    #: retrained it.
    churn: Churn = field(default_factory=Churn)
    #: A rebuild dropped the indexes and then failed. The next sync repairs it.
    rebuild_pending: bool = False
    snapshot_written: bool = False
    duration_seconds: float = 0.0
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.deleted or self.revectored or self.retagged)

    @property
    def reuse_rate(self) -> float:
        """Share of vectors that cost nothing: harvested from departing chunks, or never
        needed because the chunk was already correct. Embedding is the expensive leg of a
        sync, so this is the number that says whether an incremental pass earned its keep
        (§5.1)."""
        total = self.embedded + self.reused
        return self.reused / total if total else 1.0

    def summary(self) -> str:
        if not (self.changed or self.files_failed or self.files_current
                or self.stats_corrected):
            return (f"nothing changed ({self.files_scanned} files, "
                    f"{self.files_hashed} hashed) in {self.duration_seconds:.1f}s")
        parts = [(f"{self.files_added} added, {self.files_modified} modified, "
                  f"{self.files_removed} removed")]
        if self.files_current:
            parts.append(f"{self.files_current} already current")
        for count, label in ((self.inserted, "inserted"), (self.deleted, "deleted"),
                             (self.revectored, "revectored"), (self.retagged, "retagged")):
            if count:
                parts.append(f"{count} chunks {label}")
        if self.embedded or self.reused:
            parts.append(f"{self.embedded} embedded, {self.reused} reused "
                         f"({self.reuse_rate:.0%})")
        if self.indexes_built:
            parts.append(f"built {', '.join(self.indexes_built)}")
        if self.codebook_rebuilt:
            parts.append(f"retrained the codebook in {self.rebuild_seconds:.1f}s")
        if self.rebuild_pending:
            parts.append("a codebook rebuild failed; the next sync will repair it")
        if self.stats_corrected:
            parts.append(f"corrected the corpus count by {self.stats_corrected:+d}")
        for count, label in ((self.oversized, "chunks too long to embed"),
                             (self.files_failed, "files failed"),
                             (self.files_poisoned, "files skipped as poison"),
                             (self.files_lost, "files left to another server"),
                             (self.manifests_removed, "stale manifests removed"),
                             (self.orphans_swept, "orphans swept")):
            if count:
                parts.append(f"{count} {label}")
        return ", ".join(parts) + f" in {self.duration_seconds:.1f}s"


async def sync_codebase(root: str | Path, settings: Settings, *,
                        rehash: bool = False, sweep: bool | None = None,
                        on_progress: Callable[[IndexProgress], None] | None = None,
                        store: CouchbaseStore | None = None,
                        embedder: OllamaEmbedder | None = None) -> SyncResult:
    """Bring one already-indexed codebase up to date with the disk.

    `sweep` defaults to "whenever this is a full-hash pass" (P26); pass it explicitly to
    force or suppress the manifest reconciliation and orphan sweep.
    """
    started = time.monotonic()
    started_at = utc_now()
    resolved = k.resolve_root(root)
    collection = k.collection_name(resolved)

    owns_store = store is None
    owns_embedder = embedder is None
    store = store or CouchbaseStore(settings)
    embedder = embedder or OllamaEmbedder(settings)
    try:
        if owns_store:
            await store.open()
        # Raises NotIndexed when the codebase was never indexed, IncompatibleCollection
        # when this server's configuration disagrees with what is stored (P4). Both before
        # a single byte is read from disk.
        meta = await store.require_compatible_meta(collection, str(resolved))
        result = SyncResult(codebase_path=str(resolved), collection=collection,
                            fingerprint=meta.fingerprint)

        state, cas = await _read_state(store, collection)
        counter = state.full_hash_counter if state else 0
        full = rehash or merkle.due_for_full_hash(
            counter, settings.full_hash_every_n_syncs)
        previous = await _read_tree(store, collection, state)
        if previous is None and not full:
            # No usable snapshot: every file reads as added and no file reads as removed,
            # so the manifest reconciliation is the only thing that can find deletions.
            full = True

        progress = IndexProgress(stage="scanning")
        report = _Reporter(on_progress, progress, started)
        report(force=True)

        scanned = scan(resolved, max_file_bytes=settings.max_file_bytes,
                       custom_patterns=settings.custom_ignore_patterns)
        diff = merkle.diff(resolved, scanned.files, previous, full_hash=full)

        result.files_scanned = len(scanned.files)
        result.files_added = len(diff.added)
        result.files_modified = len(diff.modified)
        result.files_unchanged = diff.unchanged
        result.files_hashed = diff.hashed
        result.full_hash = full

        # A corpus does not usually become empty. An unmounted volume, a moved checkout or
        # a failed enumerator looks exactly like this, and both deletion paths (the diff
        # below and the manifest reconciliation in `_sweep`) would delete the entire index
        # on the strength of it. Refuse, and let `delete` be how a user says they meant it.
        empty_scan = not scanned.files
        if empty_scan and (diff.removed or await _has_manifests(store, collection)):
            log.warning("%s: the scan found no files at all; keeping the index rather "
                        "than deleting %d files from it", collection, len(diff.removed))
            diff.removed = ()

        result.added_paths = tuple(diff.added)
        result.modified_paths = tuple(diff.modified)
        result.removed_paths = tuple(diff.removed)

        log.info("sync %s: %s", resolved, diff.summary())

        await _reconcile_all(store, embedder, settings, resolved, collection, meta,
                             diff, scanned, result,
                             report=report)

        # One `system:indexes` query, and the only thing that rescues a collection whose
        # `build_index` was killed before the DDL ran (P-INV-3): its data would converge
        # here and stay unsearchable forever. `changed` alone was not enough to reach it,
        # because the run that needs rescuing is the one that leaves nothing to change: it
        # wrote every document and died before the DDL, so the next sync is idle and used
        # to skip the repair. Seen live, a codebase sat fully loaded and permanently
        # unsearchable. `indexes_built_at` is the cheap local answer, already in the state
        # document this pass has read, and it is set on every collection whose indexes are
        # known to exist, so a steady-state sync still goes nowhere near the index service.
        unconfirmed = state is None or not state.indexes_confirmed_at
        if result.changed or unconfirmed or state.rebuild_pending:
            progress.stage = "building indexes"
            report(force=True)
            await _ensure_indexes(store, collection, meta, result)

        if full if sweep is None else sweep:  # P26, or the caller overriding it
            progress.stage = "sweeping"
            report(force=True)
            await _sweep(store, collection, scanned, result, before=started_at,
                         reconcile_manifests=not empty_scan)

        # P14: retrain the codebook when the corpus has churned far enough to have moved
        # out from under it. Only after a pass that changed something (an idle sync cannot
        # have crossed a threshold it did not move) and **after the sweep**, whose
        # deletions are churn like any other. Before it, a pass whose only change came
        # from the sweep skipped the gate and then wrote a *zeroed* counter, silently
        # discarding everything accumulated since the last build.
        if result.changed:
            progress.stage = "rebuilding the codebook"
            await _maybe_rebuild(store, collection, meta, state, result, report=report)

        await _write_state(store, collection, state, previous, cas, diff, result,
                           counter=counter, full=full,
                           duration_ms=int((time.monotonic() - started) * 1000))

        result.duration_seconds = time.monotonic() - started
        progress.stage = "done"
        report(force=True)
        log.info("synced %s: %s", resolved, result.summary())
        return result
    finally:
        if owns_embedder:
            await embedder.close()
        if owns_store:
            await store.close()


async def _reconcile_all(store, embedder, settings: Settings, root: Path,
                         collection: str, meta, diff: merkle.Diff, scanned,
                         result: SyncResult, *, report: _Reporter) -> None:
    """Reconcile every changed file, then every removed one."""
    changed = diff.changed
    if not (changed or diff.removed):
        return

    stats = StatsStore(store, collection)
    identity = process_identity()
    progress = report.progress
    progress.stage = "reconciling"
    progress.files_total = len(changed) + len(diff.removed)
    report(force=True)

    if changed:
        # Only now is the model needed: an idle sync, or one that only deletes, never
        # touches Ollama. `open` is idempotent, so a caller sharing one embedder across
        # roots probes once, and a caller handing over an *unopened* one (the CLI does) is
        # not left with an embedder that raises on first use. Probing here also
        # re-validates `__meta__` against the dimension the model actually serves, which
        # the earlier check could not know (P4).
        info = await embedder.open()
        await store.require_compatible_meta(collection, result.codebase_path,
                                            info.dimension)

    stat_of = {file.relative_path: file for file in scanned.files}
    for relative_path in changed:
        await _reconcile_one(store, embedder, settings, root, collection, meta,
                             relative_path, stat_of.get(relative_path), stats,
                             identity, result)
        progress.files_done += 1
        progress.embedded, progress.reused = result.embedded, result.reused
        progress.chunks_written = result.inserted
        report()
        # P-INV-28: tree-sitter holds the GIL, so hand the loop back between files or a
        # search served by the same process waits for the whole sync.
        await asyncio.sleep(0)

    for relative_path in diff.removed:
        outcome = await reconcile_deleted_file(store, collection, relative_path)
        result.files_removed += 1
        result.deleted += outcome.deleted
        if outcome.outcome == LOST:
            result.files_lost += 1
        progress.files_done += 1
        report()


async def _reconcile_one(store, embedder, settings: Settings, root: Path,
                         collection: str, meta, relative_path: str, scanned_file,
                         stats: StatsStore, identity: str, result: SyncResult) -> None:
    if await _is_poison(store, collection, relative_path):
        result.files_poisoned += 1
        return

    try:
        chunks, raw = file_chunks(root, relative_path, settings)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        # §5.4: one bad file must not stop a sync, and the count lives in the manifest so
        # it survives the restart that a poison file tends to cause.
        reason = f"{type(exc).__name__}: {exc}"
        await record_failure(store, collection, relative_path, reason,
                             fingerprint=meta.fingerprint, indexer_id=identity)
        result.files_failed += 1
        result.failures.append((relative_path, reason))
        return

    desired: dict[str, Desired] = {}
    for chunk in chunks:
        text = embedded_text(chunk, header=settings.chunk_header)
        desired[k.chunk_key(relative_path, chunk.content)] = Desired(
            chunk, text, embedder.content_hash(text))

    outcome = await reconcile_file(
        store, collection, relative_path, desired=desired,
        # Hashed from the bytes we actually chunked, never from the scan's earlier read:
        # a manifest whose hash and chunks disagree would make the fast path skip a file
        # that was never correctly indexed.
        file_hash=hashlib.sha256(raw).hexdigest(), fingerprint=meta.fingerprint,
        embedder=embedder, stats=stats, indexer_id=identity,
        size=scanned_file.size if scanned_file else len(raw),
        mtime_ns=scanned_file.mtime_ns if scanned_file else 0)

    if outcome.outcome == SKIPPED:
        result.files_current += 1
    elif outcome.outcome == POISONED:
        result.files_poisoned += 1
    elif outcome.outcome == LOST:
        result.files_lost += 1
    else:
        result.files_reconciled += 1
    result.inserted += outcome.inserted
    result.deleted += outcome.deleted
    result.revectored += outcome.revectored
    result.retagged += outcome.retagged
    result.embedded += outcome.embedded
    result.reused += outcome.reused
    result.oversized += outcome.oversized


async def _ensure_indexes(store, collection: str, meta, result: SyncResult) -> None:
    dimension = (meta.embedding or {}).get("dimension")
    if not dimension:  # pragma: no cover - `__meta__` always records what it probed
        log.warning("%s records no embedding dimension; leaving the indexes alone",
                    collection)
        return
    outcome = await IndexManager(store, collection,
                                 codebase_path=result.codebase_path).ensure(
        dimension=dimension)
    result.indexes_built = outcome.built
    result.indexes_online = outcome.online
    if outcome.built:
        log.info("sync built %s on %s", ", ".join(outcome.built), collection)


async def _maybe_rebuild(store, collection: str, meta, state: SyncState | None,
                         result: SyncResult, *, report: _Reporter) -> None:
    """The churn gate (P14), and the one place a sync drops an index.

    Three preconditions, each a way this could otherwise make things worse:

    - **the corpus must be non-empty**, or the build has nothing to train on (P-INV-3)
      and we would drop the indexes and fail to put them back;
    - **every index must be online now**, because dropping under a live searcher is the
      one operation that genuinely breaks concurrent readers (§6.2), and compounding an
      already-broken index state helps nobody;
    - **the churn must exceed `REBUILD_FACTOR` times the corpus**, measured against
      `__stats__`, which is approximate by design (P13) and plenty for a gate this lax.

    A failure leaves the indexes dropped, so it sets `rebuildPending`: the next sync calls
    `ensure` whether or not it changed anything, and rebuilds what is missing. The counter
    is zeroed only on success: a rebuild that did not happen must not look like one that
    did.
    """
    stored = Churn.from_document(state.churn_since_build if state else None)
    pending = stored.plus(inserted=result.inserted, deleted=result.deleted,
                          revectored=result.revectored)
    result.churn = pending

    stats = await StatsStore(store, collection).read()
    corpus = getattr(stats, "document_count", 0)
    if not due_for_rebuild(pending, corpus):
        return

    manager = IndexManager(store, collection, codebase_path=result.codebase_path)
    dimension = (meta.embedding or {}).get("dimension")
    states = await manager.states()
    if not dimension or not all(states.get(name) == ONLINE for name in ALL_INDEXES):
        log.info("%s has churned %s but its indexes are not all online (%s); "
                 "leaving the codebook alone this pass", collection,
                 describe(pending, corpus), states or "none")
        return

    log.info("rebuilding the codebook on %s: %s", collection, describe(pending, corpus))
    report(force=True)
    started = time.monotonic()
    try:
        outcome = await manager.rebuild(dimension=dimension)
    except Exception:
        # The drop has already happened. Say so loudly and leave a mark the next pass
        # acts on, rather than a collection that is quietly unsearchable until someone
        # re-indexes it by hand.
        result.rebuild_pending = True
        log.exception("the codebook rebuild on %s failed after dropping its indexes; "
                      "the next sync will rebuild them", collection)
        return

    result.codebook_rebuilt = tuple(outcome.built)
    result.rebuild_seconds = time.monotonic() - started
    result.churn = ZERO
    log.info("rebuilt %s on %s in %.1fs; nothing was re-embedded",
             ", ".join(outcome.built), collection, result.rebuild_seconds)


async def _is_poison(store, collection: str, relative_path: str) -> bool:
    """§5.4: a file that has failed `MAX_FAILURES` times is not opened again.

    `reconcile_file` makes the same check, but too late to help: the failures that matter
    happen in the *chunker*, before the reconcile is called, and a file that reliably
    kills tree-sitter would otherwise take every future sync with it. So the manifest is
    read first: one KV get, on a file about to cost a read, a parse and an embedding round
    trip anyway, and only for files the diff handed over.
    """
    document, _ = await store.read_manifest(collection, k.file_key(relative_path))
    if document is None:
        return False
    if document.get("failures", 0) < MAX_FAILURES:
        return False
    log.debug("skipping %s: it has failed %d times", relative_path,
              document.get("failures"))
    return True


async def _has_manifests(store, collection: str) -> bool:
    """Only asked on the pathological path (a scan that found nothing), so the cost of
    listing the keys is paid exactly when something is already wrong."""
    return bool(await store.scan_keys(collection, k.FILE_PREFIX))


async def _sweep(store, collection: str, scanned, result: SyncResult, *,
                 before: str, reconcile_manifests: bool = True) -> None:
    """P26: reconcile the manifest set against the disk, then sweep orphaned chunks.

    Manifests first, sweep second, so anything the *manifest* step orphans is collected by
    the same pass: `reconcile_deleted_file` removes the manifest before the chunks, so a
    crash between its two steps leaves chunks nothing claims. In the other order they
    would wait a whole cycle to be noticed.
    """
    keys = await store.scan_keys(collection, k.FILE_PREFIX)
    expected = {k.file_key(file.relative_path) for file in scanned.files}
    stale = [key for key in keys if key not in expected] if reconcile_manifests else []

    if stale:
        # Only the strays are read: the key is a hash of the path, so `relativePath` has
        # to come out of the document, but only for the handful that look wrong.
        for document in (await store.get_many(collection, stale)).values():
            relative_path = document.get("relativePath")
            if not relative_path:  # pragma: no cover - a manifest without its own path
                continue
            outcome = await reconcile_deleted_file(store, collection, relative_path)
            if outcome.outcome != LOST:
                result.manifests_removed += 1
                result.files_removed += 1
                result.deleted += outcome.deleted
        log.info("removed %d manifests with no file behind them", result.manifests_removed)

    claimed: set[str] = set()
    for document in (await store.get_many(collection, keys)).values():
        claimed.update(document.get("chunkIds") or ())
    outcome = await sweep_orphans(store, collection, claimed=claimed, before=before)
    result.orphans_swept = outcome.deleted

    # P13, the half that was specified but never wired up: `__stats__` accumulates by CAS
    # delta, so a lost delta, a crash between write and delta, or a sweep's own deletions
    # leave it slightly wrong forever. Recompute it here, after the deletions above so it
    # counts what survives. That bounds the error to one sweep interval and gives BM25 a
    # number that is periodically exact.
    stats = StatsStore(store, collection)
    before_count = (await stats.read()).document_count
    rebuilt = await stats.rebuild()
    result.stats_rebuilt = True
    result.stats_corrected = rebuilt.document_count - before_count


# -- the snapshot (§4.6, R7) -------------------------------------------------------------


async def _read_state(store, collection: str) -> tuple[SyncState | None, int]:
    document, cas = await store.read_document(collection, k.SYNC_KEY)
    return (SyncState.from_document(document) if document else None), cas


async def _read_tree(store, collection: str, state: SyncState | None) -> merkle.Tree | None:
    if state is None:
        return None
    spills = merkle.spill_keys(state.tree)
    side = await store.get_many(collection, spills) if spills else {}
    return merkle.from_documents(state.tree, side)


def _tree_is_current(previous: merkle.Tree | None, tree: merkle.Tree) -> bool:
    """True when re-writing the snapshot would change nothing worth the write.

    The root hash alone is not enough. A file copied back with `cp -p`, or restored from
    an archive, hashes identically but carries a new `mtime_ns`; if that stat is never
    persisted the file is re-read on every sync from now on. So the leaves' stats have to
    match too, or the accelerator quietly stops accelerating.
    """
    if previous is None or previous.root_hash != tree.root_hash:
        return False
    before, after = previous.entries(), tree.entries()
    if len(before) != len(after):  # pragma: no cover - implied by the root hash
        return False
    return all(entry.size == after[path].size and entry.mtime_ns == after[path].mtime_ns
               for path, entry in before.items() if path in after)


async def _write_state(store, collection: str, state: SyncState | None,
                       previous: merkle.Tree | None, cas: int,
                       diff: merkle.Diff, result: SyncResult, *, counter: int,
                       full: bool, duration_ms: int) -> None:
    """Persist the snapshot: cheaply when the tree did not move, fully when it did."""
    # `result.churn` is authoritative when the gate ran: it is either the accumulated
    # total or zero, and only the gate knows which. When the pass changed nothing the
    # gate is skipped, so the stored total carries forward unchanged.
    churn = result.churn if result.changed else Churn.from_document(
        state.churn_since_build if state else None)
    counters = {
        "lastSyncAt": utc_now(),
        "lastSyncDurationMs": duration_ms,
        "lastResult": _last_result(result),
        "fullHashCounter": merkle.next_counter(counter, did_full_hash=full),
        "churnSinceBuild": churn.to_document(),
        "rebuildPending": result.rebuild_pending,
    }
    # Only a pass that actually built something moves this; otherwise the stored value
    # carries forward, because "when were the indexes last built" must survive every
    # ordinary sync in between.
    built_at = (utc_now() if (result.indexes_built or result.codebook_rebuilt)
                else (state.indexes_built_at if state else ""))
    if built_at:
        counters["indexesBuiltAt"] = built_at
    # Carried forward the same way, but moved by any pass that *saw* them online, not only
    # by one that built them: a collection built by `build_index` has never had a sync
    # record a build, and would otherwise re-probe the index service on every pass forever.
    confirmed_at = (utc_now() if result.indexes_online
                    else (state.indexes_confirmed_at if state else ""))
    if confirmed_at:
        counters["indexesConfirmedAt"] = confirmed_at

    if cas and _tree_is_current(previous, diff.tree):
        # The common case on a timer: bump the counters and leave the megabytes alone.
        result.snapshot_written = await store.patch_document(collection, k.SYNC_KEY,
                                                             counters)
        return

    tree_field, spilled = merkle.to_documents(diff.tree)
    # Side documents first, then the document that references them: a crash between the
    # two leaves unreferenced side docs (garbage, harmless) rather than a snapshot
    # pointing at documents that do not exist (one wasted full rescan).
    if spilled:
        (await store.upsert_many(collection, spilled)).raise_for_failures()

    document = SyncState(root_hash=diff.tree.root_hash, tree=tree_field,
                         file_count=diff.tree.file_count,
                         last_sync_at=counters["lastSyncAt"],
                         last_sync_duration_ms=duration_ms,
                         last_result=counters["lastResult"],
                         full_hash_counter=counters["fullHashCounter"],
                         churn_since_build=churn.to_document(),
                         rebuild_pending=result.rebuild_pending,
                         indexes_built_at=built_at,
                         indexes_confirmed_at=confirmed_at).to_document()
    if not await store.write_document(collection, k.SYNC_KEY, document, cas):
        # Another server synced the same codebase while we did. Its snapshot is as valid
        # as ours would have been, and this one is an accelerator: nothing to repair.
        log.debug("lost the __sync__ race for %s", collection)
        return
    result.snapshot_written = True

    stale = set(merkle.spill_keys(state.tree) if state else ()) - set(spilled)
    if stale:
        await store.remove_many(collection, sorted(stale))


def _last_result(result: SyncResult) -> dict:
    return {"added": result.files_added, "modified": result.files_modified,
            "removed": result.files_removed, "inserted": result.inserted,
            "deleted": result.deleted, "revectored": result.revectored,
            "retagged": result.retagged, "embedded": result.embedded,
            "reused": result.reused, "failed": result.files_failed,
            "fullHash": result.full_hash}


class _Reporter:
    """Throttled progress. Holds the one `IndexProgress` the pass mutates, so the CLI and
    the MCP tool render a sync exactly the way they render an index."""

    def __init__(self, on_progress, progress: IndexProgress, started: float):
        self.on_progress = on_progress
        self.progress = progress
        self.started = started
        self.last = 0.0

    def __call__(self, *, force: bool = False) -> None:
        if self.on_progress is None:
            return
        now = time.monotonic()
        if force or now - self.last >= PROGRESS_INTERVAL_SECONDS:
            self.progress.elapsed_seconds = now - self.started
            self.on_progress(self.progress)
            self.last = now
