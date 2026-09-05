"""What is indexed, how far along it is, and whether it can be searched. [spec §7.1]

One module because there are two front ends, the `status` MCP tool and `cbcodesearch status`,
and two front ends go wrong by disagreeing. The agent and the user looking at the same
collection must be told the same story.

Everything here is read from **Couchbase**, never from process memory, which keeps it
correct across restarts and across the three editor windows sharing one cluster:

- `__meta__` per collection is the registry of what exists (there is no second list);
- `__stats__` carries the corpus size, `__sync__` the last pass and the build time;
- `__lease:sync__` carries the *live* run (stage, files, chunks), so a server doing none
  of the work can still report what another one is doing;
- the index service supplies the build percentage, because `system:indexes` only says
  online or not, and a BHIVE build over a real corpus looks identical from there for
  minutes.

The one thing not in Couchbase is the failure of a *background* index: it lives in this
process's coordinator until the next run overwrites it, and is surfaced here because a
first index that died is otherwise indistinguishable from one still working.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .store import keys as k
from .store.couchbase import CouchbaseStore
from .store.indexes import ALL_INDEXES, ONLINE, VECTOR_INDEXES, BuildProgress, IndexManager
from .store.lease import STALE_AFTER_SECONDS
from .store.schema import Lease, Meta, SyncState

log = logging.getLogger(__name__)

#: A lease outlives its holder by design (P6: TTL, not liveness), so a status report that
#: cannot tell "actively working" from "orphaned, waiting out the TTL" is as good as wrong
#: to whoever reads it. A holder healthy enough to do anything heartbeats every 30s, so
#: three missed beats is a real signal rather than a slow batch.
#:
#: The same threshold the lease uses to decide a holder is gone, imported rather than
#: repeated: a report that says "likely dead" while `index` refuses to take over is the
#: one contradiction a reader cannot act on, and two constants is how that happens.
STALE_LEASE_SECONDS = float(STALE_AFTER_SECONDS)


@dataclass
class CodebaseStatus:
    """One codebase, as the cluster sees it."""

    codebase_path: str
    collection: str
    chunks: int = 0
    files: int = 0
    #: `{index name: state}` from `system:indexes`: the authority on *whether* it serves.
    states: dict[str, str] = field(default_factory=dict)
    #: `{index name: BuildProgress}` from the index service: the authority on *how far*.
    progress: dict[str, BuildProgress] = field(default_factory=dict)
    sync: SyncState | None = None
    #: A run in flight right now, anywhere in the cluster.
    lease: Lease | None = None
    #: A background index in *this* process that failed.
    error: str = ""

    @property
    def searchable(self) -> bool:
        """Both vector arms online. Documents load first and the indexes build after, so
        "fully loaded" and "searchable" are genuinely different states (P-INV-3)."""
        return all(self.states.get(name) == ONLINE for name in VECTOR_INDEXES)

    @property
    def building(self) -> bool:
        return bool(self.states) and not self.searchable

    @property
    def unfinished(self) -> bool:
        """Documents loaded, no vector index, and nobody working on it.

        The state a killed run leaves behind, and the one `status` used to describe as a
        plain fact: "not searchable (ix_dense: absent)", which reads as a property of the
        codebase rather than as a job that stopped halfway and can be resumed for free.
        """
        return bool(self.chunks) and not self.searchable and self.lease is None

    def remedy(self) -> str:
        """What to do about `unfinished`, in the words of the command that does it."""
        return (f"interrupted before its indexes were built. The documents are loaded, so "
                f"`index {self.codebase_path}` resumes from there rather than re-embedding")

    @property
    def documents(self) -> int:
        """What the *indexes* count through: every document in the collection, not only
        the chunks (manifests and the three system documents are indexed too)."""
        return self.chunks + self.files + 3 if self.chunks else 0

    def index_line(self) -> str:
        """Per-leg state, with the percentage wherever the index service offers one."""
        parts = []
        for name in ALL_INDEXES:
            state = self.states.get(name)
            if state is None:
                parts.append(f"{name}: absent")
            elif state == ONLINE:
                parts.append(f"{name}: online")
            else:
                found = self.progress.get(name)
                parts.append(f"{name}: "
                             f"{found.describe(self.documents) if found else state}")
        return ", ".join(parts)

    def describe(self) -> str:
        """The one-codebase report."""
        lines = [f"{self.codebase_path}",
                 f"  collection   {self.collection}",
                 f"  corpus       {self.chunks} chunks from {self.files} files",
                 f"  indexes      {self.index_line()}",
                 f"  searchable   {'yes' if self.searchable else 'not yet'}"]
        if self.sync is not None:
            lines.append(f"  last sync    {self.sync.last_sync_at}"
                         f" ({self.sync.last_sync_duration_ms} ms)")
            if self.sync.indexes_built_at:
                lines.append(f"  built        {self.sync.indexes_built_at}")
            if self.sync.rebuild_pending:
                lines.append("  WARNING      a codebook rebuild failed; the next sync "
                             "repairs it")
        if self.lease is not None:
            lines.append(f"  IN PROGRESS  {_live(self.lease)}")
        if self.error:
            lines.append(f"  FAILED       {self.error}")
        if self.unfinished:
            lines.append(f"  UNFINISHED   {self.remedy()}")
        return "\n".join(lines)

    def one_line(self) -> str:
        """The listing form: one codebase per line, for "what can I search?"."""
        if self.lease is not None:
            state = _live(self.lease)
        elif self.error:
            state = f"FAILED: {self.error}"
        elif self.searchable:
            state = "searchable"
        elif self.unfinished:
            state = f"not searchable, {self.remedy()}"
        else:
            state = f"not searchable ({self.index_line()})"
        return (f"{self.codebase_path}: {self.chunks} chunks, {self.files} files, "
                f"{state}")


def _seconds_since(timestamp: str) -> float | None:
    if not timestamp:
        return None
    try:
        when = datetime.fromisoformat(timestamp)
    except ValueError:  # pragma: no cover - a hand-edited or foreign document
        return None
    return (datetime.now(UTC) - when).total_seconds()


def _eta(lease: Lease) -> str:
    """How long the holder still has, or "" when nothing honest can be said.

    The same rule `IndexProgress.eta_seconds` uses, computed from the lease instead: files
    remaining at the average rate so far, and only once enough files are done for that
    average to mean anything. A status report with no ETA sends a caller back to poll
    blindly, which is what six identical "indexing" lines cost the last time.
    """
    elapsed = _seconds_since(lease.started_at)
    if elapsed is None or elapsed <= 0:
        return ""
    if lease.files_done < 5 or lease.files_done >= lease.files_total:
        return ""
    remaining = (elapsed / lease.files_done) * (lease.files_total - lease.files_done)
    return _duration(remaining)


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def _live(lease: Lease) -> str:
    """A run in flight, described by whatever it has actually published, or, when the
    heartbeat has gone quiet, described as what it is: a holder that most likely died
    without releasing, not one still working (P6: the lease outlives a dead holder by
    design, but a status report must not read that as progress).

    Chunks come before files because embedding is what the wait is made of: on a large
    file, files-done can sit still for minutes while chunks climb steadily.
    """
    parts = [lease.stage or "starting"]
    if lease.chunks_seen:
        parts.append(f"{lease.embedded}/{lease.chunks_seen} chunks embedded")
    elif lease.embedded:
        # A stage that has stopped counting chunks still knows how many it embedded, and
        # "2910/0" reads as a broken denominator rather than as progress.
        parts.append(f"{lease.embedded} chunks embedded")
    if lease.files_total:
        parts.append(f"{lease.files_done}/{lease.files_total} files")
    elif lease.files_done:
        parts.append(f"{lease.files_done} files")
    eta = _eta(lease)
    if eta:
        parts.append(f"~{eta} left")
    if lease.pid == os.getpid():
        # Work migrates between the servers of several open editor windows, so a pid with
        # no owner named makes a hand-off look like a restart (§6.2).
        report = f"{', '.join(parts)} in this server"
    else:
        where = f" on {lease.host}" if lease.host else ""
        report = f"{', '.join(parts)}{where} (pid {lease.pid})"

    age = _seconds_since(lease.heartbeat_at)
    if age is not None and age > STALE_LEASE_SECONDS:
        report += (f". STALE: no heartbeat for {age:.0f}s, likely dead; "
                   f"the next sync attempt takes over once its lease expires")
    return report


async def status_for(store: CouchbaseStore, meta: Meta, *, error: str = "",
                     with_progress: bool = True) -> CodebaseStatus:
    """Everything about one codebase. Never raises for a half-written collection: a
    status call is what someone reaches for *because* something looks wrong."""
    collection = k.collection_name(meta.codebase_path)
    status = CodebaseStatus(codebase_path=meta.codebase_path, collection=collection,
                            error=error)

    documents = await store.get_many(collection, [k.STATS_KEY, k.SYNC_KEY,
                                                  k.SYNC_LEASE_KEY])
    stats = documents.get(k.STATS_KEY)
    if stats:
        status.chunks = stats.get("documentCount", 0)
    sync = documents.get(k.SYNC_KEY)
    if sync:
        status.sync = SyncState.from_document(sync)
        status.files = status.sync.file_count
    lease = documents.get(k.SYNC_LEASE_KEY)
    if lease:
        status.lease = Lease.from_document(lease)

    if not status.files:
        # No snapshot yet (a first index writes manifests but no tree), so count the
        # manifests themselves rather than reporting zero files over a real corpus.
        status.files = len(await store.scan_keys(collection, k.FILE_PREFIX))

    manager = IndexManager(store, collection, codebase_path=meta.codebase_path)
    try:
        status.states = await manager.states()
    except Exception as exc:  # noqa: BLE001 - a status call must still print
        log.warning("could not read index states for %s: %s", collection, exc)
    # Only worth a round trip when something is actually mid-build.
    if with_progress and status.building:
        status.progress = await manager.build_progress()
    return status


async def all_statuses(store: CouchbaseStore, *,
                       with_progress: bool = True) -> list[CodebaseStatus]:
    """Every codebase this machine has indexed (§7.1: the collections are the registry)."""
    from .search.hybrid import indexed_codebases

    return [await status_for(store, meta, with_progress=with_progress)
            for meta in await indexed_codebases(store)]


def render_all(statuses: list[CodebaseStatus], *, roots: tuple = (),
               queued: tuple = (), indexing_now: str = "") -> str:
    """The no-codebase listing, plus the roots that are *not* indexed.

    Naming the un-indexed roots is the difference between an agent that knows what to do
    next and one that concludes the code does not exist: in a multi-root workspace the
    useful answer is usually "that repo has not been indexed yet".

    `queued` and `indexing_now` come from the server's own coordinator rather than from the
    cluster, because a codebase waiting its turn has written nothing yet: no collection, no
    lease, nothing a second server could read. Without them a queue of six looks exactly
    like six codebases nobody has asked for.
    """
    lines = []
    if statuses:
        # "Indexed" would be premature for an entry still loading (the first real index run
        # listed "0 chunks, indexing" under an "indexed" banner). Count by state instead,
        # so the header already answers "can I search yet?".
        total = len(statuses)
        ready = sum(1 for status in statuses if status.searchable)
        if ready == total:
            lines.append(f"{total} codebase(s) on this machine, all searchable:")
        elif ready:
            lines.append(f"{total} codebase(s) on this machine: {ready} searchable, "
                         f"{total - ready} not yet:")
        else:
            lines.append(f"{total} codebase(s) on this machine, none searchable yet:")
        lines += [f"  {status.one_line()}" for status in statuses]
    else:
        lines.append("Nothing is indexed on this machine yet.")

    indexed = {status.codebase_path for status in statuses}
    missing = [str(root) for root in roots if str(root) not in indexed]
    if missing:
        lines.append("")
        waiting = {path: position for position, path in enumerate(queued)}
        if indexing_now in missing or waiting:
            lines.append("Not searchable yet; this server is working through them one at "
                         "a time, so each becomes searchable as it finishes:")
        else:
            lines.append("On this server's sync list but NOT indexed: call index "
                         "with the path to make it searchable:")
        for path in missing:
            if path == indexing_now:
                lines.append(f"  {path} - indexing now")
            elif path in waiting:
                ahead = waiting[path] + (1 if indexing_now else 0)
                lines.append(f"  {path} - queued, {ahead} ahead of it")
            else:
                lines.append(f"  {path}")
    return "\n".join(lines)
