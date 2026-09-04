"""Who syncs what, and when. [spec §6.2, §6.3, P15, P6]

Three questions, kept as separate objects because they fail differently:

**Which codebases does this server keep current?** `RootList`: the MCP client's workspace
roots when it advertises any, `CBCODESEARCH_ROOTS` when it does not, plus whatever codebases
were named explicitly this session (P15). Collections outside that list stay searchable
and stay visible in `status`; they are simply another window's job.

**May this process sync that codebase right now?** `Coordinator`: one run per codebase
inside this process (§6.3's coalescing), and one run per codebase across the cluster
(§6.2's TTL lease). Neither is a correctness mechanism: the reconcile is idempotent and
CAS-guarded, so a doubled run costs effort, never data (P6). They exist so the same repo
open in three editor windows does the work once instead of three times.

**When does it happen on its own?** `Scheduler`: an interval with jitter, and a doubling
backoff for a stack that is down.

Both coalescing layers are needed. The in-process one is exact and free: a timer tick that
lands during a manual `index` joins it rather than queueing a second pass. The lease is
cross-process, approximate, and the only thing that can see the other editor windows, but
it costs a KV round trip and can expire under a live holder, which is why the in-process
check comes first.

A joined caller **does not wait**. It returns the in-flight run's progress immediately: the
honest answer to "sync this now" when a sync is already running is to say so in
milliseconds, not to hold an agent's tool call open for the four minutes someone else's
pass has left.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..config import Settings
from ..store import keys as k
from ..store.couchbase import CollectionNotFound, CouchbaseStore, NotIndexed, StoreError
from ..store.lease import LeaseHeld, LeaseManager
from ..store.schema import Lease
from .indexer import IndexProgress, IndexResult, build_index
from .sync import SyncResult, sync_codebase

log = logging.getLogger(__name__)

#: The first retry delay after a failed tick, doubling to `MAX_BACKOFF_SECONDS`. A
#: cluster that is down should not be asked every five minutes for an hour.
BASE_BACKOFF_SECONDS = 30.0
MAX_BACKOFF_SECONDS = 1800.0


def path_of(uri: str) -> Path | None:
    """A `file://` root URI as a local path, or None for anything else.

    Clients send URIs, and the spec allows non-file schemes; a remote root is not
    something this server can scan, so it is dropped rather than guessed at.
    """
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme != "file":
        return None
    if not parsed.scheme:
        return Path(uri).expanduser()
    if parsed.netloc and parsed.netloc != "localhost":
        return None  # a UNC-style host we cannot read
    return Path(unquote(parsed.path))


class RootList:
    """What this server keeps current (P15).

    Sources are layered, not merged: the client's roots *replace* the environment fallback
    when the client has any, because a workspace that dropped a folder must stop syncing
    it (a union would keep every folder ever opened). Explicitly indexed codebases are the
    exception and always join: someone asked for that one by name.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: tuple[Path, ...] = ()
        self._client_seen = False
        self._explicit: list[Path] = []

    def from_client(self, uris: Iterable[str]) -> bool:
        """Record the client's workspace roots. True when the list actually changed.

        An empty list from a client that *has* the capability is meaningful (no folders
        are open), so it is recorded as an empty client list, not as "unknown".
        """
        roots = tuple(dict.fromkeys(
            resolved for uri in uris
            if (path := path_of(uri)) is not None
            and (resolved := _safe_resolve(path)) is not None))
        changed = not self._client_seen or roots != self._client
        self._client, self._client_seen = roots, True
        if changed:
            log.info("workspace roots: %s", ", ".join(str(r) for r in roots) or "(none)")
        return changed

    def remember(self, path: str | Path) -> None:
        """A codebase named by an explicit call joins the list for the session (P15)."""
        resolved = _safe_resolve(Path(path).expanduser())
        if resolved is not None and resolved not in self._explicit:
            self._explicit.append(resolved)
            log.info("adding %s to this server's sync list", resolved)

    def current(self) -> tuple[Path, ...]:
        base = self._client if self._client_seen else self.settings.roots
        return tuple(dict.fromkeys((*base, *self._explicit)))

    @property
    def source(self) -> str:
        if self._client_seen:
            return "the MCP client's workspace roots"
        return "CBCODESEARCH_ROOTS" if self.settings.roots else "explicitly indexed paths"

    def describe(self) -> str:
        roots = self.current()
        if not roots:
            return ("no codebases on this server's sync list: the client advertises no "
                    "workspace roots and CBCODESEARCH_ROOTS is unset")
        return f"{len(roots)} from {self.source}: " + ", ".join(str(r) for r in roots)


def _safe_resolve(path: Path) -> Path | None:
    try:
        return k.resolve_root(path)
    except OSError as exc:  # pragma: no cover - a root that vanished under us
        log.warning("ignoring root %s: %s", path, exc)
        return None


@dataclass
class Run:
    """One sync or index attempt, whatever became of it."""

    path: str
    result: SyncResult | IndexResult | None = None
    #: This process was already working on that codebase; the returned progress is its.
    joined: bool = False
    #: Another *process* holds the lease. Its own progress, for an honest report.
    holder: Lease | None = None
    progress: IndexProgress | None = None
    #: The work continues after this call returned (a background index).
    background: bool = False
    #: How many codebases this one waits for. First indexes run one at a time (§6), so a
    #: caller that asked for six needs to know five of them have not started.
    queued_behind: int = 0
    #: The run itself failed. Kept as text, because the caller is a tool result.
    error: str = ""
    duration_seconds: float = 0.0

    @property
    def ran(self) -> bool:
        return self.result is not None

    def summary(self) -> str:
        if self.error:
            return f"{self.path}: {self.error}"
        if self.result is not None:
            return f"{self.path}: {self.result.summary()}"
        if self.holder is not None:
            where = f"{self.holder.host} (pid {self.holder.pid})"
            return (f"{self.path}: a run is already in progress on {where}; "
                    f"{self.holder.stage}, {_fraction(self.holder)}")
        if self.queued_behind:
            return (f"{self.path}: queued for indexing, {self.queued_behind} ahead of it. "
                    f"One codebase is embedded at a time, so each becomes searchable as it "
                    f"finishes rather than all of them at the end")
        stage = self.progress.stage if self.progress else "starting"
        done = _fraction(self.progress) if self.progress else ""
        verb = "indexing started in the background" if self.background \
            else "a run is already in progress in this server"
        return f"{self.path}: {verb} ({stage})" + (f", {done}" if done else "")


def _fraction(progress) -> str:
    total = getattr(progress, "files_total", 0)
    done = getattr(progress, "files_done", 0)
    return f"{done}/{total} files" if total else f"{done} files"


@dataclass
class _Job:
    """A first index waiting its turn: what to run, and who to tell while it runs."""

    path: str
    work: Any
    on_progress: Callable[[IndexProgress], None] | None = None


class Coordinator:
    """Runs syncs, one per codebase at a time, in this process and in the cluster.

    `clients` yields the shared `(store, embedder)` and is awaited per run rather than
    held: the MCP server must come up against a broken stack (or `doctor` could never be
    reached), so nothing here may connect until there is actually a sync to do. One
    connection and one model probe then serve every root.
    """

    def __init__(self, settings: Settings, *,
                 clients: Callable[[], Awaitable[tuple[CouchbaseStore, Any]]],
                 sync: Callable[..., object] = sync_codebase,
                 index: Callable[..., object] = build_index) -> None:
        self.settings = settings
        self._clients = clients
        self._sync = sync
        self._index = index
        self._running: dict[str, asyncio.Task] = {}
        self._progress: dict[str, IndexProgress] = {}
        #: First indexes waiting their turn, oldest first, and the one being run. A whole
        #: workspace arrives as one `index` call, and running six at once against one
        #: Ollama only makes them queue inside it: the same total wait, but nothing
        #: searchable until the end, and six half-built indexes to strand if the server
        #: exits (§6, the reason the CLI has always done these in order).
        self._pending: list[_Job] = []
        self._active: str = ""
        self._worker: asyncio.Task | None = None
        #: How a *background* run reports what became of it. A first index returns to its
        #: caller long before it finishes, so the outcome, above all a failure, has
        #: nowhere else to go; `status` reads this.
        self._last: dict[str, Run] = {}

    def in_flight(self, path: str | Path) -> IndexProgress | None:
        return self._progress.get(str(k.resolve_root(path)))

    def last_run(self, path: str | Path) -> Run | None:
        return self._last.get(str(k.resolve_root(path)))

    def queued(self) -> tuple[str, ...]:
        """Codebases waiting for a first index, in the order they will run."""
        return tuple(job.path for job in self._pending)

    def indexing_now(self) -> str:
        """The codebase this server is embedding, if any. One at a time by construction."""
        return self._active

    def recent_runs(self) -> tuple[Run, ...]:
        """Every finished run this process remembers, one per codebase (the latest)."""
        return tuple(self._last.values())

    async def sync(self, path: str | Path, *, rehash: bool = False,
                   on_progress: Callable[[IndexProgress], None] | None = None) -> Run:
        """Sync one codebase, or explain who already is.

        Never raises for "someone else is doing it": that is an outcome, not an error.
        Real failures (an unreachable cluster, a codebase that was never indexed) do
        propagate: the caller has to be able to tell those apart.
        """
        resolved = str(k.resolve_root(path))
        started = time.monotonic()

        joined = self._join(resolved, started)
        if joined is not None:
            # §6.3: a timer tick during a manual sync is a no-op, not a second pass.
            return joined

        async def work(store, embedder, report):
            return await self._sync(resolved, self.settings, rehash=rehash,
                                    store=store, embedder=embedder, on_progress=report)

        task = self._start(resolved, work=work, stage="scanning", on_progress=on_progress)
        try:
            run = await task
        except CollectionNotFound:
            # The run takes the sync lease before it reads `__meta__`, and the lease is a
            # document in the very collection a never-indexed codebase does not have. So
            # the "was this ever indexed" answer arrives here, from the lease, rather than
            # from the gate that is meant to give it. Same answer either way: callers that
            # build a first index (`_index_one`, `sync_all`, `tick`) catch `NotIndexed`.
            raise NotIndexed(resolved) from None
        finally:
            self._release(resolved)
        run.duration_seconds = time.monotonic() - started
        return run

    async def index(self, path: str | Path, *, rebuild: bool = False,
                    on_progress: Callable[[IndexProgress], None] | None = None) -> Run:
        """Index a codebase for the first time, and **return without waiting**.

        A first index is minutes to hours of embedding, so awaiting it would hold an
        agent's tool call open for the whole run, the one thing §7.1 says this tool must
        not do. The work continues on the event loop; `status` is how anyone finds out
        where it got to, which is why the outcome is kept in `_last` rather than only
        returned.
        """
        resolved = str(k.resolve_root(path))
        started = time.monotonic()

        joined = self._join(resolved, started)
        if joined is not None:
            return joined

        # The lease needs a collection to write its document into, but a first index is
        # exactly the case where the collection does not exist yet; `sync` never hits
        # this because it only runs on an already-indexed codebase. Creating it here is
        # safe under a race: create_collection treats CollectionAlreadyExistsException as
        # success, the existing answer to "two servers reached this at once".
        store, _ = await self._clients()
        collection = k.collection_name(resolved)
        try:
            await store.create_collection(collection)
        except Exception as exc:  # noqa: BLE001 - reported on the Run, not raised
            return Run(path=resolved, error=f"could not create the collection ({exc})",
                       duration_seconds=time.monotonic() - started)

        async def work(store, embedder, report):
            return await self._index(resolved, self.settings, rebuild=rebuild,
                                     store=store, embedder=embedder, on_progress=report)

        behind = self._enqueue(resolved, work=work, on_progress=on_progress)
        return Run(path=resolved, background=True, queued_behind=behind,
                   progress=self._progress.get(resolved),
                   duration_seconds=time.monotonic() - started)

    def _enqueue(self, resolved: str, *, work,
                 on_progress: Callable[[IndexProgress], None] | None) -> int:
        """Join the first-index queue; return how many codebases are ahead of this one."""
        self._pending.append(_Job(resolved, work, on_progress))
        if self._worker is None or self._worker.done():
            self._worker = asyncio.ensure_future(self._drain())
        return len(self._pending) - 1 + (1 if self._active else 0)

    async def _drain(self) -> None:
        """Run the queued first indexes in order, one at a time.

        A failure never stops the queue: `_remember` has already recorded it for `status`,
        and the five codebases behind a broken one still deserve their turn.
        """
        while self._pending:
            job = self._pending.pop(0)
            self._active = job.path
            try:
                # `_remember` has already recorded the failure on the Run that `status`
                # reads, and re-raising here would end the queue for everyone behind it.
                with contextlib.suppress(Exception):
                    await self._start(job.path, work=job.work, stage="indexing",
                                      on_progress=job.on_progress)
            finally:
                self._active = ""

    def _join(self, resolved: str, started: float) -> Run | None:
        """Whether this process is already working on that codebase, sync or index alike.

        One map for both, deliberately: a timer tick that lands during a *first index*
        must join it, and keying the two separately would let them run together and fight
        over the same manifests.
        """
        for position, job in enumerate(self._pending):
            if job.path == resolved:
                # Asked for twice before its turn came: still one job, not two.
                return Run(path=resolved, joined=True, background=True,
                           queued_behind=position + (1 if self._active else 0),
                           duration_seconds=time.monotonic() - started)
        running = self._running.get(resolved)
        if running is None or running.done():
            return None
        return Run(path=resolved, joined=True, progress=self._progress.get(resolved),
                   duration_seconds=time.monotonic() - started)

    def _start(self, resolved: str, *, work, stage: str,
               on_progress: Callable[[IndexProgress], None] | None) -> asyncio.Task:
        task = asyncio.ensure_future(
            self._run(resolved, work=work, stage=stage, on_progress=on_progress))
        self._running[resolved] = task
        task.add_done_callback(lambda done: self._remember(resolved, done))
        return task

    def _remember(self, resolved: str, task: asyncio.Task) -> None:
        """Record what became of a run, above all a background one, whose exception would
        otherwise be collected in silence and never reach a user."""
        if task.cancelled():
            self._last[resolved] = Run(path=resolved, error="cancelled")
            return
        exception = task.exception()
        if exception is not None:
            log.error("run failed for %s: %s", resolved, exception)
            self._last[resolved] = Run(path=resolved,
                                       error=str(exception) or type(exception).__name__)
        else:
            self._last[resolved] = task.result()

    def _release(self, resolved: str) -> None:
        self._running.pop(resolved, None)
        self._progress.pop(resolved, None)

    async def _run(self, resolved: str, *, work, stage: str,
                   on_progress: Callable[[IndexProgress], None] | None) -> Run:
        store, embedder = await self._clients()
        collection = k.collection_name(resolved)
        leases = LeaseManager(store, collection)
        try:
            async with leases.hold(stage=stage) as handle:
                def report(progress: IndexProgress) -> None:
                    # Into the lease document, so a server that *skips* this run can say
                    # what is happening rather than pretending nothing is (§6.2). The
                    # heartbeat persists it; this is just the live copy.
                    self._progress[resolved] = progress
                    handle.lease.stage = progress.stage
                    handle.lease.files_done = progress.files_done
                    handle.lease.files_total = progress.files_total
                    handle.lease.chunks_seen = progress.chunks_seen
                    handle.lease.embedded = progress.embedded
                    if on_progress is not None:
                        on_progress(progress)

                result = await work(store, embedder, report)
            return Run(path=resolved, result=result)
        except LeaseHeld as held:
            log.info("skipping %s: %s", resolved, held)
            return Run(path=resolved, holder=held.holder)
        finally:
            # A background run has no caller in `finally` to do this for it.
            self._release(resolved)


class Scheduler:
    """The cadence. Interval plus jitter, doubling backoff, one pass over the roots."""

    def __init__(self, coordinator: Coordinator, roots: RootList,
                 settings: Settings) -> None:
        self.coordinator = coordinator
        self.roots = roots
        self.settings = settings
        self.failures = 0
        self.ticks = 0
        self._task: asyncio.Task | None = None
        self._wake = asyncio.Event()
        self._unindexed: set[str] = set()
        self._fallback_reported = False

    @property
    def enabled(self) -> bool:
        """`CBCODESEARCH_SYNC_INTERVAL_SECONDS=0` turns the timer off entirely, for anyone who
        wants sync to happen only when they ask."""
        return self.settings.sync_interval_seconds > 0

    def delay(self) -> float:
        """Jittered interval, or a doubling backoff while the stack is failing.

        The jitter is not decoration: three editor windows opened together would
        otherwise tick in lockstep forever, and every tick but one would be a wasted
        lease acquisition.
        """
        if self.failures:
            base = min(BASE_BACKOFF_SECONDS * 2 ** (self.failures - 1),
                       MAX_BACKOFF_SECONDS)
        else:
            base = float(self.settings.sync_interval_seconds)
        jitter = base * self.settings.sync_jitter
        return max(1.0, base + random.uniform(-jitter, jitter))

    def wake(self) -> None:
        """Cut the current wait short: the roots changed, so sync the new one now rather
        than up to five minutes from now."""
        self._wake.set()

    async def start(self) -> None:
        if self._task is None and self.enabled:
            self._task = asyncio.ensure_future(self._loop())
            log.info("sync scheduler started: every %ds ±%d%%",
                     self.settings.sync_interval_seconds,
                     int(self.settings.sync_jitter * 100))

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _loop(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), self.delay())
            # Cleared *after* the wait, never before it: clearing first loses a wake that
            # arrived between `start()` and the loop's first wait, which is exactly when
            # the client's roots turn up.
            self._wake.clear()
            await self.tick()

    async def _indexed_roots(self) -> tuple[Path, ...]:
        """The last-resort sync list: everything this machine has already indexed.

        P15 takes the list from the client's workspace roots, but **that capability is
        deprecated** (SEP-2577, 2026-07-28) and a client is free not to offer it. Without
        a fallback the timer runs, finds an empty list, and keeps every index silently
        stale while reporting nothing wrong.

        Somebody indexed these on purpose, so keeping them current is what they asked
        for. Several servers doing it at once is safe and cheap: the lease means one works
        and the rest skip in milliseconds (§6.2).
        """
        try:
            store, _ = await self.coordinator._clients()
            from ..search.hybrid import indexed_codebases

            roots = tuple(Path(meta.codebase_path)
                          for meta in await indexed_codebases(store))
        except Exception as exc:  # noqa: BLE001 - a tick must never raise
            log.debug("could not list indexed codebases for the sync list: %s", exc)
            return ()
        if roots and not self._fallback_reported:
            self._fallback_reported = True
            log.info("no workspace roots from the client and CBCODESEARCH_ROOTS is unset; "
                     "syncing the %d codebase(s) indexed on this machine", len(roots))
        return roots

    async def tick(self) -> list[Run]:
        """One pass over the root list. Never raises: a scheduler that dies on a
        transient error stops syncing for the life of the process, and nobody finds out
        until a search is stale."""
        self.ticks += 1
        roots = self.roots.current() or await self._indexed_roots()
        if not roots:
            return []

        runs: list[Run] = []
        failed = False
        for root in roots:
            try:
                runs.append(await self.coordinator.sync(root))
            except NotIndexed:
                # Not an error and not something to fix by retrying: a root that was
                # never indexed is a decision the user has not made yet, and indexing it
                # uninvited would spend an hour of someone's GPU.
                if str(root) not in self._unindexed:
                    self._unindexed.add(str(root))
                    log.info("%s is on the sync list but has never been indexed; "
                             "skipping it until index is called", root)
            except (StoreError, OSError) as exc:
                failed = True
                log.warning("sync of %s failed: %s", root, exc)
            except Exception:
                failed = True
                log.exception("sync of %s failed unexpectedly", root)

        self.failures = self.failures + 1 if failed else 0
        if failed:
            log.info("backing off to %.0fs after %d consecutive failures",
                     self.delay(), self.failures)
        return runs


@dataclass
class SyncReport:
    """What `sync_all` tells the caller. Separate from `Run` because one call may cover
    several roots and has to report each one."""

    runs: list[Run] = field(default_factory=list)
    unindexed: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [run.summary() for run in self.runs]
        lines += [f"{path}: not indexed yet; call index first"
                  for path in self.unindexed]
        return "\n".join(lines) if lines else "nothing to sync"


async def sync_all(coordinator: Coordinator, paths: Sequence[str | Path], *,
                  rehash: bool = False,
                  on_progress: Callable[[IndexProgress], None] | None = None,
                  ) -> SyncReport:
    """Sync the named codebases in order, collecting rather than raising per codebase.

    Sequential on purpose: the cost is dominated by embedding, and two roots at once
    against one Ollama only makes them queue behind each other while doubling the memory
    the model needs (§6, the same reason the sync lease exists).

    A codebase that was never indexed is collected, not raised: in a multi-root workspace
    one unindexed folder must not hide the four that did sync.
    """
    report = SyncReport()
    for path in paths:
        try:
            report.runs.append(await coordinator.sync(path, rehash=rehash,
                                                      on_progress=on_progress))
        except NotIndexed:
            report.unindexed.append(str(path))
    return report
