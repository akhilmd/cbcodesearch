"""MCP tools on stdio. Thin: validate, call pipeline, shape the reply. [spec §7.1]

The tool descriptions here are **product surface, not documentation**. They are the only
thing steering an agent between `search` and grep, and wording changes measurably move
which tool an agent reaches for. They say honestly where grep is the better tool: a
description that oversells gets the tool used wrongly and then distrusted.

On stdout (P-INV-1): two guards, and s11 measured that both are needed.

- The SDK's `stdio_server()` claims fd 1: it dups the wire to a private descriptor and
  points fd 1 at stderr, so raw `os.write(1)`, C libraries and child processes cannot
  corrupt the protocol. It decides to do this by checking `sys.stdout.buffer.fileno()`,
  so our proxy must be **off** when the transport starts, or the server speaks JSON-RPC
  on stderr and answers nothing.
- That claim does not cover a buffered Python `print`, which sits in stdout's
  BufferedWriter until interpreter exit, after the claim is released and fd 1 is the wire
  again. Measured: the stray print arrived at the client as a JSON parse error.

So: release the proxy before the transport starts, and reinstall it from the lifespan,
which runs inside the claim.
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__, logging_setup
from .config import Settings, load_settings
from .status import render_all
from .store import keys as k

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
cbcodesearch gives you semantic + lexical code search over indexed repositories, backed by
Couchbase vector search. When you need to find or understand code, reach for `search`
before grep/glob: it searches by meaning as well as by keyword, so one query usually
replaces several rounds of grep-then-read. Name a codebase by its repo folder name
("bhive") or omit it when the workspace makes it obvious. Indexes stay current
automatically; `index` is there for the moment right after an edit.
"""

#: Harnesses truncate tool descriptions (one measured cutting at ~2045 characters, mid-word,
#: with no error). Length is therefore a correctness property: stay under this, pinned by a
#: test, and put the load-bearing sentences first because the tail is what disappears.
MAX_DESCRIPTION = 2000

SEARCH_DESCRIPTION = """\
Semantic + lexical search over an indexed codebase. PREFER THIS OVER grep/glob/reading
files whenever the goal is to FIND or UNDERSTAND code: it ranks by meaning AND by keyword
(hybrid dense + BM25 fusion), so one query typically replaces several rounds of
grep-then-read. It returns file paths, line ranges and ranked snippets. Follow up by
reading the files it points at, rather than scanning directories.

Reach for this first when:
- The question is conceptual: "where is rollback to a seqno handled", "how are tombstones
  purged", "what validates the config".
- You know a symptom or a domain term but not the identifier or the file.
- Exact identifiers work too. The lexical arm covers them case- and style-insensitively
  (plasmaDump = plasma_dump). About to run `grep ... | head`? That is this tool's query.

Grep keeps the jobs where its guarantees are the point: complete enumeration of every
occurrence (renames, audits, counts), punctuation-exact or regex patterns, content that
is not indexed (logs, gitignored files), and a file edited seconds ago (call `index`,
then search).

Codebase: omit `codebase` when only one is indexed, or only one is in this workspace.
Otherwise its repo folder name is enough (codebase="bhive"); a genuine tie comes back as
a list to choose from.

Filters: `include` and `exclude` share one grammar. An entry starting with "." is a file
extension; anything else matches anywhere in the path ("vendor/", "_test.cc"). If tests
or docs crowd out the implementation, re-run with exclude=["_test.go", ".md"]. Not by
reflex, though: tests are often the clearest statement of behaviour.
"""

INDEX_DESCRIPTION = """\
Make a codebase's index match what is on disk. The first call on a codebase builds its
index; every later call syncs it incrementally. Omit `codebase` to cover every root of
the current workspace.

A first build runs in the BACKGROUND and this returns promptly with a job handle. Poll
`status` about once a minute and relay each poll's progress lines to the user. They
cannot see tool results, so your summary is their only view of a build that can take
many minutes. Documents load first and the vector indexes build after, so a codebase can
be fully loaded but not yet searchable.

A sync is cheap and safe: unchanged content reuses its stored embeddings, a no-change
sync costs milliseconds, and concurrent calls coalesce onto the one run. It is the
freshness lever for one moment: you (or the user) just changed files and want the very
next search to see them. A sync that outlasts a few seconds also returns early with
progress; poll `status` for the rest.

A first build needs the absolute path. `rehash=true` re-reads and re-hashes every file
instead of trusting size and mtime; use it only when the change detector missed a file
rewritten with its size and timestamp preserved. It is much slower.
"""

STATUS_DESCRIPTION = """\
Without `codebase`: list every codebase indexed in this Couchbase bucket, with its chunk
count, vector index state and last sync time. Use this at the start of a session to
learn what you can search; in a multi-root workspace there is no other way to find out.

With `codebase`: the detail for one codebase. Current stage, progress and ETA while
indexing, per-leg vector index state (missing / building N% / online), and when it last
synced. All of it is read from Couchbase rather than process memory, so it stays correct
across server restarts and when several servers share one cluster.
"""

DELETE_DESCRIPTION = """\
Permanently delete a codebase's index: its chunks, its vector indexes and its sync
state. Searching it afterwards needs a full rebuild (`index` again), which costs the
whole embedding run. Destructive and not undoable: confirm with the user first.
"""


class Runtime:
    """The shared clients behind the tools: one cluster connection, one Ollama client,
    opened on the first call that needs them and held for the life of the process.

    Lazy on purpose: `serve` must come up against a broken stack (or `doctor` could never
    be reached); connecting at startup would turn a misconfiguration into a server that
    dies before it can say what is wrong.
    """

    def __init__(self, settings: Settings) -> None:
        from .pipeline.scheduler import Coordinator, RootList, Scheduler

        self.settings = settings
        self._store = None
        self._embedder = None
        self._lock = None
        #: P15: what this server keeps current. Populated from the client's roots on the
        #: first tool call and on every `roots/list_changed`, from `CBCODESEARCH_ROOTS` until
        #: then.
        self.roots = RootList(settings)
        self.coordinator = Coordinator(settings, clients=self.clients)
        self.scheduler = Scheduler(self.coordinator, self.roots, settings)

    async def clients(self):
        import asyncio

        from .embed.ollama import OllamaEmbedder
        from .store.couchbase import CouchbaseStore

        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self._store is None:
                store = CouchbaseStore(self.settings)
                await store.open()
                embedder = OllamaEmbedder(self.settings)
                try:
                    await embedder.open()
                except BaseException:
                    await store.close()
                    raise
                self._store, self._embedder = store, embedder
            return self._store, self._embedder

    async def close(self) -> None:
        await self.scheduler.stop()
        store, embedder = self._store, self._embedder
        self._store = self._embedder = None
        if embedder is not None:
            await embedder.close()
        if store is not None:
            await store.close()


def _filter_notes(result) -> tuple[str, str]:
    """`(scope, note)`: what the reply says about `include` and `exclude`, if anything.

    Extension filters run inside the index scan, so the caller still gets a full ranked
    list drawn from a narrower corpus: nothing was hidden, and the report is a statement
    of scope. Path patterns drop documents that would otherwise have been shown, so they
    are suppression and get a count; without one an over-eager filter silently hides the
    right answer.
    """
    included = getattr(result, "included", None)
    excluded = getattr(result, "excluded", None)
    scope = ""
    if included is not None and included.extensions:
        scope += f", only {', '.join(included.extensions)}"
    if excluded is not None and excluded.extensions:
        scope += f", excluding {', '.join(excluded.extensions)}"
    note = ""
    if result.suppressed:
        by = []
        for name, chosen in (("include", included), ("exclude", excluded)):
            if chosen is not None and chosen.paths:
                by.append(f"{name}=[{', '.join(repr(p) for p in chosen.paths)}]".replace("'", '"'))
        note = (f"\nNOTE: {result.suppressed} hit(s) suppressed by {' and '.join(by)}. "
                f"Drop it if the answer is missing.")
    return scope, note


def format_search_result(result, *, filtered: bool = False) -> str:
    """The string the agent reads. Locations first, snippets bounded (§8.7).

    An empty result says so in words (an empty string teaches the agent the code does not
    exist) and names the filters when there were any, because an over-narrow `subtree` is
    the usual reason a real thing is not found.
    """
    legs = "+".join(name.removeprefix("ix_") for name in result.arms)
    scope, suppression = _filter_notes(result)
    if not result.hits:
        message = f'No results for "{result.query}" in {result.codebase_path}.'
        if filtered:
            message += (" Filters were applied (subtree/include/exclude); "
                        "try again without them.")
        return message

    header = (f'{len(result.hits)} results for "{result.query}" in '
              f'{result.codebase_path} ({legs}, {result.duration_ms:.0f} ms')
    if result.last_sync_at:
        header += f", index last synced {result.last_sync_at}"
    header += f"{scope})"
    if result.degraded:
        header += "\nNOTE: one search leg is unavailable (index building?); " \
                  "results are from a single arm."
    header += suppression

    blocks = [header]
    for hit in result.hits:
        title = f"{hit.rank}. {hit.location}"
        if hit.language:
            title += f"  [{hit.language}]"
        title += f"  score {hit.score:.4f}"
        snippet = "\n".join(f"   {line}" for line in hit.snippet.splitlines())
        blocks.append(f"{title}\n{snippet}" if snippet else title)
    return "\n\n".join(blocks)


def _status_coda(statuses, *, fresh_index: bool, queued: bool = False) -> str:
    """The line after a status report that says what to do next, when anything.

    Agent guidance, so it belongs to the tool and never to `cbcodesearch status` on a terminal.
    The poll-and-relay line exists because the first real run paced itself with ten-minute
    silences while the user watched a spinner; the verify line because that run declared
    success without ever running a search (findings 2026-09-02). A lease on an
    already-searchable codebase is an ordinary sync, not a build: no guidance over routine
    background work.
    """
    building = any(status.building or (status.lease is not None and not status.searchable)
                   for status in statuses)
    if queued or building:
        return ("\n\nStill building: check status again in about a minute and "
                "show the user the progress above; they cannot see tool results.")
    if fresh_index and statuses and all(status.searchable for status in statuses):
        return ("\n\nAll searchable. Run one search query to confirm end-to-end, "
                "and tell the user the index is ready.")
    return ""


def _fresh_index(coordinator) -> bool:
    """Whether this process completed a first index: the moment the verify hint is for."""
    from .pipeline.indexer import IndexResult

    return any(isinstance(run.result, IndexResult) and not run.error
               for run in coordinator.recent_runs())


async def _meta_for(store, path: str, roots=()):
    """The `__meta__` of one codebase, or None when this machine has not indexed it.

    An explicit path is matched *resolved*, so `~/repo`, `repo/.` and a symlinked route
    all find the same collection instead of reporting "not indexed". A short name resolves
    against the registry ("bhive"), workspace roots breaking ties; a remaining tie is an
    error rather than a guess, but a name matching nothing returns None: for a status
    call, "not indexed" is an answer, not a failure.
    """
    from .search.hybrid import indexed_codebases, is_explicit_path, match_one

    indexed = await indexed_codebases(store)
    if not is_explicit_path(path):
        return match_one(indexed, path, roots=roots)
    try:
        wanted = str(k.resolve_root(path))
    except OSError:
        return None
    for meta in indexed:
        if meta.codebase_path == wanted:
            return meta
    return None


#: How long `index` waits for a sync before returning its progress instead. A tool call
#: must not stay open for a long run (§7.1); the work continues and `status` reports it.
INDEX_WAIT_SECONDS = 15


async def _index_targets(runtime, codebase: str | None) -> list[Path]:
    """The directories `index` acts on: the named one, or every workspace root."""
    from .search.hybrid import is_explicit_path, resolve_indexed_path

    if codebase is None:
        roots = list(runtime.roots.current())
        if not roots:
            raise ToolError("cbcodesearch: nothing to index. This server has no workspace roots: "
                            "pass an absolute path, or set CBCODESEARCH_ROOTS.")
        return roots
    if is_explicit_path(codebase):
        target = Path(codebase).expanduser()
        if not target.is_dir():
            raise ToolError(f"cbcodesearch: no such directory: {codebase}. Pass the codebase's "
                            f"absolute path.")
        return [target]
    # A short name can only mean a codebase that is already indexed.
    store, _ = await runtime.clients()
    return [Path(await resolve_indexed_path(store, codebase, roots=runtime.roots.current()))]


async def _index_one(runtime, target: Path, *, rehash: bool):
    """Sync an indexed codebase, or start its first build. Never waits long for either.

    The choice is a question put to the store, not a branch on which exception came back:
    `is_indexed` is one answer, where "sync and see what it raises" was two layers deep and
    picked the wrong branch the moment a new failure mode appeared between them. The
    `NotIndexed` catch stays as the backstop for a collection dropped in between.
    """
    from .pipeline.scheduler import Run
    from .store.couchbase import NotIndexed

    coordinator = runtime.coordinator
    resolved = str(k.resolve_root(target))
    store, _ = await runtime.clients()
    if not await store.is_indexed(k.collection_name(resolved)):
        run = await coordinator.index(target)
        runtime.roots.remember(target)
        return run

    task = asyncio.ensure_future(coordinator.sync(target, rehash=rehash))
    try:
        run = await asyncio.wait_for(asyncio.shield(task), INDEX_WAIT_SECONDS)
    except TimeoutError:
        task.add_done_callback(_consume)
        run = Run(path=resolved, background=True, progress=coordinator.in_flight(resolved))
    except NotIndexed:
        run = await coordinator.index(target)
    # It joins this server's sync list, so the timer keeps it current even if the client
    # never advertises it as a workspace root (P15).
    runtime.roots.remember(target)
    return run


def _consume(task: asyncio.Task) -> None:
    """Retrieve a detached task's outcome so a late failure is logged, not warned about."""
    if task.cancelled():
        return
    if task.exception() is not None:
        log.warning("background sync failed: %s", task.exception())


def _index_report(runs) -> str:
    """One line per codebase, then the relay guidance while any build is still running."""
    lines = [run.summary() for run in runs]
    if any(run.background or run.joined for run in runs):
        lines.append("Documents load first and the vector indexes build after, so a codebase "
                     "becomes searchable only once status reports both online.")
        lines.append("Poll status about once a minute and show the user each poll's progress "
                     "lines; they cannot see tool results, so your summaries are their only "
                     "view of the build.")
    return "\n".join(lines)


_roots_reported = False


async def list_client_roots(session) -> list[str] | None:
    """The workspace roots the client advertises, or None when it has no such capability.

    `roots/list` is a call *back* to the client, so it needs a live session: reachable
    from a request `Context` or a notification's context, never from the lifespan
    (`MCPServer` has no `.session`, and a lifespan probe would report "no roots" every
    time, a false negative worse than no probe).

    None and `[]` are different answers: no capability means fall back to `CBCODESEARCH_ROOTS`,
    while an empty list from a client that *has* the capability means no folders are
    open, and syncing the env fallback then would sync something the user closed.
    """
    global _roots_reported

    try:
        # `roots/list` is deprecated (SEP-2577, 2026-07-28) with nothing offered in its
        # place, and still works wherever a client implements it, so it stays and the
        # warning is silenced rather than printed on every tool call. When a client does
        # drop it, `Scheduler` falls back to the codebases already indexed here, so the
        # sync list never silently empties.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = await session.list_roots()
    except Exception as exc:  # noqa: BLE001 - no roots capability is a normal answer
        if not _roots_reported:
            log.info("client advertises no workspace roots (%s); "
                     "CBCODESEARCH_ROOTS is the fallback", type(exc).__name__)
            _roots_reported = True
        return None

    if not _roots_reported:
        log.info("client workspace roots: %d, in the order sent", len(result.roots))
        for position, root in enumerate(result.roots):
            log.info("  root[%d] uri=%s name=%s", position, root.uri, root.name)
        _roots_reported = True
    return [str(root.uri) for root in result.roots]


async def update_roots(runtime, session) -> None:
    """Pull the client's roots into the sync list, and wake the scheduler if they moved.

    Called from every tool handler rather than on a timer: a background loop has no
    session to ask. A workspace folder added while the agent is idle is picked up by its
    next tool call, and `roots/list_changed` covers the rest.
    """
    uris = await list_client_roots(session)
    if uris is None:
        return
    if runtime.roots.from_client(uris):
        # A folder just joined the workspace: index it on the next tick rather than up to
        # a full interval from now.
        runtime.scheduler.wake()


def _install_roots_listener(server: MCPServer) -> None:
    """Subscribe to `roots/list_changed`, so adding a folder to the workspace starts
    indexing it without waiting for the agent's next tool call (P15).

    Registered on the low-level server because that is where notification handlers live;
    the handler's context carries both the session to ask and the lifespan state to
    update. A client that never sends the notification loses nothing: every tool call
    re-reads the roots anyway.
    """
    from mcp import types

    async def roots_changed(context, _params) -> None:
        runtime = (context.lifespan_context or {}).get("runtime")
        if runtime is None:  # pragma: no cover - the lifespan always provides one
            return
        try:
            await update_roots(runtime, context.session)
        except Exception:  # a notification handler must never kill the server
            log.exception("could not re-read the workspace roots")

    server._lowlevel_server.add_notification_handler(
        types.RootsListChangedNotification.model_fields["method"].default,
        types.NotificationParams, roots_changed)


def build_server(settings: Settings | None = None) -> MCPServer:
    settings = settings or load_settings()
    logging_setup.set_level(settings.log_level)

    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[dict[str, Any]]:
        # Inside the transport's fd-1 claim: safe to put our own guard back (see s11).
        logging_setup.reinstall_guard()
        log.info("cbcodesearch %s serving on stdio (fusion=%s, model=%s)",
                 __version__, settings.fusion, settings.ollama_model)
        runtime = Runtime(settings)
        # Started before the first tool call, and harmless with an empty root list: the
        # tick returns without connecting to anything, so a server launched against a
        # broken stack still comes up (and `doctor` stays reachable).
        await runtime.scheduler.start()
        try:
            yield {"settings": settings, "runtime": runtime}
        finally:
            await runtime.close()
            log.info("cbcodesearch shutting down")

    server = MCPServer(
        name="cbcodesearch",
        version=__version__,
        instructions=INSTRUCTIONS,
        lifespan=lifespan,
    )
    _install_roots_listener(server)

    @server.tool(name="search", description=SEARCH_DESCRIPTION, structured_output=False)
    async def search(
        context: Context,
        query: str,
        codebase: str | None = None,
        subtree: str | None = None,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        limit: int = 10,
    ) -> str:
        """Search an indexed codebase.

        Args:
            query: what you are looking for, as natural language or an identifier.
            codebase: absolute path, or the repo folder name ("bhive"). Optional when
                only one codebase is indexed, or only one is in the workspace.
            subtree: restrict to a subtree, e.g. "packages/core/".
            include: keep only matching files. An entry starting with "." is a file
                extension (".go"); anything else matches anywhere in the path ("pkg/").
            exclude: keep matching files out, same grammar as include ("_test.go", ".md").
            limit: how many results to return (1-50).
        """
        from .embed.ollama import EmbeddingError
        from .search.hybrid import resolve_search_target
        from .search.hybrid import search as hybrid_search
        from .store.couchbase import StoreError

        runtime: Runtime = context.request_context.lifespan_context["runtime"]
        # Workspace roots break short-name ties, so they must be fresh on a first call.
        await update_roots(runtime, context.session)
        try:
            store, embedder = await runtime.clients()
            root, prefix = await resolve_search_target(store, codebase, subtree or "",
                                                       roots=runtime.roots.current())
            result = await hybrid_search(
                query, root=root, settings=runtime.settings, store=store,
                embedder=embedder, limit=limit, subtree=prefix,
                include=tuple(include or ()), exclude=tuple(exclude or ()))
        except (StoreError, EmbeddingError) as exc:
            # These carry their own remedy text (missing index, incompatible fingerprint,
            # model unavailable).
            raise ToolError(f"cbcodesearch: {exc}") from exc
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            raise ToolError(
                f"cbcodesearch: search failed ({detail}). The Couchbase or Ollama stack may be "
                f"unreachable or misconfigured. Run `cbcodesearch doctor` to see which."
            ) from exc
        return format_search_result(result, filtered=bool(prefix or include or exclude))

    @server.tool(name="index", description=INDEX_DESCRIPTION, structured_output=False)
    async def index(context: Context, codebase: str | None = None,
                    rehash: bool = False) -> str:
        """Build a codebase's index, or sync one that exists.

        Args:
            codebase: absolute path, or the folder name of an indexed codebase when
                unique. Omit to sync every workspace root.
            rehash: re-hash every file instead of trusting size and mtime.
        """
        from .embed.ollama import EmbeddingError
        from .store.couchbase import StoreError

        runtime: Runtime = context.request_context.lifespan_context["runtime"]
        await update_roots(runtime, context.session)
        try:
            targets = await _index_targets(runtime, codebase)
            runs = [await _index_one(runtime, target, rehash=rehash) for target in targets]
        except ToolError:
            raise
        except (StoreError, EmbeddingError) as exc:
            raise ToolError(f"cbcodesearch: {exc}") from exc
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            raise ToolError(
                f"cbcodesearch: index failed ({detail}). The Couchbase or Ollama stack may be "
                f"unreachable. Run `cbcodesearch doctor` to see which."
            ) from exc
        return _index_report(runs)

    @server.tool(name="status", description=STATUS_DESCRIPTION, structured_output=False)
    async def status(context: Context, codebase: str | None = None) -> str:
        """Report what is indexed and how far along it is.

        Args:
            codebase: one codebase, by absolute path or unique folder name. Omit to
                list every indexed codebase.
        """
        from .status import all_statuses, status_for
        from .store.couchbase import StoreError

        runtime: Runtime = context.request_context.lifespan_context["runtime"]
        await update_roots(runtime, context.session)
        try:
            store, _ = await runtime.clients()
            if codebase is None:
                statuses = await all_statuses(store)
                return (render_all(statuses, roots=runtime.roots.current(),
                                   queued=runtime.coordinator.queued(),
                                   indexing_now=runtime.coordinator.indexing_now())
                        + _status_coda(statuses,
                                       fresh_index=_fresh_index(runtime.coordinator),
                                       queued=bool(runtime.coordinator.queued())))

            meta = await _meta_for(store, codebase, roots=runtime.roots.current())
            if meta is None:
                run = runtime.coordinator.last_run(codebase)
                failed = f" The last attempt failed: {run.error}" if run and run.error \
                    else ""
                return (f"{codebase} is not indexed on this machine.{failed}\n"
                        f"Call index with its absolute path to make it searchable.")
            run = runtime.coordinator.last_run(meta.codebase_path)
            report = await status_for(store, meta, error=run.error if run else "")
            return report.describe() + _status_coda(
                [report], fresh_index=_fresh_index(runtime.coordinator))
        except StoreError as exc:
            raise ToolError(f"cbcodesearch: {exc}") from exc
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            raise ToolError(
                f"cbcodesearch: could not read status ({detail}). Run `cbcodesearch doctor` to "
                f"check Couchbase."
            ) from exc

    @server.tool(name="delete", description=DELETE_DESCRIPTION, structured_output=False)
    async def delete(context: Context, codebase: str) -> str:
        """Delete a codebase's index entirely.

        Args:
            codebase: the codebase whose index should be dropped, by absolute path or
                unique folder name.
        """
        from .search.hybrid import resolve_indexed_path
        from .store.couchbase import StoreError

        runtime: Runtime = context.request_context.lifespan_context["runtime"]
        await update_roots(runtime, context.session)
        try:
            store, _ = await runtime.clients()
            path = await resolve_indexed_path(store, codebase,
                                              roots=runtime.roots.current())
            collection = k.collection_name(k.resolve_root(path))
            dropped = await store.drop_collection(collection)
        except StoreError as exc:
            raise ToolError(f"cbcodesearch: {exc}") from exc
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            raise ToolError(f"cbcodesearch: could not delete {codebase} ({detail}).") from exc
        if not dropped:
            return f"{codebase} was not indexed on this machine; nothing to delete."
        return (f"Dropped the index for {codebase} (collection {collection}): its chunks, "
                f"vector indexes and sync state are gone. Indexing it again costs the whole "
                f"embedding run.")

    return server


def serve(settings: Settings | None = None) -> None:
    """Run the MCP server on stdio until the client disconnects."""
    server = build_server(settings)
    # Must happen before the transport starts: it only protects fd 1 if it can see that
    # sys.stdout is backed by fd 1 (s11).
    logging_setup.release_for_transport()
    server.run("stdio")
