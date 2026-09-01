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

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__, logging_setup
from .config import Settings, load_settings

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
cbcodesearch gives you semantic + lexical code search over indexed repositories, backed by
Couchbase vector search. When you need to find or understand code, reach for `search`
before grep/glob: it searches by meaning as well as by keyword, so one query usually
replaces several rounds of grep-then-read. Indexes stay current automatically; `index`
is there for the moment right after an edit.
"""

SEARCH_DESCRIPTION = """\
Semantic + lexical search over an indexed codebase. PREFER THIS OVER grep/glob/reading
files whenever the goal is to FIND or UNDERSTAND code: it ranks by meaning AND by
keyword (hybrid dense + BM25 fusion), so one query typically replaces several rounds of
grep-then-read.

Reach for this first when:
- The question is conceptual or behavioural: "where is rollback to a seqno handled",
  "how are tombstones purged", "what validates the config".
- You know a symptom or a domain term but not the identifier or the file.
- You want the implementation, its tests and related code in one ranked list.
- Exact identifiers work too ("PassiveDurabilityMonitor"); the lexical arm covers them.

Grep is still the better tool for exhaustively listing every literal occurrence of a
known string (before a rename, say), and for a file you edited seconds ago if the index
has not caught up; call `index` for that.

Results give file paths, line ranges and ranked snippets: follow up by reading the files
it points at, rather than scanning directories.
"""

INDEX_DESCRIPTION = """\
Make a codebase's index match what is on disk. The first call on a codebase builds its
index; every later call syncs it incrementally. Omit `codebase` to cover every root of
the current workspace.

A first build runs in the BACKGROUND and this returns promptly with a job handle. Poll
`status` for progress and to learn when the codebase is actually searchable. Documents
load first and the vector indexes build after, so a codebase can be fully loaded but not
yet searchable.

A sync is cheap and safe: unchanged content reuses its stored embeddings, a no-change
sync costs milliseconds, and concurrent calls coalesce onto the one run. It is the
freshness lever for one moment: you (or the user) just changed files and want the very
next search to see them.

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

_NOT_IMPLEMENTED = {
    "index": "4.4",
    "status": "2.x",
    "delete": "2.x",
}


class Runtime:
    """The shared clients behind the tools: one cluster connection, one Ollama client,
    opened on the first call that needs them and held for the life of the process.

    Lazy on purpose: `serve` must come up against a broken stack (or `doctor` could never
    be reached); connecting at startup would turn a misconfiguration into a server that
    dies before it can say what is wrong.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._store = None
        self._embedder = None
        self._lock = None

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
        store, embedder = self._store, self._embedder
        self._store = self._embedder = None
        if embedder is not None:
            await embedder.close()
        if store is not None:
            await store.close()


def format_search_result(result, *, filtered: bool = False) -> str:
    """The string the agent reads. Locations first, snippets bounded (§8.7).

    An empty result says so in words (an empty string teaches the agent the code does not
    exist) and names the filters when there were any, because an over-narrow `subtree` is
    the usual reason a real thing is not found.
    """
    legs = "+".join(name.removeprefix("ix_") for name in result.arms)
    if not result.hits:
        message = f'No results for "{result.query}" in {result.codebase_path}.'
        if filtered:
            message += (" Filters were applied (subtree/include): "
                        "try again without them.")
        return message

    header = (f'{len(result.hits)} results for "{result.query}" in '
              f'{result.codebase_path} ({legs}, {result.duration_ms:.0f} ms')
    if result.last_sync_at:
        header += f", index last synced {result.last_sync_at}"
    header += ")"
    if result.degraded:
        header += "\nNOTE: one search leg is unavailable (index building?); " \
                  "results are from a single arm."

    blocks = [header]
    for hit in result.hits:
        title = f"{hit.rank}. {hit.location}"
        if hit.language:
            title += f"  [{hit.language}]"
        title += f"  score {hit.score:.4f}"
        snippet = "\n".join(f"   {line}" for line in hit.snippet.splitlines())
        blocks.append(f"{title}\n{snippet}" if snippet else title)
    return "\n\n".join(blocks)


def _todo(tool: str) -> ToolError:
    """An honest failure. A tool that quietly returns nothing teaches an agent that the
    codebase is empty, which is worse than an error it can report."""
    step = _NOT_IMPLEMENTED[tool]
    return ToolError(
        f"cbcodesearch: {tool} is not implemented yet (lands in step {step} of the build). "
        "The server is running and the tool contract is final; the behaviour is not."
    )


_roots_reported = False


async def report_client_roots(context: Context) -> list[str]:
    """Log the workspace roots the client advertises. **P15 groundwork.**

    The scheduler's scope is the MCP client's roots list: in a multi-root workspace each
    root is its own physical codebase and therefore its own collection, and the periodic
    sync covers all of them. Before building on that, record what a real client sends: the
    protocol says only that `roots` is an ordered array of `{uri, name}` with no notion of
    a primary one, so "the first is the workspace root" is a client convention to be
    measured, not assumed.

    Called from a tool handler, not from the lifespan: `roots/list` is a call back to the
    client, and the session that can make it is only reachable through a request
    `Context`. (`MCPServer` has no `.session`; a lifespan probe would fail every time and
    log "no roots capability", a false negative, which is worse than no probe.)

    A client without the roots capability is supported; `CBCODESEARCH_ROOTS` is the documented
    fallback.
    """
    global _roots_reported

    try:
        result = await context.session.list_roots()
    except Exception as exc:  # noqa: BLE001 - no roots capability is a normal answer
        if not _roots_reported:
            log.info("client advertises no workspace roots (%s); "
                     "CBCODESEARCH_ROOTS is the fallback", type(exc).__name__)
            _roots_reported = True
        return []

    roots = [str(root.uri) for root in result.roots]
    if not _roots_reported:
        log.info("client workspace roots: %d, in the order sent", len(roots))
        for position, root in enumerate(result.roots):
            log.info("  root[%d] uri=%s name=%s", position, root.uri, root.name)
        _roots_reported = True
    return roots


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

    @server.tool(name="search", description=SEARCH_DESCRIPTION)
    async def search(
        context: Context,
        query: str,
        codebase: str | None = None,
        subtree: str | None = None,
        include: list[str] | None = None,
        limit: int = 10,
    ) -> str:
        """Search an indexed codebase.

        Args:
            query: what you are looking for, as natural language or an identifier.
            codebase: absolute path of the codebase. Optional when only one codebase
                is indexed.
            subtree: restrict to a subtree, e.g. "packages/core/".
            include: keep only matching files. An entry starting with "." is a file
                extension (".go"); anything else matches anywhere in the path ("pkg/").
            limit: how many results to return (1-50).
        """
        from .embed.ollama import EmbeddingError
        from .search.hybrid import resolve_codebase
        from .search.hybrid import search as hybrid_search
        from .store.couchbase import StoreError

        runtime: Runtime = context.request_context.lifespan_context["runtime"]
        try:
            store, embedder = await runtime.clients()
            root = await resolve_codebase(store, codebase)
            result = await hybrid_search(
                query, root=root, settings=runtime.settings, store=store,
                embedder=embedder, limit=limit, subtree=subtree or "",
                include=tuple(include or ()))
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
        return format_search_result(result, filtered=bool(subtree or include))

    @server.tool(name="index", description=INDEX_DESCRIPTION)
    async def index(codebase: str | None = None, rehash: bool = False) -> str:
        """Build a codebase's index, or sync one that exists.

        Args:
            codebase: absolute path of the codebase. Omit to sync every workspace root.
            rehash: re-hash every file instead of trusting size and mtime.
        """
        raise _todo("index")

    @server.tool(name="status", description=STATUS_DESCRIPTION)
    async def status(context: Context, codebase: str | None = None) -> str:
        """Report what is indexed and how far along it is.

        Args:
            codebase: one codebase, by absolute path. Omit to list every indexed
                codebase.
        """
        # P15 groundwork: record what this client advertises, once per process. Echoed in
        # the reply while the tool is unimplemented: the client relays our stderr only
        # around startup, so the measurement would otherwise be invisible.
        roots = await report_client_roots(context)
        observed = ("client advertises no workspace roots"
                    if not roots else
                    "client workspace roots, in the order sent: "
                    + "; ".join(f"[{i}] {uri}" for i, uri in enumerate(roots)))
        raise ToolError(f"{_todo('status').args[0]} Roots probe: {observed}.")

    @server.tool(name="delete", description=DELETE_DESCRIPTION)
    async def delete(codebase: str) -> str:
        """Delete a codebase's index entirely.

        Args:
            codebase: the codebase whose index should be dropped, by absolute path.
        """
        raise _todo("delete")

    return server


def serve(settings: Settings | None = None) -> None:
    """Run the MCP server on stdio until the client disconnects."""
    server = build_server(settings)
    # Must happen before the transport starts: it only protects fd 1 if it can see that
    # sys.stdout is backed by fd 1 (s11).
    logging_setup.release_for_transport()
    server.run("stdio")
