"""cbcodesearch command line: serve | doctor | index | search | status | delete | bench

The CLI lets the stack be verified without an MCP harness, and lets the evaluation
harness drive indexing without speaking the protocol (spec §7.2).

`serve` is the default and the only command that runs the stdio transport, so it alone
installs the stdout guard (P-INV-1).
"""

from __future__ import annotations

import argparse
import sys

from . import __version__, logging_setup

_NOT_YET = {
    "bench": "8.x",
}


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m{rest:02d}s" if minutes < 90 else f"{minutes // 60}h{minutes % 60:02d}m"


def _scope(settings) -> tuple:
    """The terminal's equivalent of the workspace roots: `CBCODESEARCH_ROOTS` plus the cwd,
    so a short name typed from inside a repo means that repo."""
    from pathlib import Path

    return (*settings.roots, Path.cwd())


def index_main(codebases: list[str], settings, *, rebuild: bool = False,
               rehash: bool = False) -> int:
    """`cbcodesearch index <codebase>...`. Build each missing index, sync each existing one.

    Progress on one rewritten stderr line, the summary on stdout. A first build takes
    minutes to hours (measured ~7 min for plasma, ~2 h for a monorepo subset), so silence
    is not an option: a user cannot tell a working build from a wedged one (§7.2).

    Codebases run in order on purpose: embedding dominates the cost, and two roots at
    once against one Ollama only queue behind each other while doubling the memory the
    model needs (§6). Syncs go through the same `Coordinator` the MCP server uses, so a
    terminal and three editor windows share one sync lease (§6.2).
    """
    import asyncio

    from .embed.ollama import EmbeddingError, OllamaEmbedder
    from .pipeline.indexer import IndexProgress, build_index
    from .pipeline.scheduler import Coordinator, SyncReport, sync_all
    from .store.couchbase import CouchbaseStore, StoreError

    interactive = sys.stderr.isatty()

    def show(progress: IndexProgress) -> None:
        if not interactive:
            return
        line = f"  {progress.stage}"
        if progress.files_total:
            line += (f" {progress.files_done}/{progress.files_total} files, "
                     f"{progress.chunks_seen} chunks, {progress.embedded} embedded")
            if progress.rate:
                line += f" ({progress.rate:.0f}/s)"
        eta = progress.eta_seconds
        if eta is not None:
            line += f", ~{_duration(eta)} left"
        print(f"\r\033[K{line}", end="", file=sys.stderr, flush=True)

    if not codebases:
        codebases = [str(root) for root in settings.roots]
        if not codebases:
            return _index_failed(interactive, "pass a codebase, or set CBCODESEARCH_ROOTS")

    async def run():
        from pathlib import Path

        from .search.hybrid import is_explicit_path, resolve_indexed_path

        store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)

        async def clients():
            await embedder.open()
            return store, embedder

        # `open` is inside the try: a failed connect must still close the store, or the
        # SDK's callbacks fire after the loop has exited and print a traceback over the
        # one-line error.
        try:
            await store.open()
            paths = []
            for codebase in codebases:
                if is_explicit_path(codebase) or Path(codebase).is_dir():
                    paths.append(codebase)
                else:
                    paths.append(await resolve_indexed_path(store, codebase,
                                                            roots=_scope(settings)))
            coordinator = Coordinator(settings, clients=clients)
            synced = SyncReport(unindexed=list(paths)) if rebuild else await sync_all(
                coordinator, paths, rehash=rehash, on_progress=show)
            built = []
            for path in synced.unindexed:
                await embedder.open()
                built.append(await build_index(path, settings, rebuild=rebuild,
                                               store=store, embedder=embedder,
                                               on_progress=show))
            return synced, built
        finally:
            await embedder.close()
            await store.close()

    try:
        synced, built = asyncio.run(run())
    except (EmbeddingError, StoreError) as exc:
        # These carry their own remedy text by construction.
        return _index_failed(interactive, str(exc))
    except FileNotFoundError as exc:
        return _index_failed(interactive, f"no such directory: {exc}")
    except Exception as exc:  # noqa: BLE001
        # The SDK's answer to a wrong address is a bare `TimeoutError` with an empty
        # message; `doctor` says which part is broken, so point at it.
        detail = str(exc) or type(exc).__name__
        return _index_failed(interactive, f"could not index ({detail}). Run `cbcodesearch doctor` "
                             "to check Couchbase, Ollama and the configuration")

    if interactive:
        print("\r\033[K", end="", file=sys.stderr)
    for run_ in synced.runs:
        print(run_.summary())
        _print_failures(run_.result.failures if run_.result is not None else [])
    for result in built:
        print(f"indexed {result.codebase_path}")
        print(f"  {result.summary()}")
        print(f"  collection {result.collection}, {result.dimension} dimensions, "
              f"{result.fingerprint}")
        _print_failures(result.failures)
    return 1 if any(run_.error for run_ in synced.runs) else 0


def _print_failures(failures) -> None:
    if not failures:
        return
    print(f"  {len(failures)} files could not be read:")
    for relative_path, reason in failures[:5]:
        print(f"    {relative_path}: {reason}")


def _index_failed(interactive: bool, message: str) -> int:
    if interactive:
        print("\r\033[K", end="", file=sys.stderr)
    print(f"cbcodesearch index: {message}", file=sys.stderr)
    return 1


def search_main(query: str, codebase: str, settings, *, limit: int = 10,
                compact: bool = False, subtree: str = "",
                include: tuple[str, ...] = (),
                exclude: tuple[str, ...] = ()) -> int:
    """`cbcodesearch search <query>`. Results on stdout, one block per hit.

    The only way to see a search without an MCP harness, so it prints what the tool
    would return rather than a prettier summary: location, score, snippet.
    """
    import asyncio

    from .embed.ollama import EmbeddingError, OllamaEmbedder
    from .search.hybrid import search
    from .store.couchbase import CouchbaseStore, StoreError

    async def run():
        from .search.hybrid import resolve_codebase

        store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)
        await store.open()
        try:
            await embedder.open()
            root = await resolve_codebase(store, codebase, roots=_scope(settings))
            return await search(query, root=root, settings=settings, store=store,
                                embedder=embedder, limit=limit, compact=compact,
                                subtree=subtree, include=include, exclude=exclude)
        finally:
            await embedder.close()
            await store.close()

    try:
        result = asyncio.run(run())
    except (EmbeddingError, StoreError) as exc:
        print(f"cbcodesearch search: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        detail = str(exc) or type(exc).__name__
        print(f"cbcodesearch search: could not search {codebase} ({detail}). Run `cbcodesearch doctor` "
              "to check Couchbase, Ollama and the configuration", file=sys.stderr)
        return 1

    if not result.hits:
        print(f"no results for {query!r} in {result.codebase_path}")
        return 0

    for hit in result.hits:
        print(f"{hit.rank}. {hit.location}  ({hit.score:.4f})")
        for line in hit.snippet.splitlines():
            print(f"     {line}")
        print()

    legs = "+".join(name.removeprefix("ix_") for name in result.arms)
    trailer = f"{len(result.hits)} results, {legs} in {result.duration_ms:.0f} ms"
    if result.degraded:
        trailer += " (degraded: one arm)"
    if result.included and result.included.extensions:
        trailer += f", only {', '.join(result.included.extensions)}"
    if result.excluded and result.excluded.extensions:
        trailer += f", excluding {', '.join(result.excluded.extensions)}"
    if result.suppressed:
        # The same counterfactual the tool reports: an over-eager path filter hides the
        # answer just as silently here.
        trailer += f", {result.suppressed} suppressed by path filters"
    if result.last_sync_at:
        trailer += f", last synced {result.last_sync_at}"
    print(trailer, file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cbcodesearch",
        description="Semantic + lexical code search for AI coding agents, "
        "backed by Couchbase and Ollama.",
    )
    parser.add_argument("--version", action="version", version=f"cbcodesearch {__version__}")
    parser.add_argument(
        "--env-file",
        metavar="PATH",
        help="read settings from this file (process environment still wins). There is no "
             "default location: credentials live where you put them, and the command that "
             "used them says so. CBCODESEARCH_ENV_FILE does the same for the MCP server.",
    )
    sub = parser.add_subparsers(dest="command", metavar="command")

    sub.add_parser("serve", help="run the MCP server on stdio (default)")
    sub.add_parser("doctor", help="check Couchbase, Ollama and configuration")

    p_index = sub.add_parser("index", help="index codebases, or sync ones already indexed")
    p_index.add_argument("codebases", nargs="*", metavar="codebase",
                         help="absolute path, or the folder name of an indexed codebase; "
                              "none means every CBCODESEARCH_ROOTS entry")
    p_index.add_argument("--rebuild", action="store_true", help="drop and rebuild")
    p_index.add_argument("--rehash", action="store_true",
                         help="re-hash every file instead of trusting size and mtime")

    p_search = sub.add_parser("search", help="search an indexed codebase")
    p_search.add_argument("query")
    p_search.add_argument("--codebase", help="absolute path or folder name; default: cwd")
    p_search.add_argument("--subtree", default="",
                          help="restrict to a subtree, e.g. packages/core/")
    p_search.add_argument("--include", action="append", default=[], metavar="PATTERN",
                          help="keep only matching files (repeatable): '.go' is an "
                               "extension, anything else matches anywhere in the path")
    p_search.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                          help="keep files out (repeatable), same grammar as --include")
    p_search.add_argument("--limit", type=int, default=10)
    p_search.add_argument("--compact", action="store_true",
                          help="locations plus one line of context, for a tight budget")

    p_status = sub.add_parser("status", help="show indexed codebases and their state")
    p_status.add_argument("codebase", nargs="?")

    p_delete = sub.add_parser("delete", help="drop a codebase's index")
    p_delete.add_argument("codebase")

    p_bench = sub.add_parser("bench", help="run the evaluation harness")
    p_bench.add_argument("codebase")

    return parser


def status_main(codebase: str | None, settings) -> int:
    """`cbcodesearch status [codebase]`. The same report the `status` tool returns, so the user
    and the agent are never told different stories about one collection."""
    import asyncio

    from .status import all_statuses, render_all, status_for
    from .store.couchbase import CouchbaseStore, StoreError

    async def run() -> int:
        store = CouchbaseStore(settings)
        await store.open()
        try:
            if codebase is None:
                print(render_all(await all_statuses(store), roots=settings.roots))
                return 0
            from .server import _meta_for

            meta = await _meta_for(store, codebase, roots=_scope(settings))
            if meta is None:
                print(f"{codebase} is not indexed on this machine. "
                      f"Run `cbcodesearch index {codebase}` to make it searchable.")
                return 1
            print((await status_for(store, meta)).describe())
            return 0
        finally:
            await store.close()

    try:
        return asyncio.run(run())
    except StoreError as exc:
        print(f"cbcodesearch status: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        detail = str(exc) or type(exc).__name__
        print(f"cbcodesearch status: could not read status ({detail}). Run `cbcodesearch doctor`.",
              file=sys.stderr)
        return 1


def delete_main(codebase: str, settings) -> int:
    """`cbcodesearch delete <codebase>`. Drops the collection: chunks, vector indexes, sync state."""
    import asyncio

    from .store import keys as k
    from .store.couchbase import CouchbaseStore, StoreError

    async def run() -> int:
        from .search.hybrid import resolve_indexed_path

        store = CouchbaseStore(settings)
        await store.open()
        try:
            resolved = await resolve_indexed_path(store, codebase, roots=_scope(settings))
            collection = k.collection_name(k.resolve_root(resolved))
            if not await store.drop_collection(collection):
                print(f"{codebase} was not indexed on this machine; nothing to delete.")
                return 0
            print(f"dropped the index for {codebase} (collection {collection})")
            print("  indexing it again costs the whole embedding run")
            return 0
        finally:
            await store.close()

    try:
        return asyncio.run(run())
    except StoreError as exc:
        print(f"cbcodesearch delete: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        detail = str(exc) or type(exc).__name__
        print(f"cbcodesearch delete: could not delete {codebase} ({detail}).", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    # `cbcodesearch` with no arguments means `cbcodesearch serve`: that is how MCP clients launch us.
    args = parser.parse_args(argv or ["serve"])
    command = args.command or "serve"

    # Guard only the stdio transport: every other command legitimately writes to stdout.
    logging_setup.install(guard_stdout=(command == "serve"))

    if command in ("serve", "doctor", "index", "search", "status", "delete"):
        # Imported here, not at module scope: `--version` and `--help` must not pay for
        # the MCP SDK or the Couchbase client, nor be broken by a failure inside them.
        from .config import ValidationError_, load_settings

        try:
            settings = load_settings(env_file=args.env_file)
        except FileNotFoundError as exc:
            print(f"cbcodesearch {command}: no such env file: {exc}", file=sys.stderr)
            return 1
        except ValidationError_ as exc:
            # One actionable line: a bad setting is exactly what doctor is for, and a
            # pydantic traceback is the worst possible answer to it.
            print(f"cbcodesearch {command}: configuration is invalid.\n{exc}", file=sys.stderr)
            return 1

        logging_setup.set_level(settings.log_level)
        if command == "serve":
            from .server import serve

            serve(settings)
            return 0

        if command == "index":
            return index_main(args.codebases, settings, rebuild=args.rebuild,
                              rehash=args.rehash)

        if command == "search":
            # No `--codebase` means "this codebase", the only reading that needs no
            # registry lookup. Resolving an omitted codebase across several indexed roots
            # is the MCP tool's problem (§7.1), not the CLI's.
            return search_main(args.query, args.codebase or ".", settings,
                               limit=args.limit, compact=args.compact,
                               subtree=args.subtree,
                               include=tuple(args.include),
                               exclude=tuple(args.exclude))

        if command == "status":
            return status_main(args.codebase, settings)

        if command == "delete":
            return delete_main(args.codebase, settings)

        from .doctor import main as doctor_main

        return doctor_main(settings, env_file=args.env_file)

    step = _NOT_YET.get(command)
    print(
        f"cbcodesearch {command}: not implemented yet (lands in step {step})",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
