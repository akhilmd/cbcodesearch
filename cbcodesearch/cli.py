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
    "index": "4.4",
    "search": "5.x",
    "status": "1.3",
    "delete": "2.x",
    "bench": "8.x",
}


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
    p_index.add_argument("codebases", nargs="*", metavar="codebase")
    p_index.add_argument("--rebuild", action="store_true", help="drop and rebuild")
    p_index.add_argument("--rehash", action="store_true")

    p_search = sub.add_parser("search", help="search an indexed codebase")
    p_search.add_argument("query")
    p_search.add_argument("--codebase")
    p_search.add_argument("--limit", type=int, default=10)

    p_status = sub.add_parser("status", help="show indexed codebases and their state")
    p_status.add_argument("codebase", nargs="?")

    p_delete = sub.add_parser("delete", help="drop a codebase's index")
    p_delete.add_argument("codebase")

    p_bench = sub.add_parser("bench", help="run the evaluation harness")
    p_bench.add_argument("codebase")

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    # `cbcodesearch` with no arguments means `cbcodesearch serve`: that is how MCP clients launch us.
    args = parser.parse_args(argv or ["serve"])
    command = args.command or "serve"

    # Guard only the stdio transport: every other command legitimately writes to stdout.
    logging_setup.install(guard_stdout=(command == "serve"))

    if command in ("serve", "doctor"):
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
