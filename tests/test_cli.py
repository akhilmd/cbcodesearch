"""CLI surface: it parses, it reports a version, and `serve` keeps stdout clean."""

from __future__ import annotations

import os
import subprocess
import sys

import cbcodesearch
from cbcodesearch.cli import build_parser


def run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "cbcodesearch", *args],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **(env or {})},
    )


def test_version():
    proc = run_cli("--version")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"cbcodesearch {cbcodesearch.__version__}"


def test_serve_writes_nothing_to_stdout():
    """A real server run: stdin is closed immediately, so it starts, sees EOF and stops.
    Nothing but JSON-RPC may reach stdout, and with no client there is no JSON-RPC."""
    proc = run_cli("serve")
    assert proc.stdout == "", f"stdout was not empty: {proc.stdout!r}"
    assert "serving on stdio" in proc.stderr
    assert proc.returncode == 0


def test_no_arguments_defaults_to_serve():
    """MCP clients launch the bare command; it must be the stdio server."""
    proc = run_cli()
    assert proc.stdout == ""
    assert "serving on stdio" in proc.stderr
    assert proc.returncode == 0


def test_unimplemented_commands_say_which_step_implements_them():
    """`bench` is the last stub; `status` and `delete` became real in step 7.0."""
    proc = run_cli("bench", "/repo")
    assert proc.returncode == 2
    assert "not implemented yet (lands in step 8.x)" in proc.stderr


def test_index_against_an_unreachable_stack_is_one_line_not_a_traceback():
    proc = run_cli("index", "/tmp",
                   env={"COUCHBASE_CONNECTION_STRING": "couchbase://127.0.0.1:1"})
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "cbcodesearch index:" in proc.stderr


def test_a_first_index_against_an_unreachable_stack_names_doctor():
    """The same contract doctor holds itself to. The SDK's answer to a wrong address is a
    bare `TimeoutError` with an empty message, the least useful thing to show a user
    while a progress line is half-drawn."""
    proc = run_cli("index", "/tmp", "--rebuild",
                   env={"COUCHBASE_CONNECTION_STRING": "couchbase://127.0.0.1:1"})
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "cbcodesearch doctor" in proc.stderr


def test_every_documented_command_parses():
    """Spec §7.2 lists the CLI commands; keep the parser and the spec in step."""
    parser = build_parser()
    cases = [
        ["serve"], ["doctor"], ["index"], ["index", "/repo"],
        ["index", "/repo", "--rebuild"], ["index", "/a", "/b"], ["index", "/a", "--rehash"],
        ["search", "how are leases renewed"], ["search", "q", "--limit", "5"],
        ["search", "q", "--include", ".go"],
        ["status"], ["status", "/repo"], ["delete", "/repo"], ["bench", "/repo"],
    ]
    for argv in cases:
        args = parser.parse_args(argv)
        assert args.command == argv[0]
