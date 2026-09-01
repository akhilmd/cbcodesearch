"""CLI surface: it parses, it reports a version, and `serve` keeps stdout clean."""

from __future__ import annotations

import subprocess
import sys

import cbcodesearch
from cbcodesearch.cli import build_parser


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "cbcodesearch", *args],
        capture_output=True,
        text=True,
        check=False,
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
    proc = run_cli("index", "/tmp")
    assert proc.returncode == 2
    assert "not implemented yet (lands in step 4.4)" in proc.stderr


def test_every_documented_command_parses():
    """Spec §7.2 lists the CLI commands; keep the parser and the spec in step."""
    parser = build_parser()
    cases = [
        ["serve"], ["doctor"], ["index"], ["index", "/repo"],
        ["index", "/repo", "--rebuild"], ["index", "/a", "/b"], ["index", "/a", "--rehash"],
        ["search", "how are leases renewed"], ["search", "q", "--limit", "5"],
        ["status"], ["status", "/repo"], ["delete", "/repo"], ["bench", "/repo"],
    ]
    for argv in cases:
        args = parser.parse_args(argv)
        assert args.command == argv[0]
