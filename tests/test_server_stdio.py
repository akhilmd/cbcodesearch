"""A real stdio round trip against `cbcodesearch serve`, over a real MCP client.

Everything goes through an actual subprocess and transport, because what is worth
testing here (the four tools are visible, a call is answered, nothing but JSON-RPC
reaches the wire) are properties of the process, not of the objects inside it.

The session is a context manager used *inside* each test rather than an async fixture:
anyio's cancel scopes must be entered and exited in the same task, and a pytest-asyncio
generator fixture tears down in a different one.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

from cbcodesearch.server import (
    DELETE_DESCRIPTION,
    INDEX_DESCRIPTION,
    SEARCH_DESCRIPTION,
    STATUS_DESCRIPTION,
    build_server,
)

REPO = Path(__file__).resolve().parent.parent
EXPECTED_TOOLS = {"search", "index", "status", "delete"}


@asynccontextmanager
async def serve_session(tmp_path: Path):
    """A live `cbcodesearch serve` subprocess, with its stderr captured to a file."""
    errlog_path = tmp_path / "stderr.log"
    with errlog_path.open("w+") as errlog:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "cbcodesearch", "serve"],
            cwd=str(REPO),
            # a clean, deliberately unconfigured environment: serve must come up without
            # a reachable Couchbase or Ollama, or `doctor` could never be reached either
            env={k: v for k, v in os.environ.items()
                 if not k.startswith(("CBCODESEARCH_", "COUCHBASE_", "OLLAMA_"))},
        )
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as client,
        ):
            init = await client.initialize()
            yield client, init, errlog_path


async def test_server_initializes_and_lists_four_tools(tmp_path):
    async with serve_session(tmp_path) as (client, init, _):
        assert init.server_info.name == "cbcodesearch"
        assert init.instructions and "search" in init.instructions

        tools = await client.list_tools()
        assert {t.name for t in tools.tools} == EXPECTED_TOOLS
        for t in tools.tools:
            assert t.description and len(t.description) > 100, f"{t.name} needs a real description"


async def test_tool_schemas_match_the_spec_signatures(tmp_path):
    async with serve_session(tmp_path) as (client, _, _):
        by_name = {t.name: t for t in (await client.list_tools()).tools}

        search = by_name["search"].input_schema
        assert set(search["properties"]) == {"query", "codebase", "subtree", "include",
                                             "limit"}
        assert search["required"] == ["query"]  # everything else optional (§7.1)

        assert set(by_name["index"].input_schema["properties"]) == {"codebase", "rehash"}
        assert not by_name["index"].input_schema.get("required")

        assert not by_name["status"].input_schema.get("required")
        assert by_name["delete"].input_schema["required"] == ["codebase"]


async def test_a_call_is_answered_and_fails_honestly(tmp_path):
    """Not-implemented must be an error, not an empty result: an agent told 'no matches'
    would conclude the code does not exist and act on that."""
    async with serve_session(tmp_path) as (client, _, _):
        result = await client.call_tool("search", {"query": "how are leases renewed"})

        # A ToolError comes back as a RESULT flagged is_error, not a protocol error, so
        # the agent sees the text and can relay it. That is what we want.
        assert result.is_error is True
        message = result.content[0].text
        assert "not implemented yet" in message
        assert "5.x" in message  # names the step, so the failure is diagnosable


async def test_stdout_carried_only_json_rpc(tmp_path):
    """Anything but protocol on the wire would have failed the client's own parser, so a
    session that gets this far is the assertion. What remains is checking that the
    server's chatter went to stderr rather than vanishing, and that the protocol did
    not."""
    async with serve_session(tmp_path) as (client, _, errlog_path):
        await client.list_tools()
        assert (await client.call_tool("delete", {"codebase": "/nowhere"})).is_error

    stderr = errlog_path.read_text()
    assert "serving on stdio" in stderr
    assert '"jsonrpc"' not in stderr, "protocol leaked onto stderr"


def test_descriptions_steer_the_agent():
    """Descriptions are product surface (§7.1): their wording is all an agent has when it
    chooses between this tool and grep. Pin the load-bearing parts."""
    assert "PREFER THIS OVER grep" in SEARCH_DESCRIPTION
    assert "Grep is still the better tool" in SEARCH_DESCRIPTION  # honest about limits
    assert "`index`" in SEARCH_DESCRIPTION  # names the remedy for a stale index

    assert "coalesce" in INDEX_DESCRIPTION  # a sync is safe to call
    assert "BACKGROUND" in INDEX_DESCRIPTION and "status" in INDEX_DESCRIPTION
    assert "not undoable" in DELETE_DESCRIPTION and "confirm with the user" in DELETE_DESCRIPTION
    assert "multi-root" in STATUS_DESCRIPTION

    for text in (SEARCH_DESCRIPTION, INDEX_DESCRIPTION, STATUS_DESCRIPTION,
                 DELETE_DESCRIPTION):
        assert "not implemented" not in text.lower(), (
            "the contract is final even when the behaviour is not")


def test_build_server_works_without_any_configuration():
    """No Couchbase, no Ollama, no env: constructing the server must still succeed, or
    `doctor` could never run against a broken stack."""
    assert build_server().name == "cbcodesearch"
