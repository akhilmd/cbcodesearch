"""A real stdio round trip against `cbcodesearch serve`, over a real MCP client.

Everything goes through an actual subprocess and transport, because what is worth
testing here (the four tools are visible, a call is answered, nothing but JSON-RPC
reaches the wire) are properties of the process, not of the objects inside it.

The session is a context manager used *inside* each test rather than an async fixture:
anyio's cancel scopes must be entered and exited in the same task, and a pytest-asyncio
generator fixture tears down in a different one.
"""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

from cbcodesearch.server import (
    DELETE_DESCRIPTION,
    INDEX_DESCRIPTION,
    MAX_DESCRIPTION,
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
                                             "exclude", "limit"}
        assert search["required"] == ["query"]  # everything else optional (§7.1)

        assert set(by_name["index"].input_schema["properties"]) == {"codebase", "rehash"}
        assert not by_name["index"].input_schema.get("required")

        assert not by_name["status"].input_schema.get("required")
        assert by_name["delete"].input_schema["required"] == ["codebase"]


async def test_tools_declare_no_output_schema_so_replies_stay_plain_text(tmp_path):
    """Left to itself the SDK derives an output schema from `-> str` and every reply reaches
    the client as structured `{"result": "line\\nline"}`: one escaped line, which made the
    status unreadable in the first real run (findings 2026-09-02). No output schema means
    no structured wrapper: plain text, real newlines."""
    async with serve_session(tmp_path) as (client, _, _):
        for tool in (await client.list_tools()).tools:
            assert tool.output_schema is None, \
                f"{tool.name} declares an output schema; replies would render as JSON"


async def test_a_call_is_answered_and_fails_honestly(tmp_path):
    """A failure must be an error, not an empty result: an agent told 'no matches' would
    conclude the code does not exist and act on that.

    Indexing a path that is not a directory is the cheapest real failure to provoke: it
    is caught before anything connects, so this stays a transport test."""
    async with serve_session(tmp_path) as (client, _, _):
        result = await client.call_tool("index",
                                        {"codebase": "/no/such/repo/here"})

        # A ToolError comes back as a RESULT flagged is_error, not a protocol error, so
        # the agent sees the text and can relay it. That is what we want.
        assert result.is_error is True
        message = result.content[0].text
        assert "no such directory" in message
        assert "/no/such/repo/here" in message  # names it, so the failure is diagnosable


async def test_index_with_no_roots_and_no_codebase_says_what_to_do(tmp_path):
    """The session's client advertises no workspace roots and CBCODESEARCH_ROOTS is unset, so
    there is genuinely nothing to index. That must name both remedies rather than
    reporting a cheerful no-op over an index nobody is keeping current (P15)."""
    async with serve_session(tmp_path) as (client, _, _):
        result = await client.call_tool("index", {})

        assert result.is_error is True
        message = result.content[0].text
        assert "nothing to index" in message
        assert "CBCODESEARCH_ROOTS" in message


async def test_search_against_an_unreachable_stack_names_the_remedy(tmp_path):
    """The session env has no Couchbase configuration on purpose: the first real tool
    call must come back as an actionable error naming doctor, not a traceback and not
    an empty result set."""
    async with serve_session(tmp_path) as (client, _, _):
        result = await client.call_tool("search", {"query": "how are leases renewed"})

        assert result.is_error is True
        message = result.content[0].text
        # (The SDK prefixes ToolError text with "Error executing tool …: ".)
        assert "cbcodesearch:" in message
        assert "doctor" in message
        assert "Traceback" not in message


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
    """Descriptions are product surface (§7.1): wording measurably changes which tool an
    agent reaches for. Pin the load-bearing parts."""
    assert "PREFER THIS OVER grep" in SEARCH_DESCRIPTION
    # A harness was measured truncating a description at ~2045 characters, mid-word,
    # with no error and nothing telling the agent it was cut. At 2178 chars this tool
    # silently lost its entire closing instruction, so length is correctness here.
    for name, text in (("search", SEARCH_DESCRIPTION), ("index", INDEX_DESCRIPTION),
                       ("status", STATUS_DESCRIPTION), ("delete", DELETE_DESCRIPTION)):
        assert len(text) <= MAX_DESCRIPTION, (
            f"{name} is {len(text)} chars; a harness truncates around "
            f"{MAX_DESCRIPTION} and the tail is what disappears")
    # The tail is the first casualty, so what the agent must not lose lives up front.
    assert "reading the files it points at" in SEARCH_DESCRIPTION[:1200]
    assert "Grep keeps the jobs" in SEARCH_DESCRIPTION  # honest about limits, by guarantee
    assert "complete enumeration" in SEARCH_DESCRIPTION
    assert "`index`" in SEARCH_DESCRIPTION  # names the remedy for a stale index
    assert 'codebase="bhive"' in SEARCH_DESCRIPTION  # the short-name grammar is taught
    assert "workspace" in SEARCH_DESCRIPTION  # and the workspace tie-break with it

    assert "coalesce" in INDEX_DESCRIPTION  # a sync is safe to call
    assert "BACKGROUND" in INDEX_DESCRIPTION and "status" in INDEX_DESCRIPTION
    assert "not undoable" in DELETE_DESCRIPTION and "confirm with the user" in DELETE_DESCRIPTION
    assert "multi-root" in STATUS_DESCRIPTION

    for text in (SEARCH_DESCRIPTION, INDEX_DESCRIPTION, STATUS_DESCRIPTION,
                 DELETE_DESCRIPTION):
        assert "not implemented" not in text.lower(), (
            "the contract is final even when the behaviour is not")


def test_format_search_result_is_locations_first_and_bounded():
    """§8.7: the result shape is a product decision. Location and rank lead, the snippet
    is indented under them, and the header carries what the agent needs to judge
    freshness and degradation."""
    from cbcodesearch.search.hybrid import SearchHit, SearchResult
    from cbcodesearch.server import format_search_result

    result = SearchResult(
        query="compact the log", codebase_path="/repo", collection="code_x",
        hits=[SearchHit(1, 0.033, "storage/lss.go", 10, 20, "go",
                        "func Compact() {\n\treturn nil\n}", "c::a")],
        arms=("ix_dense", "ix_sparse"), fusion="server", duration_ms=12.3,
        last_sync_at="2026-09-01T10:00:00Z")
    text = format_search_result(result)

    assert '1 results for "compact the log" in /repo' in text
    assert "dense+sparse" in text and "12 ms" in text
    assert "index last synced 2026-09-01T10:00:00Z" in text
    assert "1. storage/lss.go:10-20  [go]  score 0.0330" in text
    assert "   func Compact() {" in text  # snippet indented under its location
    assert "NOTE" not in text


def test_format_search_result_flags_a_degraded_search():
    from cbcodesearch.search.hybrid import SearchResult
    from cbcodesearch.server import format_search_result

    result = SearchResult(query="q", codebase_path="/repo", collection="code_x",
                          hits=[], arms=("ix_dense",))
    text = format_search_result(result)
    assert "No results" in text


def test_format_search_result_empty_names_the_filters_when_there_were_any():
    """An agent whose over-narrow subtree found nothing must be told the filter is the
    suspect: an empty answer teaches it the code does not exist."""
    from cbcodesearch.search.hybrid import SearchResult
    from cbcodesearch.server import format_search_result

    result = SearchResult(query="q", codebase_path="/repo", collection="code_x")
    assert "subtree" not in format_search_result(result)
    assert "subtree" in format_search_result(result, filtered=True)


def test_a_degraded_result_with_hits_carries_the_note():
    from cbcodesearch.search.hybrid import SearchHit, SearchResult
    from cbcodesearch.server import format_search_result

    result = SearchResult(query="q", codebase_path="/repo", collection="code_x",
                          hits=[SearchHit(1, 0.02, "a.go", 1, 2, "go", "x", "c::a")],
                          arms=("ix_sparse",))
    text = format_search_result(result)
    assert "NOTE: one search leg is unavailable" in text


def _status(**overrides):
    from cbcodesearch.status import CodebaseStatus

    base = {"codebase_path": "/repo", "collection": "code_x",
            "states": {"ix_primary": "online", "ix_dense": "online",
                       "ix_sparse": "online"}}
    return CodebaseStatus(**{**base, **overrides})


def _index_run(error: str = ""):
    from cbcodesearch.pipeline.indexer import IndexResult
    from cbcodesearch.pipeline.scheduler import Run

    return Run(path="/repo", error=error,
               result=IndexResult(codebase_path="/repo", collection="code_x",
                                  dimension=4, fingerprint="f"))


class _Coordinator:
    def __init__(self, *runs):
        self._runs = runs

    def recent_runs(self):
        return self._runs


def test_a_building_status_tells_the_agent_to_poll_and_relay():
    """The first real run paced itself with ten-minute silences while the user watched a
    spinner (findings 2026-09-02): the guidance rides in the reply itself."""
    from cbcodesearch.server import _status_coda

    coda = _status_coda([_status(states={"ix_dense": "building"})], fresh_index=False)
    assert "in about a minute" in coda
    assert "show the user" in coda


def test_a_routine_sync_lease_on_a_searchable_codebase_is_not_building():
    """The 5-minute timer holds leases all day; 'still building' over one would be
    both wrong and permanent."""
    from cbcodesearch.server import _status_coda
    from cbcodesearch.store.schema import Lease

    assert _status_coda([_status(lease=Lease(holder="h"))], fresh_index=False) == ""
    # And with a build just finished, the same routine lease still reads as done: the
    # verify hint, never the building one.
    coda = _status_coda([_status(lease=Lease(holder="h"))], fresh_index=True)
    assert "Still building" not in coda and "confirm" in coda


def test_a_lease_on_an_unsearchable_codebase_reads_as_building():
    from cbcodesearch.server import _status_coda
    from cbcodesearch.store.schema import Lease

    coda = _status_coda([_status(states={}, lease=Lease(holder="h"))], fresh_index=False)
    assert "Still building" in coda


def test_a_fresh_build_reaching_all_searchable_suggests_one_verifying_search():
    """The first indexing session declared success without ever running a search."""
    from cbcodesearch.server import _fresh_index, _status_coda

    fresh = _fresh_index(_Coordinator(_index_run()))
    assert fresh is True
    coda = _status_coda([_status()], fresh_index=fresh)
    assert "search" in coda and "confirm" in coda


def test_a_status_call_with_no_fresh_build_stays_quiet():
    from cbcodesearch.server import _fresh_index, _status_coda

    assert _status_coda([_status()], fresh_index=False) == ""
    assert _fresh_index(_Coordinator()) is False


def test_a_failed_index_is_not_a_fresh_build():
    from cbcodesearch.server import _fresh_index

    assert _fresh_index(_Coordinator(_index_run(error="boom"))) is False


def test_an_ordinary_sync_is_not_a_fresh_build():
    """The timer syncs all day; only a completed *index* earns the verify hint."""
    from cbcodesearch.pipeline.scheduler import Run
    from cbcodesearch.pipeline.sync import SyncResult
    from cbcodesearch.server import _fresh_index

    synced = Run(path="/repo", result=SyncResult(codebase_path="/repo",
                                                 collection="code_x"))
    assert _fresh_index(_Coordinator(synced)) is False


def test_the_verify_hint_needs_every_codebase_searchable():
    """A fresh build beside a dead one is not 'ready', and the dead one (no states, no
    lease) is not 'building' either, so the coda stays silent rather than cheerful."""
    from cbcodesearch.server import _status_coda

    dead = _status(codebase_path="/other", collection="code_y", states={})
    assert "confirm" not in _status_coda([_status(), dead], fresh_index=True)


def test_an_empty_listing_never_earns_the_verify_hint():
    from cbcodesearch.server import _status_coda

    assert _status_coda([], fresh_index=True) == ""


def test_the_index_description_teaches_the_relay_cadence():
    assert "once a minute" in INDEX_DESCRIPTION
    assert "cannot see tool results" in INDEX_DESCRIPTION


async def test_live_search_over_the_real_transport(tmp_path):
    """The whole product, end to end: a real client process asks the real server for
    code, and the answer comes from the real cluster. Everything else in this file runs
    unconfigured on purpose; this one loads .env.local and skips when the stack is not
    here."""
    import pytest

    env_file = REPO / ".env.local"
    corpus = Path("~/mirrors/plasma").expanduser()
    if not env_file.is_file() or not corpus.is_dir():
        pytest.skip("no .env.local, or the pinned corpus is not on this machine")

    # Being on disk is not enough: this searches a real index, so the precondition is
    # that the corpus is *indexed on this cluster*. Without the check, an emptied cluster
    # fails the test instead of skipping it, which reads as a regression and is not one.
    from cbcodesearch.config import load_settings
    from cbcodesearch.store import keys as k
    from cbcodesearch.store.couchbase import CouchbaseStore

    settings = load_settings(env_file=str(env_file))
    store = CouchbaseStore(settings)
    try:
        await store.open()
        indexed = k.collection_name(k.resolve_root(corpus)) in \
            await store.list_collections()
    except Exception:  # noqa: BLE001 - no cluster is a skip, not a failure
        indexed = False
    finally:
        await store.close()
    if not indexed:
        pytest.skip("the plasma corpus is not indexed on this cluster")

    errlog_path = tmp_path / "stderr.log"
    with errlog_path.open("w+") as errlog:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "cbcodesearch", "--env-file", str(env_file), "serve"],
            cwd=str(REPO),
            env=dict(os.environ),
        )
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            result = await client.call_tool("search", {
                "query": "how are tombstones purged during compaction",
                "codebase": str(corpus),
                "limit": 5,
                "include": [".md"],
            })

    text = result.content[0].text
    assert result.is_error is not True, text
    assert 'results for "how are tombstones purged during compaction"' in text
    assert ".md:" in text  # locations are path:start-end and honour the filter
    assert "dense+sparse" in text


async def test_live_a_short_name_in_subtree_selects_the_codebase(tmp_path):
    """The verbatim call shape that failed in the first real session (MB-73691, findings
    2026-09-02): no `codebase`, several codebases indexed, `subtree` carrying the repo's
    folder name. Replayed over the real transport, it must now search that codebase
    instead of erroring "pass `codebase`"."""
    import pytest

    env_file = REPO / ".env.local"
    if not env_file.is_file():
        pytest.skip("no .env.local on this machine")

    from cbcodesearch.config import load_settings
    from cbcodesearch.search.hybrid import indexed_codebases
    from cbcodesearch.store.couchbase import CouchbaseStore

    settings = load_settings(env_file=str(env_file))
    store = CouchbaseStore(settings)
    try:
        await store.open()
        indexed = await indexed_codebases(store)
    except Exception:  # noqa: BLE001 - no cluster is a skip, not a failure
        indexed = []
    finally:
        await store.close()
    if len(indexed) < 2:
        pytest.skip("needs several indexed codebases, or no `path` would resolve anyway")
    names = [meta.codebase_path.rsplit("/", 1)[-1] for meta in indexed]
    unique = [(meta, name) for meta, name in zip(indexed, names, strict=True)
              if names.count(name) == 1]
    if not unique:
        pytest.skip("no indexed codebase has a unique folder name to replay with")
    target, name = unique[0]

    errlog_path = tmp_path / "stderr.log"
    with errlog_path.open("w+") as errlog:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "cbcodesearch", "--env-file", str(env_file), "serve"],
            cwd=str(REPO),
            env=dict(os.environ),
        )
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            result = await client.call_tool("search", {
                "query": "initialization and configuration",
                "subtree": name,
                "limit": 5,
            })

    text = result.content[0].text
    assert result.is_error is not True, text
    assert target.codebase_path in text  # it searched the codebase the name denotes
    assert result.structured_content is None  # plain text on the wire, not {"result": …}


async def test_live_a_single_root_session_searches_without_naming_a_path(tmp_path):
    """The 7.0d gate: several codebases indexed machine-wide, but the session's workspace
    has exactly one root, so a bare `search` with no `codebase` must resolve to it rather
    than erroring 'pass `codebase`'. This client advertises no roots capability, so
    CBCODESEARCH_ROOTS is the workspace signal, exactly as the fallback is designed (P15)."""
    import pytest

    env_file = REPO / ".env.local"
    if not env_file.is_file():
        pytest.skip("no .env.local on this machine")

    from cbcodesearch.config import load_settings
    from cbcodesearch.search.hybrid import indexed_codebases
    from cbcodesearch.store.couchbase import CouchbaseStore

    settings = load_settings(env_file=str(env_file))
    store = CouchbaseStore(settings)
    try:
        await store.open()
        indexed = await indexed_codebases(store)
    except Exception:  # noqa: BLE001 - no cluster is a skip, not a failure
        indexed = []
    finally:
        await store.close()
    if len(indexed) < 2:
        pytest.skip("needs several indexed codebases, or no-path resolves trivially")
    target = indexed[0]

    errlog_path = tmp_path / "stderr.log"
    with errlog_path.open("w+") as errlog:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "cbcodesearch", "--env-file", str(env_file), "serve"],
            cwd=str(REPO),
            env={**os.environ, "CBCODESEARCH_ROOTS": target.codebase_path},
        )
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            result = await client.call_tool("search", {
                "query": "initialization and configuration", "limit": 3})

    text = result.content[0].text
    assert result.is_error is not True, text
    assert target.codebase_path in text  # resolved to the workspace's one root


def test_build_server_works_without_any_configuration():
    """No Couchbase, no Ollama, no env: constructing the server must still succeed, or
    `doctor` could never run against a broken stack."""
    assert build_server().name == "cbcodesearch"


async def test_live_cold_start_indexes_a_new_codebase_and_searches_it(tmp_path):
    """The path every user takes first, and the one nothing else covers: an empty cluster,
    a codebase that has never been indexed, `index`, then `search`.

    Written after two consecutive first-index failures shipped past a green suite. Both
    lived in the seam between the real store and the real lease, and every unit test in
    the tree stood a fake in exactly that gap: one whose docstring asserted that a sync
    only ever runs on an already-indexed codebase, which is the assumption `index` breaks
    on purpose. A cold start is cheap to assert and impossible to fake.
    """
    import pytest

    env_file = REPO / ".env.local"
    if not env_file.is_file():
        pytest.skip("no .env.local")

    from cbcodesearch.config import load_settings
    from cbcodesearch.store import keys as k
    from cbcodesearch.store.couchbase import CouchbaseStore

    settings = load_settings(env_file=str(env_file))
    store = CouchbaseStore(settings)
    try:
        await store.open()
    except Exception as exc:  # noqa: BLE001 - no cluster (or no bucket) is a skip
        pytest.skip(f"cluster not usable: {type(exc).__name__}")

    corpus = tmp_path / "coldstart"
    corpus.mkdir()
    (corpus / "store.go").write_text(
        "package store\n\n"
        "// Append writes a record to the log-structured store and returns its offset.\n"
        "func Append(record []byte) (int64, error) {\n\treturn 0, nil\n}\n")
    (corpus / "compact.go").write_text(
        "package store\n\n"
        "// Compact reclaims space by dropping tombstoned records.\n"
        "func Compact(threshold float64) error {\n\treturn nil\n}\n")
    collection = k.collection_name(k.resolve_root(corpus))

    try:
        errlog_path = tmp_path / "stderr.log"
        with errlog_path.open("w+") as errlog:
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "cbcodesearch", "--env-file", str(env_file), "serve"],
                cwd=str(REPO),
                env=dict(os.environ),
            )
            async with (
                stdio_client(params, errlog=errlog) as (read, write),
                ClientSession(read, write) as client,
            ):
                await client.initialize()

                started = await client.call_tool("index", {"codebase": str(corpus)})
                text = started.content[0].text
                assert started.is_error is not True, text
                assert "background" in text or "queued" in text, text

                # A first index returns immediately by design, so the assertion is on
                # `status` converging, not on the call that started it.
                deadline = asyncio.get_running_loop().time() + 300
                while asyncio.get_running_loop().time() < deadline:
                    report = await client.call_tool("status", {"codebase": str(corpus)})
                    text = report.content[0].text
                    if "searchable   yes" in text:
                        break
                    assert "FAILED" not in text, text
                    await asyncio.sleep(2)
                else:  # pragma: no cover - a stack this slow is a failure worth seeing
                    raise AssertionError(f"never became searchable:\n{text}")

                found = await client.call_tool("search", {
                    "query": "reclaim space tombstone compaction",
                    "codebase": str(corpus),
                    "limit": 3,
                })
                text = found.content[0].text
                assert found.is_error is not True, text
                assert "compact.go" in text, text
    finally:
        try:
            await store.drop_collection(collection)
        finally:
            await store.close()


# -- how `index` chooses between syncing and building --------------------------------------


class _DecidingStore:
    """Answers `is_indexed`, and records that nothing else was needed to decide."""

    def __init__(self, indexed: bool) -> None:
        self.indexed = indexed
        self.asked: list[str] = []

    async def is_indexed(self, collection: str) -> bool:
        self.asked.append(collection)
        return self.indexed


class _DecidingRuntime:
    def __init__(self, store, coordinator) -> None:
        self.store, self.coordinator = store, coordinator
        self.roots = type("R", (), {"remember": lambda self, target: None})()

    async def clients(self):
        return self.store, object()


class _RecordingCoordinator:
    def __init__(self) -> None:
        self.indexed: list[str] = []
        self.synced: list[str] = []

    async def index(self, target, **kwargs):
        from cbcodesearch.pipeline.scheduler import Run
        self.indexed.append(str(target))
        return Run(path=str(target), background=True)

    async def sync(self, target, **kwargs):
        from cbcodesearch.pipeline.scheduler import Run
        self.synced.append(str(target))
        return Run(path=str(target))

    def in_flight(self, path):
        return None


async def test_index_asks_whether_a_codebase_is_indexed_rather_than_guessing(tmp_path):
    """Two first-index failures came from deciding this by catching an exception thrown
    three layers down: whichever layer noticed the missing collection first decided the
    branch, and a new failure mode in between silently took the wrong one. A predicate has
    one answer."""
    from cbcodesearch.server import _index_one

    store, coordinator = _DecidingStore(indexed=False), _RecordingCoordinator()
    run = await _index_one(_DecidingRuntime(store, coordinator), tmp_path, rehash=False)

    assert coordinator.indexed == [str(tmp_path)]
    assert coordinator.synced == []  # never speculatively synced to find out
    assert run.background


async def test_index_syncs_a_codebase_that_is_already_indexed(tmp_path):
    """The other branch, from the same one answer."""
    from cbcodesearch.server import _index_one

    store, coordinator = _DecidingStore(indexed=True), _RecordingCoordinator()
    await _index_one(_DecidingRuntime(store, coordinator), tmp_path, rehash=False)

    assert coordinator.synced == [str(tmp_path)]
    assert coordinator.indexed == []
