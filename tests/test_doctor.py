"""`cbcodesearch doctor` (spec §7.2).

doctor's contract is that a broken stack yields **one actionable line, never a
traceback**, so most tests here cover failure paths. They drive real code through
`httpx.MockTransport` rather than patching our own functions: what is tested is how we
react to a server's actual response.

One test runs against the live cluster and skips when it is not up.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from cbcodesearch.config import Settings
from cbcodesearch.doctor import (
    Report,
    env_file_keys,
    parse_version,
    registration_line,
    render,
    run_checks,
    server_command,
)

VERSION_8 = {"implementationVersion": "8.5.0-0000-enterprise"}
POOLS_DEFAULT = {"nodes": [{"services": ["kv", "n1ql", "index"]}]}
NODE_SERVICES = {"nodesExt": [{"hostname": "localhost", "services": {"n1ql": 9499}}]}
BUCKET_OK = {"quota": {"rawRAM": 1024 * 1024 * 1024}}
TAGS_OK = {"models": [{"name": "embeddinggemma:latest", "capabilities": ["embedding"],
                       "details": {"embedding_length": 768, "context_length": 2048}}]}

FIELD_SPEC_ERR = {"errors": [{"code": 10511, "msg": "invalid field specification"}]}
FUSION_OK = {"status": "success", "results": [{"id": "a"}]}


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    kw.setdefault("username", "u")
    kw.setdefault("password", "p")
    return Settings(**kw)


def fake_stack(**overrides):
    """A healthy stack, with individual responses overridable by URL suffix."""
    routes = {
        "/pools": httpx.Response(200, json=VERSION_8),
        "/pools/default": httpx.Response(200, json=POOLS_DEFAULT),
        "/pools/default/nodeServices": httpx.Response(200, json=NODE_SERVICES),
        "/pools/default/buckets/cbcodesearch": httpx.Response(200, json=BUCKET_OK),
        "/query/service": httpx.Response(200, json=FIELD_SPEC_ERR),
        "/api/tags": httpx.Response(200, json=TAGS_OK),
    }
    routes.update(overrides)
    fusion_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/query/service":
            # the two vector-function probes come first, then the fusion probe
            body = request.content.decode()
            if "RECIPROCAL_FUSION" in body:
                fusion_calls["n"] += 1
                return overrides.get("__fusion__", httpx.Response(200, json=FUSION_OK))
        for suffix, response in sorted(routes.items(), key=lambda kv: -len(kv[0])):
            if path == suffix:
                return response
        return httpx.Response(404, json={})

    return httpx.MockTransport(handler)


async def check_map(transport, **setting_overrides):
    s = settings(**setting_overrides)
    async with httpx.AsyncClient(transport=transport) as client:
        report = await run_checks(s, client)
    return report, {c.name: c for c in report.checks}


# -- the healthy path ------------------------------------------------------------------


async def test_healthy_stack_passes_every_check():
    report, checks = await check_map(fake_stack())
    assert report.failed == []
    assert checks["Couchbase version"].status == "ok"
    assert checks["vector search available"].detail == (
        "approx_vector_distance, sparse_vector_distance, reciprocal_fusion")
    assert checks["model 'embeddinggemma'"].detail == "768 dims, 2048 token context"
    assert checks["chunk fits the context window"].status == "ok"
    assert [c.name for c in report.checks if c.status == "skip"] == [
        "credential roles", "embedding dimension probe"]  # named, not silently omitted


# -- failure paths: each must be one actionable line -----------------------------------


class Boom(httpx.MockTransport):
    def __init__(self, exc: Exception, only: str = ""):
        self.exc, self.only = exc, only
        super().__init__(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if not self.only or self.only in str(request.url):
            raise self.exc
        return httpx.Response(404, json={})


@pytest.mark.parametrize(
    "exc, expected",
    [
        (httpx.ConnectError("refused"), "nothing is listening"),
        (httpx.ConnectTimeout("slow"), "did not answer"),
        (httpx.RemoteProtocolError("garbage"), "did not speak HTTP"),
    ],
)
async def test_unreachable_couchbase_is_one_actionable_line(exc, expected):
    report, checks = await check_map(Boom(exc))
    check = checks["Couchbase reachable"]
    assert check.status == "fail"
    assert expected in check.remedy
    # every branch, including the unanticipated one, names what to do next
    assert "COUCHBASE_MANAGEMENT_URL" in check.remedy or "healthy" in check.remedy
    assert "Traceback" not in render(report)


async def test_bad_credentials_are_reported_as_credentials():
    report, _ = await check_map(fake_stack(**{"/pools": httpx.Response(401)}))
    assert "credentials" in " ".join(c.name for c in report.failed).lower()
    assert "COUCHBASE_PASSWORD" in report.failed[0].remedy


async def test_old_couchbase_stops_the_run_early():
    old = fake_stack(**{"/pools": httpx.Response(200, json={"implementationVersion": "7.6.2-ee"})})
    _, checks = await check_map(old)
    assert checks["Couchbase version"].status == "fail"
    assert "8.0+" in checks["Couchbase version"].remedy
    # no point probing vector support on a cluster that cannot have it
    assert "vector search available" not in checks


async def test_missing_service_is_named():
    kv_only = fake_stack(**{"/pools/default": httpx.Response(
        200, json={"nodes": [{"services": ["kv"]}]})})
    _, checks = await check_map(kv_only)
    assert checks["Couchbase services"].status == "fail"
    assert "n1ql" in checks["Couchbase services"].remedy
    assert "index" in checks["Couchbase services"].remedy


async def test_vector_functions_absent_on_this_build():
    """Error 3000 means the function does not exist; 10511 means it does but rejected our
    literal. Confusing the two would report a healthy cluster as broken, or worse."""
    no_vectors = fake_stack(**{"/query/service": httpx.Response(
        200, json={"errors": [{"code": 3000, "msg": "Invalid function"}]})})
    _, checks = await check_map(no_vectors)
    assert checks["vector search available"].status == "fail"
    assert "8.0+" in checks["vector search available"].remedy


async def test_fusion_missing_points_at_the_client_side_fallback():
    no_fusion = fake_stack(__fusion__=httpx.Response(
        200, json={"errors": [{"code": 3000, "msg": "Invalid function"}]}))
    _, checks = await check_map(no_fusion)
    assert checks["vector search available"].status == "fail"
    assert "CBCODESEARCH_FUSION=client" in checks["vector search available"].remedy


async def test_missing_bucket_says_so_without_creating_it():
    _, checks = await check_map(fake_stack(**{
        "/pools/default/buckets/cbcodesearch": httpx.Response(404, json={})}))
    check = checks["bucket 'cbcodesearch'"]
    assert check.status == "fail"
    assert "does not exist" in check.detail
    assert "COUCHBASE_BUCKET" in check.remedy


async def test_missing_model_lists_what_is_available():
    tags = {"models": [{"name": "llama3:latest"}, {"name": "nomic-embed-text:latest"}]}
    _, checks = await check_map(fake_stack(**{"/api/tags": httpx.Response(200, json=tags)}))
    check = checks["model 'embeddinggemma'"]
    assert check.status == "fail"
    assert "ollama pull embeddinggemma" in check.remedy
    assert "llama3" in check.detail  # so the user can pick one they have


async def test_model_matches_with_or_without_the_latest_tag():
    """`ollama pull x` stores `x:latest`, and users configure it both ways."""
    _, checks = await check_map(fake_stack(), ollama_model="embeddinggemma")
    assert checks["model 'embeddinggemma'"].status == "ok"


async def test_oversized_chunks_warn_about_silent_truncation():
    _, checks = await check_map(fake_stack(), chunk_size=40000, chunk_overlap=300)
    check = checks["chunk fits the context window"]
    assert check.status == "warn"
    assert "truncates silently" in check.remedy
    assert "CBCODESEARCH_CHUNK_SIZE" in check.remedy


# -- the registration line -------------------------------------------------------------


def test_registration_line_carries_configured_values_but_never_the_password():
    line = registration_line(settings(
        connection_string="couchbase://prod:12000",
        username="svc", password="hunter2",
        management_url="http://prod:8091", ollama_model="nomic-embed-text"),
        from_env_file=set())  # hermetic: never read the developer's ~/.cbcodesearch/.env
    assert line.startswith("claude mcp add cbcodesearch ")
    assert " -- " in line
    assert "COUCHBASE_CONNECTION_STRING=couchbase://prod:12000" in line
    assert "COUCHBASE_USERNAME=svc" in line
    assert "OLLAMA_MODEL=nomic-embed-text" in line
    assert "hunter2" not in line, "the password must never be echoed into a pasteable line"
    assert "COUCHBASE_PASSWORD=<your password>" in line


def test_registration_line_omits_defaults():
    """A line full of values that are already the defaults is noise to read and to keep
    in sync."""
    line = registration_line(settings(username="", password=""), from_env_file=set())
    command = " ".join(server_command())
    assert line == f"claude mcp add cbcodesearch -- {command} serve"


def test_registration_line_is_built_from_field_defaults_not_the_environment(monkeypatch):
    """Regression: comparing against `Settings()` compares against the *live* env, so
    every configured value looks like a default and drops out of the line."""
    monkeypatch.setenv("COUCHBASE_BUCKET", "prod-bucket")
    line = registration_line(Settings(_env_file=None, password=""), from_env_file=set())
    assert "COUCHBASE_BUCKET=prod-bucket" in line


def test_server_command_is_launchable_from_anywhere():
    """The MCP client starts the server from its own cwd with its own PATH. A bare
    `cbcodesearch` there fails as `command not found` inside an editor, with nothing to read."""
    tokens = server_command()
    binary = tokens[0]
    assert binary == "cbcodesearch" or Path(binary).is_absolute(), tokens
    if binary != "cbcodesearch":
        assert Path(binary).exists()
    # the whole command must not be quoted as a single token (that would name a file
    # that does not exist); each token is quoted on its own
    line = registration_line(settings(username="", password=""), from_env_file=set())
    assert "'" not in line.split(" -- ", 1)[1] or " " not in tokens[0]


def test_settings_already_in_the_env_file_are_not_repeated_on_the_command_line():
    """The server inherits HOME and reads the same ~/.cbcodesearch/.env, so repeating those
    values would put one setting in two places, which is how they drift apart."""
    configured = settings(management_url="http://localhost:9000", username="Administrator",
                          password="asdasd")
    supplied = {"COUCHBASE_MANAGEMENT_URL", "COUCHBASE_USERNAME", "COUCHBASE_PASSWORD"}

    without = registration_line(configured, from_env_file=set())
    assert "COUCHBASE_MANAGEMENT_URL" in without and "<your password>" in without

    with_file = registration_line(configured, from_env_file=supplied)
    assert "--env" not in with_file
    assert "<your password>" not in with_file


def test_env_file_keys_parses_comments_and_blanks(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n"
        "\n"
        "COUCHBASE_BUCKET=cbcodesearch\n"
        "  couchbase_username = Administrator \n"
        "MALFORMED\n"
    )
    assert env_file_keys(env_file) == {"COUCHBASE_BUCKET", "COUCHBASE_USERNAME"}


def test_env_file_keys_survives_a_missing_file(tmp_path):
    assert env_file_keys(tmp_path / "nope.env") == set()


async def test_configuration_remedies_say_where_configuration_lives():
    """Observed at the 1.5 gate: `doctor` was red in the shell while the MCP server was
    healthy, because `claude mcp add --env` gave the server settings the shell lacked.
    A remedy that blames configuration has to say where configuration comes from."""
    _, checks = await check_map(Boom(httpx.ConnectError("refused")))
    assert ".cbcodesearch/.env" in checks["Couchbase reachable"].remedy


def test_shell_metacharacters_are_quoted():
    line = registration_line(settings(bucket="my bucket; rm -rf /", password=""),
                             from_env_file=set())
    assert "'my bucket; rm -rf /'" in line


# -- rendering -------------------------------------------------------------------------


def test_render_is_plain_text_and_lists_remedies():
    from cbcodesearch.doctor import Check

    report = Report(checks=[
        Check("a", "ok", "fine"),
        Check("b", "fail", "broken", "do the thing"),
    ], register_line="claude mcp add cbcodesearch -- cbcodesearch serve")
    out = render(report)
    assert "✓ a" in out and "✗ b" in out
    assert "→ do the thing" in out
    assert "1 check(s) failed" in out
    assert "claude mcp add" not in out  # not offered while something is broken


@pytest.mark.parametrize("raw, expected", [
    ("8.5.0-0000-enterprise", (8, 5)),
    ("7.6.2-3505-enterprise", (7, 6)),
    ("8.0.0", (8, 0)),
    ("", None),
    ("unknown", None),
])
def test_parse_version(raw, expected):
    assert parse_version(raw) == expected


# -- against the real cluster ----------------------------------------------------------


def live_settings() -> Settings | None:
    mgmt = os.environ.get("CBCODESEARCH_TEST_MGMT_URL", "http://localhost:9000")
    try:
        httpx.get(f"{mgmt}/pools", timeout=1.0)
    except httpx.HTTPError:
        return None
    return settings(
        management_url=mgmt,
        username=os.environ.get("CBCODESEARCH_TEST_USER", "Administrator"),
        password=os.environ.get("CBCODESEARCH_TEST_PASSWORD", "asdasd"),
    )


async def test_against_the_live_stack():
    s = live_settings()
    if s is None:
        pytest.skip("no Couchbase on the management URL")
    report = await run_checks(s)
    vector = next(c for c in report.checks if c.name == "vector search available")
    assert vector.status == "ok", vector.remedy
    assert "reciprocal_fusion" in vector.detail
