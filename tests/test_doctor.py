"""`cbcodesearch doctor` (spec §7.2).

doctor's contract is that a broken stack yields **one actionable line, never a
traceback**, so most tests here cover failure paths.

Couchbase is faked at the query level (`FakeProbe`) because that is the surface doctor
uses: everything it asks the cluster is a SQL++ statement over the ordinary connection.
Ollama is faked with `httpx.MockTransport`. One test runs against the live cluster and
skips when it is not up.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from cbcodesearch.config import Settings
from cbcodesearch.doctor import (
    ClusterProbe,
    QueryOutcome,
    Report,
    parse_version,
    registration_line,
    render,
    run_checks,
    server_command,
)

NODES = [{"name": "127.0.0.1:9000", "services": ["index", "kv", "n1ql"],
          "ports": {"kv": 12000, "n1ql": 9499, "indexHttp": 9102}}]
TAGS_OK = {"models": [{"name": "embeddinggemma:latest", "capabilities": ["embedding"],
                       "details": {"embedding_length": 768, "context_length": 2048}}]}

FIELD_SPEC = QueryOutcome(code=10511, message="has invalid field specification")
FUSION_OK = QueryOutcome(rows=[{"id": "a"}])
UNKNOWN_FN = QueryOutcome(code=3000, message="Invalid function")


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    kw.setdefault("username", "u")
    kw.setdefault("password", "p")
    return Settings(**kw)


class FakeProbe(ClusterProbe):
    """Answers the four statements doctor asks, with per-statement overrides."""

    def __init__(self, *, version="8.5.0-0000-enterprise", nodes=None, buckets=("cbcodesearch",),
                 vector=FIELD_SPEC, fusion=FUSION_OK,
                 open_error: Exception | None = None):
        self.version, self.nodes = version, NODES if nodes is None else nodes
        self.buckets, self.vector, self.fusion = buckets, vector, fusion
        self.open_error = open_error
        self.statements: list[str] = []
        self.closed = False

    async def open(self):
        if self.open_error:
            raise self.open_error

    async def query(self, statement: str) -> QueryOutcome:
        self.statements.append(statement)
        if "ds_version" in statement:
            return (self.version if isinstance(self.version, QueryOutcome)
                    else QueryOutcome(rows=[self.version]))
        if "system:nodes" in statement:
            return (self.nodes if isinstance(self.nodes, QueryOutcome)
                    else QueryOutcome(rows=self.nodes))
        if "system:buckets" in statement:
            return (self.buckets if isinstance(self.buckets, QueryOutcome)
                    else QueryOutcome(rows=list(self.buckets)))
        if "RECIPROCAL_FUSION" in statement:
            return self.fusion
        return self.vector

    async def close(self):
        self.closed = True


SHOW_OK = {"capabilities": ["embedding"],
           "model_info": {"gemma3.context_length": 2048, "gemma3.embedding_length": 768}}


def ollama(payload=None, status=200, exc: Exception | None = None, dimension=768):
    """Answers the three endpoints doctor touches. `payload`/`status` override `/api/tags`
    only; the probe endpoints keep working, so a test about the model list does not have
    to describe an embedding call it does not care about."""

    def handler(request: httpx.Request) -> httpx.Response:
        if exc:
            raise exc
        if request.url.path == "/api/show":
            return httpx.Response(200, json=SHOW_OK)
        if request.url.path == "/api/embed":
            texts = json.loads(request.content)["input"]
            return httpx.Response(200, json={"embeddings": [[0.1] * dimension for _ in texts]})
        return httpx.Response(status, json=payload if payload is not None else TAGS_OK)

    return httpx.MockTransport(handler)


async def check_map(probe=None, transport=None, **setting_overrides):
    s = settings(**setting_overrides)
    probe = probe or FakeProbe()
    async with httpx.AsyncClient(transport=transport or ollama()) as client:
        report = await run_checks(s, client=client, probe=probe)
    return report, {c.name: c for c in report.checks}


# -- the healthy path ------------------------------------------------------------------


async def test_healthy_stack_passes_every_check():
    report, checks = await check_map()
    assert report.failed == []
    assert checks["Couchbase version"].status == "ok"
    assert checks["Couchbase services"].detail.startswith("index, kv, n1ql")
    assert checks["vector search available"].detail == (
        "approx_vector_distance, sparse_vector_distance, reciprocal_fusion")
    assert checks["bucket 'cbcodesearch'"].status == "ok"
    assert checks["model 'embeddinggemma'"].detail == "768 dims, 2048 token context"
    assert checks["embedding probe"].detail == "768 dimensions from a live embedding"
    assert checks["task prefixes"].status == "ok"
    assert [c.name for c in report.checks if c.status == "skip"] == [
        "credential roles"]  # named, not silently omitted


async def test_management_url_is_discovered_not_configured():
    """The whole reason COUCHBASE_MANAGEMENT_URL stopped being required: `system:nodes`
    reports the node's management address as its `name`."""
    report, _ = await check_map()
    assert report.management_url == "http://127.0.0.1:9000"


async def test_explicit_management_url_still_wins():
    """Kept as an override for networks where the advertised address is unreachable."""
    report, _ = await check_map(management_url="http://gateway:8091")
    assert report.management_url == "http://gateway:8091"


async def test_everything_is_asked_over_the_ordinary_connection():
    """No second endpoint and no REST client: SQL++ over the same connection."""
    probe = FakeProbe()
    await check_map(probe=probe)
    assert any("ds_version" in s for s in probe.statements)
    assert any("system:nodes" in s for s in probe.statements)
    assert any("system:buckets" in s for s in probe.statements)


# -- failure paths ---------------------------------------------------------------------


class AuthenticationException(Exception):
    """Named to match what the SDK raises; doctor classifies on the type name."""


@pytest.mark.parametrize("exc, name, expected", [
    (AuthenticationException("nope"), "Couchbase credentials", "COUCHBASE_USERNAME"),
    (TimeoutError(), "Couchbase reachable", ":12000, not the default :11210"),
    (OSError("boom"), "Couchbase reachable", "could not connect"),
])
async def test_connection_failures_are_one_actionable_line(exc, name, expected):
    report, checks = await check_map(FakeProbe(open_error=exc))
    assert checks[name].status == "fail"
    assert expected in checks[name].remedy
    assert "--env-file" in checks[name].remedy  # says where settings come from
    assert "Traceback" not in render(report)


async def test_old_couchbase_stops_the_run_early():
    _, checks = await check_map(FakeProbe(version="7.6.2-3505-enterprise"))
    assert checks["Couchbase version"].status == "fail"
    assert "8.0+" in checks["Couchbase version"].remedy
    assert "vector search available" not in checks  # no point probing


async def test_missing_service_is_named():
    kv_only = FakeProbe(nodes=[{"name": "h:8091", "services": ["kv"], "ports": {}}])
    _, checks = await check_map(kv_only)
    assert checks["Couchbase services"].status == "fail"
    assert "n1ql" in checks["Couchbase services"].remedy
    assert "index" in checks["Couchbase services"].remedy


async def test_vector_functions_absent_on_this_build():
    """3000 means the function does not exist; 10511 means it does but rejected our
    literal. Confusing the two would report a healthy cluster as broken, or worse."""
    _, checks = await check_map(FakeProbe(vector=UNKNOWN_FN))
    assert checks["vector search available"].status == "fail"
    assert "8.0+" in checks["vector search available"].remedy


async def test_fusion_missing_points_at_the_client_side_fallback():
    _, checks = await check_map(FakeProbe(fusion=UNKNOWN_FN))
    assert checks["vector search available"].status == "fail"
    assert "CBCODESEARCH_FUSION=client" in checks["vector search available"].remedy


async def test_missing_bucket_says_so_without_creating_it():
    _, checks = await check_map(FakeProbe(buckets=("travel-sample",)))
    check = checks["bucket 'cbcodesearch'"]
    assert check.status == "fail"
    assert "does not exist" in check.detail and "travel-sample" in check.detail
    assert "COUCHBASE_BUCKET" in check.remedy


async def test_unreachable_ollama_is_one_actionable_line():
    _, checks = await check_map(transport=ollama(exc=httpx.ConnectError("refused")))
    check = checks["Ollama reachable"]
    assert check.status == "fail"
    assert "ollama serve" in check.remedy and "--env-file" in check.remedy


async def test_missing_model_lists_what_is_available():
    tags = {"models": [{"name": "llama3:latest"}, {"name": "nomic-embed-text:latest"}]}
    _, checks = await check_map(transport=ollama(tags))
    check = checks["model 'embeddinggemma'"]
    assert check.status == "fail"
    assert "ollama pull embeddinggemma" in check.remedy
    assert "llama3" in check.detail  # so the user can pick one they have


async def test_model_matches_with_or_without_the_latest_tag():
    """`ollama pull x` stores `x:latest`, and users configure it both ways."""
    _, checks = await check_map(ollama_model="embeddinggemma")
    assert checks["model 'embeddinggemma'"].status == "ok"


async def test_a_chunk_budget_that_cannot_fit_the_context_fails():
    """Not a warning: every chunk of that size would be refused, so the index would be
    missing its largest content.

    The probe below it is then skipped rather than repeating the complaint: the embedding
    client refuses to open for exactly this reason, using the same estimate, so running it
    would produce a second failing row saying the same thing. One actionable line, as
    everywhere else in doctor.
    """
    _, checks = await check_map(chunk_size=40000, chunk_overlap=300)
    check = checks["chunk fits the context window"]
    assert check.status == "fail"
    assert "CBCODESEARCH_CHUNK_SIZE" in check.remedy
    assert "embedding probe" not in checks


async def test_a_chunk_budget_close_to_the_context_only_warns():
    """~1,800 tokens against a 2,048 window: it works, with less headroom than intended."""
    _, checks = await check_map(chunk_size=7000, chunk_overlap=300)
    assert checks["chunk fits the context window"].status == "warn"
    assert checks["embedding probe"].status == "ok"


async def test_a_model_with_no_known_prefixes_is_called_out():
    """Silent quality loss otherwise: the search works, it is just worse."""
    tags = {"models": [{"name": "brand-new-embedder:latest", "capabilities": ["embedding"],
                        "details": {"embedding_length": 768, "context_length": 2048}}]}
    _, checks = await check_map(transport=ollama(tags),
                                ollama_model="brand-new-embedder")
    assert checks["task prefixes"].status == "warn"
    assert "quietly worse" in checks["task prefixes"].remedy


async def test_the_probe_is_skipped_when_the_model_is_missing():
    """Asking a model that is not there to embed only restates the failure above it."""
    tags = {"models": [{"name": "something-else:latest"}]}
    _, checks = await check_map(transport=ollama(tags))
    assert checks["model 'embeddinggemma'"].status == "fail"
    assert "embedding probe" not in checks


def test_module_logging_does_not_print_above_the_report(monkeypatch, capsys):
    """The report is doctor's output. The embedding probe logs its result at info, which
    would otherwise land above the first line of a clean report."""
    import logging

    from cbcodesearch import doctor as module

    seen = {}

    async def fake_run_checks(*_args, **_kwargs):
        seen["effective"] = logging.getLogger("cbcodesearch.embed.ollama").getEffectiveLevel()
        logging.getLogger("cbcodesearch.embed.ollama").info("probed something")
        return Report(checks=[], register_line="claude mcp add cbcodesearch")

    monkeypatch.setattr(module, "run_checks", fake_run_checks)
    logging.getLogger("cbcodesearch").setLevel(logging.INFO)
    assert module.main(settings()) == 0
    assert seen["effective"] >= logging.WARNING
    assert logging.getLogger("cbcodesearch").level == logging.INFO  # restored


# -- the registration line -------------------------------------------------------------


def test_registration_line_names_the_env_file_rather_than_copying_it(tmp_path):
    """Naming the file beats copying its contents onto a command line that ends up in
    shell history, a README or a ticket."""
    env_file = tmp_path / ".env.local"
    env_file.write_text("COUCHBASE_PASSWORD=hunter2\n")
    line = registration_line(env_file)
    assert line.startswith("claude mcp add cbcodesearch -- ")
    assert line.endswith(f"--env-file {env_file.resolve()} serve")
    assert "hunter2" not in line
    assert "--env " not in line  # no settings copied onto the command line at all


def test_registration_line_without_an_env_file():
    line = registration_line(None)
    assert line == f"claude mcp add cbcodesearch -- {' '.join(server_command())} serve"


def test_registration_line_never_contains_a_password():
    for env_file in (None, "/tmp/x.env"):
        assert "password" not in registration_line(env_file).lower()


def test_server_command_is_launchable_from_anywhere():
    """The MCP client starts the server from its own cwd with its own PATH. A bare
    `cbcodesearch` there fails as `command not found` inside an editor, with nothing to read."""
    tokens = server_command()
    assert tokens[0] == "cbcodesearch" or Path(tokens[0]).is_absolute(), tokens
    if tokens[0] != "cbcodesearch":
        assert Path(tokens[0]).exists()


# -- rendering -------------------------------------------------------------------------


def test_render_lists_remedies_and_withholds_the_registration_line_while_broken():
    from cbcodesearch.doctor import Check

    report = Report(checks=[Check("a", "ok", "fine"),
                            Check("b", "fail", "broken", "do the thing")],
                    register_line="claude mcp add cbcodesearch -- cbcodesearch serve")
    out = render(report)
    assert "✓ a" in out and "✗ b" in out and "→ do the thing" in out
    assert "1 check(s) failed" in out
    assert "claude mcp add" not in out


def test_render_shows_what_it_actually_checked_against():
    """'Which model? which cluster? which bucket?' has to be answerable from the output,
    not inferred from what is absent."""
    report = Report(checks=[], register_line="x", management_url="http://127.0.0.1:9000")
    out = render(report, settings(ollama_model="embeddinggemma", bucket="cbcodesearch"))
    assert "embeddinggemma @ http://127.0.0.1:11434" in out
    assert "cbcodesearch._default" in out
    assert "http://127.0.0.1:9000" in out


@pytest.mark.parametrize("raw, expected", [
    ("8.5.0-0000-enterprise", (8, 5)),
    ("7.6.2-3505-enterprise", (7, 6)),
    ("8.0.0", (8, 0)),
    ("", None),
    ("unknown", None),
])
def test_parse_version(raw, expected):
    assert parse_version(raw) == expected


# -- configuration comes only from where it was named ----------------------------------


def test_no_implicit_config_path(monkeypatch):
    """Regression: settings must never be picked up from a file nobody named."""
    from cbcodesearch.config import load_settings, resolve_env_file

    monkeypatch.delenv("CBCODESEARCH_ENV_FILE", raising=False)
    assert resolve_env_file() is None
    monkeypatch.setenv("CBCODESEARCH_ENV_FILE", "/nonexistent/cbcodesearch.env")
    assert resolve_env_file() == Path("/nonexistent/cbcodesearch.env")
    with pytest.raises(FileNotFoundError):
        load_settings()  # named but absent: never silently fall back to defaults


def test_env_file_is_read_when_named(tmp_path, monkeypatch):
    from cbcodesearch.config import load_settings

    env_file = tmp_path / ".env.local"
    env_file.write_text("COUCHBASE_BUCKET=from-file\nCOUCHBASE_USERNAME=svc\n")
    monkeypatch.delenv("CBCODESEARCH_ENV_FILE", raising=False)
    monkeypatch.delenv("COUCHBASE_BUCKET", raising=False)

    assert load_settings(env_file=env_file).bucket == "from-file"

    monkeypatch.setenv("CBCODESEARCH_ENV_FILE", str(env_file))
    assert load_settings().bucket == "from-file"

    monkeypatch.setenv("COUCHBASE_BUCKET", "from-env")
    assert load_settings().bucket == "from-env"  # process env still wins


def test_local_settings_file_is_never_committed():
    """It holds cluster credentials; the point of keeping it in the repo was that it
    stays uncommitted."""
    import subprocess

    repo = Path(__file__).resolve().parent.parent
    tracked = subprocess.run(["git", "ls-files", ".env.local", ".env"], cwd=repo,
                             capture_output=True, text=True, check=False).stdout.strip()
    assert tracked == "", f"a credentials file is tracked by git: {tracked}"
    ignored = subprocess.run(["git", "check-ignore", ".env.local"], cwd=repo,
                             capture_output=True, text=True, check=False)
    assert ignored.returncode == 0, ".env.local is not gitignored"


# -- against the real cluster ----------------------------------------------------------


async def test_against_the_live_stack():
    env_file = Path(__file__).resolve().parent.parent / ".env.local"
    if not env_file.is_file():
        pytest.skip("no .env.local with local settings")

    from cbcodesearch.config import load_settings

    live = load_settings(env_file=env_file)
    probe = ClusterProbe(live)
    try:
        await probe.open()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cluster not reachable: {type(exc).__name__}")

    try:
        report = await run_checks(live, probe=probe)
    finally:
        await probe.close()

    vector = next(c for c in report.checks if c.name == "vector search available")
    assert vector.status == "ok", vector.remedy
    assert "reciprocal_fusion" in vector.detail
    assert report.management_url.startswith("http://"), "management URL should be discovered"


def test_the_test_environment_does_not_leak_developer_settings():
    for name in ("COUCHBASE_PASSWORD", "COUCHBASE_USERNAME"):
        assert name not in os.environ, f"{name} is set; tests would not be hermetic"
