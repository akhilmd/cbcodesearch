"""`cbcodesearch doctor`: check the stack before anything depends on it. [spec §7.2]

doctor is a product feature, not a dev tool: every check here was once a debugging
session. Its contract: **a broken stack produces one actionable line, never a
traceback**, because the reader has just had the server fail inside an editor.

v0 covers what Phase 1 can honestly verify: Couchbase reachable, new enough, running the
right services, able to do vector search, with the bucket present; Ollama reachable with
the model pulled. Role checks land in Phase 2 and embedding probes in Phase 4; checks
that do not exist yet are listed as `skip` rather than silently omitted.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from .config import DEFAULT_ENV_FILE, Settings, load_settings

log = logging.getLogger(__name__)

MIN_COUCHBASE = (8, 0)
TIMEOUT = httpx.Timeout(5.0, connect=3.0)

Status = Literal["ok", "fail", "warn", "skip"]

#: Vector functions the search path needs, probed by calling each one on a literal.
#: A *missing* function fails with 3000 "Invalid function"; a *present* one rejects the
#: literal with 10511 "invalid field specification". So 10511 is the pass signal: it
#: proves the function exists without a keyspace, an index, or any data.
_VECTOR_FUNCTIONS = ("approx_vector_distance", "sparse_vector_distance")
_FIELD_SPEC_ERROR = 10511
_UNKNOWN_FUNCTION_ERROR = 3000


@dataclass
class Check:
    name: str
    status: Status
    detail: str = ""
    remedy: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    register_line: str = ""

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    def add(self, *checks: Check) -> None:
        self.checks.extend(checks)


def parse_version(raw: str) -> tuple[int, int] | None:
    """'8.5.0-0000-enterprise' -> (8, 5). None when it cannot be read."""
    head = raw.split("-", 1)[0]
    parts = head.split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None


def _unreachable(url: str, exc: Exception, service: str, hint: str) -> str:
    """One actionable line for any transport failure.

    Every branch must end somewhere the reader can act, including the unanticipated
    ones: a bare exception class name is the traceback we promised not to print, just
    shorter.
    """
    if isinstance(exc, httpx.TimeoutException):
        return f"{url} accepted the connection but did not answer in {TIMEOUT.connect}s; " \
               f"is {service} healthy?"
    if isinstance(exc, httpx.ConnectError):
        return f"nothing is listening on {url}. {hint}"
    return f"{url} did not speak HTTP ({type(exc).__name__}). {hint}"


#: Every remedy that blames configuration must say *where configuration lives*. Settings
#: come from the process environment or `~/.cbcodesearch/.env`, and a server registered with
#: `claude mcp add --env` has settings the shell does not, so `doctor` can be red on the
#: command line while the MCP server is healthy. Observed at the 1.5 gate.
_WHERE = f"Settings come from the environment or {DEFAULT_ENV_FILE}"
_COUCHBASE_HINT = ("Start Couchbase, or set COUCHBASE_MANAGEMENT_URL; a cluster_run node "
                   f"serves management on :9000, not :8091. {_WHERE}")
_OLLAMA_HINT = f"Start it with `ollama serve`, or set OLLAMA_HOST. {_WHERE}"


async def _query(client: httpx.AsyncClient, url: str, statement: str) -> dict[str, Any]:
    response = await client.post(url, data={"statement": statement})
    return response.json()


async def check_couchbase(settings: Settings, client: httpx.AsyncClient) -> list[Check]:
    mgmt = settings.management_url
    checks: list[Check] = []

    try:
        pools = await client.get(f"{mgmt}/pools")
    except Exception as exc:  # noqa: BLE001 (every transport failure is one bad line)
        return [Check("Couchbase reachable", "fail", mgmt,
                      _unreachable(mgmt, exc, "the cluster", _COUCHBASE_HINT))]

    if pools.status_code == 401:
        return [Check("Couchbase credentials", "fail", f"401 from {mgmt}",
                      "set COUCHBASE_USERNAME and COUCHBASE_PASSWORD (in the environment "
                      "or ~/.cbcodesearch/.env)")]
    if pools.status_code != 200:
        return [Check("Couchbase reachable", "fail", f"HTTP {pools.status_code} from {mgmt}",
                      "check COUCHBASE_MANAGEMENT_URL points at a Couchbase management port")]

    body = pools.json()
    raw_version = body.get("implementationVersion", "")
    checks.append(Check("Couchbase reachable", "ok", mgmt))

    version = parse_version(raw_version)
    if version is None:
        checks.append(Check("Couchbase version", "warn", f"unrecognised: {raw_version!r}",
                            "could not parse the version; continuing"))
    elif version < MIN_COUCHBASE:
        checks.append(Check("Couchbase version", "fail", raw_version,
                            f"cbcodesearch needs {MIN_COUCHBASE[0]}.{MIN_COUCHBASE[1]}+ for vector "
                            "indexes; this cluster cannot serve hybrid search"))
        return checks
    else:
        checks.append(Check("Couchbase version", "ok", raw_version))

    # services
    try:
        default = (await client.get(f"{mgmt}/pools/default")).json()
        services = sorted({s for node in default.get("nodes", []) for s in node.get("services", [])})
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("Couchbase services", "fail", type(exc).__name__,
                            f"could not read {mgmt}/pools/default"))
        return checks

    missing = [s for s in ("kv", "n1ql", "index") if s not in services]
    checks.append(
        Check("Couchbase services", "ok", ", ".join(services)) if not missing
        else Check("Couchbase services", "fail", ", ".join(services) or "none",
                   f"missing {', '.join(missing)}; cbcodesearch needs Data, Query and Index on "
                   "the cluster")
    )
    if missing:
        return checks

    checks.append(await _check_vector_support(client, mgmt))

    bucket_url = f"{mgmt}/pools/default/buckets/{settings.bucket}"
    try:
        bucket = await client.get(bucket_url)
    except Exception as exc:  # noqa: BLE001
        checks.append(Check(f"bucket {settings.bucket!r}", "fail", type(exc).__name__, str(exc)))
        return checks

    if bucket.status_code == 200:
        quota = bucket.json().get("quota", {}).get("rawRAM", 0) // (1024 * 1024)
        checks.append(Check(f"bucket {settings.bucket!r}", "ok", f"{quota} MB quota"))
    elif bucket.status_code == 404:
        checks.append(Check(f"bucket {settings.bucket!r}", "fail", "does not exist",
                            "create it, or set COUCHBASE_BUCKET to an existing bucket. "
                            "`index` will not create it for you"))
    else:
        checks.append(Check(f"bucket {settings.bucket!r}", "fail", f"HTTP {bucket.status_code}",
                            "unexpected response from the buckets API"))
    return checks


async def _check_vector_support(client: httpx.AsyncClient, mgmt: str) -> Check:
    """Prove the vector functions exist, without creating anything.

    See `_VECTOR_FUNCTIONS`: calling one on a literal is rejected with 10511 when the
    function is present and 3000 when it is not, so the probe needs no data.
    """
    try:
        node_services = (await client.get(f"{mgmt}/pools/default/nodeServices")).json()
        ext = node_services["nodesExt"][0]
        host = ext.get("hostname") or httpx.URL(mgmt).host
        port = ext["services"]["n1ql"]
    except Exception as exc:  # noqa: BLE001
        return Check("vector search available", "fail", type(exc).__name__,
                     "could not locate the Query service via /pools/default/nodeServices")

    query_url = f"http://{host}:{port}/query/service"
    present: list[str] = []
    for function in _VECTOR_FUNCTIONS:
        statement = f'SELECT RAW {function.upper()}([1.0,0.0],[0.0,1.0],"COSINE")'
        try:
            body = await _query(client, query_url, statement)
        except Exception as exc:  # noqa: BLE001
            return Check("vector search available", "fail", type(exc).__name__,
                         f"the Query service at {query_url} did not answer")
        code = (body.get("errors") or [{}])[0].get("code")
        if code == _FIELD_SPEC_ERROR:
            present.append(function)
        elif code == _UNKNOWN_FUNCTION_ERROR:
            return Check("vector search available", "fail", f"{function} not available",
                         "this build has no vector search; cbcodesearch needs Couchbase 8.0+ "
                         "Enterprise with the Index service")
        else:
            return Check("vector search available", "warn", f"{function}: unexpected {code}",
                         "the probe could not confirm vector support; searching may still work")

    try:
        fusion = await _query(client, query_url,
                             'SELECT RAW f FROM RECIPROCAL_FUSION({"scorer":"rrf","limit":1}, '
                             '[{"id":"a"}], [{"id":"b"}]) AS f')
    except Exception as exc:  # noqa: BLE001
        return Check("vector search available", "fail", type(exc).__name__, "query service failed")

    if fusion.get("status") != "success":
        return Check("vector search available", "fail", "reciprocal_fusion unavailable",
                     "server-side fusion is missing; set CBCODESEARCH_FUSION=client to fall back "
                     "to client-side ranking")
    present.append("reciprocal_fusion")
    return Check("vector search available", "ok", ", ".join(present))


async def check_ollama(settings: Settings, client: httpx.AsyncClient) -> list[Check]:
    host = settings.ollama_host
    try:
        response = await client.get(f"{host}/api/tags")
    except Exception as exc:  # noqa: BLE001
        return [Check("Ollama reachable", "fail", host,
                      _unreachable(host, exc, "Ollama", _OLLAMA_HINT))]

    if response.status_code != 200:
        return [Check("Ollama reachable", "fail", f"HTTP {response.status_code} from {host}",
                      "OLLAMA_HOST does not look like an Ollama server")]

    checks = [Check("Ollama reachable", "ok", host)]
    models = response.json().get("models", [])
    wanted = settings.ollama_model
    # `ollama pull x` lands as `x:latest`, and users write it both ways
    match = next((m for m in models
                  if m.get("name") == wanted or m.get("name", "").split(":")[0] == wanted), None)
    if match is None:
        available = ", ".join(sorted(m.get("name", "?") for m in models)[:6]) or "none"
        checks.append(Check(f"model {wanted!r}", "fail", f"not pulled (have: {available})",
                            f"run `ollama pull {wanted}`, or set OLLAMA_MODEL to one you have"))
        return checks

    details = match.get("details", {})
    dimension = details.get("embedding_length")
    context = details.get("context_length")
    detail = ", ".join(part for part in (
        f"{dimension} dims" if dimension else "",
        f"{context} token context" if context else "",
    ) if part)
    checks.append(Check(f"model {wanted!r}", "ok", detail or "present"))

    if "embedding" not in (match.get("capabilities") or ["embedding"]):
        checks.append(Check("model is an embedding model", "fail", wanted,
                            f"{wanted} does not advertise the embedding capability"))

    if context:
        # Ollama truncates silently past the context window: the vectors come back looking
        # healthy, with the tail of every large chunk missing (findings 0.7). ~4 chars/token
        # is crude, but the margin is 3x, so it only has to catch a configuration that is
        # wrong by a lot.
        estimated = settings.chunk_size // 4
        checks.append(
            Check("chunk fits the context window", "ok",
                  f"~{estimated} tokens per chunk vs {context}")
            if estimated <= context * 0.8 else
            Check("chunk fits the context window", "warn",
                  f"~{estimated} tokens per chunk vs {context}",
                  "lower CBCODESEARCH_CHUNK_SIZE: past the window Ollama truncates silently, "
                  "so the tail of every large chunk would go unindexed")
        )
    return checks


def env_file_keys(path: Path | None = None) -> set[str]:
    """Which settings `~/.cbcodesearch/.env` already supplies.

    The server process inherits `HOME`, so it reads the same file. Anything in there
    need not be repeated on the command line; repeating it puts one setting in two
    places, which is how they drift apart.
    """
    path = path or DEFAULT_ENV_FILE
    try:
        text = path.read_text()
    except OSError:
        return set()
    keys = set()
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            keys.add(line.split("=", 1)[0].strip().upper())
    return keys


def registration_line(settings: Settings, from_env_file: set[str] | None = None) -> str:
    """The copy-pasteable `claude mcp add`, carrying only what the server cannot get for
    itself.

    The password is deliberately *not* echoed: this line is made to be pasted into a
    shell, a README or a ticket.
    """
    # The field defaults, NOT `Settings(_env_file=None)`: that still reads the process
    # environment, so every configured value would equal its "default" and the line
    # would omit exactly the settings that need carrying over.
    defaults = {name: f.default for name, f in Settings.model_fields.items()}
    supplied = env_file_keys() if from_env_file is None else from_env_file
    env: list[str] = []
    for name, alias in (
        ("connection_string", "COUCHBASE_CONNECTION_STRING"),
        ("username", "COUCHBASE_USERNAME"),
        ("bucket", "COUCHBASE_BUCKET"),
        ("scope", "COUCHBASE_SCOPE"),
        ("management_url", "COUCHBASE_MANAGEMENT_URL"),
        ("ollama_host", "OLLAMA_HOST"),
        ("ollama_model", "OLLAMA_MODEL"),
    ):
        value = getattr(settings, name)
        if value and value != defaults[name] and alias not in supplied:
            env.append(f"--env {alias}={shlex.quote(str(value))}")
    if settings.password and "COUCHBASE_PASSWORD" not in supplied:
        env.append("--env COUCHBASE_PASSWORD=<your password>")
    # quote per token: quoting the whole command would make `python -m cbcodesearch` one
    # (nonexistent) filename
    command = " ".join(shlex.quote(part) for part in server_command())
    return "claude mcp add cbcodesearch " + (" ".join(env) + " " if env else "") + f"-- {command} serve"


def server_command() -> list[str]:
    """How to invoke this cbcodesearch from somewhere else.

    A bare `cbcodesearch` only works if the install is on PATH, which it is not for a project
    venv or a checkout. The MCP client launches the server from its own cwd and
    environment, so an unqualified name fails at startup with only "command not found",
    inside an editor. Prefer the name when PATH resolves to *this* install; otherwise
    fall back to the absolute path of the running one.
    """
    installed = Path(sys.argv[0] or "").resolve()
    on_path = shutil.which("cbcodesearch")
    if on_path and installed.name == "cbcodesearch" and Path(on_path).resolve() == installed:
        return ["cbcodesearch"]
    if installed.name == "cbcodesearch" and installed.exists():
        return [str(installed)]
    # running as `python -m cbcodesearch`, or from a test: name the interpreter explicitly
    return [sys.executable, "-m", "cbcodesearch"]


async def run_checks(settings: Settings, client: httpx.AsyncClient | None = None) -> Report:
    report = Report()
    own_client = client is None
    client = client or httpx.AsyncClient(
        auth=(settings.username, settings.password), timeout=TIMEOUT
    )
    try:
        report.add(*await check_couchbase(settings, client))
        report.add(*await check_ollama(settings, client))
    finally:
        if own_client:
            await client.aclose()

    report.add(
        Check("credential roles", "skip", "", "checked from Phase 2, once DDL needs them"),
        Check("embedding dimension probe", "skip", "", "checked from Phase 4, with the "
              "embedding client"),
    )
    report.register_line = registration_line(settings)
    return report


_GLYPH = {"ok": "✓", "fail": "✗", "warn": "!", "skip": "·"}


def render(report: Report) -> str:
    lines = ["", "cbcodesearch doctor", ""]
    for check in report.checks:
        lines.append(f"  {_GLYPH[check.status]} {check.name:<32} {check.detail}".rstrip())
        if check.remedy and check.status != "ok":
            lines.append(f"      → {check.remedy}")
    lines.append("")
    if report.failed:
        lines.append(f"{len(report.failed)} check(s) failed; cbcodesearch will not work until they pass.")
    else:
        lines += ["Everything cbcodesearch needs is in place. Register it with Claude Code:", "",
                  f"  {report.register_line}"]
        if "<your password>" in report.register_line:
            lines.append("")
            lines.append("  (fill in the password; it is not echoed here on purpose)")
        elif "--env" not in report.register_line and DEFAULT_ENV_FILE.exists():
            lines.append("")
            lines.append(f"  (settings come from {DEFAULT_ENV_FILE}, which the server reads too)")
    lines.append("")
    return "\n".join(lines)


def main(settings: Settings | None = None) -> int:
    settings = settings or load_settings()
    report = asyncio.run(run_checks(settings))
    print(render(report))
    return 1 if report.failed else 0
