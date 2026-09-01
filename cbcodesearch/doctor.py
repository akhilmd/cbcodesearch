"""`cbcodesearch doctor`: check the stack before anything depends on it. [spec §7.2]

doctor is a product feature, not a dev tool: every check here was once a debugging
session in a stack of moving parts. Its contract is that **a broken stack produces one
actionable line, never a traceback**, because the reader has just had the server fail
inside an editor and has no interest in our call stack.

Everything about Couchbase is asked **of the cluster over the ordinary SDK connection**:
version, services and ports, buckets, vector-function availability. There is no second
address to configure: `system:nodes` reports every node's ports, so even the management
endpoint (needed later for index-build progress) is derived rather than declared.

Checks arrive as the thing they check becomes real. A check that does not exist yet
appears as a `skip` row rather than being omitted, so a reader can tell "not checked"
from "checked and fine". Credential roles are the remaining one.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import shutil
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Literal

import httpx

from .config import ENV_FILE_VAR, Settings, load_settings
from .embed import ollama as embed

log = logging.getLogger(__name__)

MIN_COUCHBASE = (8, 0)
#: Read is generous because the embedding probe pays for the model load: the first embed
#: after a cold start takes seconds, and reporting a healthy stack as broken because it was
#: merely cold is the worst answer doctor can give. Connect stays short: a wrong
#: `OLLAMA_HOST` should fail like the typo it is.
HTTP_TIMEOUT = httpx.Timeout(30.0, connect=3.0)
#: The SDK's own connect_timeout does not bound bootstrap against a dead address, so the
#: attempt is wrapped. Long enough for a loaded cluster, short enough to stay a CLI.
CONNECT_TIMEOUT = 6.0

Status = Literal["ok", "fail", "warn", "skip"]

#: Vector functions the search path needs, probed by calling each one on a literal.
#: A *missing* function fails with 3000 "Invalid function"; a *present* one rejects the
#: literal with 10511 "invalid field specification". So 10511 is the pass signal: it
#: proves the function exists without a keyspace, an index, or any data.
_VECTOR_FUNCTIONS = ("approx_vector_distance", "sparse_vector_distance")
_FIELD_SPEC_ERROR = 10511
_UNKNOWN_FUNCTION_ERROR = 3000

_FUSION_PROBE = ('SELECT RAW f FROM RECIPROCAL_FUSION({"scorer":"rrf","limit":1}, '
                 '[{"id":"a"}], [{"id":"b"}]) AS f')

_WHERE = ("Settings come from the environment, or from a file named with --env-file / "
          f"{ENV_FILE_VAR}")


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
    #: Management endpoint discovered from the cluster, for later phases' build progress.
    management_url: str = ""

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    def add(self, *checks: Check) -> None:
        self.checks.extend(checks)


@dataclass
class QueryOutcome:
    rows: list = field(default_factory=list)
    code: int | None = None
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.code is None


class ClusterProbe:
    """A minimal query surface over the real SDK, small enough to fake in tests."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cluster = None

    async def open(self) -> None:
        from acouchbase.cluster import Cluster
        from couchbase.auth import PasswordAuthenticator
        from couchbase.options import ClusterOptions, ClusterTimeoutOptions

        options = ClusterOptions(
            PasswordAuthenticator(self._settings.username, self._settings.password),
            timeout_options=ClusterTimeoutOptions(
                connect_timeout=timedelta(seconds=3),
                query_timeout=timedelta(seconds=10),
            ),
        )
        self._cluster = await asyncio.wait_for(
            Cluster.connect(self._settings.connection_string, options), CONNECT_TIMEOUT
        )

    async def query(self, statement: str) -> QueryOutcome:
        try:
            return QueryOutcome(rows=[row async for row in self._cluster.query(statement)])
        except Exception as exc:  # noqa: BLE001 (the error IS the answer for probes)
            context = getattr(exc, "context", None)
            return QueryOutcome(
                code=getattr(context, "first_error_code", None) or -1,
                message=str(getattr(context, "first_error_message", "") or exc),
            )

    async def close(self) -> None:
        cluster, self._cluster = self._cluster, None
        if cluster is not None:
            with_close = getattr(cluster, "close", None)
            if with_close:
                result = with_close()
                if asyncio.iscoroutine(result):
                    await result


def parse_version(raw: str) -> tuple[int, int] | None:
    """'8.5.0-0000-enterprise' -> (8, 5). None when it cannot be read."""
    head = raw.split("-", 1)[0]
    parts = head.split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None


def _connect_remedy(settings: Settings, exc: Exception) -> tuple[str, str]:
    """(check name, remedy) for a failed cluster connection."""
    name = type(exc).__name__
    if "Authentication" in name:
        return ("Couchbase credentials",
                (f"the cluster refused {settings.username or '<empty username>'}. Set "
                 f"COUCHBASE_USERNAME and COUCHBASE_PASSWORD. {_WHERE}"))
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ("Couchbase reachable",
                (f"no answer from {settings.connection_string} within {CONNECT_TIMEOUT:.0f}s. "
                 f"Start Couchbase, or check COUCHBASE_CONNECTION_STRING; a cluster_run node "
                 f"listens on :12000, not the default :11210. {_WHERE}"))
    return ("Couchbase reachable",
            f"could not connect to {settings.connection_string} ({name}). {_WHERE}")


async def check_couchbase(settings: Settings, probe: ClusterProbe) -> tuple[list[Check], str]:
    """Returns (checks, discovered management URL)."""
    try:
        await probe.open()
    except Exception as exc:  # noqa: BLE001 (every failure is one bad line)
        name, remedy = _connect_remedy(settings, exc)
        return [Check(name, "fail", settings.connection_string, remedy)], ""

    checks = [Check("Couchbase reachable", "ok", settings.connection_string)]

    version_result = await probe.query("SELECT RAW ds_version()")
    if not version_result.ok:
        checks.append(Check("Couchbase version", "fail", version_result.message[:60],
                            "the Query service did not answer; cbcodesearch needs Data, Query and "
                            "Index on the cluster"))
        return checks, ""

    raw_version = str(version_result.rows[0]) if version_result.rows else ""
    version = parse_version(raw_version)
    if version is None:
        checks.append(Check("Couchbase version", "warn", f"unrecognised: {raw_version!r}",
                            "could not parse the version; continuing"))
    elif version < MIN_COUCHBASE:
        checks.append(Check("Couchbase version", "fail", raw_version,
                            f"cbcodesearch needs {MIN_COUCHBASE[0]}.{MIN_COUCHBASE[1]}+ for vector "
                            "indexes; this cluster cannot serve hybrid search"))
        return checks, ""
    else:
        checks.append(Check("Couchbase version", "ok", raw_version))

    services_check, management_url = await _check_services(probe, settings)
    checks.append(services_check)
    if services_check.status == "fail":
        return checks, management_url

    checks.append(await _check_vector_support(probe))
    checks.append(await _check_bucket(probe, settings))
    return checks, management_url


async def _check_services(probe: ClusterProbe, settings: Settings) -> tuple[Check, str]:
    """Ports per node, straight from the cluster: no second address to configure."""
    result = await probe.query("SELECT RAW nodes FROM system:nodes")
    if not result.ok:
        return (Check("Couchbase services", "fail", result.message[:60],
                      "could not read system:nodes; the account may lack cluster-read "
                      "permission"), settings.management_url)

    services: set[str] = set()
    ports: dict[str, int] = {}
    node_address = ""
    for node in result.rows:
        services.update(node.get("services") or [])
        ports.update(node.get("ports") or {})
        # `name` is host:port of the node's MANAGEMENT endpoint; the mgmt port is not
        # listed among `ports`, which trips anyone looking for it there.
        node_address = node_address or str(node.get("name", ""))

    missing = [s for s in ("kv", "n1ql", "index") if s not in services]
    if missing:
        return (Check("Couchbase services", "fail", ", ".join(sorted(services)) or "none",
                      f"missing {', '.join(missing)}; cbcodesearch needs Data, Query and Index on "
                      "the cluster"), settings.management_url)

    # Derived, not declared. The explicit setting stays available for networks where the
    # address a node advertises is not the one we can reach.
    management_url = settings.management_url or (f"http://{node_address}" if node_address else "")
    detail = ", ".join(sorted(services))
    if "indexHttp" in ports:
        detail += f"  (index API on {ports['indexHttp']})"
    return Check("Couchbase services", "ok", detail), management_url


async def _check_vector_support(probe: ClusterProbe) -> Check:
    """Prove the vector functions exist, without creating anything.

    See `_VECTOR_FUNCTIONS`: calling one on a literal is rejected with 10511 when the
    function is present and 3000 when it is not, so the probe needs no data.
    """
    present: list[str] = []
    for function in _VECTOR_FUNCTIONS:
        result = await probe.query(f'SELECT RAW {function.upper()}([1.0,0.0],[0.0,1.0],"COSINE")')
        if result.code == _FIELD_SPEC_ERROR:
            present.append(function)
        elif result.code == _UNKNOWN_FUNCTION_ERROR:
            return Check("vector search available", "fail", f"{function} not available",
                         "this build has no vector search; cbcodesearch needs Couchbase 8.0+ "
                         "Enterprise with the Index service")
        else:
            return Check("vector search available", "warn",
                         f"{function}: unexpected {result.code}",
                         "the probe could not confirm vector support; searching may still work")

    fusion = await probe.query(_FUSION_PROBE)
    if not fusion.ok:
        return Check("vector search available", "fail", "reciprocal_fusion unavailable",
                     "server-side fusion is missing; set CBCODESEARCH_FUSION=client to fall back "
                     "to client-side ranking")
    present.append("reciprocal_fusion")
    return Check("vector search available", "ok", ", ".join(present))


async def _check_bucket(probe: ClusterProbe, settings: Settings) -> Check:
    result = await probe.query("SELECT RAW name FROM system:buckets")
    if not result.ok:
        return Check(f"bucket {settings.bucket!r}", "fail", result.message[:60],
                     "could not list buckets")
    names = [str(n) for n in result.rows]
    if settings.bucket in names:
        return Check(f"bucket {settings.bucket!r}", "ok", "exists")
    available = ", ".join(sorted(names)[:6]) or "none"
    return Check(f"bucket {settings.bucket!r}", "fail", f"does not exist (have: {available})",
                 "create it, or set COUCHBASE_BUCKET to an existing bucket. "
                 "`index` will not create it for you")


async def check_ollama(settings: Settings, client: httpx.AsyncClient) -> list[Check]:
    host = settings.ollama_host
    try:
        response = await client.get(f"{host}/api/tags")
    except Exception as exc:  # noqa: BLE001
        hint = f"Start it with `ollama serve`, or set OLLAMA_HOST. {_WHERE}"
        if isinstance(exc, httpx.TimeoutException):
            detail = f"{host} accepted the connection but did not answer. {hint}"
        elif isinstance(exc, httpx.ConnectError):
            detail = f"nothing is listening on {host}. {hint}"
        else:
            detail = f"{host} did not speak HTTP ({type(exc).__name__}). {hint}"
        return [Check("Ollama reachable", "fail", host, detail)]

    if response.status_code != 200:
        return [Check("Ollama reachable", "fail", f"HTTP {response.status_code} from {host}",
                      f"OLLAMA_HOST does not look like an Ollama server. {_WHERE}")]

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
        # Past the window Ollama would truncate silently, so cbcodesearch sends `truncate: false`
        # and skips the chunk instead (findings 0.7). Either way the content goes unindexed,
        # so catch the configuration here. ~4 chars/token is crude, but the real margin is
        # 3x, so it only has to catch a configuration that is wrong by a lot. Same estimate
        # and thresholds as the embedding client, so the two never disagree.
        estimated = (settings.chunk_size + embed.BUDGET_OVERHEAD_CHARS) // embed.CHARS_PER_TOKEN
        detail = f"~{estimated} tokens per chunk vs {context}"
        remedy = ("lower CBCODESEARCH_CHUNK_SIZE, or use a model with a longer context: "
                  "oversized chunks are refused rather than embedded, so their content "
                  "would go unindexed")
        checks.append(
            Check("chunk fits the context window", "ok", detail) if estimated <= context * 0.8
            else Check("chunk fits the context window", "warn", detail, remedy)
            if estimated <= context
            else Check("chunk fits the context window", "fail", detail, remedy)
        )
    return checks


async def check_embedding(settings: Settings, client: httpx.AsyncClient) -> list[Check]:
    """Actually embed something. [P-INV-13, spec §8.2]

    Everything above this asks Ollama what it *has*; this asks it to *do the thing*. The
    dimension it reports is the one the collection would be built on, and it is measured
    rather than read off the metadata: a mismatch between the two otherwise surfaces much
    later as an index that will not build.

    The prefixes are reported because a model with no entry in the table is embedded
    without any, a real quality loss that is invisible at search time.
    """
    embedder = embed.OllamaEmbedder(settings, client=client)
    try:
        info = await embedder.open()
    except embed.EmbeddingError as exc:
        return [Check("embedding probe", "fail", str(exc), "")]

    checks = [Check("embedding probe", "ok",
                    f"{info.dimension} dimensions from a live embedding")]
    if info.prefixes is embed.NO_PREFIX:
        checks.append(Check("task prefixes", "warn", f"none known for {info.model}",
                            "cbcodesearch will embed text as written. If this model was trained "
                            "with task prefixes, retrieval will be quietly worse than it "
                            "should be"))
    else:
        checks.append(Check("task prefixes", "ok",
                            f"{info.prefixes.document!r} / {info.prefixes.query!r}"))
    return checks


def registration_line(env_file: str | Path | None = None) -> str:
    """The copy-pasteable `claude mcp add`.

    Deliberately carries **no settings of its own**. Either the client's environment
    already has them, or an env file is named; naming the file beats copying its contents
    onto a command line that ends up in shell history, a README or a ticket. Cluster
    credentials are never printed.
    """
    command = [shlex.quote(part) for part in server_command()]
    if env_file:
        command += ["--env-file", shlex.quote(str(Path(env_file).expanduser().resolve()))]
    return "claude mcp add cbcodesearch -- " + " ".join(command) + " serve"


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


async def run_checks(
    settings: Settings,
    client: httpx.AsyncClient | None = None,
    probe: ClusterProbe | None = None,
    env_file: str | Path | None = None,
) -> Report:
    report = Report()
    own_client = client is None
    own_probe = probe is None
    client = client or httpx.AsyncClient(timeout=HTTP_TIMEOUT)
    probe = probe or ClusterProbe(settings)
    try:
        checks, management_url = await check_couchbase(settings, probe)
        report.add(*checks)
        report.management_url = management_url
        ollama = await check_ollama(settings, client)
        report.add(*ollama)
        # Only worth asking a model to embed once we know it is there. Otherwise the
        # probe restates the failure above in less useful words.
        if not any(check.status == "fail" for check in ollama):
            report.add(*await check_embedding(settings, client))
    finally:
        if own_client:
            await client.aclose()
        if own_probe:
            await probe.close()

    report.add(
        Check("credential roles", "skip", "", "checked from Phase 2, once DDL needs them"),
    )
    report.register_line = registration_line(env_file)
    return report


_GLYPH = {"ok": "✓", "fail": "✗", "warn": "!", "skip": "·"}


def render(report: Report, settings: Settings | None = None) -> str:
    lines = ["", "cbcodesearch doctor", ""]
    for check in report.checks:
        lines.append(f"  {_GLYPH[check.status]} {check.name:<32} {check.detail}".rstrip())
        if check.remedy and check.status != "ok":
            lines.append(f"      → {check.remedy}")
    lines.append("")
    if report.failed:
        lines.append(f"{len(report.failed)} check(s) failed; cbcodesearch will not work until they pass.")
    else:
        if settings is not None:
            lines += [
                f"  embedding model     {settings.ollama_model} @ {settings.ollama_host}",
                (f"  cluster             {settings.connection_string} as "
                 f"{settings.username or '<no username>'}"),
                f"  bucket.scope        {settings.bucket}.{settings.scope}",
                f"  management (found)  {report.management_url or 'n/a'}",
                "",
            ]
        lines += ["Everything cbcodesearch needs is in place. Register it with Claude Code:", "",
                  f"  {report.register_line}"]
    lines.append("")
    return "\n".join(lines)


def main(settings: Settings | None = None, env_file: str | Path | None = None) -> int:
    settings = settings or load_settings(env_file=env_file)
    # The report *is* doctor's output. A module logging its own progress at info (the
    # embedding probe does) would print above it and break the one-clean-report contract,
    # so anything below a warning is held back for the duration. Warnings and errors still
    # come through: the reader needs those whether or not doctor noticed them.
    quiet = logging.getLogger("cbcodesearch")
    restore = quiet.level
    quiet.setLevel(max(restore, logging.WARNING))
    try:
        report = asyncio.run(run_checks(settings, env_file=env_file))
    finally:
        quiet.setLevel(restore)
    print(render(report, settings))
    return 1 if report.failed else 0
