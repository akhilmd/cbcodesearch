"""Vector index DDL, the build lifecycle, and the servability guard. [spec §4.7]

Three Phase 0 rules shape everything here, each a measurement rather than a preference:

**Build after the load, once (P-INV-3/4).** BHIVE is IVF-based and trains its codebook on
real data, so indexes are created *after* the documents with `defer_build: true`, then one
`BUILD INDEX` names all of them so the collection is scanned once.

**Two vector indexes, never one (§4.8).** The engine rejects more than one vector key per
index, so dense and sparse are separate BHIVE indexes combined in the query layer. Both carry
`INCLUDE (relativePath, fileExtension)` for *correctness*: without it a filtered search returns
zero rows with no error and the index still in the plan (P-INV-27).

**"Online" is not "servable" (P-INV-6/24).** A vector scan over the wrong field is accepted:
`dist: null` rows, system documents first, and a fallback to a full primary scan that takes
minutes on a real corpus. Sargability governs index *selection*, not expression validity, so
a typo yields a silently wrong answer. The guard `EXPLAIN`s each arm once per collection per
process and asserts the expected index appears and no primary scan does. The arm statements
live here for that reason: the statement whose plan we assert on must be the one we run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import keys as k
from .couchbase import CouchbaseStore, StoreError
from .lease import LeaseHeld, LeaseManager

log = logging.getLogger(__name__)

DENSE_INDEX = "ix_dense"
SPARSE_INDEX = "ix_sparse"
#: A *named* primary index, so it can be deferred and built in the same `BUILD INDEX` as
#: the vector indexes (an unnamed `CREATE PRIMARY INDEX` cannot be). It serves the key
#: enumeration (`CouchbaseStore.scan_keys`, a `META().id` range) once built; before that
#: the query service's `#sequentialscan` does, 20x slower per file and still bounded. It
#: also exists for inspection, and it is what makes a mis-typed vector scan degrade
#: silently instead of failing, the hazard `verify_plan` exists to catch.
PRIMARY_INDEX = "ix_primary"

#: The vector indexes, in the order a search would prefer to report them.
VECTOR_INDEXES = (DENSE_INDEX, SPARSE_INDEX)
ALL_INDEXES = (PRIMARY_INDEX, *VECTOR_INDEXES)

#: Any field ever used as a search filter must be an INCLUDE column on **both** vector
#: indexes (P-INV-27), and adding one later requires a rebuild.
INCLUDE_FIELDS = ("relativePath", "fileExtension")

#: Centroids are chosen by the engine (P-INV-5): the `1.5·√N` folklore lost head-to-head
#: to auto-density on both legs.
DENSE_DESCRIPTION = "IVF,SQ8"
SPARSE_DESCRIPTION = "IVF"

#: Scan parameters shared by every arm. `topNScan` is not optional: the server's default
#: grows sub-linearly with the limit (≈75 + limit/8), so a deep arm is silently starved
#: unless it passes `topNScan >= arm_k` (P-INV-23).
#:
#: `nprobes` must scale with the corpus (step 5.5): BHIVE trains ~one centroid per
#: CENTROID_DENSITY vectors (P-INV-5), so a fixed 8 was *exhaustive* on every Phase 0
#: corpus (≤ 4 centroids) and quietly lost 0.039 dense MRR on kv_engine's 25. Measured
#: there: parity at nprobes ≈ centroid count (−0.0007 at 24, −0.0001 from 32), for
#: 10.9 → 14.2 ms. Probing every centroid is correct and cheap at today's scales; whether
#: a fraction suffices at 100k+ is the Phase 8 measurement the cap marks.
NPROBES = 8
NPROBES_MAX = 64
CENTROID_DENSITY = 1000
RERANK = True


def adaptive_nprobes(document_count: int) -> int:
    """Probe as many cells as the corpus has centroids, within [NPROBES, NPROBES_MAX]."""
    centroids = -(-max(0, document_count) // CENTROID_DENSITY)
    return max(NPROBES, min(NPROBES_MAX, centroids))

BUILD_TIMEOUT_SECONDS = 1800.0
BUILD_POLL_SECONDS = 1.0

#: How long a CREATE may retry while the query service catches up with a collection that
#: KV already sees (P-INV-7 is per-service). Matches the store's own propagation window.
KEYSPACE_PROPAGATION_TIMEOUT = 30.0
KEYSPACE_POLL_SECONDS = 0.5
#: How long to wait for another process's DDL lease before giving up on the build. The
#: builder polls the same index states we do, so a loser simply waits for the winner.
DDL_LEASE_WAIT_SECONDS = 60.0

#: The index service's status endpoint is a progress *nicety*: never let it hold up a
#: status report that is otherwise ready to print.
INDEX_STATUS_TIMEOUT = 3.0

ONLINE = "online"

#: Plans this process has already asserted on, as `(collection, key)`. Process-wide rather
#: than per `IndexManager`: the guard's cost claim (one EXPLAIN per shape per collection per
#: process) must hold for callers that build a manager per search, as the search path does.
_VERIFIED: set[tuple[str, str]] = set()


def reset_plan_cache() -> None:
    """Forget every asserted plan. For tests, and for anything that drops an index."""
    _VERIFIED.clear()


class IndexMissing(StoreError):
    """No servable vector index; the message says which, in what state, and what to do."""

    def __init__(self, collection: str, states: dict[str, str], codebase_path: str = "") -> None:
        detail = ", ".join(f"{name}: {states.get(name, 'absent')}" for name in VECTOR_INDEXES)
        target = codebase_path or "<path>"
        building = any(states.get(name) not in (None, ONLINE) for name in VECTOR_INDEXES)
        advice = ("the build is still in progress; retry in a moment" if building else
                  f"vector indexes are built at the end of indexing; run "
                  f"`cbcodesearch index {target}` to build them")
        super().__init__(f"no servable vector index on {collection} ({detail}): {advice}")
        self.collection = collection
        self.states = states


class IndexNotServable(StoreError):
    """The index exists and is online, but the plan does not use it (P-INV-24).

    Raised instead of returning the query's answer, because the answer would be a full
    primary scan: wrong, unbounded, and indistinguishable from a correct one at the API.
    """


class IndexBuildFailed(StoreError):
    pass


def dense_ddl(keyspace: str, dimension: int) -> str:
    include = ", ".join(INCLUDE_FIELDS)
    return (f"CREATE VECTOR INDEX {DENSE_INDEX} IF NOT EXISTS ON {keyspace}"
            f"(dense_vector VECTOR) INCLUDE ({include}) USING GSI "
            f'WITH {{"dimension": {dimension}, "similarity": "COSINE", '
            f'"description": "{DENSE_DESCRIPTION}", "defer_build": true}}')


def sparse_ddl(keyspace: str) -> str:
    include = ", ".join(INCLUDE_FIELDS)
    # Similarity is always DOT for a sparse index (the engine fixes it), so it is stated
    # rather than configured.
    return (f"CREATE VECTOR INDEX {SPARSE_INDEX} IF NOT EXISTS ON {keyspace}"
            f"(sparse_vector SPARSE VECTOR) INCLUDE ({include}) USING GSI "
            f'WITH {{"similarity": "DOT", "description": "{SPARSE_DESCRIPTION}", '
            f'"defer_build": true}}')


def primary_ddl(keyspace: str) -> str:
    return (f"CREATE PRIMARY INDEX {PRIMARY_INDEX} IF NOT EXISTS ON {keyspace} "
            f'USING GSI WITH {{"defer_build": true}}')


def build_ddl(keyspace: str, names: list[str]) -> str:
    return f"BUILD INDEX ON {keyspace}({', '.join(names)})"


def dense_arm(keyspace: str, *, vector: str, limit: int, alias: str = "d",
              where: str = "", nprobes: int = NPROBES) -> str:
    """One dense ANN arm, projecting `id` only (P9).

    `vector` is the SQL++ expression naming the query vector: a `$parameter` when the arm
    runs standalone, a CTE name inside a fusion statement. Never an inlined literal: that
    made the fusion statement 17,672 characters and bought nothing.
    """
    filter_clause = f"WHERE {where} " if where else ""
    return (f'SELECT RAW {{"id": META({alias}).id}} FROM {keyspace} AS {alias} '
            f'{filter_clause}ORDER BY APPROX_VECTOR_DISTANCE({alias}.dense_vector, '
            f'{vector}, "COSINE", {nprobes}, {str(RERANK).lower()}, {limit}) ASC '
            f'LIMIT {limit}')


def sparse_arm(keyspace: str, *, vector: str, limit: int, alias: str = "s",
               where: str = "", nprobes: int = NPROBES) -> str:
    """One sparse ANN arm. Distance is a negated dot product, so ascending is still best."""
    filter_clause = f"WHERE {where} " if where else ""
    return (f'SELECT RAW {{"id": META({alias}).id}} FROM {keyspace} AS {alias} '
            f'{filter_clause}ORDER BY SPARSE_VECTOR_DISTANCE({alias}.sparse_vector, '
            f'{vector}, {nprobes}, {limit}) ASC LIMIT {limit}')


#: The arm each vector index must serve, for the plan assertion.
ARMS = {DENSE_INDEX: dense_arm, SPARSE_INDEX: sparse_arm}


@dataclass(frozen=True)
class BuildProgress:
    """How far one index's build has got, as the index service sees it."""

    name: str
    status: str = ""
    percent: int = 0
    docs_indexed: int = 0

    @property
    def ready(self) -> bool:
        return self.status.lower() == "ready"

    def describe(self, total: int = 0) -> str:
        """`online` once it is ready; otherwise the phase and how far through it is.

        The percentage is computed from documents indexed rather than taken from
        `initial_build_progress`: measured against a 4,201-chunk rebuild, that field is a
        **step function** (0 throughout, then 100) while the document count climbs
        smoothly (132 → 2,456 → 4,420 over the same seconds). A number that only reads 0
        or 100 is worse than none, since it looks stuck.

        `total` is the collection's document population, slightly larger than the chunk
        count (manifests and system documents are indexed too), so the ratio is clamped:
        reporting 103% would undo the point of reporting at all.
        """
        if self.ready:
            return "online"
        label = self.status.lower() or "building"
        if total and self.docs_indexed:
            percent = round(100 * self.docs_indexed / total)
            counts = f"({self.docs_indexed}/{total} docs)"
            # Every document is in and the index is still not ready: that is the graph
            # pass, which has no document counter of its own. "99%" there would be a
            # number invented to look like progress; the phase is the honest answer.
            return f"{label} {counts}" if percent >= 100 else \
                f"{label} {percent}% {counts}"
        if self.percent:
            return f"{label} {self.percent}%"
        return f"{label}, {self.docs_indexed} docs" if self.docs_indexed else label


@dataclass(frozen=True)
class BuildOutcome:
    """What `ensure()` did. `created` and `built` are separate because the common case (a
    re-index of an already-indexed codebase) creates and builds nothing, and reporting that
    as a build would make an idle pass look like work."""

    created: tuple[str, ...] = ()
    built: tuple[str, ...] = ()
    waited_for_other: bool = False
    duration_seconds: float = 0.0
    states: dict[str, str] = field(default_factory=dict)

    @property
    def online(self) -> bool:
        return all(self.states.get(name) == ONLINE for name in VECTOR_INDEXES)


@dataclass(frozen=True)
class Servability:
    """Which arms a search may actually run.

    Fusion needs both; one online arm is a legitimate degraded search (§4.8) and zero is an
    error, never a query: a query without a servable index is a full primary scan.
    """

    collection: str
    arms: frozenset[str]
    states: dict[str, str]
    codebase_path: str = ""

    @property
    def dense(self) -> bool:
        return DENSE_INDEX in self.arms

    @property
    def sparse(self) -> bool:
        return SPARSE_INDEX in self.arms

    @property
    def fusable(self) -> bool:
        return self.dense and self.sparse

    def require(self) -> Servability:
        if not self.arms:
            raise IndexMissing(self.collection, self.states, self.codebase_path)
        return self


class IndexManager:
    """The index lifecycle of one collection: create, build, verify, drop."""

    def __init__(self, store: CouchbaseStore, collection: str, *,
                 codebase_path: str = "") -> None:
        self.store = store
        self.collection = collection
        self.codebase_path = codebase_path

    @property
    def keyspace(self) -> str:
        return self.store.keyspace(self.collection)

    # -- state -------------------------------------------------------------------------

    async def states(self) -> dict[str, str]:
        """`{index name: state}` for this collection. Absent indexes are simply absent."""
        rows = await self.store.query(
            "SELECT name, state FROM system:indexes "
            "WHERE bucket_id = $bucket AND scope_id = $scope AND keyspace_id = $collection",
            named_parameters={"bucket": self.store.settings.bucket,
                              "scope": self.store.settings.scope,
                              "collection": self.collection})
        return {row["name"]: row["state"] for row in rows}

    async def build_progress(self) -> dict[str, BuildProgress]:
        """`{index name: BuildProgress}`: how far each build has actually got.

        Two sources, because neither alone answers the question:

        * ns_server's `/indexStatus` gives the **phase**, which matters for a vector
          index: `Graph Building` is the Vamana pass, where the time goes on a large
          corpus, and is distinct from `Building`. Its own `progress` field is not a
          gradient: against a 4,201-chunk build it reported 0 throughout and 100 once
          ready.
        * the index service's `/api/v1/stats` gives `initial_build_progress` per index,
          the number that actually climbs, alongside `num_docs_indexed`.

        Neither is required. Failing to reach either degrades to a coarser answer rather
        than breaking a status call, which someone reaches for *because* something already
        looks wrong.
        """
        phases = await self._status_phases()
        stats = await self._index_service_stats()
        progress: dict[str, BuildProgress] = {}
        for name in set(phases) | set(stats):
            percent, docs = stats.get(name, (0, 0))
            progress[name] = BuildProgress(name=name, status=phases.get(name, ""),
                                           percent=percent, docs_indexed=docs)
        return progress

    async def _status_phases(self) -> dict[str, str]:
        """`{index name: phase}` from ns_server."""
        settings = self.store.settings
        payload = await self._get_json(await self.store.management_url(), "/indexStatus")
        phases: dict[str, str] = {}
        for entry in (payload or {}).get("indexes") or ():
            if (entry.get("bucket"), entry.get("scope"), entry.get("collection")) != (
                    settings.bucket, settings.scope, self.collection):
                continue
            name = entry.get("indexName") or entry.get("index") or ""
            if name:
                phases[name] = str(entry.get("status", ""))
        return phases

    async def _index_service_stats(self) -> dict[str, tuple[int, int]]:
        """`{index name: (percent, docs indexed)}` from the index service.

        Its keys are `bucket:scope:collection:index`, so the filter is a prefix match.
        """
        settings = self.store.settings
        payload = await self._get_json(await self.store.index_service_url(),
                                       "/api/v1/stats")
        prefix = f"{settings.bucket}:{settings.scope}:{self.collection}:"
        found: dict[str, tuple[int, int]] = {}
        for key, value in (payload or {}).items():
            if not key.startswith(prefix) or not isinstance(value, dict):
                continue
            found[key[len(prefix):]] = (int(value.get("initial_build_progress", 0) or 0),
                                        int(value.get("num_docs_indexed", 0) or 0))
        return found

    async def _get_json(self, base: str, path: str) -> dict | None:
        if not base:
            return None
        import httpx

        settings = self.store.settings
        try:
            async with httpx.AsyncClient(timeout=INDEX_STATUS_TIMEOUT) as client:
                response = await client.get(f"{base.rstrip('/')}{path}",
                                            auth=(settings.username, settings.password))
                response.raise_for_status()
                return response.json()
        except Exception as exc:  # noqa: BLE001 - progress is a nicety, never a blocker
            log.debug("could not read %s: %s", path, exc)
            return None

    async def servability(self, *, dimension: int, verify: bool = True) -> Servability:
        """Which arms are online *and* actually served by their index.

        `verify=False` is for a caller that asserts on its own statement: the search path
        EXPLAINs the fused statement itself (§4.8), covering both arms in the shape that
        runs; per-arm probes on top would be two extra round trips saying less.
        """
        states = await self.states()
        arms = set()
        for name in VECTOR_INDEXES:
            if states.get(name) != ONLINE:
                continue
            if verify:
                try:
                    await self.verify_arm(name, dimension=dimension)
                except IndexNotServable:
                    log.error("%s is online but does not serve its arm on %s",
                              name, self.collection)
                    raise
            arms.add(name)
        return Servability(self.collection, frozenset(arms), states, self.codebase_path)

    # -- plan assertion (P-INV-24) -----------------------------------------------------

    async def verify_arm(self, name: str, *, dimension: int) -> None:
        """`EXPLAIN` one arm and assert the index serves it. Cached per process."""
        arm = ARMS[name]
        parameter = "$qv" if name == DENSE_INDEX else "$sq"
        # EXPLAIN never evaluates the scan, so the probe vector only has to have the right
        # shape: a zero dense vector of the declared dimension, one sparse term.
        value = [0.0] * dimension if name == DENSE_INDEX else [[0], [1.0]]
        await self.verify_once(name, arm(self.keyspace, vector=parameter, limit=1),
                               expect=name, parameters={parameter[1:]: value})

    async def verify_once(self, key: str, statement: str, *,
                          expect: str | Sequence[str],
                          parameters: dict | None = None) -> None:
        """`verify_plan`, but at most once per `key` per process.

        The search path asserts on the statement it is about to run, not the arms standalone,
        so the cache is keyed by the caller's name for that shape: a fused statement and a
        degraded single-arm one are different plans.
        """
        if (self.collection, key) in _VERIFIED:
            return
        await self.verify_plan(statement, expect=expect, parameters=parameters)
        _VERIFIED.add((self.collection, key))

    async def verify_plan(self, statement: str, *, expect: str | Sequence[str],
                          parameters: dict | None = None) -> None:
        """Assert that `statement` is served by `expect` and never by a primary scan.

        Both halves matter. A missing index name means the arm is being served by
        something else; a `PrimaryScan` means it is being served by everything.
        """
        rows = await self.store.query("EXPLAIN " + statement,
                                      named_parameters=parameters or {})
        plan = json.dumps(rows)
        problems = []
        for name in (expect,) if isinstance(expect, str) else expect:
            if name not in plan:
                problems.append(f"{name} does not appear in the plan")
        for marker in ("PrimaryScan", "#primary"):
            if marker in plan:
                problems.append(f"{marker} appears in the plan")
        if problems:
            raise IndexNotServable(
                f"{self.collection}: {', '.join(problems)}. A vector scan over a field "
                f"the index does not cover is accepted and silently becomes a full scan "
                f"(P-INV-24). Statement: {statement}")

    # -- lifecycle ---------------------------------------------------------------------

    async def ensure(self, *, dimension: int, timeout: float = BUILD_TIMEOUT_SECONDS,
                     ) -> BuildOutcome:
        """Create whatever is missing, build whatever is not online, wait for online.

        Idempotent and safe to call on every index run: when everything is already online
        this is one `system:indexes` query.

        Held under `__lease:ddl__`, so several servers reaching an unindexed codebase at once
        produce one build. A loser does not fail; it waits for the winner's build, which is
        what it wanted.
        """
        started = time.monotonic()
        states = await self.states()
        if all(states.get(name) == ONLINE for name in ALL_INDEXES):
            return BuildOutcome(states=states, duration_seconds=time.monotonic() - started)

        manager = LeaseManager(self.store, self.collection)
        try:
            async with manager.hold(k.DDL_LEASE_KEY, stage="building indexes"):
                outcome = await self._build(dimension=dimension, timeout=timeout,
                                            started=started)
        except LeaseHeld as held:
            log.info("another process is building indexes on %s (%s); waiting",
                     self.collection, held.holder.holder if held.holder else "unknown")
            states = await self._wait_online(VECTOR_INDEXES, timeout=timeout)
            return BuildOutcome(waited_for_other=True, states=states,
                                duration_seconds=time.monotonic() - started)
        return outcome

    async def _build(self, *, dimension: int, timeout: float, started: float) -> BuildOutcome:
        states = await self.states()
        created = []
        for name, statement in ((PRIMARY_INDEX, primary_ddl(self.keyspace)),
                                (DENSE_INDEX, dense_ddl(self.keyspace, dimension)),
                                (SPARSE_INDEX, sparse_ddl(self.keyspace))):
            if name in states:
                continue
            await self._create_when_visible(statement)
            created.append(name)

        pending = [name for name in ALL_INDEXES if states.get(name) != ONLINE]
        if not pending:
            return BuildOutcome(created=tuple(created), states=states,
                                duration_seconds=time.monotonic() - started)

        # One BUILD for every deferred index, so the collection is scanned once (P-INV-4).
        build_error: Exception | None = None
        try:
            await self.store.query(build_ddl(self.keyspace, pending))
        except Exception as exc:  # noqa: BLE001  # a build already in flight is not a failure
            # An index already building rejects a second BUILD, and so does a collection with
            # nothing to train on. Only what the states do next tells which, so the error is
            # carried into the wait.
            build_error = exc
            log.debug("BUILD INDEX on %s: %s", self.collection, exc)

        states = await self._wait_online(pending, timeout=timeout, build_error=build_error)
        return BuildOutcome(created=tuple(created), built=tuple(pending), states=states,
                            duration_seconds=time.monotonic() - started)

    async def _create_when_visible(self, statement: str) -> None:
        """Run one CREATE, retrying while the query service cannot see the keyspace yet.

        Collection creation propagates asynchronously **per service** (P-INV-7's
        sibling): `create_collection` waits for KV visibility, but the query service
        discovers new keyspaces on its own schedule, so a CREATE INDEX fired straight
        after it can be refused with 12003 "Keyspace not found in CB datastore". Measured
        live: usually instant, occasionally seconds behind under metadata churn, and when
        it struck, the loser of the DDL race waited out its whole build timeout for
        indexes whose CREATE had died. Bounded retry on exactly that error; anything else
        propagates untouched.
        """
        from couchbase.exceptions import KeyspaceNotFoundException

        deadline = time.monotonic() + KEYSPACE_PROPAGATION_TIMEOUT
        while True:
            try:
                await self.store.query(statement)
                return
            except KeyspaceNotFoundException:
                if time.monotonic() >= deadline:
                    raise
                log.debug("the query service cannot see %s yet; retrying the CREATE",
                          self.keyspace)
                await asyncio.sleep(KEYSPACE_POLL_SECONDS)

    async def _wait_online(self, names, *, timeout: float,
                           build_error: Exception | None = None) -> dict[str, str]:
        deadline = time.monotonic() + timeout
        while True:
            states = await self.states()
            if all(states.get(name) == ONLINE for name in names):
                return states
            if time.monotonic() >= deadline:
                detail = ", ".join(f"{name}: {states.get(name, 'absent')}" for name in names)
                message = (f"indexes on {self.collection} were not online after "
                           f"{timeout:.0f}s ({detail})")
                if build_error is not None:
                    # The build itself was refused, most often because the collection holds
                    # no documents to train on: P-INV-3 arriving late.
                    message += f"; BUILD INDEX said: {build_error}"
                raise IndexBuildFailed(message)
            await asyncio.sleep(BUILD_POLL_SECONDS)

    async def drop(self, *, missing_ok: bool = True) -> list[str]:
        """Drop every index we own. Documents and vectors survive: a rebuild re-trains
        the codebook and re-embeds nothing (measured in spike s65)."""
        states = await self.states()
        dropped = []
        for name in ALL_INDEXES:
            if name not in states and missing_ok:
                continue
            await self.store.query(f"DROP INDEX {name} IF EXISTS ON {self.keyspace}")
            dropped.append(name)
        # A dropped index invalidates every plan asserted against this collection: the next
        # search must EXPLAIN again rather than trust a cache describing a vanished index.
        for entry in [e for e in _VERIFIED if e[0] == self.collection]:
            _VERIFIED.discard(entry)
        return dropped

    async def rebuild(self, *, dimension: int,
                      timeout: float = BUILD_TIMEOUT_SECONDS) -> BuildOutcome:
        """Drop and build again, under one DDL lease (P14's churn-gated rebuild, and the
        escape hatch behind `index --rebuild`).

        Drop and create are one critical section on purpose: a search arriving between them
        would see a collection with no index at all and report it as unindexed.
        """
        started = time.monotonic()
        manager = LeaseManager(self.store, self.collection)
        async with manager.hold(k.DDL_LEASE_KEY, stage="rebuilding indexes"):
            await self.drop()
            return await self._build(dimension=dimension, timeout=timeout, started=started)
