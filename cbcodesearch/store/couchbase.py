"""Connection, DDL, KV, SQL++, servability polling. [spec §4.7, P-INV-7]

This module owns the one rule everything else in `store/` depends on:

**P-INV-7: a KV operation against a collection that does not exist does not fail.** It
blocks until the operation's own timeout expires (measured: ~0.5 s before the budget, so
1.51 s on a 2 s budget) and then raises `UnAmbiguousTimeoutException`, never a typed
not-found. A dropped collection therefore presents as a slow hang with a misleading error.
So every KV handle is taken through `collection()`, which checks existence first and raises
a typed `CollectionNotFound`.

The check costs a management round trip, so its positive answer is cached: a collection
that exists stays existing for the life of the process unless we drop it. If it vanishes
out of band, the next KV timeout re-checks and converts into the typed error.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from ..config import Settings, describe_mismatch, diff_payloads
from . import keys as k
from .schema import SCHEMA_VERSION, Meta

if TYPE_CHECKING:  # pragma: no cover - typing only
    from acouchbase.cluster import Cluster

log = logging.getLogger(__name__)

#: How long to wait for a freshly created collection to become usable. Creation is
#: asynchronous across the cluster; findings 0.2 measured the first write landing after
#: ~0.5 s, and P-INV-7's blocking makes create-then-write self-solving. This bound exists
#: only so a genuinely failed creation is reported rather than waited on forever.
CREATE_PROPAGATION_TIMEOUT = 30.0
CREATE_POLL_INTERVAL = 0.25

#: In-flight KV operations per batch. The async SDK has no multi-ops (`insert_multi` and
#: friends exist only on the synchronous `Collection`, P-INV-35), so a "batch" here is a
#: bounded `gather` over single operations.
#:
#: Measured (findings 2.5, 2000 chunk documents with 768-float vectors, single-node
#: cluster_run): inserts 4.1k/s at concurrency 1, ~6.0k/s from 4 onwards and flat to 256;
#: gets 5.7k → 8.8k; removes 6.5k → 14.5k. Concurrency buys ~1.5x on inserts and nothing
#: past 8; 32 sits mid-plateau for all three. KV is not the bottleneck: 130k chunks is
#: ~22 s of insert time against ~45 min of embedding, so this is not worth tuning further.
KV_CONCURRENCY = 32

#: The key enumeration is a SQL++ range on `META().id`, served by the query service. It is
#: bounded by this server-side deadline: a slow enumeration is a failed pass that the next
#: sync retries, never a frozen process. Measured on the live cluster: one file's chunks in
#: 3 ms with `ix_primary`, 63 ms via `#sequentialscan` before it exists; a whole 3k-chunk
#: collection in 0.2-0.5 s.
KEY_QUERY_TIMEOUT_SECONDS = 60.0
#: The query service learns about a new collection on its own schedule (P-INV-7's sibling,
#: see `IndexManager._create_when_visible`): a query fired straight after
#: `create_collection` can be refused with "Keyspace not found". Every first sync of a new
#: codebase does exactly that, so the refusal is retried for as long as propagation has
#: ever been seen to take, and no longer.
KEY_QUERY_KEYSPACE_WAIT_SECONDS = 30.0
KEY_QUERY_POLL_SECONDS = 0.5


#: Distinguishes "use what this process has written" from an explicit `None`, which
#: means "no consistency requirement".
_TRACKED = object()





def timeout_exceptions() -> tuple[type[Exception], ...]:
    """Every exception this SDK uses for a timeout. **P-INV-34.**

    `UnAmbiguousTimeoutException` and `AmbiguousTimeoutException` are NOT subclasses of
    `TimeoutException`; all three are siblings under `CouchbaseException`. So `except
    TimeoutException` catches none of the timeouts actually raised, including the one
    P-INV-7 produces against a missing collection. The handler looks right and does nothing.
    """
    from couchbase.exceptions import (
        AmbiguousTimeoutException,
        TimeoutException,
        UnAmbiguousTimeoutException,
    )

    return (TimeoutException, UnAmbiguousTimeoutException, AmbiguousTimeoutException)


class StoreError(Exception):
    """Base for everything this layer raises, so callers can catch one thing."""


class NotConnected(StoreError):
    pass


class CollectionNotFound(StoreError):
    """The collection is not there: the typed answer P-INV-7 denies us.

    Raised in place of a timeout so callers can tell the user the codebase is not indexed
    (or was dropped out of band) and stop.
    """

    def __init__(self, name: str, scope: str, bucket: str) -> None:
        super().__init__(f"collection {bucket}.{scope}.{name} does not exist")
        self.name, self.scope, self.bucket = name, scope, bucket


class BucketNotFound(StoreError):
    def __init__(self, name: str) -> None:
        super().__init__(f"bucket {name!r} does not exist")
        self.name = name


class NotIndexed(StoreError):
    """The collection exists but has no `__meta__`, so nothing has been indexed into it.

    Distinct from `CollectionNotFound` on purpose: a collection with no meta is half-built
    or hand-made, and "not indexed" is right where "does not exist" would be a lie.
    """

    def __init__(self, codebase_path: str) -> None:
        super().__init__(f"{codebase_path} is not indexed yet: run index first")
        self.codebase_path = codebase_path


class IncompatibleCollection(StoreError):
    """P4: this server's configuration does not match what the collection was built with.

    Raised on both the write and the search path. Writing would mix vectors that cannot be
    compared; searching would rank a query encoded one way against documents encoded
    another, and return plausible-looking results while doing it. That is what makes
    silence unacceptable.
    """

    def __init__(self, message: str, *, differences: list[tuple[str, Any, Any]] | None = None,
                 schema_version: tuple[int, int] | None = None) -> None:
        super().__init__(message)
        self.differences = differences or []
        self.schema_version = schema_version


@dataclass(slots=True)
class BatchResult:
    """What a batch of KV writes actually did.

    `skipped` is not a failure: for content-addressed documents an existing key holds
    identical bytes, so `DocumentExists` means the work was already done (P-INV-8).
    Counting it as an error would make every re-sync look catastrophic; counting it as a
    write would make the churn numbers a fiction.
    """

    stored: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: dict[str, Exception] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failed

    def raise_for_failures(self) -> None:
        if self.failed:
            key, exc = next(iter(self.failed.items()))
            raise StoreError(
                f"{len(self.failed)} of {len(self.stored) + len(self.skipped) + len(self.failed)}"
                f" KV operations failed; first was {key}: {type(exc).__name__}: {exc}") from exc


def process_identity() -> str:
    """`pid@host:uuid`: who is writing. Recorded on manifests and held by leases, so "which
    server is doing this?" is answerable from the data rather than from `ps`."""
    return f"{os.getpid()}@{socket.gethostname()}:{uuid.uuid4().hex[:8]}"


class CouchbaseStore:
    """One cluster connection, one bucket, many per-codebase collections."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cluster: Cluster | None = None
        self._bucket = None
        #: Collections whose existence we have confirmed. Positive answers only.
        self._known: set[str] = set()
        #: Cached KV handles; the SDK builds a new one per call (see `collection`).
        self._handles: dict[str, Any] = {}
        #: Resolved once from `system:nodes` (see `management_url`).
        self._management_url: str | None = None
        self._index_service_url: str | None = None
        #: collection -> partition id -> newest mutation token this process wrote there,
        #: so a key enumeration can be made consistent with our own writes (AT_PLUS).
        self._mutations: dict[str, dict[int, Any]] = {}

    # -- lifecycle ---------------------------------------------------------------------

    async def open(self, timeout: float = 10.0) -> None:
        from acouchbase.cluster import Cluster
        from couchbase.auth import PasswordAuthenticator
        from couchbase.exceptions import BucketNotFoundException
        from couchbase.options import ClusterOptions, ClusterTimeoutOptions

        options = ClusterOptions(
            PasswordAuthenticator(self.settings.username, self.settings.password),
            timeout_options=ClusterTimeoutOptions(
                connect_timeout=timedelta(seconds=5),
                kv_timeout=timedelta(seconds=5),
                query_timeout=timedelta(seconds=75),
            ),
        )
        # The SDK's own connect_timeout does not bound bootstrap against a dead address
        # (measured: 8 s and a TimeoutError with an empty message), so bound it here.
        self._cluster = await asyncio.wait_for(
            Cluster.connect(self.settings.connection_string, options), timeout)
        self._bucket = self._cluster.bucket(self.settings.bucket)
        try:
            await asyncio.wait_for(self._bucket.on_connect(), timeout)
        except BucketNotFoundException as exc:
            raise BucketNotFound(self.settings.bucket) from exc

    async def close(self) -> None:
        cluster, self._cluster, self._bucket = self._cluster, None, None
        self._known.clear()
        self._handles.clear()
        self._mutations.clear()
        if cluster is not None:
            close = getattr(cluster, "close", None)
            if close:
                result = close()
                if asyncio.iscoroutine(result):
                    await result

    @property
    def cluster(self) -> Cluster:
        if self._cluster is None:
            raise NotConnected("open() the store first")
        return self._cluster

    @property
    def bucket(self):
        if self._bucket is None:
            raise NotConnected("open() the store first")
        return self._bucket

    def keyspace(self, name: str) -> str:
        """Backticked `bucket`.`scope`.`collection` for SQL++."""
        return f"`{self.settings.bucket}`.`{self.settings.scope}`.`{name}`"

    async def management_url(self) -> str:
        """The cluster's management endpoint: configured, or derived from the cluster.

        Derived, not declared: `system:nodes` reports each node's `name` as
        `host:<management port>`, so there is no second address for a user to get wrong.
        The explicit setting remains for networks where the address a node advertises is
        not the one we can reach. Cached: it is a cluster-wide fact.
        """
        if self.settings.management_url:
            return self.settings.management_url
        if self._management_url is None:
            await self._resolve_endpoints()
        return self._management_url or ""

    async def index_service_url(self) -> str:
        """The index service's own HTTP endpoint (`indexHttp`).

        Separate from the management endpoint because only this one publishes build
        *progress*: ns_server reports an index as building or ready, while the index
        service reports how far through the build it actually is.
        """
        if self._index_service_url is None:
            await self._resolve_endpoints()
        return self._index_service_url or ""

    async def _resolve_endpoints(self) -> None:
        """One `system:nodes` read for both addresses, so there is no second address for
        a user to configure and no second round trip to pay for."""
        self._management_url = self._management_url or ""
        self._index_service_url = self._index_service_url or ""
        try:
            rows = await self.query("SELECT RAW nodes FROM system:nodes")
        except Exception as exc:  # noqa: BLE001 - these drive a status nicety, not work
            log.debug("could not resolve cluster endpoints: %s", exc)
            return
        for row in rows:
            name = str(row.get("name", ""))
            ports = row.get("ports") or {}
            if name and not self._management_url:
                self._management_url = f"http://{name}"
            if name and ports.get("indexHttp") and not self._index_service_url:
                self._index_service_url = f"http://{name.split(':')[0]}:{ports['indexHttp']}"

    # -- collection lifecycle ----------------------------------------------------------

    async def list_collections(self) -> list[str]:
        """Every collection in the configured scope.

        This is how `status` with no codebase answers "what can I search?": the collections
        are the registry, so there is no separate list to fall out of date.
        """
        scopes = await self.bucket.collections().get_all_scopes()
        for scope in scopes:
            if scope.name == self.settings.scope:
                return sorted(c.name for c in scope.collections)
        return []

    async def collection_exists(self, name: str, *, use_cache: bool = True) -> bool:
        if use_cache and name in self._known:
            return True
        exists = name in await self.list_collections()
        if exists:
            self._known.add(name)
        else:
            self._known.discard(name)
            self._handles.pop(name, None)
        return exists

    async def collection(self, name: str):
        """A KV handle, or `CollectionNotFound`; never a hang (P-INV-7).

        The handle is cached. `bucket.scope(...).collection(...)` builds a new object every
        call, so without this every operation in a batch allocated its own, and anything
        holding a handle (a test double, a wrapper) would find the next call going
        somewhere else.
        """
        if not await self.collection_exists(name):
            raise CollectionNotFound(name, self.settings.scope, self.settings.bucket)
        handle = self._handles.get(name)
        if handle is None:
            handle = self.bucket.scope(self.settings.scope).collection(name)
            self._handles[name] = handle
        return handle

    async def create_collection(self, name: str) -> bool:
        """Create it if absent. Returns True when this call created it.

        Concurrent creation is expected (several servers may reach an unindexed codebase at
        once), so `CollectionAlreadyExists` is success, not an error. The DDL lease (§6.2)
        avoids the churn; it is not what makes this safe.
        """
        from couchbase.exceptions import (
            CollectionAlreadyExistsException,
            ScopeAlreadyExistsException,
            ScopeNotFoundException,
        )

        manager = self.bucket.collections()
        created = True
        try:
            await manager.create_collection(self.settings.scope, name)
        except CollectionAlreadyExistsException:
            created = False
        except ScopeNotFoundException:
            try:
                await manager.create_scope(self.settings.scope)
            except ScopeAlreadyExistsException:
                pass
            try:
                await manager.create_collection(self.settings.scope, name)
            except CollectionAlreadyExistsException:
                created = False

        await self._await_existence(name)
        self._known.add(name)
        return created

    async def _await_existence(self, name: str) -> None:
        """Creation propagates asynchronously; do not hand back a handle before it has.

        Otherwise the caller's first KV op pays P-INV-7's full timeout instead of the ~0.5 s
        the propagation takes.
        """
        deadline = asyncio.get_running_loop().time() + CREATE_PROPAGATION_TIMEOUT
        while True:
            if await self.collection_exists(name, use_cache=False):
                return
            if asyncio.get_running_loop().time() >= deadline:
                raise StoreError(
                    f"collection {name!r} did not appear within "
                    f"{CREATE_PROPAGATION_TIMEOUT:.0f}s of being created")
            await asyncio.sleep(CREATE_POLL_INTERVAL)

    async def drop_collection(self, name: str, *, missing_ok: bool = True) -> bool:
        """Returns True when this call dropped it."""
        from couchbase.exceptions import CollectionNotFoundException, ScopeNotFoundException

        self._known.discard(name)
        self._handles.pop(name, None)
        self._mutations.pop(name, None)
        try:
            await self.bucket.collections().drop_collection(self.settings.scope, name)
        except (CollectionNotFoundException, ScopeNotFoundException):
            if missing_ok:
                return False
            raise CollectionNotFound(name, self.settings.scope, self.settings.bucket) from None
        return True

    # -- the guard ---------------------------------------------------------------------

    async def translate_timeout(self, name: str, exc: Exception) -> Exception:
        """Turn a KV timeout into `CollectionNotFound` when that is what it really was.

        A collection can be dropped out of band (verified live, by accident), and every
        in-flight KV op against it then times out with an "unambiguous timeout" that says
        nothing about the cause. Re-check once, uncached, and report the truth.
        """
        if not isinstance(exc, timeout_exceptions()):
            return exc
        if await self.collection_exists(name, use_cache=False):
            return exc
        return CollectionNotFound(name, self.settings.scope, self.settings.bucket)

    # -- __meta__ and P4 ---------------------------------------------------------------

    async def read_meta(self, collection_name: str) -> Meta | None:
        """The collection's `__meta__`, or None when it has never been written."""
        from couchbase.exceptions import DocumentNotFoundException

        collection = await self.collection(collection_name)
        try:
            result = await collection.get(k.META_KEY)
        except DocumentNotFoundException:
            return None
        except Exception as exc:
            raise await self.translate_timeout(collection_name, exc) from exc
        return Meta.from_document(result.content_as[dict])

    async def ensure_meta(self, collection_name: str, codebase_path: str,
                          dimension: int | None = None, created_by: str = "") -> Meta:
        """Write `__meta__` once, or adopt and validate the one already there (P4).

        `insert`, never `upsert`: a creation race then resolves itself. The loser gets
        `DocumentExists`, reads the winner's document and validates against it. A second
        server joining an existing collection does exactly the same, so the race path is
        the normal path, not a special case.
        """
        from couchbase.exceptions import DocumentExistsException

        collection = await self.collection(collection_name)
        mine = Meta.from_settings(self.settings, codebase_path, dimension,
                                  created_by or process_identity())
        try:
            await collection.insert(k.META_KEY, mine.to_document())
        except DocumentExistsException:
            recorded = await self.read_meta(collection_name)
            if recorded is None:  # pragma: no cover - a delete between insert and read
                raise NotIndexed(codebase_path) from None
            self.check_compatible(recorded, dimension)
            return recorded
        return mine

    async def is_indexed(self, collection_name: str) -> bool:
        """Whether this codebase has an index to sync, asked rather than inferred.

        The caller that has to choose between syncing an index and building a first one
        used to choose by catching `NotIndexed`, which made the answer depend on which
        layer noticed the absence first: the meta gate, or the sync lease that reaches
        the collection before it. A question with a boolean answer cannot drift that way.
        The exception paths remain, as the backstop for a collection dropped between this
        answer and the work that trusts it.
        """
        if not await self.collection_exists(collection_name):
            return False
        return await self.read_meta(collection_name) is not None

    async def require_compatible_meta(self, collection_name: str, codebase_path: str,
                                      dimension: int | None = None) -> Meta:
        """The search path's gate: read `__meta__` and refuse if it disagrees (P4).

        An absent collection reports as `NotIndexed` here, though `read_meta` raises the
        more specific `CollectionNotFound`. Every caller of this gate asks one question,
        has this codebase been indexed, and a collection that was never created is the
        strongest possible no. Keeping the two apart made a *first* index impossible: the
        callers that fall back to building one (`_index_one`, `sync_all`) catch only
        `NotIndexed`, so a codebase with no collection took the error path while a
        collection that merely lacked `__meta__` took the build path.
        """
        try:
            recorded = await self.read_meta(collection_name)
        except CollectionNotFound:
            raise NotIndexed(codebase_path) from None
        if recorded is None:
            raise NotIndexed(codebase_path)
        self.check_compatible(recorded, dimension)
        return recorded

    def check_compatible(self, recorded: Meta, dimension: int | None = None) -> None:
        """Raise `IncompatibleCollection` naming the differing field, or return.

        The message carries both remedies P4 requires (match the recorded configuration, or
        re-index with rebuild), because "fingerprint mismatch" alone gives the user nothing
        to act on.
        """
        if recorded.schema_version != SCHEMA_VERSION:
            raise IncompatibleCollection(
                f"this collection was written with schema version "
                f"{recorded.schema_version}, this server speaks {SCHEMA_VERSION}. "
                "Content-addressed documents cannot be upgraded in place, so the remedy "
                "is to re-index with force=true.",
                schema_version=(SCHEMA_VERSION, recorded.schema_version))

        mine = self.settings.meta_payload(dimension)
        if dimension is None:
            # The dimension is probed from the model, not configured, and Phase 2 has no
            # embedding client yet. Adopt the recorded value rather than report a difference
            # we have not measured; the model name, which determines it, is still compared.
            # Phase 4 passes the probed value and this goes away.
            mine["embedding"]["dimension"] = recorded.embedding.get("dimension")

        differences = diff_payloads(mine, recorded.comparability_payload())
        if differences:
            raise IncompatibleCollection(
                describe_mismatch(mine, recorded.comparability_payload()),
                differences=differences)

    # -- KV batches --------------------------------------------------------------------

    async def _run_batch(self, collection_name: str, keys: list[str], operation,
                         concurrency: int) -> dict[str, Any | Exception]:
        """Bounded `gather` over single ops; the async SDK has no multi-ops (P-INV-35).

        Exceptions are returned, not raised: a batch reports per-key outcomes, because
        "already there" and "gone" are ordinary results for the operations above and only
        the caller knows which of them matter.
        """
        collection = await self.collection(collection_name)
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def one(key: str):
            async with semaphore:
                try:
                    return await operation(collection, key)
                except Exception as exc:  # noqa: BLE001 - classified by the caller
                    return await self.translate_timeout(collection_name, exc)

        outcomes = await asyncio.gather(*(one(key) for key in keys))
        self._record_mutations(collection_name, outcomes)
        return dict(zip(keys, outcomes, strict=True))

    # -- read-your-own-writes for the key enumeration ----------------------------------

    def _record_mutations(self, collection_name: str, outcomes: Iterable[Any]) -> None:
        """Remember the newest sequence number seen per partition.

        A key enumeration is not read-your-own-writes unless asked: the KV range scan ran
        against a persisted snapshot, and a query at NOT_BOUNDED reads an index that may
        not have caught up. Under load it bites: a scan of 200 documents inserted a moment
        earlier returned 197 (3.2, while the rest of the suite was writing). These tokens
        are what a caller hands to `scan_keys(consistent_with=_TRACKED)` to wait for exactly
        this process's writes and nothing more (AT_PLUS).

        The highest token per partition bounds this at the bucket's 1,024 vbuckets however
        long the process runs; `MutationState` holds a plain `set`, so handing it every
        write would grow without limit.

        Kept, though `scan_keys` no longer asks for it by default: the tokens are the only
        record of what this process has written, and they cost one comparison per write.
        `scan_keys(consistent_with=_TRACKED)` hands them to the query service as AT_PLUS,
        which is the bounded form of what the KV scan's `consistent_with` was.
        """
        tracked = self._mutations.setdefault(collection_name, {})
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                continue
            getter = getattr(outcome, "mutation_token", None)
            token = getter() if callable(getter) else None
            if token is None:
                continue
            known = tracked.get(token.partition_id)
            if known is None or token.sequence_number > known.sequence_number:
                tracked[token.partition_id] = token

    def mutation_state(self, collection_name: str):
        """What this process has written to a collection, for `consistent_with`.

        Only this process's writes; another server's are not here and need not be. The sync
        lease (§6.2) means one server mutates a codebase at a time, and a scan that lags
        another machine's write is a churn question, not a correctness one.
        """
        tracked = self._mutations.get(collection_name)
        if not tracked:
            return None

        from couchbase.mutation_state import MutationState

        state = MutationState()
        for token in tracked.values():
            state.add_mutation_token(token)
        return state

    async def insert_many(self, collection_name: str, documents: Mapping[str, dict],
                          concurrency: int = KV_CONCURRENCY) -> BatchResult:
        """Insert content-addressed documents. `DocumentExists` is a skip (P-INV-8).

        Never `upsert`: the key is derived from the content, so an existing document already
        holds the bytes we were about to write. Skipping is correct, and it is what makes a
        re-index of an unchanged tree nearly free.
        """
        from couchbase.exceptions import DocumentExistsException

        keys = list(documents)

        async def insert(collection, key: str):
            return await collection.insert(key, documents[key])

        result = BatchResult()
        for key, outcome in (await self._run_batch(
                collection_name, keys, insert, concurrency)).items():
            if isinstance(outcome, DocumentExistsException):
                result.skipped.append(key)
            elif isinstance(outcome, Exception):
                result.failed[key] = outcome
            else:
                result.stored.append(key)
        return result

    async def replace_many(self, collection_name: str, documents: Mapping[str, dict],
                           concurrency: int = KV_CONCURRENCY) -> BatchResult:
        """Replace in place: the revector path (P12).

        No CAS: the new bytes are derived from content, so two racing servers write the same
        thing. A missing document is reported rather than created, because a revector of
        something already deleted means the reconcile's view is stale and the caller should
        re-derive it.
        """
        from couchbase.exceptions import DocumentNotFoundException

        keys = list(documents)

        async def replace(collection, key: str):
            return await collection.replace(key, documents[key])

        result = BatchResult()
        for key, outcome in (await self._run_batch(
                collection_name, keys, replace, concurrency)).items():
            if isinstance(outcome, DocumentNotFoundException):
                result.missing.append(key)
            elif isinstance(outcome, Exception):
                result.failed[key] = outcome
            else:
                result.stored.append(key)
        return result

    async def remove_many(self, collection_name: str, keys: Iterable[str],
                          concurrency: int = KV_CONCURRENCY) -> BatchResult:
        """Delete. Already-gone is success: deletes are re-driven after a crash, and a
        second attempt must not turn a completed sync into a failed one."""
        from couchbase.exceptions import DocumentNotFoundException

        async def remove(collection, key: str):
            return await collection.remove(key)

        result = BatchResult()
        for key, outcome in (await self._run_batch(
                collection_name, list(keys), remove, concurrency)).items():
            if isinstance(outcome, DocumentNotFoundException):
                result.missing.append(key)
            elif isinstance(outcome, Exception):
                result.failed[key] = outcome
            else:
                result.stored.append(key)
        return result

    async def upsert_many(self, collection_name: str, documents: Mapping[str, dict],
                          concurrency: int = KV_CONCURRENCY) -> BatchResult:
        """Write regardless of what is there. **Only for accelerator state** (§4.6).

        Chunks are never written this way: their keys are content-addressed, so an
        `upsert` would overwrite a document that already holds the right bytes and lose
        `insert`'s free idempotence. The Merkle side-documents are the opposite case: the
        key names a directory, the value is whatever it now contains, and the last writer
        is by definition the most recent scan.
        """
        keys = list(documents)

        async def upsert(collection, key: str):
            return await collection.upsert(key, documents[key])

        result = BatchResult()
        for key, outcome in (await self._run_batch(
                collection_name, keys, upsert, concurrency)).items():
            if isinstance(outcome, Exception):
                result.failed[key] = outcome
            else:
                result.stored.append(key)
        return result

    async def get_many(self, collection_name: str, keys: Iterable[str],
                       concurrency: int = KV_CONCURRENCY) -> dict[str, dict]:
        """Fetch documents by key, silently omitting the ones that are gone.

        The search path's hydration step: a chunk deleted between the index scan and the
        fetch is a normal outcome of an eventually-consistent index, not an error.
        """
        from couchbase.exceptions import DocumentNotFoundException

        async def get(collection, key: str):
            return await collection.get(key)

        found: dict[str, dict] = {}
        failures: dict[str, Exception] = {}
        for key, outcome in (await self._run_batch(
                collection_name, list(keys), get, concurrency)).items():
            if isinstance(outcome, DocumentNotFoundException):
                continue
            if isinstance(outcome, Exception):
                failures[key] = outcome
            else:
                found[key] = outcome.content_as[dict]
        if failures:
            BatchResult(failed=failures).raise_for_failures()
        return found

    # -- retag: sub-document writes (P10) ----------------------------------------------

    async def retag_many(self, collection_name: str, spans: Mapping[str, tuple[int, int, list]],
                         concurrency: int = KV_CONCURRENCY) -> BatchResult:
        """Update display spans on surviving chunks, without touching content or vectors.

        A chunk whose content is unchanged but which moved must not be re-embedded or
        re-keyed, but stale line numbers would make every result below an edit point at the
        wrong lines, drifting further with each edit. So: one sub-doc write of three fields,
        no vector traffic (P10).
        """
        import couchbase.subdocument as SD
        from couchbase.exceptions import DocumentNotFoundException

        async def retag(collection, key: str):
            start, end, occurrences = spans[key]
            return await collection.mutate_in(key, [
                SD.upsert("startLine", start),
                SD.upsert("endLine", end),
                SD.upsert("occurrences", occurrences),
            ])

        result = BatchResult()
        for key, outcome in (await self._run_batch(
                collection_name, list(spans), retag, concurrency)).items():
            if isinstance(outcome, DocumentNotFoundException):
                result.missing.append(key)
            elif isinstance(outcome, Exception):
                result.failed[key] = outcome
            else:
                result.stored.append(key)
        return result

    async def read_manifest(self, collection_name: str,
                            key: str) -> tuple[dict | None, int]:
        """`(document, cas)` for one file manifest, or `(None, 0)` when absent.

        The CAS is the point (§5.2): a reconcile must still hold it when it claims the file,
        and losing it is how a stale worker is stopped from deleting a newer worker's chunks.
        """
        return await self.read_document(collection_name, key)

    async def write_manifest(self, collection_name: str, key: str, document: dict,
                             cas: int) -> bool:
        """Claim a file: `insert` when `cas` is 0, `replace`-with-CAS otherwise.

        Returns False when another writer took the claim (it wrote the manifest between our
        read and this write), which the caller must treat as "do not delete anything"
        (§5.2, property 2). Never raises for a lost race: losing is expected on a shared
        codebase, not an error.
        """
        return await self.write_document(collection_name, key, document, cas)

    async def read_document(self, collection_name: str,
                            key: str) -> tuple[dict | None, int]:
        """`(document, cas)` for any single document, or `(None, 0)` when absent."""
        from couchbase.exceptions import DocumentNotFoundException

        collection = await self.collection(collection_name)
        try:
            result = await collection.get(key)
        except DocumentNotFoundException:
            return None, 0
        except Exception as exc:
            raise await self.translate_timeout(collection_name, exc) from exc
        return result.content_as[dict], result.cas

    async def write_document(self, collection_name: str, key: str, document: dict,
                             cas: int) -> bool:
        """Compare-and-set: `insert` when `cas` is 0, `replace`-with-CAS otherwise.

        Returns False when a concurrent write won the race, never raises for it.
        """
        from couchbase.exceptions import (
            CasMismatchException,
            DocumentExistsException,
            DocumentNotFoundException,
        )
        from couchbase.options import ReplaceOptions

        collection = await self.collection(collection_name)
        try:
            if cas == 0:
                result = await collection.insert(key, document)
            else:
                result = await collection.replace(key, document, ReplaceOptions(cas=cas))
        except (CasMismatchException, DocumentExistsException, DocumentNotFoundException):
            return False
        except Exception as exc:
            raise await self.translate_timeout(collection_name, exc) from exc
        self._record_mutations(collection_name, [result])
        return True

    async def patch_document(self, collection_name: str, key: str,
                             fields: Mapping[str, Any]) -> bool:
        """Upsert a few top-level fields, leaving the rest of the document untouched.

        Exists for one case (§4.6, R7): the sync snapshot carries a Merkle tree that can
        reach megabytes, and an idle sync changes nothing in it but the counters.
        Rewriting the whole document every five minutes to bump an integer is the write
        this avoids. False means the document no longer exists, which for an accelerator
        is not an error.
        """
        import couchbase.subdocument as SD
        from couchbase.exceptions import DocumentNotFoundException

        collection = await self.collection(collection_name)
        try:
            result = await collection.mutate_in(
                key, [SD.upsert(name, value) for name, value in fields.items()])
        except DocumentNotFoundException:
            return False
        except Exception as exc:
            raise await self.translate_timeout(collection_name, exc) from exc
        self._record_mutations(collection_name, [result])
        return True

    async def remove_manifest(self, collection_name: str, key: str, cas: int) -> bool:
        """CAS-guarded manifest removal, for a file that no longer exists (§5.3).

        Same contract as `write_manifest`: False means another writer took the claim and
        the caller must not proceed to delete anything.
        """
        from couchbase.exceptions import CasMismatchException, DocumentNotFoundException
        from couchbase.options import RemoveOptions

        collection = await self.collection(collection_name)
        try:
            result = await collection.remove(key, RemoveOptions(cas=cas))
        except (CasMismatchException, DocumentNotFoundException):
            return False
        except Exception as exc:
            raise await self.translate_timeout(collection_name, exc) from exc
        self._record_mutations(collection_name, [result])
        return True

    async def lookup_chunk_meta(self, collection_name: str, keys: Iterable[str],
                                concurrency: int = KV_CONCURRENCY) -> dict[str, dict]:
        """`contentHash` and the display spans of surviving chunks, without their vectors.

        The reconcile needs exactly these four fields to sort survivors into revector (P12)
        and retag (P10/P11); pulling whole documents would drag a 768-float vector back per
        chunk for four scalars.
        """
        import couchbase.subdocument as SD
        from couchbase.exceptions import DocumentNotFoundException

        async def lookup(collection, key: str):
            return await collection.lookup_in(key, [
                SD.get("contentHash"), SD.get("startLine"),
                SD.get("endLine"), SD.get("occurrences"),
            ])

        found: dict[str, dict] = {}
        for key, outcome in (await self._run_batch(
                collection_name, list(keys), lookup, concurrency)).items():
            if isinstance(outcome, DocumentNotFoundException):
                continue
            if isinstance(outcome, Exception):
                raise outcome
            found[key] = {
                "contentHash": outcome.content_as[str](0),
                "startLine": outcome.content_as[int](1),
                "endLine": outcome.content_as[int](2),
                "occurrences": outcome.content_as[list](3),
            }
        return found

    async def lookup_spans(self, collection_name: str, keys: Iterable[str],
                           concurrency: int = KV_CONCURRENCY) -> dict[str, tuple[int, int]]:
        """Read just the line spans, without pulling content or a 768-float vector back."""
        import couchbase.subdocument as SD
        from couchbase.exceptions import DocumentNotFoundException

        async def lookup(collection, key: str):
            return await collection.lookup_in(key, [SD.get("startLine"), SD.get("endLine")])

        spans: dict[str, tuple[int, int]] = {}
        for key, outcome in (await self._run_batch(
                collection_name, list(keys), lookup, concurrency)).items():
            if isinstance(outcome, DocumentNotFoundException):
                continue
            if isinstance(outcome, Exception):
                raise outcome
            spans[key] = (outcome.content_as[int](0), outcome.content_as[int](1))
        return spans

    # -- key enumeration: the authority on what a file owns (P-INV-9, P3) ---------------

    async def scan_keys(self, collection_name: str, prefix: str, *,
                        consistent_with: Any = None) -> list[str]:
        """Every key under `prefix`, ids only, as a SQL++ range on `META().id`.

        **Why not the KV range scan.** This used to be `collection.scan(PrefixScan(...))`,
        chosen for P-INV-9 because it reads the data rather than an index. It deadlocks the
        interpreter, and it took three frozen servers and a full thread dump to see how.
        The async SDK submits a scan synchronously: `__aiter__` calls into the C++ core,
        which blocks on a future *while holding the GIL* until the range-scan orchestrator
        has started. Starting it needs KV responses. Those arrive on the SDK's asio IO
        thread, which delivers every response by calling back into Python, and so needs
        the GIL, and so waits behind the submit. ABBA: the scan waits for the IO thread,
        the IO thread waits for the scan. The sample shows exactly that, the IO thread in
        `take_gil` under `asio::io_context::run`, the submit in `handle_range_scan_op`
        holding what it wants.

        It needs one other KV response to be in flight at the moment of submit, so a scan
        from an idle process always completes (which is why the probe kept exonerating the
        cluster) and a scan from a server that is heartbeating, embedding, or answering
        `status` eventually does not. Moving the submit to a thread changed which thread
        held the GIL and nothing else. Dropping `consistent_with` shortened the window and
        nothing else. No Python-side timeout can end it, because ending it needs the GIL.

        **The query service does the same enumeration without touching our interpreter.**
        `META().id >= $lo AND META().id < $hi` is a sargable key range: on `ix_primary` when
        it exists, and on `#sequentialscan` before it does, so this works from the first
        document of a first index. Every timeout is enforced by the server, so the worst
        case is a failed pass that the next sync retries. `REQUEST_PLUS` makes the read
        see every mutation acknowledged before it, which keeps P-INV-9's actual concern,
        a delete read stale stranding orphans nothing will ever list again, at the cost of
        the index catching up first: milliseconds, and bounded like everything else here.
        Pass `consistent_with=_TRACKED` to wait only for this process's own writes (AT_PLUS)
        instead, or `None` to accept a lagging read.
        """
        from couchbase.exceptions import KeyspaceNotFoundException
        from couchbase.n1ql import QueryScanConsistency

        # The typed not-found first (P-INV-7), before the query service can turn a missing
        # collection into a misleading "keyspace not found" that reads like propagation.
        await self.collection(collection_name)

        options: dict[str, Any] = {
            "named_parameters": {"lo": prefix, "hi": prefix + "~"},
            "timeout": timedelta(seconds=KEY_QUERY_TIMEOUT_SECONDS),
            "read_only": True,
        }
        state = self.mutation_state(collection_name) if consistent_with is _TRACKED \
            else consistent_with
        if state is not None:
            options["consistent_with"] = state
        else:
            options["scan_consistency"] = QueryScanConsistency.REQUEST_PLUS
        statement = (f"SELECT RAW META().id FROM {self.keyspace(collection_name)} "
                     f"WHERE META().id >= $lo AND META().id < $hi")

        deadline = asyncio.get_running_loop().time() + KEY_QUERY_KEYSPACE_WAIT_SECONDS
        while True:
            try:
                return await self.query(statement, **options)
            except KeyspaceNotFoundException:
                if asyncio.get_running_loop().time() >= deadline:
                    raise
                await asyncio.sleep(KEY_QUERY_POLL_SECONDS)
            except Exception as exc:
                raise await self.translate_timeout(collection_name, exc) from exc

    async def scan_file_chunk_keys(self, collection_name: str, relative_path: str, *,
                                   consistent_with: Any = None) -> list[str]:
        """The chunks Couchbase actually holds for one file: the reconcile's authority."""
        return await self.scan_keys(collection_name, k.chunk_key_prefix(relative_path),
                                    consistent_with=consistent_with)

    async def scan_all_chunk_keys(self, collection_name: str, *,
                                  consistent_with: Any = None) -> list[str]:
        """Every chunk key in the collection, in one scan.

        The batched alternative to per-file scans when a sync touches many files: one fixed
        ~60 ms cost instead of one per file.
        """
        return await self.scan_keys(collection_name, k.CHUNK_PREFIX,
                                    consistent_with=consistent_with)

    async def query(self, statement: str, **options: Any) -> list[Any]:
        from couchbase.options import QueryOptions

        rows = self.cluster.query(statement, QueryOptions(**options)) if options \
            else self.cluster.query(statement)
        return [row async for row in rows]
