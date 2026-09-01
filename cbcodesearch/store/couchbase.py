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
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from ..config import Settings

if TYPE_CHECKING:  # pragma: no cover - typing only
    from acouchbase.cluster import Cluster

log = logging.getLogger(__name__)

#: How long to wait for a freshly created collection to become usable. Creation is
#: asynchronous across the cluster; findings 0.2 measured the first write landing after
#: ~0.5 s, and P-INV-7's blocking makes create-then-write self-solving. This bound exists
#: only so a genuinely failed creation is reported rather than waited on forever.
CREATE_PROPAGATION_TIMEOUT = 30.0
CREATE_POLL_INTERVAL = 0.25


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


class CouchbaseStore:
    """One cluster connection, one bucket, many per-codebase collections."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cluster: Cluster | None = None
        self._bucket = None
        #: Collections whose existence we have confirmed. Positive answers only.
        self._known: set[str] = set()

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
        return exists

    async def collection(self, name: str):
        """A KV handle, or `CollectionNotFound`; never a hang (P-INV-7)."""
        if not await self.collection_exists(name):
            raise CollectionNotFound(name, self.settings.scope, self.settings.bucket)
        return self.bucket.scope(self.settings.scope).collection(name)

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

    async def query(self, statement: str, **options: Any) -> list[Any]:
        from couchbase.options import QueryOptions

        rows = self.cluster.query(statement, QueryOptions(**options)) if options \
            else self.cluster.query(statement)
        return [row async for row in rows]
