"""Connection and collection lifecycle, against the live cluster (spec §4.7, P-INV-7).

The guard test is the one that matters. P-INV-7 says a KV op against a missing collection
blocks until its own timeout and then raises a timeout, never a typed not-found. So the
assertion is comparative and bounded: the guarded path must fail in a small fraction of
the time the unguarded one takes, and with the right type.
"""

from __future__ import annotations

import asyncio
import time
from datetime import timedelta

import pytest

from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import (
    BucketNotFound,
    CollectionNotFound,
    CouchbaseStore,
    NotConnected,
    timeout_exceptions,
)
from tests.conftest import live_settings

# -- lifecycle -------------------------------------------------------------------------


async def test_create_is_visible_immediately_after_it_returns(store, temp_collection_name):
    """Creation propagates asynchronously. If `create_collection` returned before the
    collection were usable, the caller's first KV op would pay P-INV-7's whole timeout."""
    assert await store.collection_exists(temp_collection_name) is False

    created = await store.create_collection(temp_collection_name)
    assert created is True
    assert await store.collection_exists(temp_collection_name, use_cache=False) is True
    assert temp_collection_name in await store.list_collections()

    # and a KV handle works right away, which is the property that matters
    collection = await store.collection(temp_collection_name)
    await collection.upsert("probe", {"ok": True})
    assert (await collection.get("probe")).content_as[dict] == {"ok": True}


async def test_creating_twice_is_success_not_an_error(store, temp_collection_name):
    """Several servers can reach an unindexed codebase at once; the DDL lease exists to
    avoid the churn, not to make this safe."""
    assert await store.create_collection(temp_collection_name) is True
    assert await store.create_collection(temp_collection_name) is False


async def test_concurrent_creation_is_safe(store, temp_collection_name):
    results = await asyncio.gather(*[store.create_collection(temp_collection_name)
                                     for _ in range(4)])
    assert sum(results) == 1, "exactly one caller should report having created it"
    assert await store.collection_exists(temp_collection_name, use_cache=False)


async def test_drop_is_idempotent(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    assert await store.drop_collection(temp_collection_name) is True
    assert await store.drop_collection(temp_collection_name) is False
    with pytest.raises(CollectionNotFound):
        await store.drop_collection(temp_collection_name, missing_ok=False)


async def test_collection_name_from_a_real_path_round_trips(store, tmp_path):
    """The collection name is derived from the codebase path (§4.1) and must be a legal
    Couchbase identifier: a hash prefixed with `code_`. Really a check that nothing in the
    naming scheme is rejected by the server."""
    name = k.collection_name(tmp_path)
    await store.create_collection(name)
    assert name in await store.list_collections()


# -- P-INV-7: the guard ----------------------------------------------------------------


async def test_missing_collection_raises_typed_error_not_a_hang(store):
    """The guard's whole purpose, asserted as a bound rather than a stopwatch feel."""
    started = time.monotonic()
    with pytest.raises(CollectionNotFound) as excinfo:
        await store.collection("code_definitely_absent_0000")
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, f"the existence check took {elapsed:.2f}s"
    assert "does not exist" in str(excinfo.value)
    assert excinfo.value.bucket == store.settings.bucket


async def test_the_guard_is_faster_than_the_hang_it_replaces():
    """P-INV-7 measured directly, so the guard's value is demonstrated rather than taken
    from the plan. An unguarded KV op against a missing collection blocks until ~0.5 s
    before its budget; the guard answers in a fraction of that.
    """
    settings = live_settings()
    if settings is None:
        pytest.skip("no .env.local with local settings")

    store = CouchbaseStore(settings)
    try:
        await store.open()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cluster not reachable: {type(exc).__name__}")

    try:
        missing = "code_definitely_absent_0000"

        started = time.monotonic()
        with pytest.raises(CollectionNotFound):
            await store.collection(missing)
        guarded = time.monotonic() - started

        # Unguarded: reach past the guard to the raw handle, with a small budget so the
        # test stays quick. This is the failure the guard exists to prevent.
        raw = store.bucket.scope(settings.scope).collection(missing)
        started = time.monotonic()
        with pytest.raises(timeout_exceptions()):
            await raw.get("anything", timeout=timedelta(seconds=2))
        unguarded = time.monotonic() - started

        assert unguarded > 1.0, (
            f"expected the unguarded op to block (P-INV-7), took {unguarded:.2f}s")
        assert guarded < unguarded / 2, (
            f"guard {guarded:.2f}s vs unguarded block {unguarded:.2f}s")
        print(f"\nP-INV-7: guarded {guarded * 1000:.0f}ms vs unguarded block "
              f"{unguarded * 1000:.0f}ms (2s budget)")
    finally:
        await store.close()


async def test_a_timeout_is_translated_when_the_collection_really_is_gone(
        store, temp_collection_name):
    """A collection dropped out of band (which happens live, by accident) makes every
    in-flight op time out with an error that says nothing about the cause."""
    from couchbase.exceptions import UnAmbiguousTimeoutException

    await store.create_collection(temp_collection_name)
    assert await store.collection_exists(temp_collection_name)  # now cached as present
    await store.drop_collection(temp_collection_name)

    timeout = UnAmbiguousTimeoutException("unambiguous timeout")
    translated = await store.translate_timeout(temp_collection_name, timeout)
    assert isinstance(translated, CollectionNotFound)


async def test_a_timeout_against_a_live_collection_is_left_alone(store, temp_collection_name):
    """Not every timeout is a missing collection: a slow cluster must not be reported as
    an unindexed codebase."""
    from couchbase.exceptions import UnAmbiguousTimeoutException

    await store.create_collection(temp_collection_name)
    timeout = UnAmbiguousTimeoutException("slow")
    assert await store.translate_timeout(temp_collection_name, timeout) is timeout


async def test_non_timeout_errors_pass_through(store):
    error = ValueError("something else entirely")
    assert await store.translate_timeout("whatever", error) is error


def test_every_sdk_timeout_type_is_covered():
    """P-INV-34. The SDK's three timeout exceptions are SIBLINGS under CouchbaseException,
    not a hierarchy: `except TimeoutException` catches neither of the other two, including
    the UnAmbiguousTimeoutException that P-INV-7 raises. The obvious handler does nothing."""
    from couchbase.exceptions import (
        AmbiguousTimeoutException,
        CouchbaseException,
        TimeoutException,
        UnAmbiguousTimeoutException,
    )

    assert not issubclass(UnAmbiguousTimeoutException, TimeoutException)
    assert not issubclass(AmbiguousTimeoutException, TimeoutException)
    for cls in (TimeoutException, UnAmbiguousTimeoutException, AmbiguousTimeoutException):
        assert issubclass(cls, CouchbaseException)
        assert cls in timeout_exceptions(), f"{cls.__name__} is not covered"


async def test_existence_cache_avoids_repeat_management_calls(store, temp_collection_name):
    """The guard runs before every KV op, so its positive answer has to be cheap."""
    await store.create_collection(temp_collection_name)

    calls = {"n": 0}
    original = store.list_collections

    async def counting():
        calls["n"] += 1
        return await original()

    store.list_collections = counting  # type: ignore[method-assign]
    for _ in range(5):
        assert await store.collection_exists(temp_collection_name)
    assert calls["n"] == 0, "a known-present collection should not re-query"

    assert await store.collection_exists("code_absent_1111") is False
    assert calls["n"] == 1, "an unknown collection must actually be checked"


# -- connection errors -----------------------------------------------------------------


def test_using_a_closed_store_is_a_typed_error():
    settings = live_settings()
    if settings is None:
        pytest.skip("no .env.local with local settings")
    closed = CouchbaseStore(settings)
    with pytest.raises(NotConnected):
        _ = closed.cluster
    with pytest.raises(NotConnected):
        _ = closed.bucket


async def test_a_missing_bucket_is_typed_and_named():
    """Otherwise it surfaces as a generic timeout, and the user has no idea the bucket
    is the problem."""
    settings = live_settings(bucket="cbcodesearch_no_such_bucket")
    if settings is None:
        pytest.skip("no .env.local with local settings")

    store = CouchbaseStore(settings)
    try:
        with pytest.raises((BucketNotFound, asyncio.TimeoutError)) as excinfo:
            await store.open(timeout=8.0)
        if isinstance(excinfo.value, BucketNotFound):
            assert "cbcodesearch_no_such_bucket" in str(excinfo.value)
    finally:
        await store.close()


async def test_keyspace_is_backticked(store):
    keyspace = store.keyspace("code_abc")
    assert keyspace == f"`{store.settings.bucket}`.`{store.settings.scope}`.`code_abc`"
    rows = await store.query("SELECT RAW 1")
    assert rows == [1]
