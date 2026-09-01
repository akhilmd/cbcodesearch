"""`__meta__` and P4 fingerprint enforcement, live (spec §4.4, §8.10).

P4 exists because silent comparability failures are never only about the model: a server
with different chunking wrote vectors that could not be compared to the existing ones, and
nothing complained. So the two things worth testing are that a race resolves into
agreement, and that a disagreement is refused on both the write and the search path,
naming the field.
"""

from __future__ import annotations

import asyncio

import pytest

from cbcodesearch.config import load_settings
from cbcodesearch.store.couchbase import (
    CouchbaseStore,
    IncompatibleCollection,
    NotIndexed,
    process_identity,
)
from cbcodesearch.store.schema import SCHEMA_VERSION, Meta
from tests.conftest import ENV_FILE, live_settings


async def store_with(**overrides):
    """A second store against the same cluster with different settings."""
    settings = live_settings(**overrides)
    if settings is None:
        pytest.skip("no .env.local with local settings")
    other = CouchbaseStore(settings)
    await other.open()
    return other


# -- creation --------------------------------------------------------------------------


async def test_meta_is_written_once_and_read_back(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    assert await store.read_meta(temp_collection_name) is None

    written = await store.ensure_meta(temp_collection_name, "/repo/plasma")
    assert written.codebase_path == "/repo/plasma"
    assert written.schema_version == SCHEMA_VERSION
    assert written.fingerprint == store.settings.fingerprint(
        written.embedding.get("dimension"))

    read_back = await store.read_meta(temp_collection_name)
    assert read_back.to_document() == written.to_document()


async def test_ensure_meta_is_idempotent(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    first = await store.ensure_meta(temp_collection_name, "/repo/plasma")
    second = await store.ensure_meta(temp_collection_name, "/repo/plasma")

    assert second.fingerprint == first.fingerprint
    assert second.created_at == first.created_at, "the second call must not rewrite it"


async def test_concurrent_creation_resolves_into_one_document(store, temp_collection_name):
    """P4's race: `insert` means the loser reads the winner's document rather than
    clobbering it, so N servers reaching an unindexed codebase at once converge."""
    await store.create_collection(temp_collection_name)

    metas = await asyncio.gather(*[
        store.ensure_meta(temp_collection_name, "/repo/plasma") for _ in range(5)])

    stored = await store.read_meta(temp_collection_name)
    assert len({m.created_at for m in metas}) == 1, "all callers must see one createdAt"
    assert all(m.created_at == stored.created_at for m in metas)
    assert all(m.fingerprint == stored.fingerprint for m in metas)


async def test_the_loser_of_a_race_adopts_the_winners_document(store, temp_collection_name):
    """Not merely 'does not crash': the second caller must come back holding what is
    actually stored, since that is what everything downstream compares against."""
    await store.create_collection(temp_collection_name)
    winner = await store.ensure_meta(temp_collection_name, "/repo/plasma",
                                     created_by="first-server")

    loser = await store.ensure_meta(temp_collection_name, "/repo/plasma",
                                    created_by="second-server")
    assert loser.created_by == "first-server"
    assert loser.created_at == winner.created_at


# -- refusal (P4) ----------------------------------------------------------------------


async def test_a_different_chunk_size_is_refused_on_the_write_path(store, temp_collection_name):
    await store.create_collection(temp_collection_name)
    await store.ensure_meta(temp_collection_name, "/repo/plasma")

    other = await store_with(chunk_size=1800)
    try:
        with pytest.raises(IncompatibleCollection) as excinfo:
            await other.ensure_meta(temp_collection_name, "/repo/plasma")
    finally:
        await other.close()

    message = str(excinfo.value)
    assert "chunking.chunkSize" in message
    assert "1800" in message and "1200" in message
    assert "force=true" in message  # both remedies named
    assert excinfo.value.differences == [("chunking.chunkSize", 1800, 1200)]


async def test_the_same_disagreement_is_refused_on_the_search_path(store, temp_collection_name):
    """A mismatch that only blocked writes would let a wrongly configured server keep
    answering searches, ranking a query encoded one way against documents encoded another
    and returning plausible results while doing it."""
    await store.create_collection(temp_collection_name)
    await store.ensure_meta(temp_collection_name, "/repo/plasma")

    other = await store_with(ollama_model="nomic-embed-text")
    try:
        with pytest.raises(IncompatibleCollection) as excinfo:
            await other.require_compatible_meta(temp_collection_name, "/repo/plasma")
    finally:
        await other.close()

    assert "embedding.model" in str(excinfo.value)


@pytest.mark.parametrize("overrides, field", [
    ({"chunk_size": 1800}, "chunking.chunkSize"),
    ({"chunk_overlap": 300}, "chunking.overlap"),   # non-default since step 4.6
    ({"chunk_header": "off"}, "chunking.header"),
    ({"ollama_model": "nomic-embed-text"}, "embedding.model"),
])
async def test_every_comparability_setting_is_enforced(store, temp_collection_name,
                                                       overrides, field):
    await store.create_collection(temp_collection_name)
    await store.ensure_meta(temp_collection_name, "/repo/plasma")

    other = await store_with(**overrides)
    try:
        with pytest.raises(IncompatibleCollection) as excinfo:
            await other.require_compatible_meta(temp_collection_name, "/repo/plasma")
    finally:
        await other.close()
    assert field in str(excinfo.value)


@pytest.mark.parametrize("overrides", [
    {"fusion": "client"},
    {"fusion_weight_dense": 3.0},
    {"arm_limit": 20},
    {"embed_batch": 16},
    {"max_file_bytes": 42},
    {"sync_interval_seconds": 30},
])
async def test_query_time_and_operational_settings_are_not_enforced(
        store, temp_collection_name, overrides):
    """The other half of P4: a setting that does not change what a vector *means* must
    stay freely changeable against an existing collection, or A/B-ing `CBCODESEARCH_FUSION`
    would demand a re-index."""
    await store.create_collection(temp_collection_name)
    await store.ensure_meta(temp_collection_name, "/repo/plasma")

    other = await store_with(**overrides)
    try:
        adopted = await other.require_compatible_meta(temp_collection_name, "/repo/plasma")
        assert adopted.fingerprint  # accepted, no exception
    finally:
        await other.close()


async def test_a_missing_meta_is_not_indexed_rather_than_not_found(store, temp_collection_name):
    """A collection with no meta is half-built or hand-made; 'does not exist' would be a
    lie, and 'not indexed' is what the user can act on."""
    await store.create_collection(temp_collection_name)
    with pytest.raises(NotIndexed) as excinfo:
        await store.require_compatible_meta(temp_collection_name, "/repo/plasma")
    assert "/repo/plasma" in str(excinfo.value)
    assert "index" in str(excinfo.value)


async def test_an_absent_collection_is_not_indexed_so_a_first_index_can_run(store):
    """The gate is how `index` decides between syncing and building, and it decides by
    catching `NotIndexed`. A collection that does not exist yet is exactly the first-index
    case, so it must report as not indexed rather than as `CollectionNotFound`, which no
    caller catches. The fakes raise `NotIndexed` directly, so only a live store proves it.
    """
    with pytest.raises(NotIndexed):
        await store.require_compatible_meta("code_never_created", "/repo/plasma")


# -- schema version (§8.10) ------------------------------------------------------------


def test_a_newer_schema_version_is_refused_with_the_only_real_remedy():
    """Content-addressed documents cannot be upgraded in place (their keys already exist,
    so a write is a no-op), so the remedy is always drop and re-index."""
    settings = live_settings() or load_settings(env_file=None)
    store = CouchbaseStore(settings)

    recorded = Meta.from_settings(settings, "/repo", dimension=768)
    recorded.schema_version = SCHEMA_VERSION + 1

    with pytest.raises(IncompatibleCollection) as excinfo:
        store.check_compatible(recorded, dimension=768)
    assert excinfo.value.schema_version == (SCHEMA_VERSION, SCHEMA_VERSION + 1)
    assert "force=true" in str(excinfo.value)


# -- the dimension, which is probed rather than configured ------------------------------


def test_an_unprobed_dimension_adopts_the_recorded_one():
    """Phase 2 has no embedding client, so the dimension is unknown here. Reporting a
    difference we have not measured would refuse every Phase 2 connection; the model
    name that determines it is still compared."""
    settings = live_settings() or load_settings(env_file=None)
    store = CouchbaseStore(settings)
    recorded = Meta.from_settings(settings, "/repo", dimension=768)

    store.check_compatible(recorded, dimension=None)   # adopted, no exception
    store.check_compatible(recorded, dimension=768)    # and matches when known

    with pytest.raises(IncompatibleCollection) as excinfo:
        store.check_compatible(recorded, dimension=1024)
    assert "embedding.dimension" in str(excinfo.value)


def test_process_identity_is_traceable_and_unique():
    """Recorded on manifests and held by leases, so 'which server is doing this?' is
    answerable from the data rather than from `ps` on the right machine."""
    first, second = process_identity(), process_identity()
    assert first != second
    assert "@" in first and ":" in first
    assert first.split("@")[0].isdigit()


def test_env_file_exists_for_these_tests():
    if not ENV_FILE.is_file():
        pytest.skip("no .env.local; live meta tests are skipped")
