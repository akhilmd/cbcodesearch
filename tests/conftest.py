"""Shared fixtures. Live tests skip cleanly when the local cluster is not up."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"


def live_settings(**overrides):
    """Settings for the local cluster, or None when there is no local configuration."""
    if not ENV_FILE.is_file():
        return None
    from cbcodesearch.config import load_settings

    return load_settings(env_file=ENV_FILE, **overrides)


@pytest.fixture(autouse=True)
def _forget_verified_plans():
    """The plan cache is process-wide (one EXPLAIN per shape per collection per process),
    so without this a test asserting that a bad plan is refused passes only when it runs
    first."""
    from cbcodesearch.store.indexes import reset_plan_cache

    reset_plan_cache()
    yield
    reset_plan_cache()


@pytest.fixture
async def store():
    """An open `CouchbaseStore` against the local cluster, skipped when unreachable.

    Collections created by a test are dropped afterwards even if it failed: a leaked
    collection is invisible until a different test starts behaving oddly.
    """
    settings = live_settings()
    if settings is None:
        pytest.skip("no .env.local with local settings")

    from cbcodesearch.store.couchbase import CouchbaseStore

    opened = CouchbaseStore(settings)
    try:
        await opened.open()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cluster not reachable: {type(exc).__name__}")

    created: list[str] = []
    original_create = opened.create_collection

    async def tracking_create(name: str) -> bool:
        created.append(name)
        return await original_create(name)

    opened.create_collection = tracking_create  # type: ignore[method-assign]
    try:
        yield opened
    finally:
        for name in created:
            try:
                await original_create.__self__.drop_collection(name)
            except Exception:  # noqa: BLE001 - cleanup must not mask the real failure
                log_name = name
                print(f"warning: could not drop test collection {log_name}")
        await opened.close()


@pytest.fixture
def temp_collection_name() -> str:
    """A collection name no other run will reuse."""
    return f"test_{uuid.uuid4().hex[:12]}"


# -- the sync pipeline's doubles (see `sync_fakes.py`) -------------------------------------


@pytest.fixture
def corpus(tmp_path):
    """Three small Go files in two directories: a Merkle tree with depth, and failure
    messages that stay readable."""
    from sync_fakes import go_file

    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "lss.go").write_text(go_file("store", "Append", "_ = input"))
    (tmp_path / "store" / "page.go").write_text(go_file("store", "Split", "_ = input"))
    (tmp_path / "main.go").write_text(go_file("main", "Run", "println(1)"))
    return tmp_path


@pytest.fixture
def fake_sync_services(monkeypatch):
    """`__stats__` has its own CAS-composition tests and the index DDL needs a live query
    service, so both are stubbed for every test that drives `sync_codebase`."""
    from sync_fakes import FakeIndexManager, FakeStats

    from cbcodesearch.pipeline import sync as sync_module

    monkeypatch.setattr(sync_module, "StatsStore", FakeStats)
    monkeypatch.setattr(sync_module, "IndexManager", FakeIndexManager)
    FakeIndexManager.reset()
    FakeStats.reset()
    return FakeIndexManager
