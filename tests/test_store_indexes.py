"""Vector index DDL, the build lifecycle and the servability guard (spec §4.7, step 5.1).

Most of this is testable without a cluster: the decisions are in the *statements* and the
state machine around them. What gets created, that one `BUILD INDEX` covers all of it, that a
second process waits rather than building again, and that a plan without the expected index
is refused. A live run cannot show these quickly: a build that created two indexes in two
passes still ends up online.

The fakes cannot show whether the engine accepts the DDL or the plan really names the index,
so the live tests at the bottom cover the two hazards Phase 0 identified: a real build on a
loaded collection, and a deliberately wrong field name caught by the plan assertion rather
than answered with a full scan (P-INV-24).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from cbcodesearch.config import Settings
from cbcodesearch.store import keys as k
from cbcodesearch.store.indexes import (
    ALL_INDEXES,
    DENSE_INDEX,
    NPROBES,
    ONLINE,
    PRIMARY_INDEX,
    SPARSE_INDEX,
    IndexBuildFailed,
    IndexManager,
    IndexMissing,
    IndexNotServable,
    Servability,
    build_ddl,
    dense_arm,
    dense_ddl,
    primary_ddl,
    sparse_arm,
    sparse_ddl,
)

KS = "`cbcodesearch`.`_default`.`code_x`"


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    return Settings(**kw)


# -- the statements ---------------------------------------------------------------------


def test_the_dense_ddl_defers_its_build_and_declares_its_dimension():
    statement = dense_ddl(KS, 768)
    assert statement.startswith(f"CREATE VECTOR INDEX {DENSE_INDEX} IF NOT EXISTS ON {KS}")
    assert "(dense_vector VECTOR)" in statement
    assert '"dimension": 768' in statement
    assert '"similarity": "COSINE"' in statement
    assert '"defer_build": true' in statement


def test_the_sparse_ddl_names_the_sparse_key_and_fixes_dot_similarity():
    statement = sparse_ddl(KS)
    assert "(sparse_vector SPARSE VECTOR)" in statement
    assert '"similarity": "DOT"' in statement
    assert '"defer_build": true' in statement
    assert "dimension" not in statement  # a sparse index has no declared dimension


@pytest.mark.parametrize("statement", [dense_ddl(KS, 4), sparse_ddl(KS)])
def test_both_vector_indexes_include_every_filterable_field(statement):
    """P-INV-27: without INCLUDE a filtered search returns zero rows and no error, and
    adding a column later costs a rebuild, so this is correctness, not tuning."""
    assert "INCLUDE (relativePath, fileExtension)" in statement


def test_the_primary_index_is_named_so_it_can_join_the_one_build():
    assert primary_ddl(KS).startswith(f"CREATE PRIMARY INDEX {PRIMARY_INDEX} IF NOT EXISTS")
    assert '"defer_build": true' in primary_ddl(KS)


def test_one_build_statement_names_every_index():
    """P-INV-4: one BUILD means the collection is scanned once, not once per index."""
    assert build_ddl(KS, list(ALL_INDEXES)) == \
        f"BUILD INDEX ON {KS}(ix_primary, ix_dense, ix_sparse)"


def test_an_arm_projects_only_the_id():
    """P9: with the RRF scorer the arm's score is never read, so a covering plan and fat
    rows buy nothing; the documents come back over KV."""
    for arm in (dense_arm(KS, vector="$qv", limit=50),
                sparse_arm(KS, vector="$sq", limit=50)):
        assert 'SELECT RAW {"id": META(' in arm
        assert "content" not in arm
        assert "relativePath" not in arm


def test_an_arm_passes_topnscan_equal_to_its_limit():
    """P-INV-23: the server's default topNScan grows sub-linearly with the limit, so a
    deep arm is silently starved unless it asks for its own depth."""
    assert dense_arm(KS, vector="cqv", limit=500).endswith(
        f'APPROX_VECTOR_DISTANCE(d.dense_vector, cqv, "COSINE", {NPROBES}, true, 500) '
        f"ASC LIMIT 500")
    assert sparse_arm(KS, vector="csq", limit=500).endswith(
        f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, csq, {NPROBES}, 500) ASC LIMIT 500")


def test_an_arm_names_its_query_vector_rather_than_inlining_it():
    arm = dense_arm(KS, vector="cqv", limit=10)
    assert "cqv" in arm
    assert "0.0" not in arm and "[" not in arm


def test_an_arm_carries_a_filter_before_the_order_by():
    arm = dense_arm(KS, vector="$qv", limit=10, where="d.relativePath LIKE 'src/%'")
    assert " WHERE d.relativePath LIKE 'src/%' ORDER BY " in arm


# -- the fakes --------------------------------------------------------------------------


class FakeKV:
    """Enough of a KV collection for the DDL lease: insert-or-conflict, get, remove."""

    def __init__(self) -> None:
        self.documents: dict[str, dict] = {}

    async def insert(self, key, document, *args, **kwargs):
        from couchbase.exceptions import DocumentExistsException
        if key in self.documents:
            raise DocumentExistsException()
        self.documents[key] = document
        return SimpleNamespace(cas=1)

    async def get(self, key, *args, **kwargs):
        from couchbase.exceptions import DocumentNotFoundException
        if key not in self.documents:
            raise DocumentNotFoundException()
        return SimpleNamespace(content_as={dict: self.documents[key]})

    async def replace(self, key, document, *args, **kwargs):
        self.documents[key] = document
        return SimpleNamespace(cas=1)

    async def remove(self, key, *args, **kwargs):
        self.documents.pop(key, None)


class FakeStore:
    """A query service that remembers index states.

    `build_polls` is how many `system:indexes` reads a build takes to finish, which is what
    makes "wait for online" a real wait rather than a straight line.
    """

    def __init__(self, states: dict[str, str] | None = None, *, build_polls: int = 1,
                 build_error: Exception | None = None) -> None:
        self.settings = settings()
        self.statements: list[str] = []
        self.states: dict[str, str] = dict(states or {})
        self.kv = FakeKV()
        self.build_polls = build_polls
        self.build_error = build_error
        self.explain_plan: list | None = None
        self._pending: list[str] = []

    def keyspace(self, name: str) -> str:
        return f"`cbcodesearch`.`_default`.`{name}`"

    async def collection(self, name: str):
        return self.kv

    async def query(self, statement: str, **options):
        self.statements.append(statement)
        if statement.startswith("SELECT name, state FROM system:indexes"):
            if self._pending:
                self.build_polls -= 1
                if self.build_polls <= 0:
                    for name in self._pending:
                        self.states[name] = ONLINE
                    self._pending = []
            return [{"name": name, "state": state} for name, state in self.states.items()]
        if statement.startswith("EXPLAIN"):
            return self.explain_plan if self.explain_plan is not None \
                else plan_using(DENSE_INDEX if "dense_vector" in statement else SPARSE_INDEX)
        if statement.startswith("CREATE"):
            self.states[statement.split()[3]] = "deferred"
            return []
        if statement.startswith("BUILD INDEX"):
            if self.build_error is not None:
                raise self.build_error
            self._pending += [name.strip()
                              for name in statement.split("(", 1)[1].rstrip(")").split(",")]
            for name in self._pending:
                self.states[name] = "building"
            return []
        if statement.startswith("DROP INDEX"):
            self.states.pop(statement.split()[2], None)
            return []
        raise AssertionError(f"unexpected statement: {statement}")

    def ddl(self) -> list[str]:
        return [s for s in self.statements
                if s.startswith(("CREATE", "BUILD", "DROP"))]


def plan_using(index: str) -> list:
    return [{"plan": {"~children": [{"#operator": "IndexScan3", "index": index}]}}]


def online() -> dict[str, str]:
    return {name: ONLINE for name in ALL_INDEXES}


def manager(store: FakeStore) -> IndexManager:
    return IndexManager(store, "code_x", codebase_path="/repo")


@pytest.fixture(autouse=True)
def _quick_polls(monkeypatch):
    """The shipped poll interval is a second; a unit test on a fake state machine should not
    wait that long. Every `ensure` below also passes a short timeout, so a lifecycle bug that
    never reaches online fails in a moment rather than in half an hour."""
    monkeypatch.setattr("cbcodesearch.store.indexes.BUILD_POLL_SECONDS", 0.01)


# -- state and lifecycle ----------------------------------------------------------------


async def test_states_are_read_for_this_collection_only():
    store = FakeStore({DENSE_INDEX: ONLINE, SPARSE_INDEX: "building"})
    assert await manager(store).states() == {DENSE_INDEX: ONLINE, SPARSE_INDEX: "building"}
    assert "keyspace_id = $collection" in store.statements[0]


async def test_ensure_creates_everything_deferred_then_builds_once():
    store = FakeStore()
    outcome = await manager(store).ensure(dimension=768, timeout=5)

    creates = [s for s in store.ddl() if s.startswith("CREATE")]
    builds = [s for s in store.ddl() if s.startswith("BUILD")]
    assert len(creates) == 3 and all('"defer_build": true' in s for s in creates)
    assert len(builds) == 1
    assert set(outcome.created) == set(ALL_INDEXES)
    assert outcome.online


async def test_a_create_outrunning_the_query_service_is_retried_not_fatal(monkeypatch):
    """Collection creation propagates per service (P-INV-7): KV sees it before the query
    service, so a CREATE fired straight after `create_collection` can be refused with
    12003 "Keyspace not found in CB datastore". Measured live: it failed one run outright
    and left the DDL race's loser waiting out its whole build timeout for indexes whose
    CREATE had died. The CREATE retries until the keyspace appears."""
    from couchbase.exceptions import KeyspaceNotFoundException

    monkeypatch.setattr("cbcodesearch.store.indexes.KEYSPACE_POLL_SECONDS", 0.01)

    class LaggingStore(FakeStore):
        def __init__(self, *, lag: int):
            super().__init__()
            self.lag = lag
            self.refused = 0

        async def query(self, statement: str, **options):
            if statement.startswith("CREATE") and self.lag > 0:
                self.lag -= 1
                self.refused += 1
                raise KeyspaceNotFoundException()
            return await super().query(statement, **options)

    store = LaggingStore(lag=2)
    outcome = await manager(store).ensure(dimension=768, timeout=5)

    assert store.refused == 2
    assert set(outcome.created) == set(ALL_INDEXES)
    assert outcome.online


async def test_a_keyspace_that_never_appears_still_fails_in_bounded_time(monkeypatch):
    """The retry covers a propagation window, not a missing keyspace: one that genuinely
    does not exist (dropped from under us) must still surface as the error it is."""
    from couchbase.exceptions import KeyspaceNotFoundException

    monkeypatch.setattr("cbcodesearch.store.indexes.KEYSPACE_POLL_SECONDS", 0.01)
    monkeypatch.setattr("cbcodesearch.store.indexes.KEYSPACE_PROPAGATION_TIMEOUT", 0.05)

    class GoneStore(FakeStore):
        async def query(self, statement: str, **options):
            if statement.startswith("CREATE"):
                raise KeyspaceNotFoundException()
            return await super().query(statement, **options)

    with pytest.raises(KeyspaceNotFoundException):
        await manager(GoneStore()).ensure(dimension=768, timeout=5)


async def test_ensure_on_an_already_built_collection_touches_nothing():
    """The common case (every re-index of an indexed codebase) must cost one query."""
    store = FakeStore(online())
    outcome = await manager(store).ensure(dimension=768, timeout=5)

    assert store.ddl() == []
    assert outcome.created == () and outcome.built == ()
    assert len(store.statements) == 1


async def test_ensure_builds_only_what_is_not_online():
    store = FakeStore({PRIMARY_INDEX: ONLINE, DENSE_INDEX: ONLINE})
    await manager(store).ensure(dimension=768, timeout=5)

    creates = [s for s in store.ddl() if s.startswith("CREATE")]
    builds = [s for s in store.ddl() if s.startswith("BUILD")]
    assert len(creates) == 1 and SPARSE_INDEX in creates[0]
    assert builds == [build_ddl(store.keyspace("code_x"), [SPARSE_INDEX])]


async def test_ensure_waits_for_the_build_instead_of_returning_deferred():
    store = FakeStore(build_polls=3)
    outcome = await manager(store).ensure(dimension=4, timeout=5)
    assert outcome.online


async def test_ensure_holds_the_ddl_lease_while_it_builds():
    store = FakeStore()
    held: list[str] = []
    original = FakeKV.insert

    async def watching(self, key, document, *args, **kwargs):
        held.append(key)
        return await original(self, key, document, *args, **kwargs)

    FakeKV.insert = watching
    try:
        await manager(store).ensure(dimension=4, timeout=5)
    finally:
        FakeKV.insert = original
    assert held == [k.DDL_LEASE_KEY]
    assert store.kv.documents == {}  # released on the way out


async def test_a_second_process_waits_for_the_builder_rather_than_building_again():
    """Several servers reaching an unindexed codebase at once is the expected case (P6);
    two BUILD statements over one collection is not."""
    store = FakeStore(build_polls=2)
    store.kv.documents[k.DDL_LEASE_KEY] = {"type": "lease", "holder": "someone-else"}

    async def finish_the_build():
        await asyncio.sleep(0.05)
        store.states.update(online())

    _, outcome = await asyncio.gather(finish_the_build(),
                                      manager(store).ensure(dimension=4, timeout=5))
    assert outcome.waited_for_other
    assert outcome.online
    assert store.ddl() == []


async def test_a_build_that_never_comes_online_fails_with_what_the_server_said():
    """A refused BUILD is not raised immediately (an index already building refuses one too),
    so the error has to survive the wait and be reported when the wait gives up."""
    store = FakeStore(build_error=RuntimeError("index has no documents to build"))
    with pytest.raises(IndexBuildFailed) as raised:
        await manager(store).ensure(dimension=4, timeout=0.0)
    assert "no documents to build" in str(raised.value)
    assert "code_x" in str(raised.value)


async def test_rebuild_drops_and_recreates_inside_one_lease():
    store = FakeStore(online())
    await manager(store).rebuild(dimension=768, timeout=5)

    kinds = [s.split()[0] for s in store.ddl()]
    assert kinds == ["DROP", "DROP", "DROP", "CREATE", "CREATE", "CREATE", "BUILD"]
    assert store.kv.documents == {}


async def test_drop_leaves_nothing_verified():
    """A dropped index invalidates this process's plan assertions: the next search must
    EXPLAIN again rather than trust a cache describing an index that no longer exists."""
    from cbcodesearch.store.indexes import _VERIFIED

    store = FakeStore(online())
    owner = manager(store)
    await owner.verify_arm(DENSE_INDEX, dimension=4)
    assert ("code_x", DENSE_INDEX) in _VERIFIED
    await owner.drop()
    assert not [entry for entry in _VERIFIED if entry[0] == "code_x"]


# -- the servability guard (P-INV-24) ----------------------------------------------------


async def test_a_plan_that_uses_the_index_is_accepted():
    store = FakeStore(online())
    await manager(store).verify_arm(DENSE_INDEX, dimension=4)
    assert any(s.startswith("EXPLAIN") for s in store.statements)


async def test_a_primary_scan_in_the_plan_is_refused():
    store = FakeStore(online())
    store.explain_plan = [{"plan": {"#operator": "PrimaryScan3", "index": "#primary"}}]
    with pytest.raises(IndexNotServable) as raised:
        await manager(store).verify_arm(DENSE_INDEX, dimension=4)
    assert "PrimaryScan" in str(raised.value)


async def test_a_plan_without_the_expected_index_is_refused():
    store = FakeStore(online())
    store.explain_plan = plan_using("ix_something_else")
    with pytest.raises(IndexNotServable) as raised:
        await manager(store).verify_arm(SPARSE_INDEX, dimension=4)
    assert SPARSE_INDEX in str(raised.value)


async def test_each_arm_is_explained_once_per_process():
    store = FakeStore(online())
    owner = manager(store)
    for _ in range(3):
        await owner.servability(dimension=4)
    assert len([s for s in store.statements if s.startswith("EXPLAIN")]) == 2


async def test_servability_reports_one_online_arm_as_degraded_not_broken():
    store = FakeStore({PRIMARY_INDEX: ONLINE, DENSE_INDEX: ONLINE, SPARSE_INDEX: "building"})
    servable = await manager(store).servability(dimension=4)
    assert servable.dense and not servable.sparse
    assert not servable.fusable
    assert servable.require() is servable  # one arm is a search, not an error


async def test_no_online_arm_is_an_actionable_error_naming_the_codebase():
    store = FakeStore({PRIMARY_INDEX: ONLINE})
    servable = await manager(store).servability(dimension=4)
    with pytest.raises(IndexMissing) as raised:
        servable.require()
    message = str(raised.value)
    assert "code_x" in message and "cbcodesearch index /repo" in message
    assert "ix_dense: absent" in message and "ix_sparse: absent" in message


def test_a_build_in_progress_says_so_instead_of_telling_you_to_index_again():
    message = str(IndexMissing("code_x", {DENSE_INDEX: "building"}, "/repo"))
    assert "in progress" in message
    assert "cbcodesearch index" not in message


def test_servability_of_nothing_is_not_fusable():
    empty = Servability("code_x", frozenset(), {})
    assert not empty.dense and not empty.sparse and not empty.fusable


# -- live -------------------------------------------------------------------------------


@pytest.fixture
async def loaded(store, temp_collection_name):
    """A collection with real vectors in it. BHIVE trains on data (P-INV-3), so there is
    no such thing as a useful index test over an empty collection."""
    import random

    await store.create_collection(temp_collection_name)
    documents = {}
    for i in range(200):
        random.seed(i)
        documents[f"c::{i:04d}"] = {
            "type": "chunk", "relativePath": f"pkg{i % 5}/file{i}.go",
            "fileExtension": ".go", "startLine": 1, "endLine": 9, "content": f"chunk {i}",
            "contentHash": f"{i:064x}", "language": "go",
            "dense_vector": [random.random() for _ in range(8)],
            "sparse_vector": [[i % 97, (i * 7) % 97], [1.5, 2.5]],
        }
    result = await store.insert_many(temp_collection_name, documents)
    result.raise_for_failures()
    return temp_collection_name


async def test_live_indexes_build_and_serve_both_arms(store, loaded):
    owner = IndexManager(store, loaded, codebase_path="/repo")
    outcome = await owner.ensure(dimension=8, timeout=300)

    assert outcome.online, outcome.states
    assert set(outcome.built) == set(ALL_INDEXES)
    # The guard's real question, asked against a real plan: are these arms actually
    # served by the indexes we just built?
    servable = await owner.servability(dimension=8)
    assert servable.fusable, servable.states

    again = await IndexManager(store, loaded).ensure(dimension=8)
    assert again.created == () and again.built == ()


async def test_live_a_wrong_field_is_caught_by_the_plan_not_by_the_rows(store, loaded):
    """P-INV-24, the whole reason this guard exists: the sparse function over the dense
    field is *accepted*, returns null distances with system documents first, and quietly
    becomes a full scan. Only the plan says so."""
    owner = IndexManager(store, loaded)
    await owner.ensure(dimension=8, timeout=300)
    keyspace = store.keyspace(loaded)

    wrong = (f'SELECT RAW {{"id": META(s).id}} FROM {keyspace} AS s '
             f"ORDER BY SPARSE_VECTOR_DISTANCE(s.dense_vector, $sq, 8, 5) ASC LIMIT 5")
    rows = await store.query(wrong, named_parameters={"sq": [[1], [1.0]]})
    assert rows, "the wrong-field query is expected to answer, wrongly"

    with pytest.raises(IndexNotServable):
        await owner.verify_plan(wrong, expect=SPARSE_INDEX,
                                parameters={"sq": [[1], [1.0]]})


async def test_live_a_missing_index_is_reported_before_any_query_runs(store,
                                                                      temp_collection_name):
    await store.create_collection(temp_collection_name)
    servable = await IndexManager(store, temp_collection_name,
                                  codebase_path="/repo").servability(dimension=8)
    with pytest.raises(IndexMissing):
        servable.require()


async def test_live_rebuild_keeps_the_documents(store, loaded):
    owner = IndexManager(store, loaded)
    await owner.ensure(dimension=8, timeout=300)
    before = await store.get_many(loaded, ["c::0001"])

    outcome = await owner.rebuild(dimension=8, timeout=300)
    assert outcome.online
    assert await store.get_many(loaded, ["c::0001"]) == before
