"""The hybrid search path (spec §4.8, §8.7, step 5.2).

The fake is a query service, not a mock of `search()`'s collaborators: it answers
`system:indexes`, `EXPLAIN` and the fusion statement, so the real `IndexManager`,
servability guard and statement builder all run. These tests therefore fail when the
*statement* is wrong, the one place a search can be wrong unnoticed: a fused query over a
starved arm still returns ten plausible rows.

The live tests at the bottom run against the corpora the Phase 4 pipeline loaded: a fake
cannot answer whether the engine accepts the CTE form or whether the results are any good.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cbcodesearch.config import Settings
from cbcodesearch.embed.ollama import ModelInfo, Prefixes
from cbcodesearch.search.hybrid import (
    MAX_FETCH,
    MAX_LIMIT,
    OVERFETCH,
    RRF_PENALTY,
    SearchError,
    SearchHit,
    collapse_overlaps,
    filter_clause,
    fusion_statement,
    like_escape,
    like_prefix,
    local_rrf,
    parse_filter,
    resolve_codebase,
    resolve_indexed_path,
    resolve_search_target,
    search,
    single_arm_statement,
    snippet_of,
)
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import NotIndexed
from cbcodesearch.store.indexes import ALL_INDEXES, DENSE_INDEX, ONLINE, SPARSE_INDEX
from cbcodesearch.store.schema import Meta

pytestmark = pytest.mark.usefixtures("_no_machine_variance")

#: Captured before anything patches it: the live tests need the *real* machine identity,
#: because the collection they look for was named with it.
REAL_MACHINE_IDENTITY = k.machine_identity


@pytest.fixture
def _no_machine_variance(monkeypatch):
    monkeypatch.setattr("cbcodesearch.store.keys.machine_identity", lambda: "test-machine")


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    return Settings(**kw)


class FakeEmbedder:
    def __init__(self, dimension: int = 4):
        self.info = ModelInfo("fake-model", dimension, 2048, Prefixes("doc: ", "qry: "))
        self.queries: list[str] = []

    async def embed_query(self, text: str):
        self.queries.append(text)
        return [0.5] * self.info.dimension


class FakeKV:
    def __init__(self, documents):
        self.documents = documents

    async def get(self, key, *args, **kwargs):
        from couchbase.exceptions import DocumentNotFoundException
        if key not in self.documents:
            raise DocumentNotFoundException()
        return SimpleNamespace(content_as={dict: self.documents[key]}, cas=1)


QUERY = "compact the log"


def df_for(text: str, count: int = 3) -> dict[str, int]:
    """A corpus df that has actually seen this query's terms.

    Keyed by sparse *dimension*, as `__stats__` stores it (P18), which is why this helper
    exists rather than a hand-written dict: a df of invented keys silently encodes to an
    empty query vector, the search degrades to dense alone, and every assertion about
    fusion quietly stops testing anything.
    """
    from cbcodesearch.sparse.bm25 import encode_tokens
    from cbcodesearch.sparse.tokenizer import tokenize

    return {str(index): count for index in encode_tokens(tokenize(text)).indices}


def chunk_document(index: int, path: str = "storage/lss.go", start: int = 1,
                   content: str = "func Compact() {}") -> dict:
    return {"type": "chunk", "relativePath": path, "startLine": start,
            "endLine": start + 5, "content": content, "contentHash": f"{index:064x}",
            "language": "go", "fileExtension": ".go"}


class FakeStore:
    """A query service that answers index states, EXPLAIN, and the search itself."""

    def __init__(self, *, rows=None, documents=None, states=None, stats=None,
                 exists: bool = True, sync_at: str = "2026-09-01T10:00:00.000Z"):
        self.settings = settings()
        self.exists = exists
        self.states = states if states is not None else {n: ONLINE for n in ALL_INDEXES}
        self.rows = rows if rows is not None else [
            {"id": "c::a", "score": 0.033}, {"id": "c::b", "score": 0.016}]
        self.documents = documents if documents is not None else {
            "c::a": chunk_document(1), "c::b": chunk_document(2, "storage/tuner.go")}
        self.system = {
            k.STATS_KEY: {"type": "stats", "documentCount": 100,
                          "df": stats if stats is not None else df_for(QUERY)},
            k.SYNC_KEY: {"type": "sync", "lastSyncAt": sync_at},
        }
        self.statements: list[tuple[str, dict]] = []
        self.explained: list[str] = []
        self.hydrated: list[list[str]] = []

    def keyspace(self, name: str) -> str:
        return f"`cbcodesearch`.`_default`.`{name}`"

    async def collection_exists(self, name, *, use_cache: bool = True) -> bool:
        return self.exists

    async def collection(self, name):
        return FakeKV(self.system)

    async def require_compatible_meta(self, collection, codebase_path, dimension=None):
        return Meta.from_settings(self.settings, codebase_path, dimension, "test")

    async def get_many(self, collection, keys, concurrency=32):
        keys = list(keys)
        self.hydrated.append(keys)
        source = {**self.documents, **self.system}
        return {key: source[key] for key in keys if key in source}

    async def query(self, statement: str, **options):
        parameters = options.get("named_parameters") or {}
        if statement.startswith("SELECT name, state FROM system:indexes"):
            return [{"name": n, "state": s} for n, s in self.states.items()]
        if statement.startswith("EXPLAIN"):
            self.explained.append(statement)
            named = [n for n in (DENSE_INDEX, SPARSE_INDEX)
                     if (n == DENSE_INDEX and "dense_vector" in statement)
                     or (n == SPARSE_INDEX and "sparse_vector" in statement)]
            return [{"plan": {"~children": [{"#operator": "IndexScan3", "index": n}
                                            for n in named]}}]
        self.statements.append((statement, parameters))
        if isinstance(self.rows, dict):
            # Client fusion runs the arms separately, so the fake answers each by leg.
            return list(self.rows["dense" if "dense_vector" in statement else "sparse"])
        return list(self.rows)

    @property
    def executed(self) -> str:
        assert len(self.statements) == 1, self.statements
        return self.statements[0][0]

    @property
    def parameters(self) -> dict:
        return self.statements[0][1]


async def run(tmp_path, **kwargs):
    store = kwargs.pop("store", None) or FakeStore()
    embedder = kwargs.pop("embedder", None) or FakeEmbedder()
    configured = kwargs.pop("settings", None) or settings()
    result = await search(kwargs.pop("query", QUERY), root=tmp_path,
                          settings=configured, store=store, embedder=embedder, **kwargs)
    return result, store


# -- the statement ----------------------------------------------------------------------

KS = "`cbcodesearch`.`_default`.`code_x`"


def test_the_query_vectors_are_bound_by_a_cte_and_never_inlined():
    """P-INV-25: parameters are invisible inside fusion arms and an arm-level LET is
    rejected, so the CTE is the only sanctioned form; inlining cost 2.7x."""
    statement = fusion_statement(KS, limit=15, arm_k=100, weight_dense=1.0,
                                 weight_sparse=1.0)
    assert statement.startswith("WITH cqv AS ($qv), csq AS ($sq) ")
    assert "cqv" in statement and "csq" in statement
    assert "$qv" not in statement.split("SELECT f.*")[1]
    assert len(statement) < 1000  # the inlined form was 17,672 characters


def test_the_fusion_options_ask_for_rank_fusion_at_the_configured_weights():
    """P-INV-19: dense cosine distance and negated BM25 dot are incomparable scales, and
    the score-based scorers mangle negative distances, which is all our sparse arm has."""
    statement = fusion_statement(KS, limit=15, arm_k=100, weight_dense=2.0,
                                 weight_sparse=0.5)
    options = json.loads(statement.split("RECIPROCAL_FUSION(", 1)[1].split(", (SELECT")[0])
    assert options["scorer"] == "rrf"
    assert options["limit"] == 15
    assert options["args"] == [{"weight": 2.0, "penalty": RRF_PENALTY},
                               {"weight": 0.5, "penalty": RRF_PENALTY}]


def test_both_arms_are_subqueries_of_the_fusion():
    statement = fusion_statement(KS, limit=15, arm_k=100, weight_dense=1.0,
                                 weight_sparse=1.0)
    assert "(SELECT RAW {\"id\": META(d).id}" in statement
    assert "(SELECT RAW {\"id\": META(s).id}" in statement
    assert statement.endswith(") AS f")


def test_a_single_arm_statement_is_the_arm_itself():
    """Fusing one list is the identity, so a degraded search has nothing to fuse."""
    statement = single_arm_statement(KS, index=SPARSE_INDEX, limit=20)
    assert "RECIPROCAL_FUSION" not in statement
    assert "$sq" in statement


# -- what search() sends ------------------------------------------------------------------


async def test_a_search_fuses_both_arms_on_the_server(tmp_path):
    result, store = await run(tmp_path)

    assert "RECIPROCAL_FUSION" in store.executed
    assert result.arms == (DENSE_INDEX, SPARSE_INDEX)
    assert result.fusion == "server"
    assert not result.degraded


async def test_the_arms_are_asked_for_arm_k_and_the_fusion_for_limit_plus_overfetch(tmp_path):
    """Overfetch is not a tuning knob: insert-before-delete means a fused id can name a
    document that no longer exists, and without the surplus the search returns short."""
    configured = settings(CBCODESEARCH_ARM_LIMIT=10)
    _, store = await run(tmp_path, limit=10, settings=configured)

    options = json.loads(store.executed.split("RECIPROCAL_FUSION(", 1)[1]
                         .split(", (SELECT")[0])
    assert options["limit"] == 10 + OVERFETCH
    assert store.executed.count("LIMIT 100") == 2  # arm_k = 10 * 10
    # P-INV-23: an arm that does not pass topNScan >= its own limit is silently starved,
    # and CBCODESEARCH_ARM_LIMIT (the recall dial) becomes a no-op.
    assert '"COSINE", 8, true, 100) ASC' in store.executed
    assert "s.sparse_vector, csq, 8, 100) ASC" in store.executed


async def test_both_query_vectors_are_sent_as_parameters(tmp_path):
    _, store = await run(tmp_path)
    assert sorted(store.parameters) == ["qv", "sq"]
    assert len(store.parameters["qv"]) == 4
    assert len(store.parameters["sq"]) == 2  # [[indices], [values]]


async def test_a_limit_below_one_is_refused_before_the_engine_sees_it(tmp_path):
    """The engine validates it too, but buries the message inside a generic 5010
    "Error evaluating ExpressionScan" (findings 0.10)."""
    with pytest.raises(SearchError) as raised:
        await run(tmp_path, limit=0)
    assert "at least 1" in str(raised.value)


async def test_an_absurd_limit_is_capped(tmp_path):
    _, store = await run(tmp_path, limit=10_000)
    options = json.loads(store.executed.split("RECIPROCAL_FUSION(", 1)[1]
                         .split(", (SELECT")[0])
    assert options["limit"] == MAX_LIMIT + OVERFETCH


async def test_the_statement_that_runs_is_the_statement_that_was_explained(tmp_path):
    """P-INV-24: asserting on the arms standalone would not catch a fusion statement
    that plans differently, and a wrong plan answers rather than failing."""
    _, store = await run(tmp_path)
    assert store.explained == ["EXPLAIN " + store.executed]


async def test_the_plan_is_explained_once_per_process_not_once_per_search(tmp_path):
    store = FakeStore()
    embedder = FakeEmbedder()
    configured = settings()
    for _ in range(3):
        await search(QUERY, root=tmp_path, settings=configured, store=store,
                     embedder=embedder)
    assert len(store.explained) == 1


# -- degradation ---------------------------------------------------------------------------


async def test_one_servable_index_is_a_degraded_search_not_a_failure(tmp_path):
    store = FakeStore(states={"ix_primary": ONLINE, DENSE_INDEX: ONLINE,
                              SPARSE_INDEX: "building"},
                      rows=[{"id": "c::a"}, {"id": "c::b"}])
    result, store = await run(tmp_path, store=store)

    assert "RECIPROCAL_FUSION" not in store.executed
    assert result.arms == (DENSE_INDEX,)
    assert result.degraded
    assert "sq" not in store.parameters


async def test_a_degraded_search_is_scored_on_the_fusion_scale(tmp_path):
    """So a caller comparing two searches is not comparing an RRF score with a cosine
    distance; the numbers are exactly what fusing one list would have produced."""
    store = FakeStore(states={"ix_primary": ONLINE, DENSE_INDEX: ONLINE},
                      rows=[{"id": "c::a"}, {"id": "c::b"}])
    result, _ = await run(tmp_path, store=store)
    assert [hit.score for hit in result.hits] == [1 / RRF_PENALTY, 1 / (RRF_PENALTY + 1)]


async def test_a_query_of_terms_the_corpus_has_never_seen_runs_dense_alone(tmp_path):
    """An empty sparse vector matches nothing, so sending it would silently halve the
    search rather than fail it."""
    store = FakeStore(stats={}, rows=[{"id": "c::a"}])
    result, store = await run(tmp_path, store=store)
    assert result.arms == (DENSE_INDEX,)
    assert "sparse_vector" not in store.executed


async def test_an_unindexed_codebase_says_so(tmp_path):
    with pytest.raises(NotIndexed):
        await run(tmp_path, store=FakeStore(exists=False))


async def test_no_servable_index_is_an_error_rather_than_a_full_scan(tmp_path):
    """P-INV-6: without a servable index the query service silently does a primary scan:
    system documents first, minutes on a real corpus."""
    from cbcodesearch.store.indexes import IndexMissing

    with pytest.raises(IndexMissing):
        await run(tmp_path, store=FakeStore(states={"ix_primary": ONLINE}))


# -- adaptive nprobes (step 5.5) --------------------------------------------------------


def test_nprobes_tracks_the_corpus_centroid_count():
    """BHIVE trains ~one centroid per thousand vectors (P-INV-5), and a fixed nprobes=8
    was exhaustive on every small corpus while losing 0.039 dense MRR on 24k chunks."""
    from cbcodesearch.store.indexes import adaptive_nprobes

    assert adaptive_nprobes(0) == 8
    assert adaptive_nprobes(4_201) == 8       # plasma: fewer centroids than the floor
    assert adaptive_nprobes(24_370) == 25     # kv_engine: one probe per centroid
    assert adaptive_nprobes(1_000_000) == 64  # capped until Phase 8 measures deeper


async def test_the_arms_probe_as_many_cells_as_the_corpus_has_centroids(tmp_path):
    store = FakeStore()
    store.system[k.STATS_KEY]["documentCount"] = 24_370
    _, store = await run(tmp_path, store=store)
    assert '"COSINE", 25, true' in store.executed
    assert "sparse_vector, csq, 25," in store.executed


# -- filters (step 5.4) ----------------------------------------------------------------------


def test_a_subtree_becomes_a_sargable_like_inside_the_arm():
    clause = filter_clause("d", subtree="packages/core/")
    assert clause == "d.relativePath LIKE 'packages/core/%' ESCAPE '!'"


def test_like_wildcards_in_a_real_path_are_escaped():
    """`_` is a LIKE wildcard and a completely ordinary path character
    (`cmd/plasma_dump/`); unescaped it quietly widens the filter to any character."""
    assert like_prefix("cmd/plasma_dump/") == "cmd/plasma!_dump/%"
    assert like_prefix("a%b") == "a!%b%"
    assert like_prefix("a!b") == "a!!b%"


def test_a_quote_in_a_filter_value_stays_inside_the_literal():
    """Filters are inlined because parameters are invisible inside fusion arms
    (P-INV-25), so the quoting is load-bearing, not hygiene."""
    clause = filter_clause("d", subtree="pkg'; DROP COLLECTION x; --/")
    assert "''" in clause
    assert clause.count("'") % 2 == 0  # every quote opened is closed


def test_include_extensions_are_deduplicated_and_sorted():
    clause = filter_clause("s", include=parse_filter([".md", ".go", ".GO", ""]))
    assert clause == "s.fileExtension IN ['.go', '.md']"


def test_a_dotless_include_entry_is_a_path_pattern_not_an_extension():
    """One grammar for both sides: only a leading dot means an extension, so `go` is a
    path substring and never reaches SQL."""
    parsed = parse_filter(["go"])
    assert parsed.paths == ("go",) and parsed.extensions == ()
    assert filter_clause("s", include=parsed) == ""


def test_prefix_and_extensions_combine_with_and():
    clause = filter_clause("d", subtree="src/", include=parse_filter([".ts"]))
    assert clause == ("d.relativePath LIKE 'src/%' ESCAPE '!' "
                      "AND d.fileExtension IN ['.ts']")


def test_no_filters_is_no_clause():
    assert filter_clause("d") == ""


def test_a_leading_slash_or_dot_slash_is_stripped_from_the_prefix():
    """Stored paths are root-relative; an absolute-looking prefix would match nothing,
    silently."""
    assert "LIKE 'src/%'" in filter_clause("d", subtree="/src/")
    assert "LIKE 'src/%'" in filter_clause("d", subtree="./src/")


def test_the_fused_statement_filters_inside_both_arms():
    """P-INV-27 territory: the filter has to ride the ANN scan of each arm; there is no
    post-filter position in a fusion statement that would not starve the result."""
    statement = fusion_statement(KS, limit=15, arm_k=100, weight_dense=1.0,
                                 weight_sparse=1.0, subtree="docs/",
                                 include=parse_filter([".md"]))
    assert statement.count("LIKE 'docs/%' ESCAPE '!'") == 2
    assert statement.count("IN ['.md']") == 2
    assert "WHERE d.relativePath" in statement and "WHERE s.relativePath" in statement


async def test_a_filtered_search_sends_the_filter_and_verifies_its_own_shape(tmp_path):
    store = FakeStore()
    embedder = FakeEmbedder()
    configured = settings()
    await search(QUERY, root=tmp_path, settings=configured, store=store,
                 embedder=embedder)
    await search(QUERY, root=tmp_path, settings=configured, store=store,
                 embedder=embedder, subtree="docs/")

    unfiltered, filtered = (statement for statement, _ in store.statements)
    assert "LIKE" not in unfiltered
    assert "LIKE 'docs/%' ESCAPE '!'" in filtered
    # A filtered statement plans differently, so it is its own entry in the plan cache.
    assert len(store.explained) == 2


async def test_client_fusion_filters_both_arms_too(tmp_path):
    store = FakeStore(rows=client_rows(), documents=client_documents())
    await run(tmp_path, store=store, settings=settings(CBCODESEARCH_FUSION="client"),
              include=(".go",))
    statements = [statement for statement, _ in store.statements]
    assert len(statements) == 2
    assert all("fileExtension IN ['.go']" in statement for statement in statements)


# -- include and exclude filters (step 7.0e) ------------------------------------------------------------------


def test_an_entry_starting_with_a_dot_is_an_extension():
    parsed = parse_filter([".md"])
    assert parsed.extensions == (".md",) and parsed.paths == ()


def test_anything_else_is_a_path_pattern():
    parsed = parse_filter(["_test.go", "vendor/"])
    assert parsed.paths == ("_test.go", "vendor/") and parsed.extensions == ()


def test_the_glob_spelling_an_agent_reaches_for_first_works():
    """`*_test.go` is what an agent writes; it must mean the same as `_test.go`."""
    assert parse_filter(["*_test.go"]).paths == parse_filter(["_test.go"]).paths


def test_a_dotted_entry_containing_a_slash_is_a_path_not_an_extension():
    """`.github/` is a directory, not a file extension."""
    parsed = parse_filter([".github/"])
    assert parsed.paths == (".github/",) and parsed.extensions == ()


def test_blank_and_duplicate_entries_are_dropped():
    parsed = parse_filter(["", "  ", "*", ".md", ".MD", "_test.go", "_test.go"])
    assert parsed.extensions == (".md",) and parsed.paths == ("_test.go",)


def test_filter_matching_folds_the_path_as_well_as_the_pattern():
    """Both sides, or the C++/Java habit of `FooTEST.cc` slips through a `_test` pattern
    written in lower case, and on a case-insensitive filesystem that is the same file."""
    assert parse_filter(["_TEST.go"]).matches("pkg/thing_test.go")   # pattern folded
    assert parse_filter(["_test.cc"]).matches("pkg/Thing_TEST.cc")   # path folded


def test_excluded_extensions_go_to_sql_and_stay_covered():
    """The measured fast path: `fileExtension NOT IN [...]` keeps the covering plan."""
    clause = filter_clause("d", exclude=parse_filter([".md"]))
    assert clause == "d.fileExtension NOT IN ['.md']"


def test_path_patterns_never_reach_sql():
    """19× fused (s70b). They are applied client-side instead, so the WHERE stays empty."""
    assert filter_clause("d", exclude=parse_filter(["_test.go"])) == ""


def test_exclude_combines_with_the_include_side_filters():
    clause = filter_clause("d", subtree="pkg/", include=parse_filter([".go"]),
                           exclude=parse_filter([".md"]))
    assert "relativePath LIKE 'pkg/%'" in clause
    assert "fileExtension IN ['.go']" in clause
    assert "fileExtension NOT IN ['.md']" in clause


def test_the_underscore_wildcard_cannot_hide_latest_go():
    """`_` is a single-character LIKE wildcard: an unescaped `%_test.go` matches
    `latest.go` ("la" + any char + "test.go"). The escape is correctness, not hygiene."""
    assert like_escape("_test.go") == "!_test.go"
    # And the client-side path matcher is a literal substring, never a pattern.
    assert not parse_filter(["_test.go"]).matches("pkg/latest.go")
    assert parse_filter(["_test.go"]).matches("pkg/page_test.go")


def test_percent_in_a_pattern_is_escaped_too():
    assert like_escape("100%") == "100!%"
    assert like_escape("a!b") == "a!!b"


async def test_a_path_exclusion_removes_the_hit_client_side(tmp_path):
    store = FakeStore(
        rows=[{"id": "c::a", "score": 0.03}, {"id": "c::b", "score": 0.02}],
        documents={"c::a": chunk_document(1, "storage/lss_test.go"),
                   "c::b": chunk_document(2, "storage/lss.go")})
    result, _ = await run(tmp_path, store=store, exclude=["_test.go"])
    assert [hit.relative_path for hit in result.hits] == ["storage/lss.go"]


async def test_a_path_exclusion_widens_the_fusion_so_survivors_remain(tmp_path):
    """Filtering after fusion can only remove rows, so the fusion must be asked for more
    of them: cheap on the covered plan (3 ms at limit 60), unlike pushing the exclusion
    into SQL (19x)."""
    _, plain = await run(tmp_path, limit=10)
    _, widened = await run(tmp_path, limit=10, exclude=["_test.go"])
    assert "LIMIT 15" in plain.executed or '"limit": 15' in plain.executed
    assert "55" in widened.executed  # 10 * PATH_EXCLUDE_FETCH_FACTOR + OVERFETCH


async def test_an_extension_exclusion_does_not_widen_anything(tmp_path):
    """It is exact in SQL, so there is nothing for a wider window to rescue."""
    _, store = await run(tmp_path, limit=10, exclude=[".md"])
    assert "fileExtension NOT IN ['.md']" in store.executed
    assert "55" not in store.executed


async def test_the_fetch_inflation_is_capped(tmp_path):
    _, store = await run(tmp_path, limit=MAX_LIMIT, exclude=["_test.go"])
    assert str(MAX_FETCH) in store.executed


async def test_an_exclusion_statement_gets_its_own_plan_assertion(tmp_path):
    """P-INV-24: an exclusion plans differently, so it must not reuse an include-only
    assertion from the plan cache."""
    from cbcodesearch.store.indexes import reset_plan_cache

    reset_plan_cache()
    store = FakeStore()
    await run(tmp_path, store=store)
    await run(tmp_path, store=store, exclude=[".md"])
    assert len(store.explained) == 2


async def test_a_path_exclusion_reports_what_it_suppressed(tmp_path):
    """Silence would be the worse failure: an over-eager exclusion hides the right
    answer and nothing tells the caller it happened."""
    from cbcodesearch.server import format_search_result

    store = FakeStore(
        rows=[{"id": f"c::{n}", "score": 0.03 - n / 1000} for n in range(4)],
        documents={"c::0": chunk_document(0, "a_test.go"),
                   "c::1": chunk_document(1, "b.go"),
                   "c::2": chunk_document(2, "c_test.go"),
                   "c::3": chunk_document(3, "d.go")})
    result, _ = await run(tmp_path, store=store, limit=4, exclude=["_test.go"])
    assert result.suppressed == 2
    text = format_search_result(result, filtered=True)
    assert "2 hit(s) suppressed" in text
    assert '"_test.go"' in text
    assert "Drop it if the answer is missing" in text


async def test_the_suppression_count_is_the_window_the_caller_would_have_seen(tmp_path):
    """Not everything the filter dropped. A path exclusion runs over a fetch inflated
    five-fold, so most of what it drops was never going to be displayed; reporting that
    larger number would be true and misleading."""
    store = FakeStore(
        rows=[{"id": f"c::{n}", "score": 0.03 - n / 1000} for n in range(20)],
        documents={f"c::{n}": chunk_document(n, f"t{n}_test.go" if n else "keep.go")
                   for n in range(20)})
    result, _ = await run(tmp_path, store=store, limit=2, exclude=["_test.go"])
    # 19 of the 20 fused rows are excluded, but only 2 were ever going to be shown.
    assert result.suppressed == 1
    assert [hit.relative_path for hit in result.hits] == ["keep.go"]



async def test_an_include_path_pattern_keeps_only_matching_hits(tmp_path):
    """The include side gained path patterns with the shared grammar, and they cannot be
    pushed down (19x, s70b), so they run client-side over the same inflated fetch."""
    store = FakeStore(
        rows=[{"id": "c::a", "score": 0.03}, {"id": "c::b", "score": 0.02}],
        documents={"c::a": chunk_document(1, "storage/lss.go"),
                   "c::b": chunk_document(2, "cmd/tool/main.go")})
    result, _ = await run(tmp_path, store=store, include=["storage/"])
    assert [hit.relative_path for hit in result.hits] == ["storage/lss.go"]


async def test_an_include_path_pattern_widens_the_fusion_too(tmp_path):
    _, plain = await run(tmp_path, limit=10)
    _, widened = await run(tmp_path, limit=10, include=["storage/"])
    assert "LIMIT 15" in plain.executed or '"limit": 15' in plain.executed
    assert "LIMIT 55" in widened.executed or '"limit": 55' in widened.executed


async def test_an_include_extension_is_pushed_into_sql(tmp_path):
    _, store = await run(tmp_path, include=[".go"])
    assert "fileExtension IN ['.go']" in store.executed


async def test_an_include_pattern_reports_what_it_suppressed(tmp_path):
    store = FakeStore(
        rows=[{"id": f"c::{n}", "score": 0.03} for n in range(4)],
        documents={f"c::{n}": chunk_document(n, f"cmd/f{n}.go") for n in range(4)})
    result, _ = await run(tmp_path, store=store, limit=4, include=["storage/"])
    assert result.hits == []
    assert result.suppressed == 4
    assert result.included is not None and result.included.paths == ("storage/",)

async def test_an_extension_exclusion_reports_scope_not_suppression(tmp_path):
    """It is applied inside the scan, so the ranked list is full, drawn from a narrower
    corpus. Nothing was hidden, and calling it suppression would be a lie."""
    from cbcodesearch.server import format_search_result

    result, _ = await run(tmp_path, exclude=[".md"])
    assert result.suppressed == 0
    text = format_search_result(result, filtered=True)
    assert "excluding .md" in text
    assert "suppressed" not in text


async def test_no_exclusion_adds_no_noise_to_the_header(tmp_path):
    from cbcodesearch.server import format_search_result

    result, _ = await run(tmp_path)
    text = format_search_result(result)
    assert "excluding" not in text and "suppressed" not in text


async def test_excluding_everything_says_so_rather_than_returning_nothing_silently(tmp_path):
    from cbcodesearch.server import format_search_result

    store = FakeStore(documents={"c::a": chunk_document(1, "a_test.go"),
                                 "c::b": chunk_document(2, "b_test.go")})
    result, _ = await run(tmp_path, store=store, exclude=["_test.go"])
    assert result.hits == []
    assert "Filters were applied" in format_search_result(result, filtered=True)


class RegistryStore(FakeStore):
    """`resolve_codebase` reads the registry: the collections and their `__meta__`."""

    def __init__(self, metas: dict[str, object], **kwargs):
        super().__init__(**kwargs)
        self.metas = metas

    async def list_collections(self):
        return sorted([*self.metas, "_default"])

    async def read_meta(self, name):
        value = self.metas[name]
        if isinstance(value, Exception):
            raise value
        return value


def meta_for(path: str, machine_suffix: str = "") -> Meta:
    meta = Meta.from_settings(settings(), path, 4, "test")
    if machine_suffix:
        meta.machine = meta.machine[:-len(machine_suffix)] + machine_suffix
    return meta


async def test_an_explicit_path_wins_without_touching_the_registry():
    assert await resolve_codebase(RegistryStore({}), "/repo") == "/repo"


async def test_no_path_resolves_to_the_single_indexed_codebase():
    store = RegistryStore({"code_aa": meta_for("/repo")})
    assert await resolve_codebase(store, None) == "/repo"


async def test_no_path_with_nothing_indexed_says_how_to_start():
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(RegistryStore({}), None)
    assert "index" in str(raised.value)


async def test_no_path_with_several_indexed_lists_them():
    store = RegistryStore({"code_aa": meta_for("/repo-a"), "code_bb": meta_for("/repo-b")})
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(store, None)
    assert "/repo-a" in str(raised.value) and "/repo-b" in str(raised.value)


async def test_another_machines_collection_is_not_offered():
    """Collection identity includes the machine: another laptop's /repo on this cluster
    is not searchable from here, so offering it would be a lie."""
    store = RegistryStore({"code_aa": meta_for("/repo"),
                           "code_bb": meta_for("/other", machine_suffix="ffff")})
    assert await resolve_codebase(store, None) == "/repo"


async def test_one_unreadable_meta_does_not_hide_the_rest():
    store = RegistryStore({"code_aa": KeyError("codebasePath"),
                           "code_bb": meta_for("/repo")})
    assert await resolve_codebase(store, None) == "/repo"


# -- short names (step 7.0a): the grammar agents actually use --------------------------------


def workspace_store() -> RegistryStore:
    """A registry shaped like the first dogfood workspace: six roots, one cluster."""
    return RegistryStore({
        "code_aa": meta_for("/w/goproj/src/github.com/couchbase/bhive"),
        "code_bb": meta_for("/w/goproj/src/github.com/couchbase/indexing"),
        "code_cc": meta_for("/w/goproj/src/github.com/couchbase/nitro"),
        "code_dd": meta_for("/w/magma"),
    })


async def test_a_unique_folder_name_resolves_to_its_codebase():
    store = workspace_store()
    assert (await resolve_codebase(store, "bhive")
            == "/w/goproj/src/github.com/couchbase/bhive")


async def test_a_folder_name_is_matched_case_insensitively():
    assert (await resolve_codebase(workspace_store(), "BHive")
            == "/w/goproj/src/github.com/couchbase/bhive")


async def test_a_path_suffix_resolves_when_the_basename_alone_would_not():
    assert (await resolve_codebase(workspace_store(), "couchbase/nitro")
            == "/w/goproj/src/github.com/couchbase/nitro")


async def test_a_unique_substring_is_the_last_resort():
    assert await resolve_codebase(workspace_store(), "magm") == "/w/magma"


async def test_an_exact_basename_beats_a_mere_substring():
    """`bhive` must stay unambiguous the day `bhive-tools` is indexed."""
    store = RegistryStore({"code_aa": meta_for("/w/bhive"),
                           "code_bb": meta_for("/w/bhive-tools")})
    assert await resolve_codebase(store, "bhive") == "/w/bhive"


async def test_an_ambiguous_name_is_an_error_that_names_the_candidates():
    store = RegistryStore({"code_aa": meta_for("/laptop/one/repo"),
                           "code_bb": meta_for("/laptop/two/repo")})
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(store, "repo")
    assert "/laptop/one/repo" in str(raised.value)
    assert "/laptop/two/repo" in str(raised.value)


async def test_a_name_matching_nothing_lists_what_is_indexed():
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(workspace_store(), "plasma")
    assert "does not name an indexed codebase" in str(raised.value)
    assert "/w/magma" in str(raised.value)


async def test_the_several_indexed_error_teaches_the_short_form():
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(workspace_store(), None)
    assert 'codebase="bhive"' in str(raised.value)


async def test_a_lone_subtree_naming_a_codebase_selects_it():
    """The verbatim first call of the first real session (MB-73691): no `codebase`,
    `subtree="bhive"`, six codebases indexed. It errored then; it resolves now."""
    root, prefix = await resolve_search_target(workspace_store(), None,
                                               subtree="bhive")
    assert root == "/w/goproj/src/github.com/couchbase/bhive"
    assert prefix == ""


async def test_the_rest_of_a_reinterpreted_prefix_stays_a_subtree_filter():
    root, prefix = await resolve_search_target(workspace_store(), None,
                                               subtree="bhive/cmd/tools")
    assert root == "/w/goproj/src/github.com/couchbase/bhive"
    assert prefix == "cmd/tools"


async def test_a_prefix_that_names_no_codebase_reraises_the_pick_one_error():
    with pytest.raises(SearchError) as raised:
        await resolve_search_target(workspace_store(), None, subtree="cmd/tools")
    assert "pass `codebase`" in str(raised.value)


async def test_with_a_single_codebase_the_prefix_is_never_reinterpreted():
    """One codebase indexed: the bare call resolves fine, so a prefix that happens to equal
    the repo's folder name must stay what the caller said: a subtree filter."""
    store = RegistryStore({"code_aa": meta_for("/w/bhive")})
    root, prefix = await resolve_search_target(store, None, subtree="bhive")
    assert root == "/w/bhive"
    assert prefix == "bhive"


async def test_an_explicit_path_keeps_its_prefix_verbatim():
    root, prefix = await resolve_search_target(workspace_store(), "/w/magma",
                                               subtree="docs")
    assert (root, prefix) == ("/w/magma", "docs")


async def test_resolve_indexed_path_accepts_a_short_name():
    assert await resolve_indexed_path(workspace_store(), "nitro") \
        == "/w/goproj/src/github.com/couchbase/nitro"


async def test_resolve_indexed_path_passes_an_explicit_path_through():
    assert await resolve_indexed_path(workspace_store(), "/anywhere") == "/anywhere"


async def test_resolve_indexed_path_rejects_a_name_matching_nothing():
    with pytest.raises(SearchError):
        await resolve_indexed_path(workspace_store(), "plasma")


async def test_a_suffix_matches_whole_segments_not_string_tails():
    """`couchbase/nitro` must not also mean `mycouchbase/nitro`: the tier is a path suffix,
    and paths are made of segments."""
    store = RegistryStore({"code_aa": meta_for("/w/couchbase/nitro"),
                           "code_bb": meta_for("/w/mycouchbase/nitro")})
    assert await resolve_codebase(store, "couchbase/nitro") == "/w/couchbase/nitro"


async def test_a_dot_relative_path_is_explicit_not_a_short_name():
    """`./repo` is a filesystem route: passed through untouched, never matched against the
    registry, even when the registry could claim it."""
    assert await resolve_codebase(workspace_store(), "./bhive") == "./bhive"


async def test_an_ambiguous_prefix_is_not_guessed():
    store = RegistryStore({"code_aa": meta_for("/laptop/one/repo"),
                           "code_bb": meta_for("/laptop/two/repo")})
    with pytest.raises(SearchError) as raised:
        await resolve_search_target(store, None, subtree="repo")
    assert "pass `codebase`" in str(raised.value)


# -- workspace scoping (step 7.0d): "the plasma in front of you" -------------------------------


def two_plasmas() -> RegistryStore:
    """The registry is machine-wide: one plasma per workspace, both on this cluster."""
    return RegistryStore({"code_aa": meta_for("/w/couchbase/plasma"),
                          "code_bb": meta_for("/mirrors/plasma")})


async def test_the_workspace_breaks_a_short_name_tie():
    got = await resolve_codebase(two_plasmas(), "plasma",
                                 roots=("/w/couchbase/plasma",))
    assert got == "/w/couchbase/plasma"


async def test_the_other_workspace_gets_the_other_plasma():
    got = await resolve_codebase(two_plasmas(), "plasma", roots=("/mirrors/plasma",))
    assert got == "/mirrors/plasma"


async def test_a_true_tie_both_in_the_workspace_still_errors():
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(two_plasmas(), "plasma",
                               roots=("/w/couchbase/plasma", "/mirrors/plasma"))
    assert "/w/couchbase/plasma" in str(raised.value)
    assert "/mirrors/plasma" in str(raised.value)


async def test_a_name_from_no_workspace_still_lists_every_candidate():
    """Scoping is a tie-breaker, not a filter: a short name may legitimately mean a
    codebase from another workspace, so zero members leaves the full candidate list, as
    the *ambiguity* error, not "does not name an indexed codebase"."""
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(two_plasmas(), "plasma", roots=("/elsewhere/repo",))
    assert "names 2 indexed codebases" in str(raised.value)
    assert "/w/couchbase/plasma" in str(raised.value)
    assert "/mirrors/plasma" in str(raised.value)


async def test_no_path_resolves_to_the_only_workspace_member():
    """A single-repo window with six codebases indexed machine-wide: the bare call with no
    `codebase` must mean the codebase in front of the agent, not an error."""
    got = await resolve_codebase(workspace_store(), None, roots=("/w/magma",))
    assert got == "/w/magma"


async def test_no_path_with_two_workspace_members_errors_over_those():
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(workspace_store(), None,
                               roots=("/w/magma",
                                      "/w/goproj/src/github.com/couchbase/nitro"))
    message = str(raised.value)
    assert "in this workspace" in message
    assert "/w/magma" in message and "nitro" in message
    assert "bhive" not in message  # not a workspace member, not worth listing


async def test_no_path_with_no_roots_keeps_the_original_error():
    with pytest.raises(SearchError) as raised:
        await resolve_codebase(workspace_store(), None)
    assert "are indexed" in str(raised.value)


async def test_a_sole_workspace_member_wins_before_any_reinterpretation():
    """With exactly one indexed workspace member the bare call resolves to it, so the
    prefix stays what the caller said (a subtree filter) by the same rule that protects
    the single-codebase case: reinterpret only what would otherwise error."""
    root, prefix = await resolve_search_target(
        two_plasmas(), None, subtree="plasma/cmd", roots=("/mirrors/plasma",))
    assert (root, prefix) == ("/mirrors/plasma", "plasma/cmd")


async def test_the_workspace_scopes_the_prefix_reinterpretation_too():
    """Two workspace members, so the bare call still errors, and the prefix names one of
    two same-named codebases: the workspace picks between the plasmas."""
    store = RegistryStore({"code_aa": meta_for("/w/couchbase/plasma"),
                           "code_bb": meta_for("/mirrors/plasma"),
                           "code_cc": meta_for("/w/nitro")})
    root, prefix = await resolve_search_target(
        store, None, subtree="plasma/cmd",
        roots=("/w/couchbase/plasma", "/w/nitro"))
    assert (root, prefix) == ("/w/couchbase/plasma", "cmd")


async def test_a_root_that_is_the_parent_folder_still_scopes():
    """A workspace whose one root is the folder *containing* the repos."""
    got = await resolve_codebase(two_plasmas(), "plasma", roots=("/w",))
    assert got == "/w/couchbase/plasma"


async def test_the_cwd_inside_a_repo_scopes_like_a_root():
    """The CLI's scope signal: a cwd deep inside one of the candidates."""
    got = await resolve_codebase(two_plasmas(), "plasma",
                                 roots=("/mirrors/plasma/cmd/tools",))
    assert got == "/mirrors/plasma"


async def test_an_explicit_path_never_consults_the_workspace():
    got = await resolve_codebase(two_plasmas(), "/somewhere/else",
                                 roots=("/mirrors/plasma",))
    assert got == "/somewhere/else"


async def test_resolve_indexed_path_uses_the_workspace_tie_break():
    got = await resolve_indexed_path(two_plasmas(), "plasma",
                                     roots=("/mirrors/plasma",))
    assert got == "/mirrors/plasma"


# -- client-side fusion (step 5.3) -----------------------------------------------------------


def test_local_rrf_is_zero_based_and_weighted():
    """P-INV-20: the server's RRF scores rank 1 as `weight/60`. Matching that exactly is
    what lets the A/B gate compare scores instead of just orders."""
    fused = dict(local_rrf([["a", "b"], ["b", "a"]], (2.0, 1.0)))
    assert fused["a"] == pytest.approx(2.0 / 60 + 1.0 / 61)
    assert fused["b"] == pytest.approx(2.0 / 61 + 1.0 / 60)


def test_local_rrf_breaks_ties_by_id_so_the_order_is_deterministic():
    fused = local_rrf([["b", "a"], ["a", "b"]], (1.0, 1.0))
    assert [identifier for identifier, _ in fused] == ["a", "b"]
    assert fused[0][1] == fused[1][1]


def client_rows():
    return {"dense": [{"id": "c::a"}, {"id": "c::b"}],
            "sparse": [{"id": "c::b"}, {"id": "c::c"}]}


def client_documents():
    return {"c::a": chunk_document(1, "storage/lss.go"),
            "c::b": chunk_document(2, "storage/tuner.go"),
            "c::c": chunk_document(3, "storage/recovery.go")}


async def test_client_fusion_runs_the_two_arms_and_fuses_here(tmp_path):
    store = FakeStore(rows=client_rows(), documents=client_documents())
    result, store = await run(tmp_path, store=store,
                              settings=settings(CBCODESEARCH_FUSION="client"))

    statements = [statement for statement, _ in store.statements]
    assert len(statements) == 2
    assert all("RECIPROCAL_FUSION" not in statement for statement in statements)
    assert result.fusion == "client"
    assert not result.degraded

    # b is in both arms, so it wins; the scores are exactly the server's formula.
    assert [hit.chunk_id for hit in result.hits] == ["c::b", "c::a", "c::c"]
    assert [hit.score for hit in result.hits] == pytest.approx(
        [1 / 61 + 1 / 60, 1 / 60, 1 / 61])


async def test_client_arms_carry_only_their_own_vector(tmp_path):
    """The dense arm must not receive $sq and vice versa: an unused parameter is how a
    copy-paste later turns into a silently shared statement."""
    store = FakeStore(rows=client_rows(), documents=client_documents())
    await run(tmp_path, store=store, settings=settings(CBCODESEARCH_FUSION="client"))

    by_statement = {("dense" if "dense_vector" in statement else "sparse"): parameters
                    for statement, parameters in store.statements}
    assert sorted(by_statement["dense"]) == ["qv"]
    assert sorted(by_statement["sparse"]) == ["sq"]


async def test_client_fusion_asserts_both_arm_plans_once(tmp_path):
    store = FakeStore(rows=client_rows(), documents=client_documents())
    embedder = FakeEmbedder()
    configured = settings(CBCODESEARCH_FUSION="client")
    for _ in range(3):
        await search(QUERY, root=tmp_path, settings=configured, store=store,
                     embedder=embedder)

    assert len(store.explained) == 2
    assert any("dense_vector" in statement for statement in store.explained)
    assert any("sparse_vector" in statement for statement in store.explained)


async def test_client_fusion_honours_the_configured_weights(tmp_path):
    """The dial 5.5 sweeps must reach the fallback path too, or the tuned defaults would
    quietly apply to one mode and not the other."""
    store = FakeStore(rows=client_rows(), documents=client_documents())
    result, _ = await run(tmp_path, store=store,
                          settings=settings(CBCODESEARCH_FUSION="client",
                                            CBCODESEARCH_FUSION_WEIGHT_DENSE="4.0",
                                            CBCODESEARCH_FUSION_WEIGHT_SPARSE="0.01"))
    # With dense this dominant, its order wins outright: a, then b, then sparse-only c.
    # (At equal weights b, present in both arms, would win, so this is the dial moving.)
    assert [hit.chunk_id for hit in result.hits] == ["c::a", "c::b", "c::c"]


async def test_client_fusion_hydrates_no_more_than_the_overfetched_limit(tmp_path):
    """The arms fetch arm_k ids each; without the cut, hydration reads up to 2×arm_k
    documents over KV to display ten: the fat-row mistake P9 exists to prevent, one layer
    down."""
    rows = {"dense": [{"id": f"c::d{i}"} for i in range(100)],
            "sparse": [{"id": f"c::s{i}"} for i in range(100)]}
    documents = {f"c::d{i}": chunk_document(i, f"pkg/d{i}.go") for i in range(100)}
    documents |= {f"c::s{i}": chunk_document(100 + i, f"pkg/s{i}.go") for i in range(100)}
    _, store = await run(tmp_path, limit=10, settings=settings(CBCODESEARCH_FUSION="client"),
                         store=FakeStore(rows=rows, documents=documents))

    chunk_reads = [keys for keys in store.hydrated if not keys[0].startswith("__")]
    assert len(chunk_reads) == 1
    assert len(chunk_reads[0]) == 10 + OVERFETCH


async def test_the_fusion_mode_does_not_change_a_degraded_search(tmp_path):
    store = FakeStore(states={"ix_primary": ONLINE, DENSE_INDEX: ONLINE},
                      rows=[{"id": "c::a"}])
    result, store = await run(tmp_path, store=store,
                              settings=settings(CBCODESEARCH_FUSION="client"))
    assert len(store.statements) == 1
    assert result.arms == (DENSE_INDEX,)
    assert result.fusion == DENSE_INDEX


# -- results ---------------------------------------------------------------------------------


async def test_hits_are_hydrated_over_kv_and_ranked_from_one(tmp_path):
    result, _ = await run(tmp_path)

    assert [hit.rank for hit in result.hits] == [1, 2]
    assert result.hits[0].relative_path == "storage/lss.go"
    assert result.hits[0].location == "storage/lss.go:1-6"
    assert result.hits[0].snippet == "func Compact() {}"


async def test_a_fused_id_whose_document_is_gone_is_dropped_not_reported(tmp_path):
    """Insert-before-delete (§5.2) makes this normal, not exceptional."""
    store = FakeStore(rows=[{"id": "c::gone", "score": 0.03},
                            {"id": "c::a", "score": 0.02}])
    result, _ = await run(tmp_path, store=store)
    assert [hit.chunk_id for hit in result.hits] == ["c::a"]
    assert result.hits[0].rank == 1


async def test_no_more_than_the_requested_number_of_hits_comes_back(tmp_path):
    rows = [{"id": f"c::{i}", "score": 1 / (60 + i)} for i in range(20)]
    documents = {f"c::{i}": chunk_document(i, f"pkg{i}/f.go") for i in range(20)}
    result, _ = await run(tmp_path, limit=3, store=FakeStore(rows=rows, documents=documents))
    assert len(result.hits) == 3


async def test_two_hits_over_one_region_do_not_both_take_a_slot(tmp_path):
    """Identical content collapses to one document with several occurrences (P11) and a
    re-chunk can leave neighbours abutting, so a result set could spend two of the caller's
    ten slots on one region."""
    rows = [{"id": "c::a", "score": 0.03}, {"id": "c::overlap", "score": 0.02},
            {"id": "c::b", "score": 0.01}]
    documents = {
        "c::a": chunk_document(1, "storage/lss.go", start=10),
        "c::overlap": chunk_document(2, "storage/lss.go", start=12),
        "c::b": chunk_document(3, "storage/tuner.go"),
    }
    result, _ = await run(tmp_path, limit=2,
                          store=FakeStore(rows=rows, documents=documents))
    assert [hit.chunk_id for hit in result.hits] == ["c::a", "c::b"]


async def test_the_result_is_stamped_with_the_last_sync(tmp_path):
    """§8.7: an agent has to be able to tell that the file it just wrote is not in here."""
    result, _ = await run(tmp_path)
    assert result.last_sync_at == "2026-09-01T10:00:00.000Z"


def test_two_hits_over_one_region_collapse_to_the_better_ranked_one():
    hits = [SearchHit(1, 0.03, "a.go", 10, 20, "go", "", "c::1"),
            SearchHit(2, 0.02, "a.go", 15, 25, "go", "", "c::2"),
            SearchHit(3, 0.01, "b.go", 15, 25, "go", "", "c::3")]
    kept = collapse_overlaps(hits)
    assert [hit.chunk_id for hit in kept] == ["c::1", "c::3"]


def test_a_snippet_is_capped_on_lines_and_characters_and_says_it_was_cut():
    text = "\n".join(f"line {i}" for i in range(100))
    snippet = snippet_of(text, max_lines=5, max_chars=1000)
    assert snippet.splitlines()[:5] == [f"line {i}" for i in range(5)]
    assert snippet.endswith("…")

    wide = "\n".join("x" * 100 for _ in range(10))
    assert len(snippet_of(wide, max_chars=250)) < 400


def test_a_snippet_that_fits_is_not_marked_as_cut():
    assert snippet_of("one\ntwo") == "one\ntwo"


def test_compact_mode_truncates_a_very_long_line():
    """A markdown table row in the plasma docs is one 700-character line; returning it
    whole makes the budget mode cost more than the normal one."""
    from cbcodesearch.search.hybrid import COMPACT_MAX_CHARS

    snippet = snippet_of("| " + "x" * 900 + " |", compact=True)
    assert len(snippet) == COMPACT_MAX_CHARS + 1
    assert snippet.endswith("…")


def test_compact_mode_returns_the_first_real_line():
    """Locations plus one line of context: the tight-budget shape §8.7 asks for."""
    assert snippet_of("\n\n  func Compact() {\n\tbody\n}", compact=True) == "func Compact() {"


# -- live ----------------------------------------------------------------------------------


LIVE_CORPUS = "~/mirrors/plasma"


@pytest.fixture
async def live_stack(monkeypatch):
    """The plasma corpus, indexed by the Phase 4 pipeline and built by step 5.1."""
    from pathlib import Path

    # Undo the module-wide pin: a fake machine identity names a different collection, and
    # the test would look for the corpus under a name nothing ever wrote.
    monkeypatch.setattr(k, "machine_identity", REAL_MACHINE_IDENTITY)

    from cbcodesearch.embed.ollama import OllamaEmbedder
    from cbcodesearch.store.couchbase import CouchbaseStore
    from tests.conftest import live_settings

    configured = live_settings()
    root = Path(LIVE_CORPUS).expanduser()
    if configured is None or not root.is_dir():
        pytest.skip("no .env.local, or the pinned corpus is not on this machine")

    store = CouchbaseStore(configured)
    try:
        await store.open()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cluster not reachable: {type(exc).__name__}")
    if not await store.collection_exists(k.collection_name(root)):
        await store.close()
        pytest.skip(f"{root} is not indexed on this cluster")

    embedder = OllamaEmbedder(configured)
    try:
        await embedder.open()
    except Exception as exc:  # noqa: BLE001
        await store.close()
        pytest.skip(f"Ollama not reachable: {type(exc).__name__}")
    try:
        yield configured, store, embedder, root
    finally:
        await embedder.close()
        await store.close()


async def test_live_a_conceptual_query_finds_the_right_file(live_stack):
    """The whole product claim in one assertion: a question with none of the identifiers
    in it lands on the code that answers it."""
    configured, store, embedder, root = live_stack
    result = await search("reclaim log space below an offset", root=root,
                          settings=configured, store=store, embedder=embedder, limit=10)

    assert result.arms == (DENSE_INDEX, SPARSE_INDEX)
    assert len(result.hits) == 10
    assert [hit.rank for hit in result.hits] == list(range(1, 11))
    assert all(hit.score > 0 for hit in result.hits)
    assert any("log" in hit.relative_path for hit in result.hits[:3]), \
        [hit.location for hit in result.hits[:3]]


async def test_live_an_exact_identifier_is_found_by_the_lexical_arm(live_stack):
    configured, store, embedder, root = live_stack
    result = await search("lssCtx", root=root, settings=configured, store=store,
                          embedder=embedder, limit=5)
    assert result.hits
    assert any("lssctx" in hit.relative_path.lower() for hit in result.hits)


async def test_live_results_are_bounded_in_size(live_stack):
    """§8.7 is a product requirement, not formatting: the claim is fewer tokens than grep."""
    configured, store, embedder, root = live_stack
    result = await search("recovery", root=root, settings=configured, store=store,
                          embedder=embedder, limit=10)
    assert all(len(hit.snippet) <= 1000 for hit in result.hits)

    compact = await search("recovery", root=root, settings=configured, store=store,
                           embedder=embedder, limit=10, compact=True)
    assert sum(len(hit.snippet) for hit in compact.hits) < \
        sum(len(hit.snippet) for hit in result.hits)


def score_groups(scored: list[tuple[str, float]]) -> list[tuple[float, frozenset[str]]]:
    """Collapse a best-first `(id, score)` list into its distinct-score groups.

    P-INV-26: the server's order *within* a tie is unspecified, so agreement between the
    two fusion paths means equal group sequences: order compared only where scores differ,
    membership where they do not. Scores are rounded to 12 decimals, where findings 0.9b
    measured the two implementations equal.
    """
    groups: list[tuple[float, set[str]]] = []
    for identifier, score in scored:
        key = round(score, 12)
        if groups and groups[-1][0] == key:
            groups[-1][1].add(identifier)
        else:
            groups.append((key, {identifier}))
    return [(score, frozenset(members)) for score, members in groups]


async def test_live_server_and_client_fusion_agree_rank_for_rank(live_stack):
    """The step 5.3 gate. Same arms, two fusers: the server's RECIPROCAL_FUSION against
    our local_rrf, compared at the fusion level so hydration and overlap-collapse cannot
    mask a disagreement. The client path has the specified tie-break, so it is the
    reference; a mismatch outside a tie group means the server path is wrong."""
    from cbcodesearch.search.hybrid import fusion_statement, local_rrf, single_arm_statement
    from cbcodesearch.sparse.bm25 import encode_query
    from cbcodesearch.store.stats import StatsStore

    _, store, embedder, root = live_stack
    collection = k.collection_name(root)
    keyspace = store.keyspace(collection)
    stats = await StatsStore(store, collection).read()
    arm_k, limit = 100, 20

    for query in ("reclaim log space below an offset",
                  "how are tombstones purged during compaction", "lssCtx"):
        qv = await embedder.embed_query(query)
        sq = encode_query(query, df=stats.df,
                          document_count=stats.document_count).as_pair()

        server = await store.query(
            fusion_statement(keyspace, limit=limit, arm_k=arm_k,
                             weight_dense=1.0, weight_sparse=1.0),
            named_parameters={"qv": qv, "sq": sq})
        dense = await store.query(
            single_arm_statement(keyspace, index=DENSE_INDEX, limit=arm_k),
            named_parameters={"qv": qv})
        sparse = await store.query(
            single_arm_statement(keyspace, index=SPARSE_INDEX, limit=arm_k),
            named_parameters={"sq": sq})
        client = local_rrf([[row["id"] for row in dense],
                            [row["id"] for row in sparse]], (1.0, 1.0))[:limit]

        server_groups = score_groups([(row["id"], row["score"]) for row in server])
        client_groups = score_groups(client)
        # The limit can split the last tie group differently on each side; every group
        # before it must match exactly, scores included.
        comparable = min(len(server_groups), len(client_groups)) - 1
        assert comparable >= 3, f"{query!r}: too few groups to say anything"
        assert server_groups[:comparable] == client_groups[:comparable], query


async def test_live_a_client_mode_search_stands_alone(live_stack):
    """The escape hatch has to be a working search, not just a reference: same corpus,
    same query, results worth reading."""
    configured, store, embedder, root = live_stack
    client_settings = configured.model_copy(update={"fusion": "client"})

    result = await search("reclaim log space below an offset", root=root,
                          settings=client_settings, store=store, embedder=embedder,
                          limit=10)
    assert result.fusion == "client"
    assert len(result.hits) == 10
    assert any("log" in hit.relative_path for hit in result.hits[:3])


async def test_live_a_selective_prefix_returns_a_full_result_set(live_stack):
    """The step 5.4 gate, on real data: docs/ holds 39 of plasma's 4,201 chunks (0.9%
    selective, the same shape as the 0.5 spike). A post-filter would return almost
    nothing; the pushed-down filter must fill the limit."""
    configured, store, embedder, root = live_stack
    result = await search("how compaction is triggered", root=root, settings=configured,
                          store=store, embedder=embedder, limit=10, subtree="docs/")

    assert len(result.hits) == 10, [hit.location for hit in result.hits]
    assert all(hit.relative_path.startswith("docs/") for hit in result.hits)
    assert result.arms == (DENSE_INDEX, SPARSE_INDEX)


async def test_live_a_prefix_containing_a_like_wildcard_matches_only_itself(live_stack):
    """`cmd/plasma_dump/` has a real `_` in it. Without escaping, LIKE would also accept
    `plasmaXdump` (invisible over-matching); with it, every hit is under the real path."""
    configured, store, embedder, root = live_stack
    result = await search("dump tool", root=root, settings=configured, store=store,
                          embedder=embedder, limit=10, subtree="cmd/plasma_dump/")

    assert result.hits
    assert all(hit.relative_path.startswith("cmd/plasma_dump/") for hit in result.hits)


async def test_live_an_extension_filter_narrows_to_that_type(live_stack):
    configured, store, embedder, root = live_stack
    result = await search("purge ratio statistics", root=root, settings=configured,
                          store=store, embedder=embedder, limit=10, include=(".md",))

    assert len(result.hits) == 10
    assert all(hit.relative_path.endswith(".md") for hit in result.hits)


async def test_live_a_prefix_matching_nothing_is_empty_not_an_error(live_stack):
    configured, store, embedder, root = live_stack
    result = await search("anything", root=root, settings=configured, store=store,
                          embedder=embedder, limit=5, subtree="no/such/dir/")
    assert result.hits == []
