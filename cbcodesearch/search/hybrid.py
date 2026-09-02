"""Hybrid search: two ANN arms fused in the query engine, hydrated over KV. [spec §4.8, §8.7]

Four Phase 0 measurements settle the shape:

**Fusion runs on the server, bound through a CTE (P8).** `RECIPROCAL_FUSION` runs each arm
in its own goroutine inside one statement, so the scans are concurrent and only fused ids
cross the wire. Query-vector parameters are invisible inside fusion arms (P-INV-25) and an
arm-level `LET` is rejected, so the vectors are bound by a `WITH` clause and referenced by
name. Never inlined: that produced a 17 KB statement whose parsing cost more than the search.

**The scorer must be `rrf` (P-INV-19).** Dense cosine distance and negated BM25 dot are
incomparable scales, and the score-based scorers mangle negative distances, which is what
the sparse arm produces.

**Arms project `META().id` only (P9).** Rank fusion never reads the arm's own score, so a
covering plan buys nothing; documents come back over KV, the cheapest read path and immune
to index staleness. A fused id can name a document deleted since the scan, so the fusion
overfetches and the surplus absorbs the misses.

**An online index does not make a plan trustworthy (P-INV-24).** The fusion statement is
`EXPLAIN`ed once per collection per process before it runs.

Results are shaped for a token budget, not completeness (§8.7): snippets are capped,
overlapping spans from one file collapse into the best-ranked, and the result carries the
collection's last sync time so an agent can tell that a file it just wrote is not in here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath

from ..config import Settings
from ..embed.ollama import OllamaEmbedder
from ..sparse.bm25 import encode_query
from ..store import keys as k
from ..store.couchbase import CouchbaseStore, NotIndexed, StoreError
from ..store.indexes import (
    DENSE_INDEX,
    SPARSE_INDEX,
    IndexManager,
    adaptive_nprobes,
    dense_arm,
    sparse_arm,
)
from ..store.stats import StatsStore

log = logging.getLogger(__name__)

#: The RRF penalty, per arm. This implementation is 0-based (rank 1 scores `1/60`, not the
#: textbook `1/61`, P-INV-20), so fused scores will not match an external RRF and only
#: *ranks* are comparable across implementations.
RRF_PENALTY = 60

#: Extra rows asked of the fusion beyond the caller's limit. Insert-before-delete (§5.2)
#: means a fused id can name a document that no longer exists; the surplus absorbs those
#: misses so a search does not return short.
OVERFETCH = 5

#: A caller asking for more than this is asking for a file listing, not a search, and the
#: whole value claim is "fewer tokens than grep" (§8.7).
MAX_LIMIT = 50

#: Snippet caps. A chunk is at most `chunk_size` characters, so this only bites on the
#: largest ones, but it bounds the response however the chunker is configured.
SNIPPET_MAX_CHARS = 900
SNIPPET_MAX_LINES = 40

#: Compact mode is a *budget* mode, so its one line is short. Measured need: a markdown
#: table row in the plasma docs is a single 700-character line, not the "one line of
#: context" §8.7 asks for.
COMPACT_MAX_CHARS = 160


#: LIKE-pattern escape character. Deliberately not backslash: backslash is also the
#: string-literal escape in SQL++, and escaping through two layers is correct on the day
#: it is written and wrong after the first edit.
LIKE_ESCAPE = "!"


class SearchError(StoreError):
    """Search could not run. Always carries what to do about it."""


def sql_string(value: str) -> str:
    """A SQL++ string literal. Filters are inlined rather than parameterised because
    parameters are invisible inside fusion arms (P-INV-25), the same reason the query
    vectors ride a CTE, so quoting is load-bearing here, not hygiene."""
    return "'" + value.replace("'", "''") + "'"


def like_prefix(value: str) -> str:
    """`value` as a LIKE pattern matching exactly the strings that start with it.

    `%` and `_` are wildcards, and `_` is *common* in code paths (`cmd/plasma_dump/`),
    where unescaped it would quietly widen the filter to any character. Everything is
    escaped with `!` and the caller appends `ESCAPE '!'`.
    """
    escaped = (value.replace(LIKE_ESCAPE, LIKE_ESCAPE * 2)
               .replace("%", LIKE_ESCAPE + "%").replace("_", LIKE_ESCAPE + "_"))
    return escaped + "%"


def filter_clause(alias: str, *, subtree: str = "",
                  include: Sequence[str] = ()) -> str:
    """The WHERE fragment of one arm, or "" when there is nothing to filter.

    Both fields are INCLUDE columns on both vector indexes (P-INV-27), which is what makes
    these predicates run *inside* the ANN scan: a 1%-selective prefix returns a full result
    set, measured faster than the unfiltered scan, not starved (findings 0.5). Never filter
    here on a field not in INCLUDE: the same query would return zero rows with no error.
    """
    parts = []
    if subtree:
        pattern = like_prefix(k.nfc(subtree.lstrip("/").removeprefix("./")))
        parts.append(f"{alias}.relativePath LIKE {sql_string(pattern)} "
                     f"ESCAPE {sql_string(LIKE_ESCAPE)}")
    if include:
        # ".go" and "go" both mean .go files; stored extensions carry the dot (§4.2).
        normalized = sorted({ext if ext.startswith(".") else "." + ext
                             for ext in include if ext})
        parts.append(f"{alias}.fileExtension IN [{', '.join(sql_string(e) for e in normalized)}]")
    return " AND ".join(parts)


@dataclass(frozen=True)
class SearchHit:
    rank: int
    score: float
    relative_path: str
    start_line: int
    end_line: int
    language: str
    snippet: str
    chunk_id: str

    @property
    def location(self) -> str:
        """`path:start-end`: clickable in the harness, and the form §8.7 asks for."""
        return f"{self.relative_path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class SearchResult:
    query: str
    codebase_path: str
    collection: str
    hits: list[SearchHit] = field(default_factory=list)
    #: Which arms actually ran. One arm is a degraded search, not a failure.
    arms: tuple[str, ...] = ()
    fusion: str = "server"
    duration_ms: float = 0.0
    #: When this collection was last synced, so a caller can tell that the file it just
    #: wrote is not in these results yet (§8.7). Empty until Phase 6 writes `__sync__`.
    last_sync_at: str = ""

    @property
    def degraded(self) -> bool:
        return len(self.arms) < 2


def fusion_options(*, limit: int, weight_dense: float, weight_sparse: float) -> str:
    """The `RECIPROCAL_FUSION` options object.

    `scorer` is `rrf` and nothing else (P-INV-19). `score: true` returns the fused score,
    useful for diagnostics; ranking never depends on it.
    """
    return json.dumps({
        "scorer": "rrf",
        "score": True,
        "limit": limit,
        "args": [{"weight": weight_dense, "penalty": RRF_PENALTY},
                 {"weight": weight_sparse, "penalty": RRF_PENALTY}],
    })


def fusion_statement(keyspace: str, *, limit: int, arm_k: int, weight_dense: float,
                     weight_sparse: float, subtree: str = "",
                     include: Sequence[str] = (), nprobes: int | None = None) -> str:
    """The whole search, as one statement.

    The `WITH` clause is load-bearing: `$qv` and `$sq` are ordinary parameters outside the
    fusion and invisible inside it, so they are bound to `cqv` and `csq` here and referenced
    by name in each arm (P-INV-25, findings 0.9b). Filters live in **each arm's** WHERE:
    there is no post-filter position in a fusion statement that would not starve the result.
    """
    from ..store.indexes import NPROBES

    options = fusion_options(limit=limit, weight_dense=weight_dense,
                             weight_sparse=weight_sparse)
    nprobes = NPROBES if nprobes is None else nprobes
    dense = dense_arm(keyspace, vector="cqv", limit=arm_k, nprobes=nprobes,
                      where=filter_clause("d", subtree=subtree,
                                          include=include))
    sparse = sparse_arm(keyspace, vector="csq", limit=arm_k, nprobes=nprobes,
                        where=filter_clause("s", subtree=subtree,
                                            include=include))
    return (f"WITH cqv AS ($qv), csq AS ($sq) "
            f"SELECT f.* FROM RECIPROCAL_FUSION({options}, ({dense}), ({sparse})) AS f")


def single_arm_statement(keyspace: str, *, index: str, limit: int, subtree: str = "",
                         include: Sequence[str] = (),
                         nprobes: int | None = None) -> str:
    """One arm, run directly: the degradation when only one index is servable. Fusing one
    list is the identity, so the engine has nothing to do."""
    from ..store.indexes import NPROBES

    arm = dense_arm if index == DENSE_INDEX else sparse_arm
    vector = "$qv" if index == DENSE_INDEX else "$sq"
    alias = "d" if index == DENSE_INDEX else "s"
    return arm(keyspace, vector=vector, limit=limit,
               nprobes=NPROBES if nprobes is None else nprobes,
               where=filter_clause(alias, subtree=subtree, include=include))


def local_rrf(rankings: Sequence[Sequence[str]], weights: Sequence[float],
              *, penalty: int = RRF_PENALTY) -> list[tuple[str, float]]:
    """Weighted reciprocal-rank fusion, **0-based to match the server's** (P-INV-20):
    rank 1 scores `weight/60`, not the textbook `weight/61`.

    Scores are therefore comparable with `RECIPROCAL_FUSION`'s (findings 0.9b measured them
    equal to 12 decimals), which makes the client path an A/B reference rather than a
    lookalike. Ties are broken by id for determinism; the server's tie order is unspecified
    (P-INV-26), so the agreement gate compares order only where scores differ.
    """
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for position, identifier in enumerate(ranking):
            scores[identifier] = scores.get(identifier, 0.0) + weight / (penalty + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def snippet_of(content: str, *, compact: bool = False,
               max_chars: int = SNIPPET_MAX_CHARS,
               max_lines: int = SNIPPET_MAX_LINES) -> str:
    """Cap the snippet on both axes, at a line boundary, and say that it was cut.

    Compact mode returns the first non-blank line: enough for the agent to decide whether
    to read the file, the point of a location-first result (§8.7).
    """
    lines = content.splitlines()
    if compact:
        for line in lines:
            if line.strip():
                text = line.strip()
                return text if len(text) <= COMPACT_MAX_CHARS \
                    else text[:COMPACT_MAX_CHARS] + "…"
        return ""

    cut = lines[:max_lines]
    kept: list[str] = []
    budget = max_chars
    for line in cut:
        if budget - len(line) < 0 and kept:
            break
        kept.append(line)
        budget -= len(line) + 1
    text = "\n".join(kept)
    return text + "\n…" if len(kept) < len(lines) else text


def collapse_overlaps(hits: list[SearchHit]) -> list[SearchHit]:
    """Drop a hit whose span is covered by a better-ranked hit in the same file.

    Chunks do not overlap at current defaults, but identical content collapses to one
    document with several occurrences (P11) and a re-chunk can leave neighbours abutting,
    so a result set can spend two entries on one region. Order is preserved: the survivor
    is the higher-ranked hit.
    """
    kept: list[SearchHit] = []
    for hit in hits:
        covered = any(other.relative_path == hit.relative_path
                      and other.start_line <= hit.end_line
                      and hit.start_line <= other.end_line
                      for other in kept)
        if not covered:
            kept.append(hit)
    return kept


async def search(query: str, *, root: str | Path, settings: Settings,
                 store: CouchbaseStore, embedder: OllamaEmbedder,
                 limit: int = 10, compact: bool = False, subtree: str = "",
                 include: Sequence[str] = ()) -> SearchResult:
    """Search one indexed codebase.

    `store` and `embedder` are supplied open: a search must not pay for a connection, and
    the MCP server holds one for the life of the process.

    `subtree` scopes to a subtree and `include` to file extensions or path fragments; both
    are pushed into each ANN arm (findings 0.5), so a filtered search is a narrower scan
    rather than a wider scan post-filtered down.
    """
    if limit < 1:
        # The engine validates this too, but its message arrives buried inside a generic
        # 5010 "Error evaluating ExpressionScan" (findings 0.10).
        raise SearchError(f"limit must be at least 1, got {limit}")
    limit = min(limit, MAX_LIMIT)

    started = time.monotonic()
    resolved = k.resolve_root(root)
    collection = k.collection_name(resolved)
    if not await store.collection_exists(collection):
        raise NotIndexed(str(resolved))

    info = embedder.info
    await store.require_compatible_meta(collection, str(resolved), info.dimension)

    manager = IndexManager(store, collection, codebase_path=str(resolved))
    # verify=False: the fused statement's plan assertion below covers both arms in the
    # shape that runs (§4.8); per-arm probes would be two extra round trips saying less.
    servable = (await manager.servability(dimension=info.dimension,
                                          verify=False)).require()

    keyspace = store.keyspace(collection)
    arm_k = settings.arm_k(limit)
    fetch = limit + OVERFETCH

    dense_vector, sparse_pair, document_count = await _query_vectors(
        query, store, collection, embedder, want_sparse=servable.sparse)
    # Probe as many IVF cells as the corpus has centroids (step 5.5): a fixed nprobes
    # was exhaustive on small corpora and quietly lost 0.039 dense MRR on 24k chunks.
    nprobes = adaptive_nprobes(document_count)
    arms = tuple(name for name in (DENSE_INDEX, SPARSE_INDEX)
                 if name in servable.arms
                 and (name == DENSE_INDEX or sparse_pair is not None))
    if not arms:
        raise SearchError(
            f"no arm can run for this query on {collection}: the dense index is not "
            f"servable and the query has no term this corpus has ever seen")

    parameters: dict[str, object] = {}
    if DENSE_INDEX in arms:
        parameters["qv"] = dense_vector
    if SPARSE_INDEX in arms:
        parameters["sq"] = sparse_pair

    # Three executions, one contract: `scored` is `(id, fused score)` best-first, and the
    # statement that ran is the one whose plan was asserted (P-INV-24), cached so the
    # guard costs one EXPLAIN per shape per collection per process.
    # A filtered statement plans differently (index spans join the vector scan), so it is
    # a distinct shape to the plan-assertion cache.
    filtered = ":filtered" if (subtree or include) else ""
    if len(arms) == 2 and settings.fusion == "client":
        scored = await _client_fusion(store, manager, keyspace, parameters,
                                      settings=settings, arm_k=arm_k, fetch=fetch,
                                      subtree=subtree, include=include,
                                      filtered=filtered, nprobes=nprobes)
    elif len(arms) == 2:
        statement = fusion_statement(
            keyspace, limit=fetch, arm_k=arm_k,
            weight_dense=settings.fusion_weight_dense,
            weight_sparse=settings.fusion_weight_sparse,
            subtree=subtree, include=include, nprobes=nprobes)
        await manager.verify_once(f"search:fused{filtered}", statement, expect=arms,
                                  parameters=parameters)
        rows = await store.query(statement, named_parameters=parameters)
        scored = [(row["id"], row["score"]) for row in rows]
    else:
        statement = single_arm_statement(keyspace, index=arms[0], limit=max(arm_k, fetch),
                                         subtree=subtree, include=include,
                                         nprobes=nprobes)
        await manager.verify_once(f"search:arm:{arms[0]}{filtered}", statement,
                                  expect=arms[0], parameters=parameters)
        rows = await store.query(statement, named_parameters=parameters)
        weight = (settings.fusion_weight_dense if arms[0] == DENSE_INDEX
                  else settings.fusion_weight_sparse)
        # Fusing one list is the identity, so the degraded search goes through the same
        # scorer and lands on the same scale as a fused result.
        scored = local_rrf([[row["id"] for row in rows]], (weight,))[:fetch]

    hits = await _hydrate(store, collection, scored, limit=limit, compact=compact)
    return SearchResult(
        query=query, codebase_path=str(resolved), collection=collection, hits=hits,
        arms=arms, fusion=settings.fusion if len(arms) == 2 else arms[0],
        duration_ms=(time.monotonic() - started) * 1000,
        last_sync_at=await _last_sync_at(store, collection))


async def _client_fusion(store: CouchbaseStore, manager: IndexManager, keyspace: str,
                         parameters: dict, *, settings: Settings, arm_k: int, fetch: int,
                         subtree: str = "", include: Sequence[str] = (),
                         filtered: str = "", nprobes: int | None = None,
                         ) -> list[tuple[str, float]]:
    """Two parameterised arms in parallel, fused here (`CBCODESEARCH_FUSION=client`, §12.7).

    The escape hatch for upstream immaturity, and the A/B reference for the server path:
    the arm statements are the ones the server embeds in its CTE; only the vector binding
    differs (`$qv`/`$sq` directly, since standalone arms can see parameters). A rank
    disagreement between the two modes is therefore a fuser bug, not an arm difference.
    """
    dense_statement = single_arm_statement(keyspace, index=DENSE_INDEX, limit=arm_k,
                                           subtree=subtree, include=include,
                                           nprobes=nprobes)
    sparse_statement = single_arm_statement(keyspace, index=SPARSE_INDEX, limit=arm_k,
                                            subtree=subtree, include=include,
                                            nprobes=nprobes)
    await manager.verify_once(f"search:arm:{DENSE_INDEX}{filtered}", dense_statement,
                              expect=DENSE_INDEX, parameters={"qv": parameters["qv"]})
    await manager.verify_once(f"search:arm:{SPARSE_INDEX}{filtered}", sparse_statement,
                              expect=SPARSE_INDEX, parameters={"sq": parameters["sq"]})
    dense_rows, sparse_rows = await asyncio.gather(
        store.query(dense_statement, named_parameters={"qv": parameters["qv"]}),
        store.query(sparse_statement, named_parameters={"sq": parameters["sq"]}))
    fused = local_rrf([[row["id"] for row in dense_rows],
                       [row["id"] for row in sparse_rows]],
                      (settings.fusion_weight_dense, settings.fusion_weight_sparse))
    return fused[:fetch]


async def _query_vectors(query: str, store: CouchbaseStore, collection: str,
                         embedder: OllamaEmbedder, *, want_sparse: bool):
    """Embed the query and encode it as BM25, concurrently.

    The sparse side needs `__stats__` (the corpus df) and can legitimately come back empty:
    a query of terms the corpus has never seen encodes to nothing, and an empty sparse
    vector matches nothing. That is a reason to run dense alone, not to fail.

    `__stats__` is read even for a dense-only search: its document count sizes `nprobes`,
    the one number an arm needs about the corpus it is scanning.
    """
    async def sparse():
        stats = await StatsStore(store, collection).read()
        if not want_sparse:
            return None, stats.document_count
        if not stats.document_count:
            log.debug("%s has no __stats__ yet; searching dense only", collection)
            return None, 0
        vector = encode_query(query, df=stats.df, document_count=stats.document_count)
        return (vector.as_pair() if vector.indices else None), stats.document_count

    dense_vector, (sparse_pair, document_count) = await asyncio.gather(
        embedder.embed_query(query), sparse())
    return dense_vector, sparse_pair, document_count


async def _hydrate(store: CouchbaseStore, collection: str,
                   scored: list[tuple[str, float]], *, limit: int,
                   compact: bool) -> list[SearchHit]:
    """Fetch the fused ids over KV and shape them (P9).

    A missing id is not an error: a document deleted between the scan and this read is
    what the overfetch is for.
    """
    if not scored:
        return []
    documents = await store.get_many(collection, [identifier for identifier, _ in scored])
    hits: list[SearchHit] = []
    for identifier, score in scored:
        document = documents.get(identifier)
        if document is None:
            continue
        hits.append(SearchHit(
            rank=0, score=score,
            relative_path=document["relativePath"],
            start_line=document.get("startLine", 0),
            end_line=document.get("endLine", 0),
            language=document.get("language", ""),
            snippet=snippet_of(document.get("content", ""), compact=compact),
            chunk_id=identifier))
    collapsed = collapse_overlaps(hits)[:limit]
    return [replace(hit, rank=position) for position, hit in enumerate(collapsed, start=1)]


async def _last_sync_at(store: CouchbaseStore, collection: str) -> str:
    documents = await store.get_many(collection, [k.SYNC_KEY])
    document = documents.get(k.SYNC_KEY)
    return document.get("lastSyncAt", "") if document else ""


async def indexed_codebases(store: CouchbaseStore) -> list:
    """The codebases **this machine** has indexed, straight from the cluster.

    The collections are the registry (no separate list to fall out of date), and the
    machine scoping is not a nicety: collection identity includes the machine, so another
    laptop's `/Users/x/repo` on the same cluster is a different collection this machine
    cannot re-derive a name for; offering it as searchable would be a lie.
    """
    import hashlib

    mine = hashlib.sha256(k.machine_identity().encode("utf-8")).hexdigest()[:k.HASH_HEX]
    found = []
    for name in await store.list_collections():
        if not name.startswith(k.COLLECTION_PREFIX):
            continue
        try:
            meta = await store.read_meta(name)
        except Exception as exc:  # noqa: BLE001  # one broken meta must not hide the rest
            log.warning("unreadable __meta__ in %s: %s", name, exc)
            continue
        if meta is not None and meta.machine == mine:
            found.append(meta)
    return sorted(found, key=lambda meta: meta.codebase_path)


def is_explicit_path(path: str) -> bool:
    """A real filesystem route rather than a short name: absolute, `~`- or `.`-relative.

    Everything else names an indexed codebase and is never resolved against the server's
    cwd: an MCP server's cwd is wherever the client launched it, and a name that silently
    means a different directory per client is worse than an error.
    """
    return path.startswith(("/", "~", "."))


def match_codebases(indexed: list, name: str) -> list:
    """The indexed codebases a short name denotes, from the most precise tier that matches.

    Tiers keep "bhive" unambiguous the day `bhive-tools` is indexed: exact folder name,
    then whole-segment path suffix (`couchbase/bhive`), then plain substring. Case is
    folded (agents inflect names freely; a unique match is a unique match), but a tie
    within a tier stays an error at the caller, never a guess.
    """
    wanted = k.nfc(name).strip("/").casefold()
    paths = [(meta, k.nfc(meta.codebase_path).casefold()) for meta in indexed]
    for tier in (
        lambda p: p.rsplit("/", 1)[-1] == wanted,
        lambda p: p.endswith("/" + wanted),
        lambda p: wanted in p,
    ):
        found = [meta for meta, p in paths if tier(p)]
        if found:
            return found
    return []


def _basename_example(indexed: list) -> str:
    """A short name that would actually work, for teaching in error text."""
    names = [meta.codebase_path.rsplit("/", 1)[-1] for meta in indexed]
    for meta, name in zip(indexed, names, strict=True):
        if names.count(name) == 1:
            return name
    return indexed[0].codebase_path


def _no_match_error(indexed: list, name: str) -> SearchError:
    if not indexed:
        return SearchError("nothing is indexed on this machine yet: call index "
                           "with the repository's absolute path first")
    listing = ", ".join(meta.codebase_path for meta in indexed)
    return SearchError(f'"{name}" does not name an indexed codebase. Indexed here: '
                       f'{listing}. Pass an absolute path or a unique folder name.')


def _ambiguous_error(matches: list, name: str) -> SearchError:
    listing = ", ".join(meta.codebase_path for meta in matches)
    return SearchError(f'"{name}" names {len(matches)} indexed codebases: {listing}. '
                       f'Pass more of the path to say which one.')


def in_workspace(codebase_path: str, roots: Sequence[str | Path]) -> bool:
    """Whether a codebase is what a workspace root points at.

    Containment counts both ways: a codebase equal to a root (the usual case; roots are
    what got indexed), a codebase *inside* a root (a workspace folder holding several
    repos), and a root inside the codebase (the CLI's cwd, somewhere within the repo).
    The registry is machine-wide, so this is the only signal that says "the plasma in
    front of you" when two plasmas are indexed.
    """
    target = PurePath(k.nfc(str(codebase_path)))
    for root in roots:
        try:
            resolved = PurePath(str(k.resolve_root(root)))
        except (OSError, RuntimeError):  # pragma: no cover - an unresolvable root
            continue
        if (target == resolved or target.is_relative_to(resolved)
                or resolved.is_relative_to(target)):
            return True
    return False


def _scoped(matches: list, roots: Sequence) -> list:
    """Narrow several matches by the workspace, when that yields a *sole* survivor.

    Scoping is a tie-breaker, never a filter: several workspace members stay ambiguous
    (all worth listing), and zero workspace members leaves the original set, since a
    short name may legitimately mean a codebase from another workspace.
    """
    if not roots:
        return matches
    inside = [meta for meta in matches if in_workspace(meta.codebase_path, roots)]
    return inside or matches


def match_one(indexed: list, name: str, *, roots: Sequence = ()):
    """The single codebase a short name denotes, or None when it names none.

    Several matches are first scoped to the workspace roots (a sole member of the current
    workspace wins); a remaining tie raises rather than guessing, since acting on the
    wrong codebase is worse than asking again.
    """
    matches = _scoped(match_codebases(indexed, name), roots)
    if len(matches) > 1:
        raise _ambiguous_error(matches, name)
    return matches[0] if matches else None


async def resolve_codebase(store: CouchbaseStore, path: str | None, *,
                           roots: Sequence = ()) -> str:
    """An explicit path wins; a short name resolves against the registry, scoped by the
    workspace; no `codebase` means "the" codebase: the only one indexed, or the only one
    of `roots` that is (§7.1).

    Short names are the grammar agents use: the first real session reached for `"bhive"`,
    not the absolute path (findings 2026-09-02). The workspace tier exists because the
    registry is machine-wide: a second `plasma` indexed from another workspace must not
    cost every session an error when the client's roots already say which one is meant.
    Zero and a true tie are still errors that say what to do: told nothing, an agent
    concludes the code does not exist and acts on that.
    """
    if path and is_explicit_path(path):
        return path
    indexed = await indexed_codebases(store)
    if path:
        found = match_one(indexed, path, roots=roots)
        if found is None:
            raise _no_match_error(indexed, path)
        return found.codebase_path
    if len(indexed) == 1:
        return indexed[0].codebase_path
    if not indexed:
        raise _no_match_error(indexed, "")
    scoped = _scoped(indexed, roots)
    if len(scoped) == 1:
        return scoped[0].codebase_path
    where = "in this workspace" if len(scoped) < len(indexed) else "indexed"
    listing = ", ".join(meta.codebase_path for meta in scoped)
    raise SearchError(f'{len(scoped)} codebases are {where}; pass `codebase` to say which '
                      f'one; the repo folder name is enough (e.g. '
                      f'codebase="{_basename_example(scoped)}"): {listing}')


async def resolve_search_target(store: CouchbaseStore, path: str | None,
                                subtree: str = "", *,
                                roots: Sequence = ()) -> tuple[str, str]:
    """The codebase to search and the subtree filter that remains after resolving it.

    Covers the one call shape `resolve_codebase` cannot: no `codebase`, several codebases,
    and a `subtree` whose first segment names one of them, the natural way an agent says
    "search the bhive codebase" (the verbatim first call of the first real session).
    Reinterpreting it is strictly compatible: without a `codebase` that call always errored.
    Only the exact-folder-name tier applies (a subtree filter that merely *contains* a
    codebase's name far more likely means the subtree), scoped by the workspace like every
    other short name.
    """
    if path:
        return await resolve_codebase(store, path, roots=roots), subtree
    try:
        return await resolve_codebase(store, None, roots=roots), subtree
    except SearchError:
        if not subtree:
            raise
        first, _, rest = k.nfc(subtree).strip("/").partition("/")
        wanted = first.casefold()
        matches = _scoped(
            [meta for meta in await indexed_codebases(store)
             if k.nfc(meta.codebase_path).casefold().rsplit("/", 1)[-1] == wanted],
            roots)
        if len(matches) == 1:
            return matches[0].codebase_path, rest
        raise


async def resolve_indexed_path(store: CouchbaseStore, path: str, *,
                               roots: Sequence = ()) -> str:
    """`codebase` as the registry knows it: explicit paths pass through, short names must
    name exactly one indexed codebase (workspace roots break ties). For the tools that
    *operate on* an existing index (sync, `delete`), where a name matching nothing is a
    wrong target, not a first run."""
    if is_explicit_path(path):
        return path
    indexed = await indexed_codebases(store)
    found = match_one(indexed, path, roots=roots)
    if found is None:
        raise _no_match_error(indexed, path)
    return found.codebase_path
