"""What the two exclusion plan shapes actually cost, and whether the slow one is avoidable.

Round 1 (s70) found no starvation (even an exclusion removing most of a Go repo returned
a full result set) but two very different plans:

- **covered**: `fileExtension NOT IN [...]` keeps `covers`, keeps `limit` pushed into the
  IndexScan, no Fetch. The fast path inclusions already enjoy.
- **fetch-then-filter**: a leading-wildcard `NOT LIKE '%_test.go'` loses `covers` and the
  pushed limit, gains a `Fetch` and an outer `Filter`. Correct, but it reads documents.

Open questions: cost, and whether a different formulation keeps the cover, i.e. is it the
*negation* or the *leading wildcard* that breaks it? Measured on the largest corpus, over
the fused statement that actually runs, not a single arm.

Read-only.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time

sys.path.insert(0, ".")

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.search.hybrid import fusion_statement, indexed_codebases
from cbcodesearch.sparse.bm25 import encode_query
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import dense_arm
from cbcodesearch.store.stats import StatsStore

QUERY = "index build and mutation handling"
LIMIT = 12
REPEATS = 5


def shapes() -> list[tuple[str, str]]:
    return [
        ("baseline, no filter", ""),
        ("covered: ext NOT IN ['.md']", "d.fileExtension NOT IN ['.md']"),
        ("covered?: anchored LIKE 'secondary%'",
         "d.relativePath LIKE 'secondary%' ESCAPE '!'"),
        ("wildcard, POSITIVE: LIKE '%!_test.go'",
         "d.relativePath LIKE '%!_test.go' ESCAPE '!'"),
        ("wildcard, NEGATED via NOT(...): NOT (LIKE '%!_test.go')",
         "NOT (d.relativePath LIKE '%!_test.go' ESCAPE '!')"),
        ("wildcard, NEGATED via NOT LIKE: NOT LIKE '%!_test.go'",
         "d.relativePath NOT LIKE '%!_test.go' ESCAPE '!'"),
    ]


async def timed(store, statement, parameters, repeats=REPEATS):
    """Best-of and median wall clock, so one cold outlier does not decide anything."""
    times, rows = [], []
    for _ in range(repeats):
        started = time.monotonic()
        result = await store.query(statement, named_parameters=parameters)
        times.append((time.monotonic() - started) * 1000)
        rows = result
    return min(times), statistics.median(times), len(rows)


async def main() -> None:
    settings = load_settings(env_file=".env.local")
    store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)
    await store.open()
    await embedder.open()
    try:
        metas = await indexed_codebases(store)
        target = next((m for m in metas if m.codebase_path.endswith("indexing")), metas[0])
        collection = k.collection_name(target.codebase_path)
        keyspace = store.keyspace(collection)
        stats = await StatsStore(store, collection).read()
        print(f"corpus: {target.codebase_path}  ({stats.document_count} chunks)\n")

        vector = await embedder.embed_query(QUERY)
        sparse = encode_query(QUERY, df=stats.df, document_count=stats.document_count)

        print("--- single dense arm ---")
        for label, where in shapes():
            statement = dense_arm(keyspace, vector="$qv", limit=LIMIT, where=where)
            explained = await store.query("EXPLAIN " + statement,
                                          named_parameters={"qv": vector})
            blob = str(explained)
            covered = "covers" in blob
            fetch = "Fetch" in blob
            best, median, count = await timed(store, statement, {"qv": vector})
            print(f"  {label:52s} covers={str(covered):5s} fetch={str(fetch):5s} "
                  f"rows={count:2d}  best={best:7.1f}ms median={median:7.1f}ms")

        print("\n--- fused statement (what actually runs) ---")
        for label, where in [("baseline, no filter", ""),
                             ("covered: ext NOT IN ['.md']", "EXT"),
                             ("wildcard: NOT LIKE '%_test.go'", "PATH")]:
            if where == "EXT":
                statement = fusion_statement(
                    keyspace, limit=LIMIT, arm_k=settings.arm_k(LIMIT),
                    weight_dense=settings.fusion_weight_dense,
                    weight_sparse=settings.fusion_weight_sparse,
                    include=None, subtree="")
                statement = statement.replace(
                    "WHERE ", "WHERE d.fileExtension NOT IN ['.md'] AND ", 1)
            elif where == "PATH":
                statement = fusion_statement(
                    keyspace, limit=LIMIT, arm_k=settings.arm_k(LIMIT),
                    weight_dense=settings.fusion_weight_dense,
                    weight_sparse=settings.fusion_weight_sparse)
                statement = statement.replace(
                    "ORDER BY APPROX",
                    "WHERE NOT (d.relativePath LIKE '%!_test.go' ESCAPE '!') "
                    "ORDER BY APPROX", 1)
                statement = statement.replace(
                    "ORDER BY SPARSE",
                    "WHERE NOT (s.relativePath LIKE '%!_test.go' ESCAPE '!') "
                    "ORDER BY SPARSE", 1)
            else:
                statement = fusion_statement(
                    keyspace, limit=LIMIT, arm_k=settings.arm_k(LIMIT),
                    weight_dense=settings.fusion_weight_dense,
                    weight_sparse=settings.fusion_weight_sparse)
            params = {"qv": vector, "sq": sparse.as_pair()}
            try:
                best, median, count = await timed(store, statement, params)
                print(f"  {label:52s} rows={count:2d}  best={best:7.1f}ms "
                      f"median={median:7.1f}ms")
            except Exception as exc:  # noqa: BLE001
                print(f"  {label:52s} FAILED: {str(exc)[:120]}")
    finally:
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
