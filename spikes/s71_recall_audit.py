"""Is the ANN index actually returning the right neighbours, or has it drifted?

The layer the session A/B cannot see. A whole-session result conflates corpus integrity,
index health, retrieval quality, tool usability and agent behaviour; when a search comes
back full of test files, "the index drifted" and "that is what the embedding model
believes" produce the identical symptom and the identical bad session.

This separates them, per collection, without touching anything:

- **Recall against near-exhaustive probing.** The production scan probes
  `adaptive_nprobes(n)` cells. Re-run the same query at `NPROBES_MAX` and at a
  deliberately huge probe count: if the top-k moves, the production scan is
  under-probing and every ranking judgement above it was made on a partial scan.
- **Recall against brute force.** Pull every dense vector and rank by exact cosine in
  Python. The only answer that owes nothing to the index: if brute force agrees with the
  ANN, the index is faithful and a junk-looking result set is the embedding's honest
  opinion (a retrieval-quality question, not an index one).

Read-only: SELECT only, no DDL, no writes.
"""

from __future__ import annotations

import asyncio
import math
import sys

sys.path.insert(0, ".")

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.search.hybrid import indexed_codebases
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import (
    NPROBES_MAX,
    adaptive_nprobes,
    dense_arm,
)
from cbcodesearch.store.stats import StatsStore

TOP_K = 12

#: The queries that actually produced the suspect result sets, so this audits the real
#: complaint rather than a convenient one.
CASES = {
    "magma": "TTL expiry document expiration compaction callback",
    "plasma": "page compaction and delta chain handling",
    "indexing": "index build and mutation handling",
}


def cosine_distance(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 1.0
    return 1.0 - dot / (na * nb)


async def ann_ids(store, keyspace, vector, *, nprobes: int, limit: int) -> list[str]:
    statement = dense_arm(keyspace, vector="$qv", limit=limit, nprobes=nprobes)
    rows = await store.query(statement, named_parameters={"qv": vector})
    return [row["id"] for row in rows]


async def brute_force_ids(store, keyspace, vector, *, limit: int) -> tuple[list[str], int]:
    """Exact top-k over every stored dense vector. Owes nothing to the index."""
    rows = await store.query(
        f"SELECT RAW {{'id': META(c).id, 'v': c.dense_vector}} FROM {keyspace} AS c "
        f"WHERE c.type = 'chunk' AND c.dense_vector IS NOT MISSING",
        named_parameters={})
    scored = [(cosine_distance(vector, row["v"]), row["id"])
              for row in rows if row.get("v")]
    scored.sort()
    return [identifier for _, identifier in scored[:limit]], len(scored)


def overlap(a: list[str], b: list[str]) -> float:
    return len(set(a) & set(b)) / len(a) if a else 0.0


async def main() -> None:
    settings = load_settings(env_file=".env.local")
    store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)
    await store.open()
    await embedder.open()
    try:
        for meta in await indexed_codebases(store):
            name = meta.codebase_path.rsplit("/", 1)[-1]
            if name not in CASES:
                continue
            collection = k.collection_name(meta.codebase_path)
            keyspace = store.keyspace(collection)
            stats = await StatsStore(store, collection).read()
            production = adaptive_nprobes(stats.document_count)
            query = CASES[name]

            print(f"\n{'=' * 76}\n{name}: {stats.document_count} chunks, "
                  f"production nprobes={production} (max {NPROBES_MAX})")
            print(f"  query: {query!r}")
            vector = await embedder.embed_query(query)

            baseline = await ann_ids(store, keyspace, vector, nprobes=production,
                                     limit=TOP_K)
            deeper = await ann_ids(store, keyspace, vector, nprobes=NPROBES_MAX,
                                   limit=TOP_K)
            huge = await ann_ids(store, keyspace, vector, nprobes=4096, limit=TOP_K)
            exact, counted = await brute_force_ids(store, keyspace, vector, limit=TOP_K)

            print(f"  scanned {counted} vectors by brute force")
            print(f"  recall@{TOP_K} vs nprobes={NPROBES_MAX:<5d} "
                  f"{overlap(baseline, deeper) * 100:5.1f}%")
            print(f"  recall@{TOP_K} vs nprobes=4096  {overlap(baseline, huge) * 100:5.1f}%")
            print(f"  recall@{TOP_K} vs BRUTE FORCE   "
                  f"{overlap(baseline, exact) * 100:5.1f}%   <-- the one that matters")

            documents = await store.get_many(collection, list(dict.fromkeys(
                [*baseline[:5], *exact[:5]])))

            def show(label, ids):
                print(f"  {label}")
                for position, identifier in enumerate(ids[:5], start=1):
                    doc = documents.get(identifier) or {}
                    path = doc.get("relativePath", identifier[:40])
                    print(f"     {position}. {path}:{doc.get('startLine', '?')}")

            show("production ANN top 5:", baseline)
            show("brute-force  top 5:", exact)
    finally:
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
