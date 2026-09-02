"""FileFilter against every indexed codebase, which is the point: they differ.

Six corpora with different test conventions (`_test.go`, `_test.cc`, `Test.java`-ish),
documentation habits (a README-heavy repo, a docs/ tree, none at all) and directory
shapes. A filter that works on plasma and quietly does nothing on kv_engine is not a
feature.

For each corpus: how much each exclusion removes, whether a conceptual query's top hits
change, and what it costs. Read-only.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time

sys.path.insert(0, ".")

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.search.hybrid import indexed_codebases, search
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore

#: Deliberately conceptual, so the corpus decides what surfaces rather than the query.
QUERIES = [
    "how is configuration validated at startup",
    "background task scheduling and intervals",
    "error handling when a write fails",
]
EXCLUDES = ["_test.go", "_test.cc", "test", ".md"]
LIMIT = 10


def is_testish(path: str) -> bool:
    low = path.casefold()
    return ("_test." in low or low.startswith("test") or "/test" in low
            or "test_" in low.rsplit("/", 1)[-1])


async def composition(store, collection) -> dict:
    """What the corpus is made of, straight from the index."""
    rows = await store.query(
        f"SELECT c.fileExtension AS ext, COUNT(*) AS n "
        f"FROM {store.keyspace(collection)} AS c "
        f"WHERE c.type = 'chunk' GROUP BY c.fileExtension ORDER BY n DESC",
        named_parameters={})
    return {row.get("ext") or "(none)": row["n"] for row in rows}


async def main() -> None:
    settings = load_settings(env_file=".env.local")
    store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)
    await store.open()
    await embedder.open()
    try:
        for meta in await indexed_codebases(store):
            name = meta.codebase_path.rsplit("/", 1)[-1]
            collection = k.collection_name(meta.codebase_path)
            print(f"\n{'=' * 78}\n{name}  ({meta.codebase_path})")
            try:
                mix = await composition(store, collection)
            except Exception as exc:  # noqa: BLE001
                print(f"  composition unavailable: {exc}")
                mix = {}
            top = ", ".join(f"{ext} {n}" for ext, n in list(mix.items())[:6])
            print(f"  chunk mix: {top}")

            for query in QUERIES:
                plain = await search(query, root=meta.codebase_path, settings=settings,
                                     store=store, embedder=embedder, limit=LIMIT,
                                     compact=True)
                started = time.monotonic()
                filtered = await search(query, root=meta.codebase_path,
                                        settings=settings, store=store,
                                        embedder=embedder, limit=LIMIT, compact=True,
                                        exclude=EXCLUDES)
                elapsed = (time.monotonic() - started) * 1000

                before = [h.relative_path for h in plain.hits]
                after = [h.relative_path for h in filtered.hits]
                tests_before = sum(1 for p in before if is_testish(p))
                docs_before = sum(1 for p in before if p.casefold().endswith(".md"))
                leaked = [p for p in after if is_testish(p) or p.casefold().endswith(".md")]
                print(f"\n  q: {query}")
                print(f"     plain    {len(before):2d} hits: {tests_before} test, "
                      f"{docs_before} md   top: {before[0] if before else '-'}")
                print(f"     excluded {len(after):2d} hits: {elapsed:6.1f}ms          "
                      f"top: {after[0] if after else '-'}")
                if leaked:
                    print(f"     !! LEAKED past the filter: {leaked}")
                if before and after and before[0] != after[0]:
                    print("     -> the top hit changed")
    finally:
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
