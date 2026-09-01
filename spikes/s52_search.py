"""Step 5.2: what does a real search cost, and where does the time go?

`search()` does four things per call: embed the query, read `__stats__`, run the fused
statement, hydrate over KV. Only the third was measured in Phase 0 (5.5 ms server-side on
1k synthetic documents), and the first is an HTTP round trip to Ollama that no query tuning
will shrink, so the split matters more than the total before 5.5 tunes anything.

    .venv/bin/python spikes/s52_search.py [~/mirrors/plasma]
"""
import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.search.hybrid import search
from cbcodesearch.store.couchbase import CouchbaseStore

QUERIES = [
    "reclaim log space below an offset",
    "how are tombstones purged during compaction",
    "recovery after an unclean shutdown",
    "lssCtx",
    "what validates the config",
]
ROUNDS = 10


async def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/mirrors/plasma").expanduser()
    settings = load_settings(env_file=Path(__file__).resolve().parent.parent / ".env.local")

    store = CouchbaseStore(settings)
    await store.open()
    async with OllamaEmbedder(settings) as embedder:
        print(f"{root}\n")
        for query in QUERIES:
            result = await search(query, root=root, settings=settings, store=store,
                                  embedder=embedder, limit=5)
            print(f"  {query!r}: {len(result.hits)} hits, "
                  f"{'+'.join(a.removeprefix('ix_') for a in result.arms)}")
            for hit in result.hits[:3]:
                print(f"      {hit.score:.4f}  {hit.location}")

        # Where the time goes. The embedding is warm by now, the steady state an agent
        # sees; a cold model adds seconds and is a different measurement.
        totals, embeddings = [], []
        for _ in range(ROUNDS):
            for query in QUERIES:
                started = time.monotonic()
                await embedder.embed_query(query)
                embeddings.append((time.monotonic() - started) * 1000)
                started = time.monotonic()
                await search(query, root=root, settings=settings, store=store,
                             embedder=embedder, limit=10)
                totals.append((time.monotonic() - started) * 1000)

        print(f"\n  search p50 {statistics.median(totals):.0f} ms "
              f"(p90 {sorted(totals)[int(len(totals) * 0.9)]:.0f} ms) over "
              f"{len(totals)} calls")
        print(f"  of which embedding the query: p50 "
              f"{statistics.median(embeddings):.0f} ms")
    await store.close()


asyncio.run(main())
