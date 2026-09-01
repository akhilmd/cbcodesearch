"""2.5: what should KV_CONCURRENCY be?

The async SDK has no multi-ops (P-INV-35), so every batch is a bounded gather over single
operations and the bound is a real tuning decision. At 130k chunks the difference between
4k/s and 15k/s is minutes of the indexing budget.

Sweeps concurrency over a fixed corpus, three times each, reporting the median.
"""
import asyncio
import statistics
import time
import uuid

from cbcodesearch.config import load_settings
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.schema import Chunk

N = 2000
LEVELS = [1, 4, 8, 16, 32, 64, 128, 256]
REPEATS = 3


def documents(n: int, salt: str) -> dict:
    out = {}
    for i in range(n):
        content = f"func body {salt} {i}"
        chunk = Chunk(relative_path="bench.go", start_line=i, end_line=i + 3,
                      content=content, content_hash=k.chunk_hash("bench.go", content),
                      language="go", dense_vector=[0.01] * 768,
                      sparse_vector=[[i % 65536], [1.0]])
        out[k.chunk_key("bench.go", content)] = chunk.to_document()
    return out


async def main():
    settings = load_settings(env_file=".env.local")
    store = CouchbaseStore(settings)
    await store.open()
    name = f"bench_{uuid.uuid4().hex[:10]}"
    await store.create_collection(name)
    print(f"collection {name}, {N} chunk documents with 768-float vectors\n")
    print(f"{'concurrency':>12} {'insert/s':>10} {'get/s':>10} {'remove/s':>10}")
    try:
        for level in LEVELS:
            inserts, gets, removes = [], [], []
            for repeat in range(REPEATS):
                docs = documents(N, f"{level}-{repeat}")

                t0 = time.monotonic()
                result = await store.insert_many(name, docs, concurrency=level)
                inserts.append(N / (time.monotonic() - t0))
                assert len(result.stored) == N, result.failed

                t0 = time.monotonic()
                found = await store.get_many(name, list(docs), concurrency=level)
                gets.append(N / (time.monotonic() - t0))
                assert len(found) == N

                t0 = time.monotonic()
                await store.remove_many(name, list(docs), concurrency=level)
                removes.append(N / (time.monotonic() - t0))

            print(f"{level:>12} {statistics.median(inserts):>10.0f} "
                  f"{statistics.median(gets):>10.0f} {statistics.median(removes):>10.0f}")
    finally:
        await store.drop_collection(name)
        await store.close()


asyncio.run(main())
