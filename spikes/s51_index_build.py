"""Step 5.1 gate: build the vector indexes on a real, already-loaded collection.

Unit tests fake the query service and live tests build over 200 synthetic documents; neither
answers the two questions only a real corpus can:

  1. **How long does the build take** on a collection loaded by the Phase 4 pipeline (plasma:
     4,201 chunks of 768 dimensions)? This decides whether the build belongs at the end of
     `build_index` or must be reported and awaited separately.
  2. **Do the arms return distances**, not just a plan naming the index? P-INV-24's failure
     mode is a query that answers wrongly, so the runtime backstop is a non-null distance on
     real vectors.

    .venv/bin/python spikes/s51_index_build.py ~/projects/plasma [--rebuild]
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.sparse.bm25 import encode_query
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import (
    DENSE_INDEX,
    SPARSE_INDEX,
    IndexManager,
    dense_arm,
    sparse_arm,
)
from cbcodesearch.store.stats import StatsStore

QUERY = "reclaim log space below an offset"


async def main():
    root = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.cwd()
    rebuild = "--rebuild" in sys.argv
    settings = load_settings(env_file=Path(__file__).resolve().parent.parent / ".env.local")
    collection = k.collection_name(root)

    store = CouchbaseStore(settings)
    await store.open()
    async with OllamaEmbedder(settings) as embedder:
        info = embedder.info
        print(f"{root} -> {collection} (dim {info.dimension})")
        chunks = await store.scan_all_chunk_keys(collection)
        print(f"  {len(chunks)} chunk documents already loaded")

        manager = IndexManager(store, collection, codebase_path=str(root))
        print(f"  states before: {await manager.states()}")

        started = time.monotonic()
        outcome = await manager.rebuild(dimension=info.dimension) if rebuild \
            else await manager.ensure(dimension=info.dimension)
        print(f"  created {list(outcome.created)}, built {list(outcome.built)} "
              f"in {time.monotonic() - started:.1f}s")
        print(f"  states after:  {outcome.states}")

        servable = await manager.servability(dimension=info.dimension)
        print(f"  servable arms: {sorted(servable.arms)} (fusable={servable.fusable})")

        # The runtime backstop: real vectors, real distances, nothing null.
        keyspace = store.keyspace(collection)
        dense_vector = await embedder.embed_query(QUERY)
        stats = await StatsStore(store, collection).read()
        sparse_vector = encode_query(QUERY, df=stats.df,
                                     document_count=stats.document_count).as_pair()
        for name, arm, parameter, value in (
                (DENSE_INDEX, dense_arm, "qv", dense_vector),
                (SPARSE_INDEX, sparse_arm, "sq", sparse_vector)):
            statement = arm(keyspace, vector=f"${parameter}", limit=5)
            started = time.monotonic()
            rows = await store.query(statement, named_parameters={parameter: value})
            elapsed = (time.monotonic() - started) * 1000
            # The arm projects `id` only (P9), so the distances come from a diagnostic
            # statement built beside it: a null distance is P-INV-24's signature.
            alias = "d" if name == DENSE_INDEX else "s"
            distance = statement.split("ORDER BY ")[1].split(" ASC")[0]
            distances = await store.query(
                f'SELECT RAW {{"dist": {distance}, "path": {alias}.relativePath}} '
                f"FROM {keyspace} AS {alias} ORDER BY {distance} ASC LIMIT 3",
                named_parameters={parameter: value})
            print(f"  {name}: {len(rows)} rows in {elapsed:.0f} ms")
            for row in distances[:3]:
                print(f"      {row['dist']!r:>22}  {row['path']}")
    await store.close()


asyncio.run(main())
