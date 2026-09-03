"""Would a composite vector index cover a path exclusion that the current one will not?

Step 7.0e settled *what to do* by measurement (extensions in SQL, path patterns
client-side), but not *why the planner refuses to cover a leading-wildcard predicate*,
nor whether a different index shape would change its mind. Open questions:

1. Does making the scalar a leading **key** rather than an INCLUDE column change the
   plan for `NOT LIKE '%_test.go'`? (Prediction: no. The blocker is sargability, not
   key-vs-payload; a leading wildcard can form no span either way.)
2. Does a **derived boolean** key (`isTest`) turn the exclusion into a covered equality,
   the way `fileExtension NOT IN [...]` already is? (Prediction: yes, and that is the
   only shape that could win, at the price of a schema change and a re-index.)

Run in a scratch collection with synthetic vectors, never against a real corpus: the
question is plan *shape*, which EXPLAIN answers on fifty documents as well as on fifty
thousand. The collection is dropped at the end.
"""

from __future__ import annotations

import asyncio
import random
import sys

sys.path.insert(0, ".")

from cbcodesearch.config import load_settings
from cbcodesearch.store.couchbase import CouchbaseStore

COLLECTION = "spike_s72_composite"
DIMENSION = 768
DOCUMENTS = 60
BUILD_TIMEOUT = 180.0


def document(index: int) -> dict:
    is_test = index % 3 == 0
    name = f"pkg/thing_{index}_test.go" if is_test else f"pkg/thing_{index}.go"
    return {
        "type": "chunk",
        "relativePath": name,
        "fileExtension": ".go",
        "isTest": is_test,
        "content": f"func Thing{index}() {{}}",
        "dense_vector": [random.random() for _ in range(DIMENSION)],
    }


INDEXES = {
    # What production builds today: vector key, scalars as payload.
    "s72_include": '(dense_vector VECTOR) INCLUDE (relativePath, fileExtension, isTest)',
    # Composite with a *low-cardinality* leading key. relativePath is deliberately not
    # tried as a key: it is unique per file, so it would shatter the vector space.
    "s72_composite_ext": '(fileExtension, dense_vector VECTOR) INCLUDE (relativePath, isTest)',
    # The only shape that can make the exclusion an equality.
    "s72_composite_istest": '(isTest, dense_vector VECTOR) INCLUDE (relativePath, fileExtension)',
}

PREDICATES = {
    "path NOT LIKE '%_test.go'": "NOT (c.relativePath LIKE '%!_test.go' ESCAPE '!')",
    "ext NOT IN ['.md']": "c.fileExtension NOT IN ['.md']",
    "isTest = false": "c.isTest = false",
}


def verdict(plan: str) -> str:
    covered = "covers" in plan
    fetch = "Fetch" in plan
    return (f"covers={'Y' if covered else 'N'} fetch={'Y' if fetch else 'N'}  "
            f"{'COVERED' if covered and not fetch else 'FETCH-THEN-FILTER'}")


async def main() -> None:
    settings = load_settings(env_file=".env.local")
    store = CouchbaseStore(settings)
    await store.open()
    keyspace = store.keyspace(COLLECTION)
    try:
        print(f"creating scratch collection {COLLECTION}")
        await store.create_collection(COLLECTION)
        collection = await store.collection(COLLECTION)
        for index in range(DOCUMENTS):
            await collection.upsert(f"c::{index}", document(index))
        print(f"  {DOCUMENTS} synthetic documents written")

        for name, shape in INDEXES.items():
            ddl = (f"CREATE VECTOR INDEX {name} IF NOT EXISTS ON {keyspace}{shape} "
                   f'USING GSI WITH {{"dimension": {DIMENSION}, "similarity": "COSINE", '
                   f'"description": "IVF,SQ8", "defer_build": true}}')
            try:
                await store.query(ddl, named_parameters={})
                print(f"  created {name}")
            except Exception as exc:  # noqa: BLE001
                print(f"  FAILED to create {name}: {str(exc)[:200]}")

        names = ", ".join(INDEXES)
        await store.query(f"BUILD INDEX ON {keyspace}({names}) USING GSI",
                          named_parameters={})
        print("  building…")
        for _ in range(int(BUILD_TIMEOUT)):
            rows = await store.query(
                "SELECT name, state FROM system:indexes WHERE keyspace_id = $c",
                named_parameters={"c": COLLECTION})
            states = {r["name"]: r["state"] for r in rows}
            if all(states.get(n) == "online" for n in INDEXES):
                print(f"  online: {states}")
                break
            await asyncio.sleep(1.0)
        else:
            print(f"  gave up waiting; states={states}")

        vector = [random.random() for _ in range(DIMENSION)]
        print()
        for index_name in INDEXES:
            print(f"=== {index_name}")
            for label, where in PREDICATES.items():
                statement = (
                    f'SELECT RAW {{"id": META(c).id}} FROM {keyspace} AS c '
                    f'USE INDEX ({index_name} USING GSI) WHERE {where} '
                    f'ORDER BY APPROX_VECTOR_DISTANCE(c.dense_vector, $qv, "COSINE") ASC '
                    f'LIMIT 5')
                try:
                    plan = str(await store.query("EXPLAIN " + statement,
                                                 named_parameters={"qv": vector}))
                    used = index_name if index_name in plan else "OTHER INDEX"
                    print(f"    {label:28s} {verdict(plan)}  served-by={used}")
                except Exception as exc:  # noqa: BLE001
                    print(f"    {label:28s} EXPLAIN failed: {str(exc)[:120]}")
            print()
    finally:
        try:
            await store.drop_collection(COLLECTION)
            print(f"dropped scratch collection {COLLECTION}")
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: could not drop {COLLECTION}: {exc}")
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
