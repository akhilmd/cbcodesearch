"""0.5 follow-up: sparse+1% filter returned 5/10. Term overlap, or scan depth?"""
import asyncio, json, os, random
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default", "spike_filter"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
random.seed(23)
async def q(c,s,**kw): return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=90), **kw))]

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect(); coll = b.scope(SCOPE).collection(COLL)
    # Rebuilding the previous run's query vector is impractical (it consumed randoms after
    # the corpus); take a fresh one and compute ground truth locally.
    sq = [sorted(random.sample(range(300),20)), [1.0]*20]
    qterms = set(sq[0])

    rare = await q(c, f"SELECT META(d).id AS id, d.sparse_vector FROM {KS} AS d "
                      f"WHERE d.relativePath LIKE 'rare/%'")
    hits = [r["id"] for r in rare if qterms & set(r["sparse_vector"][0])]
    print(f"rare/ docs: {len(rare)};  sharing >=1 query term: {len(hits)}  <- local ground truth")

    for tns in (10, 50, 200, 1000):
        rows = await q(c, f"SELECT META(d).id AS id FROM {KS} AS d "
                          f"WHERE d.relativePath LIKE 'rare/%' ORDER BY "
                          f"SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, {tns}) ASC LIMIT 10",
                       named_parameters={"sq":sq})
        print(f"  topNScan={tns:<5} -> {len(rows)} rows"
              f"{'   == ground truth' if len(rows)==len(hits) else ''}")

    print("\ncontrol: dense arm, same 1% filter, varying topNScan (no overlap constraint)")
    import math
    qv=[random.gauss(0,1) for _ in range(768)]
    n=math.sqrt(sum(x*x for x in qv)); qv=[x/n for x in qv]
    for tns in (10, 200):
        rows = await q(c, f"SELECT META(d).id AS id FROM {KS} AS d "
                          f"WHERE d.relativePath LIKE 'rare/%' ORDER BY "
                          f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {tns}) ASC LIMIT 10',
                       named_parameters={"qv":qv})
        print(f"  topNScan={tns:<5} -> {len(rows)} rows")
asyncio.run(main())
