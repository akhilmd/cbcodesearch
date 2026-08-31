"""0.5 follow-up 2: sparse ANN returns 5 of 8 genuinely-matching rare/ docs.
Is it the filter, nprobes, or query-term pruning (P-INV-22)?"""
import asyncio, os, random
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
    b = c.bucket(BUCKET); await b.on_connect()
    sq = [sorted(random.sample(range(300),20)), [1.0]*20]
    qt = set(sq[0])
    allrows = await q(c, f"SELECT META(d).id AS id, d.relativePath, d.sparse_vector FROM {KS} AS d")
    truth_all  = {r["id"] for r in allrows if qt & set(r["sparse_vector"][0])}
    truth_rare = {r["id"] for r in allrows if r["relativePath"].startswith("rare/") and qt & set(r["sparse_vector"][0])}
    print(f"corpus {len(allrows)}; docs sharing >=1 query term: {len(truth_all)}; of those under rare/: {len(truth_rare)}\n")

    print("A. UNFILTERED sparse arm: can it even see all matching docs?")
    for lim in (100, 1000):
        rows = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY "
                          f"SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, {lim}) ASC LIMIT {lim}",
                       named_parameters={"sq":sq})
        got=set(rows)
        print(f"  LIMIT/topNScan {lim:<5} -> {len(rows)} rows; "
              f"recall of true matches {len(got & truth_all)}/{len(truth_all)}; "
              f"rare found {len(got & truth_rare)}/{len(truth_rare)}")

    print("\nB. FILTERED to rare/ (1%), varying nprobes")
    for np_ in (1, 8, 64, 256):
        rows = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d WHERE d.relativePath LIKE 'rare/%' "
                          f"ORDER BY SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, {np_}, 500) ASC LIMIT 50",
                       named_parameters={"sq":sq})
        print(f"  nprobes={np_:<4} -> {len(rows)} rows; rare recall {len(set(rows) & truth_rare)}/{len(truth_rare)}")

    print("\nC. Is it query-term pruning? shrink the query to few terms")
    for nterms in (1, 3, 20):
        s2 = [sq[0][:nterms], [1.0]*nterms]
        t2 = {r["id"] for r in allrows if r["relativePath"].startswith("rare/")
              and set(s2[0]) & set(r["sparse_vector"][0])}
        rows = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d WHERE d.relativePath LIKE 'rare/%' "
                          f"ORDER BY SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, 500) ASC LIMIT 50",
                       named_parameters={"sq":s2})
        print(f"  query terms={nterms:<3} -> {len(rows)} rows; true rare matches {len(t2)}; "
              f"recall {len(set(rows) & t2)}/{len(t2)}")

    print("\nD. brute-force control (no vector index): SQL++ over stored vectors")
    print(f"  true rare matches = {len(truth_rare)} (computed in Python from stored sparse_vector)")
asyncio.run(main())
