"""0.3 follow-up: (a) why did LIMIT 1000 return 200 rows? (b) what does the
sparse function actually do when handed a dense field?"""
import asyncio, math, os, random
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET", "cbcodesearch"), "_default", "spike_vec"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"

async def q(cluster, stmt, **p):
    rows = []
    async for r in cluster.query(stmt, QueryOptions(named_parameters=p,
                                                    timeout=timedelta(seconds=120))):
        rows.append(r)
    return rows

async def main():
    cluster = await Cluster.connect("couchbase://localhost:12000",
                                    ClusterOptions(PasswordAuthenticator("Administrator", "asdasd")))
    b = cluster.bucket(BUCKET); await b.on_connect()
    coll = b.scope(SCOPE).collection(COLL)
    qv = (await coll.get("c::000042")).content_as[dict]["dense_vector"]
    sq = (await coll.get("c::000042")).content_as[dict]["sparse_vector"]

    print("=== (a) rows returned vs LIMIT (dense ANN, nprobes=8, rerank=true) ===")
    for lim in (10, 50, 100, 150, 200, 250, 500, 1000):
        rows = await q(cluster, f"SELECT META(d).id AS id, APPROX_VECTOR_DISTANCE("
                                f'd.dense_vector, $qv, "COSINE", 8, true) AS dist '
                                f"FROM {KS} AS d ORDER BY dist ASC LIMIT {lim}", qv=qv)
        print(f"  LIMIT {lim:<5} -> {len(rows):>4} rows")

    print("\n  with explicit topNScan=2000:")
    for lim in (200, 500, 1000):
        rows = await q(cluster, f"SELECT META(d).id AS id, APPROX_VECTOR_DISTANCE("
                                f'd.dense_vector, $qv, "COSINE", 8, true, 2000) AS dist '
                                f"FROM {KS} AS d ORDER BY dist ASC LIMIT {lim}", qv=qv)
        print(f"  LIMIT {lim:<5} -> {len(rows):>4} rows")

    print("\n  without rerank (…, 8, false):")
    for lim in (200, 500, 1000):
        rows = await q(cluster, f"SELECT META(d).id AS id, APPROX_VECTOR_DISTANCE("
                                f'd.dense_vector, $qv, "COSINE", 8, false) AS dist '
                                f"FROM {KS} AS d ORDER BY dist ASC LIMIT {lim}", qv=qv)
        print(f"  LIMIT {lim:<5} -> {len(rows):>4} rows")

    print("\n=== sparse: rows returned vs LIMIT ===")
    for lim in (10, 200, 500, 1000):
        rows = await q(cluster, f"SELECT META(s).id AS id, SPARSE_VECTOR_DISTANCE("
                                f"s.sparse_vector, $sq, 3) AS dist "
                                f"FROM {KS} AS s ORDER BY dist ASC LIMIT {lim}", sq=sq)
        print(f"  LIMIT {lim:<5} -> {len(rows):>4} rows")

    print("\n=== (b) SPARSE_VECTOR_DISTANCE handed a DENSE field ===")
    rows = await q(cluster, f"SELECT META(s).id AS id, SPARSE_VECTOR_DISTANCE("
                            f"s.dense_vector, $sq, 3) AS dist "
                            f"FROM {KS} AS s ORDER BY dist ASC LIMIT 5", sq=sq)
    print(f"  rows: {len(rows)}; sample: {rows[:3]}")
    plan = await q(cluster, f"EXPLAIN SELECT META(s).id AS id, SPARSE_VECTOR_DISTANCE("
                            f"s.dense_vector, $sq, 3) AS dist "
                            f"FROM {KS} AS s ORDER BY dist ASC LIMIT 5", sq=sq)
    import json
    txt = json.dumps(plan)
    for probe in ("PrimaryScan", "IndexScan3", "ix_sparse", "ix_dense", "#primary"):
        print(f"  plan mentions {probe:<14}: {probe in txt}")

    print("\n=== control: correct field, is the vector index actually used? ===")
    plan = await q(cluster, f"EXPLAIN SELECT META(s).id AS id, SPARSE_VECTOR_DISTANCE("
                            f"s.sparse_vector, $sq, 3) AS dist "
                            f"FROM {KS} AS s ORDER BY dist ASC LIMIT 5", sq=sq)
    txt = json.dumps(plan)
    for probe in ("PrimaryScan", "ix_sparse", "#primary"):
        print(f"  plan mentions {probe:<14}: {probe in txt}")

asyncio.run(main())
