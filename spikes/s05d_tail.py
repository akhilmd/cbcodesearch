"""0.5 follow-up 3: sparse ANN returned 5 of 8 matching rare/ docs. Are the 3 missing
ones the low-scoring tail (acceptable ANN behaviour) or arbitrary (a real problem)?"""
import asyncio, os, random
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions
BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default", "spike_filter"
KS=f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
random.seed(23)
async def q(c,s,**kw): return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=90),**kw))]
async def main():
    c=await Cluster.connect("couchbase://localhost:12000",
                            ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b=c.bucket(BUCKET); await b.on_connect()
    sq=[sorted(random.sample(range(300),20)),[1.0]*20]
    qmap=dict(zip(sq[0],sq[1]))
    rows=await q(c,f"SELECT META(d).id AS id, d.sparse_vector FROM {KS} AS d WHERE d.relativePath LIKE 'rare/%'")
    truth=[]
    for r in rows:
        idx,val=r["sparse_vector"]
        dot=sum(qmap.get(i,0.0)*v for i,v in zip(idx,val))
        if dot>0: truth.append((r["id"],dot))
    truth.sort(key=lambda kv:-kv[1])
    print("true ranking of matching rare/ docs (by exact dot):")
    for i,(d,s) in enumerate(truth): print(f"  {i}. {d}  dot={s:.3f}")

    got=await q(c,f"SELECT META(d).id AS id, SPARSE_VECTOR_DISTANCE(d.sparse_vector,$sq,8,500) AS dist "
                  f"FROM {KS} AS d WHERE d.relativePath LIKE 'rare/%' ORDER BY dist ASC LIMIT 50",
                named_parameters={"sq":sq})
    print("\nreturned by sparse ANN:")
    for i,r in enumerate(got): print(f"  {i}. {r['id']}  dist={r['dist']:.3f}  (=-dot {-r['dist']:.3f})")
    gotset={r["id"] for r in got}
    missing=[(d,s) for d,s in truth if d not in gotset]
    print(f"\nmissing {len(missing)}: " + ", ".join(f"{d}(dot={s:.3f})" for d,s in missing))
    ranks=[i for i,(d,_) in enumerate(truth) if d not in gotset]
    print(f"their true ranks: {ranks} out of 0..{len(truth)-1}")
    topk_ok = all(d in gotset for d,_ in truth[:len(got)])
    print(f"\nVERDICT: the {len(got)} returned are exactly the true top-{len(got)}: {topk_ok}")
asyncio.run(main())
