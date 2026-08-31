"""Is the DOC side capped too? Docs in spike_vec carry 60 terms. A <=10-term query
should score exactly against all 60 if the document vector is stored in full."""
import asyncio, os, random
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions
BUCKET,SCOPE,COLL=os.environ.get("SPIKE_BUCKET","cbcodesearch"),"_default","spike_vec"
KS=f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
async def q(c,s,**kw): return [r async for r in c.query(s,QueryOptions(timeout=timedelta(seconds=90),**kw))]
async def main():
    c=await Cluster.connect("couchbase://localhost:12000",
                            ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b=c.bucket(BUCKET); await b.on_connect()
    docs=await q(c,f"SELECT META(d).id AS id, d.sparse_vector FROM {KS} AS d "
                   f"WHERE d.sparse_vector IS NOT MISSING")
    store={r["id"]:dict(zip(*r["sparse_vector"])) for r in docs}
    print(f"docs sampled: {len(store)}; terms/doc: {len(next(iter(store.values())))}")
    # pick 8 terms that a specific rich document actually has
    victim=list(store)[3]; vt=list(store[victim].items())[:8]
    sq=[[i for i,_ in vt],[1.0]*8]
    qmap=dict(zip(*sq))
    rows=await q(c,f"SELECT META(d).id AS id, SPARSE_VECTOR_DISTANCE(d.sparse_vector,$sq,8,500) AS dist "
                   f"FROM {KS} AS d ORDER BY dist ASC LIMIT 20",named_parameters={"sq":sq})
    print(f"\n8-term query drawn from {victim} (which has {len(store[victim])} terms):")
    exact=0
    for r in rows[:8]:
        true=sum(qmap.get(i,0.0)*v for i,v in store[r["id"]].items())
        got=-r["dist"]
        m = abs(true-got)/true < 0.02 if true>0 else None
        exact += 1 if m else 0
        print(f"  {r['id']}  server={got:8.3f}  true={true:8.3f}  {'exact' if m else 'DIFFERS'}")
    print(f"\nDOC SIDE VERDICT: {exact}/8 exact -> document vectors are stored in full "
          f"({len(store[victim])} terms all scored)" if exact>=7 else
          f"\nDOC SIDE PROBLEM: only {exact}/8 exact")
asyncio.run(main())
