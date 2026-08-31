"""0.5 follow-up 4: scores diverge from true dot as query terms grow -> the query
vector is being pruned server-side (P-INV-22). Find the threshold."""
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
    docs=await q(c,f"SELECT META(d).id AS id, d.sparse_vector FROM {KS} AS d")
    store={r["id"]:dict(zip(*r["sparse_vector"])) for r in docs}
    terms=sorted(random.sample(range(300),64))

    print(" nterms | returned | exact-score matches | max rel. error")
    print(" -------+----------+---------------------+---------------")
    for n in (7,8,9,10,11,12):
        sq=[terms[:n],[1.0]*n]
        qmap=dict(zip(*sq))
        rows=await q(c,f"SELECT META(d).id AS id, SPARSE_VECTOR_DISTANCE(d.sparse_vector,$sq,8,1000) AS dist "
                       f"FROM {KS} AS d ORDER BY dist ASC LIMIT 200", named_parameters={"sq":sq})
        exact=0; worst=0.0
        for r in rows:
            true=sum(qmap.get(i,0.0)*v for i,v in store[r["id"]].items())
            got=-r["dist"]
            if true>0:
                err=abs(true-got)/true
                worst=max(worst,err)
                if err<0.02: exact+=1
        print(f" {n:>6} | {len(rows):>8} | {exact:>5}/{len(rows):<14} | {worst*100:>10.1f}%")

    print("\nInterpretation: exact while the query fits the server's NNZ budget;")
    print("scores shrink and documents vanish once it is exceeded.")
asyncio.run(main())
