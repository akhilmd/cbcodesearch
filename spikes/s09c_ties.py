"""Is CTE-fusion's set mismatch only ties at the limit boundary (P-INV-26)?"""
import asyncio, json, statistics, time
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions
BUCKET, SCOPE, F = "cbcodesearch", "_default", "spike_fusion"
def ks(c): return f"`{BUCKET}`.`{SCOPE}`.`{c}`"
async def q(c,s,**kw): return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=90),**kw))]
def local_rrf(lists,w,p,limit):
    acc={}
    for lst,ww,pp in zip(lists,w,p):
        for i,d in enumerate(lst): acc[d]=acc.get(d,0.0)+ww/(pp+i)
    return sorted(acc.items(), key=lambda kv:-kv[1])[:limit]
async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect(); coll=b.scope(SCOPE).collection(F)
    ids = await q(c, f"SELECT RAW META(d).id FROM {ks(F)} AS d ORDER BY META(d).id LIMIT 200")
    qv=(await coll.get(ids[7])).content_as[dict]["dense_vector"]
    sq=(await coll.get(ids[123])).content_as[dict]["sparse_vector"]
    K=60
    dl=await q(c,f"SELECT RAW META(d).id FROM {ks(F)} AS d ORDER BY "
                 f'APPROX_VECTOR_DISTANCE(d.dense_vector,$qv,"COSINE",8,true,{K}) ASC LIMIT {K}',
               named_parameters={"qv":qv})
    sl=await q(c,f"SELECT RAW META(s).id FROM {ks(F)} AS s ORDER BY "
                 f"SPARSE_VECTOR_DISTANCE(s.sparse_vector,$sq,8,{K}) ASC LIMIT {K}",
               named_parameters={"sq":sq})
    opts=json.dumps({"scorer":"rrf","score":True,"limit":12,
                     "args":[{"weight":1.0,"penalty":60},{"weight":1.0,"penalty":60}]})
    cte=(f"WITH cqv AS ($qv), csq AS ($sq) SELECT f.* FROM RECIPROCAL_FUSION({opts}, "
         f'(SELECT RAW {{"id": META(d).id}} FROM {ks(F)} AS d ORDER BY '
         f'APPROX_VECTOR_DISTANCE(d.dense_vector,cqv,"COSINE",8,true,{K}) ASC LIMIT {K}), '
         f'(SELECT RAW {{"id": META(s).id}} FROM {ks(F)} AS s ORDER BY '
         f'SPARSE_VECTOR_DISTANCE(s.sparse_vector,csq,8,{K}) ASC LIMIT {K})) AS f')
    rows=await q(c,cte,named_parameters={"qv":qv,"sq":sq})
    exp=local_rrf([dl,sl],[1,1],[60,60],12)
    srv_set={r["id"] for r in rows}; loc_set={d for d,_ in exp}
    diff=srv_set^loc_set
    boundary=min(s for _,s in exp)
    all_at_boundary=all(
        abs((next((r["score"] for r in rows if r["id"]==d), None) or
             dict(exp).get(d)) - boundary) < 1e-12 for d in diff)
    print(f"set symmetric difference: {len(diff)} ids; all carry the boundary score "
          f"{boundary:.12f}: {all_at_boundary}")
    print("=> mismatch is P-INV-26 boundary ties only" if all_at_boundary else "=> REAL divergence")

    # fair latency rematch, interleaved
    async def cli():
        t0=time.monotonic()
        a,bb=await asyncio.gather(
            q(c,f"SELECT RAW META(d).id FROM {ks(F)} AS d ORDER BY "
                f'APPROX_VECTOR_DISTANCE(d.dense_vector,$qv,"COSINE",8,true,{K}) ASC LIMIT {K}',
              named_parameters={"qv":qv}),
            q(c,f"SELECT RAW META(s).id FROM {ks(F)} AS s ORDER BY "
                f"SPARSE_VECTOR_DISTANCE(s.sparse_vector,$sq,8,{K}) ASC LIMIT {K}",
              named_parameters={"sq":sq}))
        local_rrf([a,bb],[1,1],[60,60],12); return (time.monotonic()-t0)*1000
    async def srv():
        t0=time.monotonic(); await q(c,cte,named_parameters={"qv":qv,"sq":sq})
        return (time.monotonic()-t0)*1000
    await cli(); await srv()
    cs, ss = [], []
    for _ in range(15):
        cs.append(await cli()); ss.append(await srv())
    print(f"interleaved p50: client {statistics.median(cs):.1f}ms  vs  CTE server {statistics.median(ss):.1f}ms")
asyncio.run(main())
