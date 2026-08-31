"""0.4 follow-up: (a) is the order mismatch only ties? (b) where does the
server-side latency go: parse or scan?"""
import asyncio, json, os, statistics, time
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default", "spike_fusion"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
K = 60
async def q(c, s, **kw): return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=90), **kw))]

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect(); coll = b.scope(SCOPE).collection(COLL)
    ids = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY META(d).id LIMIT 200")
    qv = (await coll.get(ids[7])).content_as[dict]["dense_vector"]
    sq = (await coll.get(ids[123])).content_as[dict]["sparse_vector"]
    dl = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY "
                    f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {K}) ASC LIMIT {K}',
                 named_parameters={"qv":qv})
    sl = await q(c, f"SELECT RAW META(s).id FROM {KS} AS s ORDER BY "
                    f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {K}) ASC LIMIT {K}",
                 named_parameters={"sq":sq})
    opts = {"scorer":"rrf","score":True,"limit":12,
            "args":[{"weight":1.0,"penalty":60},{"weight":1.0,"penalty":60}]}
    stmt = (f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, "
            f'(SELECT RAW {{"id": META(d).id}} FROM {KS} AS d ORDER BY '
            f'APPROX_VECTOR_DISTANCE(d.dense_vector, {json.dumps(qv)}, "COSINE", 8, true, {K}) ASC LIMIT {K}), '
            f'(SELECT RAW {{"id": META(s).id}} FROM {KS} AS s ORDER BY '
            f'SPARSE_VECTOR_DISTANCE(s.sparse_vector, {json.dumps(sq)}, 8, {K}) ASC LIMIT {K})) AS f')
    srv = await q(c, stmt)
    acc = {}
    for lst,w,p in ((dl,1.0,60),(sl,1.0,60)):
        for i,d in enumerate(lst): acc[d]=acc.get(d,0.0)+w/(p+i)
    loc = sorted(acc.items(), key=lambda kv:-kv[1])[:12]
    print("rank | server id      score          | local id       score          | tie?")
    only_ties = True
    for i,(r,(ld,ls)) in enumerate(zip(srv,loc)):
        same = r["id"]==ld
        tie = abs(r["score"]-ls) < 1e-12
        if not same and not tie: only_ties = False
        print(f"{i:>4} | {r['id']:<14} {r['score']:.12f} | {ld:<14} {ls:.12f} | "
              f"{'same' if same else ('TIED-SWAP' if tie else 'REAL DIFF')}")
    print(f"\nmismatch is tie-breaking only: {only_ties}")
    print(f"score sequences identical: {[round(r['score'],12) for r in srv]==[round(s,12) for _,s in loc]}")
    print(f"result SETS identical: {set(r['id'] for r in srv)==set(d for d,_ in loc)}")

    print("\n=== where does server-side time go? ===")
    async def t(stmt, **kw):
        ts=[]
        for _ in range(10):
            t0=time.monotonic(); await q(c, stmt, **kw); ts.append((time.monotonic()-t0)*1000)
        return statistics.median(ts)
    big = json.dumps(qv)
    print(f"  fusion, inlined 768-dim ({len(stmt):,} chars)      p50 {await t(stmt):.1f}ms")
    trivial = (f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, "
               f'[{{"id":"a"}},{{"id":"b"}}], [{{"id":"b"}},{{"id":"c"}}]) AS f')
    print(f"  fusion, literal tiny arms ({len(trivial)} chars)         p50 {await t(trivial):.1f}ms")
    dense_inline = (f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY "
                    f'APPROX_VECTOR_DISTANCE(d.dense_vector, {big}, "COSINE", 8, true, {K}) ASC LIMIT {K}')
    print(f"  single dense arm, INLINED ({len(dense_inline):,} chars)   p50 {await t(dense_inline):.1f}ms")
    dense_param = (f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY "
                   f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {K}) ASC LIMIT {K}')
    print(f"  single dense arm, PARAM ({len(dense_param)} chars)        p50 {await t(dense_param, named_parameters={'qv':qv}):.1f}ms")
    sp = (f"SELECT RAW META(s).id FROM {KS} AS s ORDER BY "
          f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {K}) ASC LIMIT {K}")
    print(f"  single sparse arm, PARAM                          p50 {await t(sp, named_parameters={'sq':sq}):.1f}ms")
asyncio.run(main())
