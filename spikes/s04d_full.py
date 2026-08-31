"""0.4 completion: full RECIPROCAL_FUSION checklist using INLINED vector literals
(the only form that works; see s04c), plus the P8 decision measurement:
server-side fusion with a 17KB statement vs client-side two parameterized queries.
Reuses the spike_fusion corpus built by s04_fusion.py."""
import asyncio, json, os, statistics, time
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default", "spike_fusion"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
ARM_K = 60
def ok(l,d=""):   print(f"  \033[32mOK\033[0m   {l:<50} {d}")
def bad(l,d=""):  print(f"  \033[31mFAIL\033[0m {l:<50} {d}")
def note(l,d=""): print(f"  --   {l:<50} {d}")

async def q(c, stmt, **kw):
    return [r async for r in c.query(stmt, QueryOptions(timeout=timedelta(seconds=90), **kw))]

def dense_arm(qv, k=ARM_K):
    return (f'(SELECT RAW {{"id": META(d).id}} FROM {KS} AS d ORDER BY '
            f'APPROX_VECTOR_DISTANCE(d.dense_vector, {json.dumps(qv)}, "COSINE", 8, true, {k}) '
            f'ASC LIMIT {k})')
def sparse_arm(sq, k=ARM_K):
    return (f'(SELECT RAW {{"id": META(s).id}} FROM {KS} AS s ORDER BY '
            f'SPARSE_VECTOR_DISTANCE(s.sparse_vector, {json.dumps(sq)}, 8, {k}) ASC LIMIT {k})')
def fuse(opts, *arms):
    return f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, " + ", ".join(arms) + ") AS f"
def local_rrf(lists, weights, penalties, limit):
    acc = {}
    for lst, w, p in zip(lists, weights, penalties):
        for i, d in enumerate(lst): acc[d] = acc.get(d, 0.0) + w/(p+i)
    return sorted(acc.items(), key=lambda kv: -kv[1])[:limit]

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect(); coll = b.scope(SCOPE).collection(COLL)
    ids = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY META(d).id LIMIT 200")
    qv = (await coll.get(ids[7])).content_as[dict]["dense_vector"]
    sq = (await coll.get(ids[123])).content_as[dict]["sparse_vector"]

    print("="*82, "\n1. ARMS STANDALONE (ground truth)\n" + "="*82)
    dl = await q(c, f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY "
                    f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {ARM_K}) '
                    f"ASC LIMIT {ARM_K}", named_parameters={"qv":qv})
    sl = await q(c, f"SELECT RAW META(s).id FROM {KS} AS s ORDER BY "
                    f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {ARM_K}) ASC LIMIT {ARM_K}",
                 named_parameters={"sq":sq})
    ok("standalone arms (named params work here)", f"dense={len(dl)}, sparse={len(sl)}, overlap={len(set(dl)&set(sl))}")

    print("\n" + "="*82, "\n2. FUSION == LOCAL RRF?\n" + "="*82)
    base = {"scorer":"rrf","score":True,"limit":10,
            "args":[{"weight":1.0,"penalty":60},{"weight":1.0,"penalty":60}]}
    rows = await q(c, fuse(base, dense_arm(qv), sparse_arm(sq)))
    srv = [r["id"] for r in rows]
    exp = local_rrf([dl,sl],[1,1],[60,60],10)
    (ok if srv==[d for d,_ in exp] else bad)("order matches local 0-based RRF",
        "" if srv==[d for d,_ in exp] else f"\n      server={srv}\n      local ={[d for d,_ in exp]}")
    got, want = rows[0]["score"], exp[0][1]
    (ok if abs(got-want)<1e-12 else bad)("top score == sum w/(penalty+rank0)",
                                         f"server={got:.12f} local={want:.12f}")
    ok("per-arm scores echoed", f"{[k for k in rows[0] if k.startswith('score_')]}")
    note("P-INV-20 check", f"a rank-0-only doc scores {1/60:.12f} (1/60, not 1/61)")

    print("\n" + "="*82, "\n3. WEIGHT / PENALTY\n" + "="*82)
    for label, w, p in [("dense-heavy (1, 0.1)",[1.0,0.1],[60,60]),
                        ("sparse-heavy (0.1, 1)",[0.1,1.0],[60,60]),
                        ("penalty (1, 1000)",[1.0,1.0],[1,1000])]:
        o = {"scorer":"rrf","score":True,"limit":10,
             "args":[{"weight":w[0],"penalty":p[0]},{"weight":w[1],"penalty":p[1]}]}
        r = [x["id"] for x in await q(c, fuse(o, dense_arm(qv), sparse_arm(sq)))]
        l = [d for d,_ in local_rrf([dl,sl],w,p,10)]
        (ok if r==l else bad)(label, "matches local" if r==l else f"\n      srv={r}\n      loc={l}")

    print("\n" + "="*82, "\n4. ZERO-ROW ARM\n" + "="*82)
    empty = [[65000,65001],[1.0,1.0]]
    n = len(await q(c, f"SELECT RAW META(s).id FROM {KS} AS s ORDER BY "
                       f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {ARM_K}) ASC LIMIT {ARM_K}",
                    named_parameters={"sq":empty}))
    r = [x["id"] for x in await q(c, fuse(base, dense_arm(qv), sparse_arm(empty)))]
    (ok if r==dl[:10] else bad)(f"empty sparse arm ({n} rows) -> dense order survives", str(r[:3]))

    print("\n" + "="*82, "\n5. ARM LIMIT vs FUSION LIMIT\n" + "="*82)
    for k, lim in [(60,10),(5,20),(60,100)]:
        o = dict(base); o["limit"] = lim
        r = await q(c, fuse(o, dense_arm(qv,k), sparse_arm(sq,k)))
        note(f"arm LIMIT {k}, fusion limit {lim}", f"-> {len(r)} rows")

    try:
        await q(c, fuse(dict(base, limit=0), dense_arm(qv), sparse_arm(sq)))
        note("fusion limit 0", "accepted")
    except Exception as e:
        bd=str(getattr(getattr(e,"context",None),"response_body","") or e)
        m=bd.split('"msg":"')[1][:60] if '"msg":"' in bd else str(e)[:60]
        note("fusion limit 0 REJECTED", m)

    print("\n" + "="*82, "\n6. ARM COUNT\n" + "="*82)
    plain = f'(SELECT RAW {{"id": META(p).id}} FROM {KS} AS p WHERE p.relativePath LIKE "pkg1/%" LIMIT 30)'
    o3 = {"scorer":"rrf","score":True,"limit":5,"args":[{"weight":1,"penalty":60}]*3}
    try:
        r = await q(c, fuse(o3, dense_arm(qv), sparse_arm(sq), plain))
        ok("3 arms (dense + sparse + non-vector)", f"{len(r)} rows, fields={[k for k in r[0] if k.startswith('score_')]}")
    except Exception as e: bad("3 arms", str(e)[:120])
    o16 = {"scorer":"rrf","limit":5,"args":[{"weight":1,"penalty":60}]*16}
    try:
        await q(c, fuse(o16, dense_arm(qv), sparse_arm(sq), *([plain]*14))); ok("16 arms accepted")
    except Exception as e: bad("16 arms", str(e)[:120])
    o17 = {"scorer":"rrf","limit":5,"args":[{"weight":1,"penalty":60}]*17}
    try:
        await q(c, fuse(o17, dense_arm(qv), sparse_arm(sq), *([plain]*15))); bad("17 arms accepted")
    except Exception as e:
        body=str(getattr(getattr(e,"context",None),"response_body","") or e)
        msg = body.split('"msg":"')[1][:90] if '"msg":"' in body else str(e)[:90]
        ok("17 arms rejected", msg)

    print("\n" + "="*82, "\n7. P8 DECISION: server-side (inlined) vs client-side\n" + "="*82)
    stmt = fuse(base, dense_arm(qv), sparse_arm(sq))
    note("inlined statement size", f"{len(stmt):,} chars")
    async def server_once():
        t=time.monotonic(); await q(c, stmt); return (time.monotonic()-t)*1000
    async def client_once():
        t=time.monotonic()
        a,bb = await asyncio.gather(
            q(c, f"SELECT RAW META(d).id FROM {KS} AS d ORDER BY "
                 f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {ARM_K}) ASC LIMIT {ARM_K}',
              named_parameters={"qv":qv}),
            q(c, f"SELECT RAW META(s).id FROM {KS} AS s ORDER BY "
                 f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {ARM_K}) ASC LIMIT {ARM_K}",
              named_parameters={"sq":sq}))
        local_rrf([a,bb],[1,1],[60,60],10)
        return (time.monotonic()-t)*1000
    for f in (server_once, client_once): await f()   # warm
    s_t = [await server_once() for _ in range(12)]
    c_t = [await client_once() for _ in range(12)]
    ok("server-side fusion (inlined)", f"p50 {statistics.median(s_t):.1f}ms  min {min(s_t):.1f}  max {max(s_t):.1f}")
    ok("client-side (2 parallel + local RRF)", f"p50 {statistics.median(c_t):.1f}ms  min {min(c_t):.1f}  max {max(c_t):.1f}")
    srv_ids = [r["id"] for r in await q(c, stmt)]
    cli = [d for d,_ in local_rrf([dl,sl],[1,1],[60,60],10)]
    (ok if srv_ids==cli else bad)("both paths agree on ranking", "identical" if srv_ids==cli else "DIFFER")
asyncio.run(main())
