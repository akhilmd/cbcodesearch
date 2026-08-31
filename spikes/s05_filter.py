"""Step 0.5: is a relativePath filter applied INSIDE the ANN scan, or after LIMIT?

R8: if the engine post-filters the top-k, a selective subtree filter silently starves
recall with no error. Empirical test: build a corpus where 1% of documents live under
'rare/', run an ANN query filtered to that prefix with LIMIT 10, and count rows.
Pre-filter => 10. Post-filter => ~0.
"""
import asyncio, json, math, os, random, statistics, time
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default"
NDOCS, DIM, RARE = 1000, 768, 10
random.seed(23)
def ok(l,d=""):   print(f"  \033[32mOK\033[0m   {l:<52} {d}")
def bad(l,d=""):  print(f"  \033[31mFAIL\033[0m {l:<52} {d}")
def note(l,d=""): print(f"  --   {l:<52} {d}")
def unit(v):
    n=math.sqrt(sum(x*x for x in v)) or 1.0; return [x/n for x in v]
async def q(c,s,**kw): return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=120), **kw))]

async def build(c, cm, b, coll_name, include):
    ks = f"`{BUCKET}`.`{SCOPE}`.`{coll_name}`"
    try: await cm.drop_collection(SCOPE, coll_name)
    except Exception: pass
    await cm.create_collection(SCOPE, coll_name)
    coll = b.scope(SCOPE).collection(coll_name)
    for _ in range(60):
        try: await coll.upsert("__p__",{}); break
        except Exception: await asyncio.sleep(0.1)
    await coll.remove("__p__")
    docs={}
    for i in range(NDOCS):
        rare = i < RARE
        idx = sorted(random.sample(range(300), 20))
        docs[f"c::{i:05d}"] = {
            "relativePath": (f"rare/deep/mod{i}.go" if rare else f"common/pkg{i%9}/f{i%61}.go"),
            "fileExtension": ".go",
            "dense_vector": unit([random.gauss(0,1) for _ in range(DIM)]),
            "sparse_vector": [idx,[round(random.uniform(.5,3.),3) for _ in idx]]}
    ids=list(docs)
    for j in range(0,NDOCS,100):
        await asyncio.gather(*[coll.insert(k,docs[k]) for k in ids[j:j+100]])
    inc = "INCLUDE (relativePath, fileExtension) " if include else ""
    await q(c, f"CREATE PRIMARY INDEX IF NOT EXISTS ON {ks}")
    await q(c, f"CREATE VECTOR INDEX ix_dense ON {ks}(dense_vector VECTOR) {inc}"
               f'USING GSI WITH {{"dimension":{DIM},"similarity":"COSINE","description":"IVF,SQ8","defer_build":true}}')
    await q(c, f"CREATE VECTOR INDEX ix_sparse ON {ks}(sparse_vector SPARSE VECTOR) {inc}"
               f'USING GSI WITH {{"similarity":"DOT","description":"IVF","defer_build":true}}')
    await q(c, f"BUILD INDEX ON {ks}(ix_dense, ix_sparse)")
    while True:
        st={r["name"]:r["state"] for r in await q(c, f"SELECT name,state FROM system:indexes "
                                                    f"WHERE keyspace_id='{coll_name}' AND name LIKE 'ix_%'")}
        if len(st)==2 and all(v=="online" for v in st.values()): break
        await asyncio.sleep(1)
    return ks, docs

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect(); cm=b.collections()

    print("="*84, f"\n0. CORPUS: {RARE}/{NDOCS} docs under rare/ (1%), INCLUDE columns present\n" + "="*84)
    ks, docs = await build(c, cm, b, "spike_filter", include=True)
    ok("built spike_filter", f"{NDOCS} docs, indexes online, INCLUDE (relativePath, fileExtension)")
    qv = unit([random.gauss(0,1) for _ in range(DIM)])       # unrelated to any doc
    sq = [sorted(random.sample(range(300),20)), [1.0]*20]

    D = lambda k: f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {k})'
    S = lambda k: f"SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, {k})"

    print("\n" + "="*84, "\n1. DENSE ARM: does a 1%-selective filter starve the result?\n" + "="*84)
    for label, where, param in [("no filter", "", {"qv":qv}),
                                ("LIKE 'common/%' (99%)", "WHERE d.relativePath LIKE 'common/%' ", {"qv":qv}),
                                ("LIKE 'rare/%'  (1%)",   "WHERE d.relativePath LIKE 'rare/%' ",   {"qv":qv})]:
        rows = await q(c, f"SELECT META(d).id AS id, d.relativePath FROM {ks} AS d {where}"
                          f"ORDER BY {D(10)} ASC LIMIT 10", named_parameters=param)
        allrare = all(r["relativePath"].startswith("rare/") for r in rows) if rows else None
        verdict = ("PRE-filter (index-side)" if len(rows)==10 else
                   f"POST-filter: STARVED ({len(rows)}/10)") if "rare" in label else ""
        (ok if (len(rows)==10) else bad)(f"dense {label}", f"{len(rows)} rows  {verdict}"
                                         + (f"  all under rare/: {allrare}" if allrare is not None and "rare" in label else ""))

    print("\n" + "="*84, "\n2. SPARSE ARM: same question\n" + "="*84)
    for label, where in [("no filter",""),
                         ("LIKE 'rare/%' (1%)","WHERE d.relativePath LIKE 'rare/%' ")]:
        rows = await q(c, f"SELECT META(d).id AS id, d.relativePath FROM {ks} AS d {where}"
                          f"ORDER BY {S(10)} ASC LIMIT 10", named_parameters={"sq":sq})
        (ok if rows else bad)(f"sparse {label}", f"{len(rows)} rows")

    print("\n" + "="*84, "\n3. EXPLAIN: where does the filter live?\n" + "="*84)
    for leg, expr, param in [("dense", D(10), {"qv":qv}), ("sparse", S(10), {"sq":sq})]:
        plan = await q(c, f"EXPLAIN SELECT META(d).id AS id FROM {ks} AS d "
                          f"WHERE d.relativePath LIKE 'rare/%' ORDER BY {expr} ASC LIMIT 10",
                       named_parameters=param)
        txt = json.dumps(plan)
        idx = "ix_dense" if leg=="dense" else "ix_sparse"
        note(f"{leg}: uses {idx}", str(idx in txt))
        note(f"{leg}: PrimaryScan in plan", str("PrimaryScan" in txt))
        # locate the operator carrying the LIKE
        ops = []
        def walk(o, path=""):
            if isinstance(o, dict):
                if "#operator" in o:
                    body = json.dumps(o)
                    if "relativePath" in body and "LIKE" in body.upper():
                        ops.append(o["#operator"])
                for k,v in o.items(): walk(v, path+"/"+k)
            elif isinstance(o, list):
                for v in o: walk(v, path)
        walk(plan)
        note(f"{leg}: operators carrying the LIKE", ", ".join(dict.fromkeys(ops)) or "none found")

    print("\n" + "="*84, "\n4. DOES `INCLUDE` MATTER? same test, indexes without INCLUDE\n" + "="*84)
    ks2, _ = await build(c, cm, b, "spike_filter_noinc", include=False)
    rows = await q(c, f"SELECT META(d).id AS id FROM {ks2} AS d "
                      f"WHERE d.relativePath LIKE 'rare/%' ORDER BY "
                      f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, 10) ASC LIMIT 10',
                   named_parameters={"qv":qv})
    (ok if len(rows)==10 else bad)("no-INCLUDE index, 1% filter", f"{len(rows)}/10 rows")
    plan = await q(c, f"EXPLAIN SELECT META(d).id AS id FROM {ks2} AS d "
                      f"WHERE d.relativePath LIKE 'rare/%' ORDER BY "
                      f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, 10) ASC LIMIT 10',
                   named_parameters={"qv":qv})
    note("no-INCLUDE: uses ix_dense", str("ix_dense" in json.dumps(plan)))

    print("\n" + "="*84, "\n5. LATENCY COST OF THE FILTER\n" + "="*84)
    async def t(stmt, **kw):
        ts=[]
        for _ in range(8):
            t0=time.monotonic(); await q(c, stmt, **kw); ts.append((time.monotonic()-t0)*1000)
        return statistics.median(ts)
    base = f"SELECT META(d).id AS id FROM {ks} AS d ORDER BY {D(60)} ASC LIMIT 60"
    filt = f"SELECT META(d).id AS id FROM {ks} AS d WHERE d.relativePath LIKE 'rare/%' ORDER BY {D(60)} ASC LIMIT 60"
    note("dense arm, no filter", f"p50 {await t(base, named_parameters={'qv':qv}):.1f}ms")
    note("dense arm, 1% filter", f"p50 {await t(filt, named_parameters={'qv':qv}):.1f}ms")
asyncio.run(main())
