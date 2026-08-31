"""Step 0.4: RECIPROCAL_FUSION smoke test (spec §4.8, P8/P9, P-INV-19..21).

The function is implemented upstream with NO tests and NO docs, so nothing here is
verified until it runs. Method: run each arm standalone, recompute RRF locally in
Python, and compare with the server's order. An exact match means we understand the
implementation.

Corpus is built so BOTH arms return deep, partially-overlapping candidate lists (the
0.3 corpus had near-zero sparse term overlap by construction).
"""
import asyncio, json, math, os, random
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET", "cbcodesearch"), "_default", "spike_fusion"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
NDOCS, DIM, VOCAB, TERMS = 800, 768, 300, 20
ARM_K = 60
random.seed(11)

def ok(l, d=""):   print(f"  \033[32mOK\033[0m   {l:<50} {d}")
def bad(l, d=""):  print(f"  \033[31mFAIL\033[0m {l:<50} {d}")
def note(l, d=""): print(f"  --   {l:<50} {d}")

def unit(v):
    n = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/n for x in v]

async def q(cluster, stmt, **p):
    rows = []
    async for r in cluster.query(stmt, QueryOptions(named_parameters=p,
                                                    timeout=timedelta(seconds=120))):
        rows.append(r)
    return rows

def arm_sql(alias, order_expr, limit):
    return (f'(SELECT RAW {{"id": META({alias}).id}} FROM {KS} AS {alias} '
            f'ORDER BY {order_expr} ASC LIMIT {limit})')

DENSE_ORDER  = lambda k: f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {k})'
SPARSE_ORDER = lambda k: f'SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {k})'

def local_rrf(arm_lists, weights, penalties, limit):
    """Spec's reading of func_fusion.go: 0-based, score = sum_a weight_a/(penalty_a + i)."""
    acc = {}
    for lst, w, pen in zip(arm_lists, weights, penalties):
        for i, doc in enumerate(lst):
            acc[doc] = acc.get(doc, 0.0) + w / (pen + i)
    return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]

async def main():
    cluster = await Cluster.connect("couchbase://localhost:12000",
                                    ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = cluster.bucket(BUCKET); await b.on_connect(); cm = b.collections()

    print("="*82, "\n0. CORPUS (both arms must return deep, overlapping lists)\n" + "="*82)
    try: await cm.drop_collection(SCOPE, COLL)
    except Exception: pass
    await cm.create_collection(SCOPE, COLL)
    coll = b.scope(SCOPE).collection(COLL)
    for _ in range(60):
        try: await coll.upsert("__probe__", {}); break
        except Exception: await asyncio.sleep(0.1)
    await coll.remove("__probe__")

    docs = {}
    for i in range(NDOCS):
        idx = sorted(random.sample(range(VOCAB), TERMS))          # small vocab => overlap
        docs[f"c::{i:05d}"] = {
            "type":"chunk", "relativePath": f"pkg{i%5}/f{i%37}.go", "fileExtension":".go",
            "dense_vector": unit([random.gauss(0,1) for _ in range(DIM)]),
            "sparse_vector": [idx, [round(random.uniform(.5,3.),3) for _ in idx]]}
    ids = list(docs)
    for j in range(0, NDOCS, 100):
        await asyncio.gather(*[coll.insert(k, docs[k]) for k in ids[j:j+100]])
    await q(cluster, f"CREATE PRIMARY INDEX IF NOT EXISTS ON {KS}")
    await q(cluster, f"CREATE VECTOR INDEX ix_dense ON {KS}(dense_vector VECTOR) "
                     f'USING GSI WITH {{"dimension":{DIM},"similarity":"COSINE",'
                     f'"description":"IVF,SQ8","defer_build":true}}')
    await q(cluster, f"CREATE VECTOR INDEX ix_sparse ON {KS}(sparse_vector SPARSE VECTOR) "
                     f'USING GSI WITH {{"similarity":"DOT","description":"IVF","defer_build":true}}')
    await q(cluster, f"BUILD INDEX ON {KS}(ix_dense, ix_sparse)")
    while True:
        st = {r["name"]: r["state"] for r in await q(cluster,
              f"SELECT name,state FROM system:indexes WHERE keyspace_id='{COLL}' AND name LIKE 'ix_%'")}
        if len(st)==2 and all(v=="online" for v in st.values()): break
        await asyncio.sleep(1)
    ok(f"{NDOCS} docs loaded, both indexes online", f"vocab={VOCAB}, {TERMS} terms/doc")

    qv = docs["c::00007"]["dense_vector"] if "c::00007" in docs else docs[ids[7]]["dense_vector"]
    sq = docs[ids[123]]["sparse_vector"]

    print("\n" + "="*82, "\n1. STANDALONE ARMS (the ground truth for local RRF)\n" + "="*82)
    dense_rows  = await q(cluster, f"SELECT RAW META(d).id FROM {KS} AS d "
                                   f"ORDER BY {DENSE_ORDER(ARM_K)} ASC LIMIT {ARM_K}", qv=qv)
    sparse_rows = await q(cluster, f"SELECT RAW META(s).id FROM {KS} AS s "
                                   f"ORDER BY {SPARSE_ORDER(ARM_K)} ASC LIMIT {ARM_K}", sq=sq)
    ok("dense arm standalone", f"{len(dense_rows)} rows, top={dense_rows[:2]}")
    ok("sparse arm standalone", f"{len(sparse_rows)} rows, top={sparse_rows[:2]}")
    overlap = len(set(dense_rows) & set(sparse_rows))
    note("arm overlap", f"{overlap} ids in both (fusion is meaningful only if > 0)")

    def fusion_sql(opts, arms):
        return (f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, "
                + ", ".join(arms) + ") AS f")

    print("\n" + "="*82, "\n2. TWO-ARM FUSION, and does it match locally-computed RRF?\n" + "="*82)
    arms = [arm_sql("d", DENSE_ORDER(ARM_K), ARM_K), arm_sql("s", SPARSE_ORDER(ARM_K), ARM_K)]
    opts = {"scorer":"rrf", "score":True, "limit":10,
            "args":[{"weight":1.0,"penalty":60},{"weight":1.0,"penalty":60}]}
    try:
        rows = await q(cluster, fusion_sql(opts, arms), qv=qv, sq=sq)
        ok("RECIPROCAL_FUSION executed", f"{len(rows)} rows")
        note("first row keys", str(sorted(rows[0].keys())) if rows else "-")
        note("row 0", json.dumps(rows[0])[:150] if rows else "-")
        server = [r["id"] for r in rows]
        expect = local_rrf([dense_rows, sparse_rows], [1.0,1.0], [60,60], 10)
        match = server == [d for d,_ in expect]
        (ok if match else bad)("server order == local 0-based RRF", "" if match else
                               f"\n      server={server}\n      local ={[d for d,_ in expect]}")
        if rows and "score" in rows[0]:
            got, exp = rows[0]["score"], expect[0][1]
            close = abs(got-exp) < 1e-9
            (ok if close else bad)("top score == sum w/(penalty+rank0)  [P-INV-20]",
                                   f"server={got:.10f} local={exp:.10f}")
        else:
            bad("score:true", "no score field returned")
        per_arm = [k for k in rows[0] if k.startswith("score_")] if rows else []
        (ok if per_arm else bad)("per-arm scores echoed", f"fields={per_arm}")
    except Exception as e:
        bad("two-arm fusion", f"{type(e).__name__}: {str(e)[:300]}")
        return

    print("\n" + "="*82, "\n3. WEIGHT and PENALTY actually change the order\n" + "="*82)
    for label, w, pen in [("dense-heavy w=(1,0.1)", [1.0,0.1], [60,60]),
                          ("sparse-heavy w=(0.1,1)", [0.1,1.0], [60,60]),
                          ("penalty=(1,1000)",       [1.0,1.0], [1,1000])]:
        o = {"scorer":"rrf","score":True,"limit":10,
             "args":[{"weight":w[0],"penalty":pen[0]},{"weight":w[1],"penalty":pen[1]}]}
        r = await q(cluster, fusion_sql(o, arms), qv=qv, sq=sq)
        srv = [x["id"] for x in r]
        loc = [d for d,_ in local_rrf([dense_rows,sparse_rows], w, pen, 10)]
        (ok if srv==loc else bad)(label, ("matches local" if srv==loc else
                                          f"\n      server={srv}\n      local ={loc}"))

    print("\n" + "="*82, "\n4. ZERO-ROW ARM\n" + "="*82)
    empty_sq = [[65000,65001,65002],[1.0,1.0,1.0]]          # terms no document has
    empty_rows = await q(cluster, f"SELECT RAW META(s).id FROM {KS} AS s "
                                  f"ORDER BY {SPARSE_ORDER(ARM_K)} ASC LIMIT {ARM_K}", sq=empty_sq)
    note("sparse arm with unseen terms", f"{len(empty_rows)} rows standalone")
    try:
        r = await q(cluster, fusion_sql(opts, arms), qv=qv, sq=empty_sq)
        srv = [x["id"] for x in r]
        same = srv == dense_rows[:10]
        (ok if same else note)("fusion with one empty arm",
                               "returns the surviving arm's order" if same else f"{srv[:5]}")
    except Exception as e:
        bad("fusion with one empty arm", f"{type(e).__name__}: {str(e)[:200]}")

    print("\n" + "="*82, "\n5. ARM LIMIT vs FUSION LIMIT\n" + "="*82)
    for arm_k, fus_lim in [(60,10),(5,20),(60,100)]:
        a = [arm_sql("d", DENSE_ORDER(arm_k), arm_k), arm_sql("s", SPARSE_ORDER(arm_k), arm_k)]
        o = dict(opts); o["limit"] = fus_lim
        r = await q(cluster, fusion_sql(o, a), qv=qv, sq=sq)
        note(f"arm LIMIT {arm_k}, fusion limit {fus_lim}", f"-> {len(r)} rows")

    print("\n" + "="*82, "\n6. ARM COUNT (2..16 per spec)\n" + "="*82)
    third = (f'(SELECT RAW {{"id": META(p).id}} FROM {KS} AS p '
             f'WHERE p.relativePath LIKE "pkg1/%" LIMIT 30)')
    try:
        r = await q(cluster, fusion_sql(opts | {"args":[{"weight":1,"penalty":60}]*3},
                                        arms+[third]), qv=qv, sq=sq)
        ok("three arms (dense + sparse + non-vector)", f"{len(r)} rows")
    except Exception as e:
        bad("three arms", f"{type(e).__name__}: {str(e)[:200]}")
    try:
        many = arms + [third]*15
        await q(cluster, fusion_sql(opts | {"args":[{"weight":1,"penalty":60}]*17}, many), qv=qv, sq=sq)
        bad("17 arms", "accepted; expected rejection at >16")
    except Exception as e:
        ok("17 arms rejected", str(e)[:90].replace("\n"," "))

    print("\n" + "="*82, "\n7. P-INV-19: non-rrf scorer on a negative-distance arm\n" + "="*82)
    for scorer in ("rsf","sum","avg"):
        try:
            o = {"scorer":scorer,"score":True,"limit":5,
                 "args":[{"weight":1.0},{"weight":1.0}]}
            r = await q(cluster, fusion_sql(o, arms), qv=qv, sq=sq)
            note(f"scorer={scorer}", f"{len(r)} rows, top={[x.get('id') for x in r[:3]]}")
        except Exception as e:
            note(f"scorer={scorer}", f"rejected: {str(e)[:80]}")
    note("verdict", "spec keeps rrf only (P-INV-19) regardless: scales are incomparable")

asyncio.run(main())
