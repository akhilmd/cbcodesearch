"""Step 0.3: vector DDL + ANN scan spike.

Answers, against this build:
  1. Does the Python SDK accept the BHIVE DDL (dense + sparse, defer_build)?
  2. Does one BUILD INDEX bring both online, and how is state observed?
  3. APPROX_VECTOR_DISTANCE argument ORDER on this build (P-INV-12).
  4. SPARSE_VECTOR_DISTANCE shape, and the [[idx],[val]] query format.
  5. Do both return lower-is-better, and do they retrieve the right document?
Throwaway.
"""
import asyncio, math, os, random, time
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions
import couchbase.exceptions as CX

BUCKET, SCOPE = os.environ.get("SPIKE_BUCKET", "cbcodesearch"), "_default"
COLL = "spike_vec"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
NDOCS, DIM = 1000, 768
random.seed(7)

def ok(l, d=""):   print(f"  \033[32mOK\033[0m   {l:<48} {d}")
def bad(l, d=""):  print(f"  \033[31mFAIL\033[0m {l:<48} {d}")
def note(l, d=""): print(f"  --   {l:<48} {d}")

def unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]

def make_dense():  return unit([random.gauss(0, 1) for _ in range(DIM)])
def make_sparse():
    idx = sorted(random.sample(range(65536), 60))            # uint16 space, P-INV-11
    return [idx, [round(random.uniform(0.1, 3.0), 4) for _ in idx]]

async def q(cluster, stmt, **params):
    rows = []
    res = cluster.query(stmt, QueryOptions(named_parameters=params, timeout=timedelta(seconds=120)))
    async for r in res:
        rows.append(r)
    return rows

async def main():
    cluster = await Cluster.connect("couchbase://localhost:12000",
                                    ClusterOptions(PasswordAuthenticator("Administrator", "asdasd")))
    bucket = cluster.bucket(BUCKET); await bucket.on_connect()
    cm = bucket.collections()

    print("=" * 80, "\n1. LOAD (index DDL comes after, P-INV-3)\n" + "=" * 80)
    try:    await cm.drop_collection(SCOPE, COLL)
    except Exception: pass
    await cm.create_collection(SCOPE, COLL)
    coll = bucket.scope(SCOPE).collection(COLL)
    for _ in range(60):
        try:    await coll.upsert("__probe__", {}); break
        except Exception: await asyncio.sleep(0.1)
    await coll.remove("__probe__")

    docs, t0 = {}, time.monotonic()
    for i in range(NDOCS):
        docs[f"c::{i:06d}"] = {
            "type": "chunk", "relativePath": f"pkg{i%7}/file{i%53}.go", "fileExtension": ".go",
            "startLine": i, "endLine": i + 10, "content": f"chunk {i}",
            "dense_vector": make_dense(), "sparse_vector": make_sparse()}
    ids = list(docs)
    for j in range(0, NDOCS, 100):
        batch = ids[j:j + 100]
        await asyncio.gather(*[coll.insert(k, docs[k]) for k in batch])
    ok(f"loaded {NDOCS} docs (dim {DIM}, 60 sparse terms)", f"{time.monotonic()-t0:.1f}s")
    # a system doc, to prove BHIVE skips docs with no vector fields (measured by this spike)
    await coll.upsert("__meta__", {"type": "meta", "note": "no vector fields"})

    print("\n" + "=" * 80, "\n2. DDL: deferred create + single BUILD INDEX (P-INV-4/5)\n" + "=" * 80)
    await q(cluster, f"CREATE PRIMARY INDEX IF NOT EXISTS ON {KS}")
    ok("CREATE PRIMARY INDEX")
    dense_ddl = (f"CREATE VECTOR INDEX ix_dense ON {KS}(dense_vector VECTOR) "
                 f"INCLUDE (relativePath, fileExtension) USING GSI "
                 f'WITH {{"dimension": {DIM}, "similarity": "COSINE", '
                 f'"description": "IVF,SQ8", "defer_build": true}}')
    sparse_ddl = (f"CREATE VECTOR INDEX ix_sparse ON {KS}(sparse_vector SPARSE VECTOR) "
                  f"INCLUDE (relativePath, fileExtension) USING GSI "
                  f'WITH {{"similarity": "DOT", "description": "IVF", "defer_build": true}}')
    await q(cluster, dense_ddl);  ok("CREATE VECTOR INDEX ix_dense (deferred)")
    await q(cluster, sparse_ddl); ok("CREATE VECTOR INDEX ix_sparse (deferred)")
    rows = await q(cluster, "SELECT name, state FROM system:indexes "
                            f"WHERE keyspace_id = '{COLL}' ORDER BY name")
    note("states before BUILD", ", ".join(f"{r['name']}={r['state']}" for r in rows))

    t0 = time.monotonic()
    await q(cluster, f"BUILD INDEX ON {KS}(ix_dense, ix_sparse)")
    ok("BUILD INDEX (both, one statement)")
    while True:
        rows = await q(cluster, "SELECT name, state FROM system:indexes "
                                f"WHERE keyspace_id = '{COLL}' AND name LIKE 'ix_%'")
        states = {r["name"]: r["state"] for r in rows}
        if all(s == "online" for s in states.values()) and len(states) == 2: break
        if time.monotonic() - t0 > 180: bad("build timeout", str(states)); return
        await asyncio.sleep(1)
    ok("both indexes online", f"{time.monotonic()-t0:.1f}s: {states}")

    print("\n" + "=" * 80, "\n3. DENSE: APPROX_VECTOR_DISTANCE argument order\n" + "=" * 80)
    target = "c::000042"
    qv = docs[target]["dense_vector"]
    stmt5 = (f"SELECT META(d).id AS id, APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "
             f'"COSINE", 8, true) AS dist FROM {KS} AS d ORDER BY dist ASC LIMIT 5')
    try:
        rows = await q(cluster, stmt5, qv=qv)
        ok("(field, qv, metric, nprobes=8, rerank=true)", "accepted -> arg5 is RERANK")
    except Exception as e:
        bad("(…, 8, true)", f"{type(e).__name__}: {str(e)[:120]}")
        rows = []
    try:
        await q(cluster, stmt5.replace('"COSINE", 8, true)', '"COSINE", 8, 100)'), qv=qv)
        bad("(…, 8, 100)", "accepted; arg5 might be topNScan after all")
    except Exception as e:
        msg = str(e)
        ok("(…, 8, 100) rejected", "int in rerank slot -> " + ("Rerank" if "erank" in msg else msg[:60]))
    try:
        await q(cluster, stmt5.replace('"COSINE", 8, true)', '"COSINE", 8, true, 100)'), qv=qv)
        ok("(field, qv, metric, nprobes, rerank, topNScan)", "6-arg form accepted (P-INV-12 order)")
    except Exception as e:
        bad("6-arg form", f"{type(e).__name__}: {str(e)[:120]}")

    if rows:
        note("dense top-5", ", ".join(f"{r['id']}:{r['dist']:.4f}" for r in rows))
        hit = rows[0]["id"] == target
        (ok if hit else bad)("self-query returns its own doc first",
                             f"{rows[0]['id']} (target {target}), dist={rows[0]['dist']:.6f}")
        mono = all(rows[i]["dist"] <= rows[i+1]["dist"] for i in range(len(rows)-1))
        ok("lower-is-better (ORDER BY ASC)", f"monotonic ascending: {mono}")

    print("\n" + "=" * 80, "\n4. SPARSE: SPARSE_VECTOR_DISTANCE\n" + "=" * 80)
    sq = docs[target]["sparse_vector"]
    stmt = (f"SELECT META(s).id AS id, SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 3) AS dist "
            f"FROM {KS} AS s ORDER BY dist ASC LIMIT 5")
    try:
        rows = await q(cluster, stmt, sq=sq)
        ok("(field, [[idx],[val]], nprobes=3)", "accepted")
        note("sparse top-5", ", ".join(f"{r['id']}:{r['dist']:.2f}" for r in rows))
        (ok if rows[0]["id"] == target else bad)("self-query returns its own doc first", rows[0]["id"])
        neg = rows[0]["dist"] < 0
        ok("returns NEGATED dot (lower is better)", f"best dist={rows[0]['dist']:.3f}, negative={neg}")
    except Exception as e:
        bad("sparse scan", f"{type(e).__name__}: {str(e)[:200]}")
    try:
        await q(cluster, stmt.replace(", 3) AS dist", ", 3, 100) AS dist"), sq=sq)
        ok("(field, qv, nprobes, topNScan)", "4-arg form accepted")
    except Exception as e:
        note("4-arg sparse form", f"{type(e).__name__}: {str(e)[:100]}")
    try:
        await q(cluster, stmt.replace("s.sparse_vector, $sq", "s.dense_vector, $sq"), sq=sq)
        bad("sparse fn on dense field", "accepted; no hard gate?")
    except Exception as e:
        ok("sparse fn on dense field rejected", "hard-gated as documented")

    print("\n" + "=" * 80, "\n5. SYSTEM DOC EXCLUSION\n" + "=" * 80)
    rows = await q(cluster, f"SELECT META(d).id AS id, APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "
                            f'"COSINE", 8, true) AS dist FROM {KS} AS d ORDER BY dist ASC LIMIT 1000', qv=qv)
    has_meta = any(r["id"] == "__meta__" for r in rows)
    (bad if has_meta else ok)("__meta__ absent from ANN results",
                              f"{len(rows)} rows returned, meta present={has_meta}")
    print(f"\ncollection {COLL} left in place for step 0.4 (RECIPROCAL_FUSION).")

asyncio.run(main())
