"""Step 0.9b: adversarial re-check of the Phase 0 findings.

A. Prefix scan: findings 0.2 says both "cost is scan setup, not payload" AND
   "0.35 ms per key => per-file scan is sub-millisecond". Those contradict.
   Measure setup vs marginal cost properly.
B. P8 reversal: inlining was declared the ONLY working form for fusion arms, but
   two workarounds were never tried: a WITH (CTE) binding and a per-arm LET.
   If either carries a parameter into the arm, the 17KB-statement argument dies.
C. P16 assumes the server prunes a >10-term sparse query to "some 10". WHICH 10?
   By weight, or by position? P16's top-10-by-IDF strategy is only equivalent if
   the server prunes by weight; if it prunes by position, term ORDER matters.
D. P-INV-27 control: add INCLUDE to the no-INCLUDE collection's index and confirm
   the starved query comes back to life (proves INCLUDE was the variable).
E. P-INV-30 changed a default off one run. Re-measure concurrency 1/2/4 twice.
F. P-INV-7 wording says "blocks the FULL timeout" but 0.2 measured 2.51 s on a 3 s
   budget. Re-time with 2 s and 5 s budgets.
"""
import asyncio, json, math, random, statistics, time
from datetime import timedelta
import httpx
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions, ScanOptions
from couchbase.kv_range_scan import PrefixScan
import couchbase.exceptions as CX

BUCKET, SCOPE = "cbcodesearch", "_default"
def ks(c): return f"`{BUCKET}`.`{SCOPE}`.`{c}`"
def ok(l, d=""):   print(f"  \033[32mOK\033[0m   {l:<52} {d}")
def bad(l, d=""):  print(f"  \033[31mFAIL\033[0m {l:<52} {d}")
def note(l, d=""): print(f"  --   {l:<52} {d}")

async def q(c, s, **kw):
    return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=90), **kw))]

async def main():
    cluster = await Cluster.connect("couchbase://localhost:12000",
                                    ClusterOptions(PasswordAuthenticator("Administrator", "asdasd")))
    b = cluster.bucket(BUCKET); await b.on_connect()

    # ---------------- A. prefix scan: setup vs marginal ----------------
    print("=" * 84, "\nA. PREFIX SCAN COST STRUCTURE\n" + "=" * 84)
    cm = b.collections()
    coll_name = "recheck_scan"
    try: await cm.drop_collection(SCOPE, coll_name)
    except Exception: pass
    await cm.create_collection(SCOPE, coll_name)
    coll = b.scope(SCOPE).collection(coll_name)
    for _ in range(60):
        try: await coll.upsert("__p__", {}); break
        except Exception: await asyncio.sleep(0.1)
    for n, pref in ((5, "p05"), (20, "p20"), (100, "p100"), (200, "p200")):
        for i in range(n):
            await coll.insert(f"c::{pref}::{i:04d}", {"i": i, "pad": "x" * 2000})
    async def scan_ms(pref):
        t0 = time.monotonic()
        n = 0
        async for _ in coll.scan(PrefixScan(f"c::{pref}::"), ScanOptions(ids_only=True)): n += 1
        return (time.monotonic() - t0) * 1000, n
    await scan_ms("p05")  # warm
    for pref, n in (("p05", 5), ("p20", 20), ("p100", 100), ("p200", 200)):
        ts = [await scan_ms(pref) for _ in range(5)]
        med = statistics.median(t for t, _ in ts)
        note(f"prefix with {n:>3} keys", f"p50 {med:6.1f}ms  ({med/n:5.2f} ms/key naive)")
    t0 = time.monotonic()
    await asyncio.gather(scan_ms("p05"), scan_ms("p20"), scan_ms("p100"), scan_ms("p200"))
    note("4 scans concurrently", f"{(time.monotonic()-t0)*1000:6.1f}ms wall")
    await cm.drop_collection(SCOPE, coll_name)

    # ---------------- B. fusion parameter workarounds ----------------
    print("\n" + "=" * 84, "\nB. FUSION PARAMETER WORKAROUNDS NEVER TRIED IN 0.4\n" + "=" * 84)
    fcoll = "spike_fusion"
    ids = await q(cluster, f"SELECT RAW META(d).id FROM {ks(fcoll)} AS d ORDER BY META(d).id LIMIT 10")
    d0 = (await b.scope(SCOPE).collection(fcoll).get(ids[7])).content_as[dict]
    qv, sq = d0["dense_vector"], d0["sparse_vector"]
    opts = json.dumps({"scorer": "rrf", "score": True, "limit": 5,
                       "args": [{"weight": 1.0, "penalty": 60}, {"weight": 1.0, "penalty": 60}]})
    async def try_stmt(label, stmt, **kw):
        try:
            rows = await q(cluster, stmt, **kw)
            got = [r.get("id") for r in rows[:3]]
            ok(label, f"{len(rows)} rows, top={got}")
            return rows
        except Exception as e:
            body = str(getattr(getattr(e, "context", None), "response_body", "") or e)
            msg = body.split('"msg":"')[1][:110] if '"msg":"' in body else str(e)[:110]
            bad(label, msg)
            return None
    arm_d = lambda v: (f'(SELECT RAW {{"id": META(d).id}} FROM {ks(fcoll)} AS d ORDER BY '
                       f'APPROX_VECTOR_DISTANCE(d.dense_vector, {v}, "COSINE", 8, true, 60) ASC LIMIT 60)')
    arm_s = lambda v: (f'(SELECT RAW {{"id": META(s).id}} FROM {ks(fcoll)} AS s ORDER BY '
                       f'SPARSE_VECTOR_DISTANCE(s.sparse_vector, {v}, 8, 60) ASC LIMIT 60)')
    await try_stmt("WITH cte AS ($qv): both arms via CTE names",
                   f"WITH cqv AS ($qv), csq AS ($sq) "
                   f"SELECT f.* FROM RECIPROCAL_FUSION({opts}, {arm_d('cqv')}, {arm_s('csq')}) AS f",
                   named_parameters={"qv": qv, "sq": sq})
    await try_stmt("arm-level LET binding",
                   f"SELECT f.* FROM RECIPROCAL_FUSION({opts}, "
                   f'(SELECT RAW {{"id": META(d).id}} FROM {ks(fcoll)} AS d LET v = $qv ORDER BY '
                   f'APPROX_VECTOR_DISTANCE(d.dense_vector, v, "COSINE", 8, true, 60) ASC LIMIT 60), '
                   f"{arm_s('$sq')}) AS f",
                   named_parameters={"qv": qv, "sq": sq})
    # control: same CTE form outside fusion (does CTE even sarg the index alone?)
    await try_stmt("control: CTE param on a standalone arm",
                   f"WITH cqv AS ($qv) SELECT META(d).id AS id FROM {ks(fcoll)} AS d ORDER BY "
                   f'APPROX_VECTOR_DISTANCE(d.dense_vector, cqv, "COSINE", 8, true, 60) ASC LIMIT 5',
                   named_parameters={"qv": qv})

    # ---------------- C. WHICH 10 terms survive the sparse query cap? ----------------
    print("\n" + "=" * 84, "\nC. SPARSE QUERY PRUNING RULE: by WEIGHT or by POSITION?\n" + "=" * 84)
    scoll = "spike_filter"
    docs = await q(cluster, f"SELECT META(d).id AS id, d.sparse_vector FROM {ks(scoll)} AS d")
    store = {r["id"]: dict(zip(*r["sparse_vector"])) for r in docs}
    vocab = sorted({t for v in store.values() for t in v})
    random.seed(99)
    terms20 = sorted(random.sample(vocab, 20))
    # interleave: even positions heavy (5.0), odd positions light (0.05), in INDEX order
    weights = [5.0 if i % 2 == 0 else 0.05 for i in range(20)]
    heavy = {t for t, w in zip(terms20, weights) if w == 5.0}
    first10, last10 = set(terms20[:10]), set(terms20[10:])
    sqv = [terms20, weights]
    rows = await q(cluster, f"SELECT META(d).id AS id, "
                            f"SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, 500) AS dist "
                            f"FROM {ks(scoll)} AS d ORDER BY dist ASC LIMIT 60",
                   named_parameters={"sq": sqv})
    qmap = dict(zip(terms20, weights))
    def dot(dv, keep):
        return sum(qmap[t] * v for t, v in dv.items() if t in qmap and t in keep)
    hyp = {"full-20": set(terms20), "top10-by-weight": heavy,
           "first10-by-index": first10, "last10-by-index": last10}
    tallies = {h: 0 for h in hyp}
    n_scored = 0
    for r in rows:
        got = -r["dist"]
        if got <= 0: continue
        n_scored += 1
        for h, keep in hyp.items():
            want = dot(store[r["id"]], keep)
            if want > 0 and abs(want - got) / max(got, 1e-9) < 0.02:
                tallies[h] += 1
    for h, n in sorted(tallies.items(), key=lambda kv: -kv[1]):
        note(f"hypothesis: server keeps {h}", f"matches {n}/{n_scored} returned scores")
    # does ordering the ARRAY by weight change anything? heavy terms first, unsorted indices
    by_weight = sorted(zip(terms20, weights), key=lambda tw: -tw[1])
    sqv2 = [[t for t, _ in by_weight], [w for _, w in by_weight]]
    try:
        rows2 = await q(cluster, f"SELECT META(d).id AS id, "
                                 f"SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, 500) AS dist "
                                 f"FROM {ks(scoll)} AS d ORDER BY dist ASC LIMIT 60",
                        named_parameters={"sq": sqv2})
        t2 = {h: 0 for h in hyp}; n2 = 0
        for r in rows2:
            got = -r["dist"]
            if got <= 0: continue
            n2 += 1
            for h, keep in hyp.items():
                want = dot(store[r["id"]], keep)
                if want > 0 and abs(want - got) / max(got, 1e-9) < 0.02:
                    t2[h] += 1
        best = max(t2, key=t2.get)
        note("unsorted (weight-desc) indices accepted", f"best hypothesis now: {best} ({t2[best]}/{n2})")
    except Exception as e:
        note("unsorted (weight-desc) indices", f"REJECTED: {str(e)[:90]}")

    # ---------------- D. INCLUDE control ----------------
    print("\n" + "=" * 84, "\nD. P-INV-27 CONTROL: give the starved index INCLUDE columns\n" + "=" * 84)
    nk = ks("spike_filter_noinc")
    qv2 = [random.gauss(0, 1) for _ in range(768)]
    m = math.sqrt(sum(x * x for x in qv2)); qv2 = [x / m for x in qv2]
    stmt = (f"SELECT META(d).id AS id FROM {nk} AS d WHERE d.relativePath LIKE 'rare/%' "
            f'ORDER BY APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, 10) ASC LIMIT 10')
    before = await q(cluster, stmt, named_parameters={"qv": qv2})
    await q(cluster, f"DROP INDEX ix_dense ON {nk}")
    await q(cluster, f"CREATE VECTOR INDEX ix_dense ON {nk}(dense_vector VECTOR) "
                     f"INCLUDE (relativePath, fileExtension) USING GSI "
                     f'WITH {{"dimension":768,"similarity":"COSINE","description":"IVF,SQ8"}}')
    while True:
        st = await q(cluster, "SELECT RAW state FROM system:indexes "
                              "WHERE keyspace_id='spike_filter_noinc' AND name='ix_dense'")
        if st and st[0] == "online": break
        await asyncio.sleep(1)
    after = await q(cluster, stmt, named_parameters={"qv": qv2})
    (ok if len(before) == 0 and len(after) == 10 else bad)(
        "same collection, same query, only INCLUDE changed",
        f"rows before={len(before)}, after={len(after)}: INCLUDE was the variable")

    # ---------------- E. Ollama concurrency, second opinion ----------------
    print("\n" + "=" * 84, "\nE. OLLAMA CONCURRENCY RE-MEASURE (changed a default)\n" + "=" * 84)
    chunk = "func (l *lss) trim() error { return nil }\n" * 24
    async with httpx.AsyncClient() as hc:
        async def embed(texts):
            r = await hc.post("http://127.0.0.1:11434/api/embed",
                              json={"model": "embeddinggemma", "input": texts}, timeout=600)
            r.raise_for_status()
        async def run(conc, n=96, bs=16):
            sem = asyncio.Semaphore(conc)
            async def one(i):
                async with sem: await embed([chunk] * bs)
            t0 = time.monotonic()
            await asyncio.gather(*[one(i) for i in range(n // bs)])
            return n / (time.monotonic() - t0)
        await run(1)  # warm
        for rep in (1, 2):
            rates = {c: await run(c) for c in (1, 2, 4)}
            note(f"round {rep}", "  ".join(f"conc {c}: {r:5.1f} ch/s" for c, r in rates.items()))

    # ---------------- F. P-INV-7 timing precision ----------------
    print("\n" + "=" * 84, "\nF. P-INV-7: does the block track the configured timeout?\n" + "=" * 84)
    ghost = b.scope(SCOPE).collection("no_such_collection_zz")
    for budget in (2, 5):
        t0 = time.monotonic()
        try:
            await ghost.get("x", timeout=timedelta(seconds=budget))
            bad(f"budget {budget}s", "returned?!")
        except Exception as e:
            dt = time.monotonic() - t0
            note(f"budget {budget}s", f"raised {type(e).__name__} after {dt:.2f}s")

asyncio.run(main())
