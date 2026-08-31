"""0.9b part 2: the two follow-ups the re-check forced.

B2. The WITH-clause (CTE) form carries parameters into fusion arms. If it is also
    CORRECT (ranking == client RRF) and FAST (no 17KB parse), P8's reversal was
    premature. Verify ranking against local RRF, EXPLAIN the arms, measure latency.

C2. The pruning-rule test used weights 5.0/0.05, too lopsided: dropping the light
    terms lands within tolerance of the full dot, so 'full-20' and 'top10-by-weight'
    both matched. Redo with weights 1..20 (every drop is material).
"""
import asyncio, json, random, statistics, time
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE = "cbcodesearch", "_default"
def ks(c): return f"`{BUCKET}`.`{SCOPE}`.`{c}`"
def ok(l, d=""):   print(f"  \033[32mOK\033[0m   {l:<54} {d}")
def bad(l, d=""):  print(f"  \033[31mFAIL\033[0m {l:<54} {d}")
def note(l, d=""): print(f"  --   {l:<54} {d}")

async def q(c, s, **kw):
    return [r async for r in c.query(s, QueryOptions(timeout=timedelta(seconds=90), **kw))]

def local_rrf(lists, weights, penalties, limit):
    acc = {}
    for lst, w, p in zip(lists, weights, penalties):
        for i, d in enumerate(lst):
            acc[d] = acc.get(d, 0.0) + w / (p + i)
    return sorted(acc.items(), key=lambda kv: -kv[1])[:limit]

async def main():
    cluster = await Cluster.connect("couchbase://localhost:12000",
                                    ClusterOptions(PasswordAuthenticator("Administrator", "asdasd")))
    b = cluster.bucket(BUCKET); await b.on_connect()
    F = "spike_fusion"; K = 60

    print("=" * 86, "\nB2. CTE FUSION: correct? pushed down? fast?\n" + "=" * 86)
    ids = await q(cluster, f"SELECT RAW META(d).id FROM {ks(F)} AS d ORDER BY META(d).id LIMIT 200")
    coll = b.scope(SCOPE).collection(F)
    qv = (await coll.get(ids[7])).content_as[dict]["dense_vector"]
    sq = (await coll.get(ids[123])).content_as[dict]["sparse_vector"]

    dl = await q(cluster, f"SELECT RAW META(d).id FROM {ks(F)} AS d ORDER BY "
                          f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {K}) ASC LIMIT {K}',
                 named_parameters={"qv": qv})
    sl = await q(cluster, f"SELECT RAW META(s).id FROM {ks(F)} AS s ORDER BY "
                          f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {K}) ASC LIMIT {K}",
                 named_parameters={"sq": sq})
    opts = json.dumps({"scorer": "rrf", "score": True, "limit": 12,
                       "args": [{"weight": 1.0, "penalty": 60}, {"weight": 1.0, "penalty": 60}]})
    cte_stmt = (f"WITH cqv AS ($qv), csq AS ($sq) "
                f"SELECT f.* FROM RECIPROCAL_FUSION({opts}, "
                f'(SELECT RAW {{"id": META(d).id}} FROM {ks(F)} AS d ORDER BY '
                f'APPROX_VECTOR_DISTANCE(d.dense_vector, cqv, "COSINE", 8, true, {K}) ASC LIMIT {K}), '
                f'(SELECT RAW {{"id": META(s).id}} FROM {ks(F)} AS s ORDER BY '
                f'SPARSE_VECTOR_DISTANCE(s.sparse_vector, csq, 8, {K}) ASC LIMIT {K})) AS f')
    rows = await q(cluster, cte_stmt, named_parameters={"qv": qv, "sq": sq})
    exp = local_rrf([dl, sl], [1, 1], [60, 60], 12)
    score_seq_ok = [round(r["score"], 12) for r in rows] == [round(s, 12) for _, s in exp]
    set_ok = {r["id"] for r in rows} == {d for d, _ in exp}
    (ok if score_seq_ok and set_ok else bad)(
        "CTE fusion == local RRF (scores + sets, P-INV-26 aware)",
        f"scores match={score_seq_ok}, sets match={set_ok}")
    note("statement size", f"{len(cte_stmt)} chars (inlined form was 17,672)")

    plan = await q(cluster, "EXPLAIN " + cte_stmt, named_parameters={"qv": qv, "sq": sq})
    txt = json.dumps(plan)
    (ok if "PrimaryScan" not in txt else bad)(
        "EXPLAIN: no PrimaryScan in either arm",
        f"ix_dense={'ix_dense' in txt}, ix_sparse={'ix_sparse' in txt}")

    async def t(stmt, **kw):
        ts = []
        for _ in range(12):
            t0 = time.monotonic(); await q(cluster, stmt, **kw); ts.append((time.monotonic() - t0) * 1000)
        return statistics.median(ts)
    await t(cte_stmt, named_parameters={"qv": qv, "sq": sq})  # warm
    cte_ms = await t(cte_stmt, named_parameters={"qv": qv, "sq": sq})
    async def client_once():
        t0 = time.monotonic()
        a, bb = await asyncio.gather(
            q(cluster, f"SELECT RAW META(d).id FROM {ks(F)} AS d ORDER BY "
                       f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, {K}) ASC LIMIT {K}',
              named_parameters={"qv": qv}),
            q(cluster, f"SELECT RAW META(s).id FROM {ks(F)} AS s ORDER BY "
                       f"SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, {K}) ASC LIMIT {K}",
              named_parameters={"sq": sq}))
        local_rrf([a, bb], [1, 1], [60, 60], 12)
        return (time.monotonic() - t0) * 1000
    await client_once()
    cli_ms = statistics.median([await client_once() for _ in range(12)])
    note("latency", f"CTE server fusion p50 {cte_ms:.1f}ms   vs   client-side p50 {cli_ms:.1f}ms")

    print("\n" + "=" * 86, "\nC2. PRUNING RULE, with discriminating weights (1..20)\n" + "=" * 86)
    S = "spike_filter"
    docs = await q(cluster, f"SELECT META(d).id AS id, d.sparse_vector FROM {ks(S)} AS d")
    store = {r["id"]: dict(zip(*r["sparse_vector"])) for r in docs}
    vocab = sorted({t for v in store.values() for t in v})
    random.seed(7)
    terms = sorted(random.sample(vocab, 20))
    wperm = list(range(1, 21)); random.shuffle(wperm)          # weights 1..20, shuffled vs index order
    weights = [float(w) for w in wperm]
    qmap = dict(zip(terms, weights))
    top10w = {t for t, _ in sorted(qmap.items(), key=lambda kv: -kv[1])[:10]}
    hyp = {"full-20": set(terms), "top10-by-weight": top10w,
           "bottom10-by-weight": set(terms) - top10w,
           "first10-by-index": set(terms[:10]), "last10-by-index": set(terms[10:])}
    rows = await q(cluster, f"SELECT META(d).id AS id, "
                            f"SPARSE_VECTOR_DISTANCE(d.sparse_vector, $sq, 8, 500) AS dist "
                            f"FROM {ks(S)} AS d ORDER BY dist ASC LIMIT 80",
                   named_parameters={"sq": [terms, weights]})
    tallies = {h: 0 for h in hyp}; n = 0
    for r in rows:
        got = -r["dist"]
        if got <= 0: continue
        n += 1
        for h, keep in hyp.items():
            want = sum(qmap[t] * v for t, v in store[r["id"]].items() if t in qmap and t in keep)
            if want > 0 and abs(want - got) / got < 0.01:
                tallies[h] += 1
    for h, c in sorted(tallies.items(), key=lambda kv: -kv[1]):
        marker = "  <-- the rule" if c == n and c > 0 else ""
        note(f"server keeps {h}", f"{c}/{n} scores explained{marker}")

asyncio.run(main())
