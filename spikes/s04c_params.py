"""0.4 follow-up: named params fail inside fusion arms. What DOES work?"""
import asyncio, json, os
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default", "spike_fusion"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"
OPTS = json.dumps({"scorer":"rrf","score":True,"limit":5,
                   "args":[{"weight":1.0,"penalty":60},{"weight":1.0,"penalty":60}]})

async def run(c, label, stmt, **kw):
    try:
        rows = [r async for r in c.query(stmt, QueryOptions(timeout=timedelta(seconds=90), **kw))]
        print(f"  OK    {label:<44} {len(rows)} rows  top={[r.get('id') for r in rows[:3]]}")
        return rows
    except Exception as e:
        ctx = getattr(e,"context",None)
        body = str(getattr(ctx,"response_body","") or e)
        msg = body.split('"msg":"')[1][:150] if '"msg":"' in body else str(e)[:150]
        print(f"  FAIL  {label:<44} {msg}")
        return None

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect()
    coll = b.scope(SCOPE).collection(COLL)
    ids = [r async for r in c.query(f"SELECT RAW META(d).id FROM {KS} AS d LIMIT 1")]
    d0 = (await coll.get(ids[0])).content_as[dict]
    qv, sq = d0["dense_vector"], d0["sparse_vector"]

    dense = lambda v: (f'(SELECT RAW {{"id": META(d).id}} FROM {KS} AS d ORDER BY '
                       f'APPROX_VECTOR_DISTANCE(d.dense_vector, {v}, "COSINE", 8, true, 60) ASC LIMIT 60)')
    sparse = lambda v: (f'(SELECT RAW {{"id": META(s).id}} FROM {KS} AS s ORDER BY '
                        f'SPARSE_VECTOR_DISTANCE(s.sparse_vector, {v}, 8, 60) ASC LIMIT 60)')
    fuse = lambda a1, a2: f"SELECT f.* FROM RECIPROCAL_FUSION({OPTS}, {a1}, {a2}) AS f"

    print("=== baseline: arms OUTSIDE fusion, named params ===")
    await run(c, "dense arm alone, $qv",
              f'SELECT META(d).id AS id FROM {KS} AS d ORDER BY '
              f'APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, 60) ASC LIMIT 5',
              named_parameters={"qv":qv})

    print("\n=== inside fusion ===")
    await run(c, "named params $qv/$sq", fuse(dense("$qv"), sparse("$sq")),
              named_parameters={"qv":qv,"sq":sq})
    await run(c, "positional params $1/$2", fuse(dense("$1"), sparse("$2")),
              positional_parameters=[qv,sq])
    await run(c, "inlined literals", fuse(dense(json.dumps(qv)), sparse(json.dumps(sq))))
    await run(c, "dense inlined + sparse named", fuse(dense(json.dumps(qv)), sparse("$sq")),
              named_parameters={"sq":sq})
    await run(c, "dense named + sparse inlined", fuse(dense("$qv"), sparse(json.dumps(sq))),
              named_parameters={"qv":qv})

    print("\n=== one vector arm + one non-vector arm ===")
    plain = f'(SELECT RAW {{"id": META(p).id}} FROM {KS} AS p WHERE p.relativePath LIKE "pkg1/%" LIMIT 30)'
    await run(c, "named param, vector arm + plain arm", fuse(dense("$qv"), plain),
              named_parameters={"qv":qv})

    print("\n=== statement size of the inlined form ===")
    s = fuse(dense(json.dumps(qv)), sparse(json.dumps(sq)))
    print(f"  inlined statement length: {len(s):,} chars "
          f"(dense {len(json.dumps(qv)):,} + sparse {len(json.dumps(sq)):,})")
asyncio.run(main())
