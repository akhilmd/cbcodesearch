import asyncio, json, os
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

BUCKET, SCOPE, COLL = os.environ.get("SPIKE_BUCKET","cbcodesearch"), "_default", "spike_fusion"
KS = f"`{BUCKET}`.`{SCOPE}`.`{COLL}`"

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator","asdasd")))
    b = c.bucket(BUCKET); await b.on_connect()
    coll = b.scope(SCOPE).collection(COLL)
    ids = [r async for r in c.query(f"SELECT RAW META(d).id FROM {KS} AS d LIMIT 1")]
    d0 = (await coll.get(ids[0])).content_as[dict]
    qv, sq = d0["dense_vector"], d0["sparse_vector"]

    arms = (f'(SELECT RAW {{"id": META(d).id}} FROM {KS} AS d '
            f'ORDER BY APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", 8, true, 60) ASC LIMIT 60)',
            f'(SELECT RAW {{"id": META(s).id}} FROM {KS} AS s '
            f'ORDER BY SPARSE_VECTOR_DISTANCE(s.sparse_vector, $sq, 8, 60) ASC LIMIT 60)')
    opts = {"scorer":"rrf","score":True,"limit":10,
            "args":[{"weight":1.0,"penalty":60},{"weight":1.0,"penalty":60}]}

    variants = {
      "SELECT f.*":        f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, {arms[0]}, {arms[1]}) AS f",
      "SELECT RAW f":      f"SELECT RAW f FROM RECIPROCAL_FUSION({json.dumps(opts)}, {arms[0]}, {arms[1]}) AS f",
      "no score option":   f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps({k:v for k,v in opts.items() if k!='score'})}, {arms[0]}, {arms[1]}) AS f",
      "no args option":    f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps({'scorer':'rrf','limit':10})}, {arms[0]}, {arms[1]}) AS f",
      "literal arms":      f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, "
                           f'[{{"id":"a"}},{{"id":"b"}}], [{{"id":"b"}},{{"id":"c"}}]) AS f',
      "select-list call":  f"SELECT RECIPROCAL_FUSION({json.dumps(opts)}, "
                           f'[{{"id":"a"}},{{"id":"b"}}], [{{"id":"b"}},{{"id":"c"}}]) AS f',
    }
    for label, stmt in variants.items():
        try:
            rows = [r async for r in c.query(stmt, QueryOptions(named_parameters={"qv":qv,"sq":sq},
                                                                timeout=timedelta(seconds=60)))]
            print(f"\n### {label}: OK ({len(rows)} rows)")
            print("   ", json.dumps(rows[:3])[:300])
        except Exception as e:
            ctx = getattr(e, "context", None)
            detail = ""
            if ctx is not None:
                raw = getattr(ctx, "response_body", None) or getattr(ctx, "first_error_message", None)
                detail = str(raw)[:600]
            print(f"\n### {label}: {type(e).__name__}")
            print("   ", (detail or str(e))[:600].replace("\n"," "))
asyncio.run(main())
