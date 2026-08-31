"""What exactly is the RECIPROCAL_FUSION limit:0 crash, and whose bug is it?

Isolation: run fusion over LITERAL array arms (no keyspace, no index, no scan).
If limit:0 still fails there, the indexer is not involved: it is pure query-engine
(func_fusion.go / ExpressionScan) behaviour.
"""
import asyncio, json
from datetime import timedelta
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, QueryOptions

ARMS = '[{"id":"a"},{"id":"b"},{"id":"c"}], [{"id":"b"},{"id":"d"}]'

async def run(c, label, opts):
    stmt = f"SELECT f.* FROM RECIPROCAL_FUSION({json.dumps(opts)}, {ARMS}) AS f"
    try:
        rows = [r async for r in c.query(stmt, QueryOptions(timeout=timedelta(seconds=30)))]
        print(f"  {label:<28} OK: {len(rows)} rows  {[r.get('id') for r in rows]}")
    except Exception as e:
        body = str(getattr(getattr(e, "context", None), "response_body", "") or e)
        print(f"  {label:<28} FAIL:")
        try:
            errs = json.loads(body[body.index('{'):]) if '{' in body else {}
            for err in errs.get("errors", []):
                print(f"      code={err.get('code')}  msg={err.get('msg')[:200]}")
                if isinstance(err.get("reason"), dict):
                    print(f"      reason: {json.dumps(err['reason'])[:300]}")
        except Exception:
            print("      " + body[:400].replace("\n", " "))

async def main():
    c = await Cluster.connect("couchbase://localhost:12000",
                              ClusterOptions(PasswordAuthenticator("Administrator", "asdasd")))
    b = c.bucket("cbcodesearch"); await b.on_connect()
    base = {"scorer": "rrf", "score": True, "args": [{"weight": 1, "penalty": 60}] * 2}
    print("LITERAL ARMS, no keyspace, no index, no GSI involvement:")
    await run(c, "limit: 5 (control)", base | {"limit": 5})
    await run(c, "limit: 0", base | {"limit": 0})
    await run(c, "limit: -1", base | {"limit": -1})
    await run(c, 'limit: "5" (string)', base | {"limit": "5"})
    await run(c, "limit omitted", base)
    await run(c, "limit: 1.5 (float)", base | {"limit": 1.5})

asyncio.run(main())
