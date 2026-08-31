"""0.2 follow-up: is ids_only really slower than fetching bodies, or was that warmup?"""
import asyncio, time, os
from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, ScanOptions
from couchbase.kv_range_scan import PrefixScan
import couchbase.exceptions as CX

BUCKET, SCOPE = os.environ.get("SPIKE_BUCKET", "cbcodesearch"), "_default"
COLL = f"spike_scan_{int(time.time())}"

async def timed(coll, ids_only):
    t0 = time.monotonic(); n = 0
    opts = ScanOptions(ids_only=True) if ids_only else ScanOptions()
    async for _ in coll.scan(PrefixScan("c::deadbeef::"), opts):
        n += 1
    return (time.monotonic() - t0) * 1000, n

async def main():
    cluster = await Cluster.connect("couchbase://localhost:12000",
                                    ClusterOptions(PasswordAuthenticator("Administrator", "asdasd")))
    bucket = cluster.bucket(BUCKET); await bucket.on_connect()
    cm = bucket.collections()
    await cm.create_collection(SCOPE, COLL)
    coll = bucket.scope(SCOPE).collection(COLL)
    for _ in range(60):
        try:
            await coll.upsert("probe", {}); break
        except Exception: await asyncio.sleep(0.1)

    for i in range(200):
        await coll.insert(f"c::deadbeef::{i:04d}", {"i": i, "payload": "y" * 2000})
    print(f"200 docs @ ~2KB in {COLL}\n")

    await timed(coll, True)   # discard: warm the scan path
    print(f"{'run':<5}{'ids_only (ms)':>16}{'with bodies (ms)':>20}")
    for r in range(4):
        t_ids, n1 = await timed(coll, True)
        t_bod, n2 = await timed(coll, False)
        print(f"{r:<5}{t_ids:>13.0f} ({n1}){t_bod:>16.0f} ({n2})")
    await cm.drop_collection(SCOPE, COLL)
    print("\ndropped", COLL)

asyncio.run(main())
