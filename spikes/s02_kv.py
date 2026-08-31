"""Step 0.2: Couchbase KV spike.

Verifies against the live cluster and the installed SDK:
  1. async connect (acouchbase)
  2. bucket + collection creation via the management API
  3. P-INV-7: does a KV op on a NONEXISTENT collection hang until timeout?
  4. existence propagation: how long after create_collection can KV write?
  5. insert / replace with CAS (match + mismatch)
  6. insert with TTL, and whether the doc really disappears
  7. sub-document: lookup_in, mutate_in upsert, mutate_in counter
  8. KV prefix scan, with and without ids_only
Throwaway. Prints an observed-shape table; records nothing itself.
"""
import asyncio, time, traceback
from datetime import timedelta

from acouchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions, ScanOptions
from couchbase.management.buckets import CreateBucketSettings, BucketType
from couchbase.kv_range_scan import PrefixScan
import couchbase.subdocument as SD
import couchbase.exceptions as CX

CONN, USER, PW = "couchbase://localhost:12000", "Administrator", "asdasd"
import os
BUCKET, SCOPE = os.environ.get("SPIKE_BUCKET", "cbcodesearch"), "_default"
COLL = f"spike_{int(time.time())}"

def ok(label, detail=""):  print(f"  \033[32mOK\033[0m   {label:<46} {detail}")
def note(label, detail=""): print(f"  --   {label:<46} {detail}")
def bad(label, detail=""):  print(f"  \033[31mFAIL\033[0m {label:<46} {detail}")

async def main():
    print("=" * 78, "\n1. CONNECT\n" + "=" * 78)
    cluster = await Cluster.connect(CONN, ClusterOptions(PasswordAuthenticator(USER, PW)))
    ok("Cluster.connect() awaited", CONN)

    # ---- 2. bucket + collection ------------------------------------------------
    print("\n" + "=" * 78, "\n2. BUCKET + COLLECTION (management API)\n" + "=" * 78)
    bm = cluster.buckets()
    existing = [b.name for b in (await bm.get_all_buckets())]
    note("existing buckets", ", ".join(existing))
    if BUCKET not in existing:
        try:
            await bm.create_bucket(CreateBucketSettings(
                name=BUCKET, bucket_type=BucketType.COUCHBASE, ram_quota_mb=256, flush_enabled=True))
            ok("create_bucket", f"{BUCKET} (256MB) created")
            await asyncio.sleep(3)
        except CX.InvalidArgumentException as e:
            bad("create_bucket", "cluster RAM quota exhausted; see findings")
            raise
    else:
        note("bucket reuse", f"{BUCKET} exists; spike uses a throwaway collection in it")

    bucket = cluster.bucket(BUCKET)
    await bucket.on_connect()
    cm = bucket.collections()

    # nonexistent-collection probe must run BEFORE we create the collection
    print("\n" + "=" * 78, "\n3. P-INV-7: KV op on a NONEXISTENT collection\n" + "=" * 78)
    ghost = bucket.scope(SCOPE).collection("no_such_collection_xyz")
    t0 = time.monotonic()
    try:
        await ghost.get("anything", timeout=timedelta(seconds=3))
        bad("KV get on missing collection", "returned?!")
    except Exception as e:
        dt = time.monotonic() - t0
        kind = type(e).__name__
        verdict = "HANGS until timeout (guard needed)" if dt > 2.0 else "fails fast"
        ok(f"KV get on missing collection -> {kind}", f"{dt:.2f}s: {verdict}")

    # ---- 4. existence propagation ---------------------------------------------
    print("\n" + "=" * 78, "\n4. EXISTENCE PROPAGATION after create_collection\n" + "=" * 78)
    try:
        await cm.create_collection(SCOPE, COLL)
    except TypeError:
        from couchbase.management.collections import CollectionSpec
        await cm.create_collection(CollectionSpec(COLL, scope_name=SCOPE))
    t_created = time.monotonic()
    coll = bucket.scope(SCOPE).collection(COLL)
    attempts = 0
    while True:
        attempts += 1
        try:
            await coll.upsert("probe", {"n": 1}, timeout=timedelta(seconds=2))
            break
        except Exception:
            if time.monotonic() - t_created > 30:
                bad("collection never became writable", "> 30s"); return
            await asyncio.sleep(0.1)
    ok("collection writable", f"after {time.monotonic()-t_created:.2f}s, {attempts} attempt(s)")

    # ---- 5. CAS ----------------------------------------------------------------
    print("\n" + "=" * 78, "\n5. INSERT / REPLACE WITH CAS\n" + "=" * 78)
    await coll.insert("cas_doc", {"v": 1})
    ok("insert", "cas_doc")
    try:
        await coll.insert("cas_doc", {"v": 1})
        bad("duplicate insert", "should have raised")
    except CX.DocumentExistsException as e:
        ok("duplicate insert -> DocumentExistsException", "P-INV-8 skip path confirmed")
    g = await coll.get("cas_doc")
    cas_good = g.cas
    r = await coll.replace("cas_doc", {"v": 2}, cas=cas_good)
    ok("replace with current CAS", f"new cas={r.cas}")
    try:
        await coll.replace("cas_doc", {"v": 3}, cas=cas_good)   # stale now
        bad("replace with stale CAS", "should have raised")
    except CX.CasMismatchException:
        ok("replace with stale CAS -> CasMismatchException", "manifest guard viable (P3)")

    # ---- 6. TTL ----------------------------------------------------------------
    print("\n" + "=" * 78, "\n6. INSERT WITH TTL (lease mechanism, §6.2)\n" + "=" * 78)
    await coll.insert("ttl_doc", {"holder": "spike"}, expiry=timedelta(seconds=2))
    ok("insert with expiry=2s")
    try:
        await coll.insert("ttl_doc", {"holder": "other"})
        bad("insert while lease held", "should have raised")
    except CX.DocumentExistsException:
        ok("insert while unexpired -> DocumentExists", "lease acquire/refuse works")
    await asyncio.sleep(3.5)
    try:
        await coll.get("ttl_doc")
        bad("get after TTL", "doc still present")
    except CX.DocumentNotFoundException:
        ok("get after TTL -> DocumentNotFound", "lease self-clears")
    await coll.insert("ttl_doc", {"holder": "second"})
    ok("re-insert after expiry", "lease steal works")

    # ---- 7. sub-document -------------------------------------------------------
    print("\n" + "=" * 78, "\n7. SUB-DOCUMENT (retag P10, stats counters P13)\n" + "=" * 78)
    await coll.upsert("sd_doc", {"startLine": 10, "endLine": 20, "content": "x" * 5000,
                                 "df": {"alpha": 3}})
    res = await coll.lookup_in("sd_doc", [SD.get("startLine"), SD.get("endLine")])
    ok("lookup_in (partial read)", f"startLine={res.content_as[int](0)}, endLine={res.content_as[int](1)}")
    await coll.mutate_in("sd_doc", [SD.upsert("startLine", 42), SD.upsert("endLine", 55)])
    g = await coll.get("sd_doc")
    v = g.content_as[dict]
    ok("mutate_in upsert (retag)", f"spans now {v['startLine']}-{v['endLine']}, content intact={len(v['content'])==5000}")
    await coll.mutate_in("sd_doc", [SD.counter("df.alpha", 2), SD.counter("df.beta", 1)])
    v = (await coll.get("sd_doc")).content_as[dict]
    ok("mutate_in counter", f"df={v['df']} (beta auto-created)")

    # ---- 8. prefix scan --------------------------------------------------------
    print("\n" + "=" * 78, "\n8. KV PREFIX SCAN (P-INV-9)\n" + "=" * 78)
    for i in range(12):
        await coll.insert(f"c::deadbeef::{i:04d}", {"i": i, "payload": "y" * 2000})
    for i in range(3):
        await coll.insert(f"c::feedface::{i:04d}", {"i": i})
    t0 = time.monotonic()
    ids = []
    res = coll.scan(PrefixScan("c::deadbeef::"), ScanOptions(ids_only=True))
    async for item in res:
        ids.append(item.id)
    t_ids = time.monotonic() - t0
    ok("scan(PrefixScan, ids_only=True)", f"{len(ids)} ids in {t_ids*1000:.0f}ms, bodies omitted")
    t0 = time.monotonic()
    bodies = []
    res = coll.scan(PrefixScan("c::deadbeef::"))
    async for item in res:
        bodies.append(item.content_as[dict])
    t_bodies = time.monotonic() - t0
    ok("scan(PrefixScan) with bodies", f"{len(bodies)} docs in {t_bodies*1000:.0f}ms")
    note("prefix isolation", f"feedface docs excluded: {all('deadbeef' in i for i in ids)}")

    # ---- cleanup ---------------------------------------------------------------
    print("\n" + "=" * 78, "\nCLEANUP\n" + "=" * 78)
    await cm.drop_collection(SCOPE, COLL)
    ok("drop_collection", COLL)
    note("existing collections untouched", "spike used only its own collection")

asyncio.run(main())
