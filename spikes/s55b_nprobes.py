"""Step 5.5 follow-up: dense ANN loses 0.039 MRR on kv_engine at nprobes=8. Recall or bug?

The IVF geometry says recall: auto-density is ~1000 vectors/centroid (P-INV-5), so plasma
(4.2k chunks, ~4 centroids) was *exhaustive* at nprobes=8 (which is why Phase 0 measured
ANN ≡ BF there), while kv_engine (24.4k, ~24 centroids) probes a third of its cells. If
so, MRR converges to brute force as nprobes approaches the centroid count, and the
question becomes what the convergence costs.

Sweeps the dense arm's nprobes on the corpus, against the same oracle as s55_gate.

    .venv/bin/python -u spikes/s55b_nprobes.py kv_engine
"""
import asyncio
import pickle
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.eval.harness import DenseIndex, Query, evaluate
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from s55_gate import ARM_K, load_corpus, load_ground_truth, relevant_for

REPO = Path(__file__).resolve().parent.parent
NPROBES_SWEEP = (8, 12, 16, 24, 32, 48, 64)


async def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else "kv_engine"
    root = Path(f"~/mirrors/{corpus}").expanduser()
    settings = load_settings(env_file=REPO / ".env.local")
    collection = k.collection_name(root)
    truth = load_ground_truth(corpus)
    cache = pickle.loads(Path(f"/tmp/cbcodesearch-s55-{corpus}.pkl").read_bytes())

    store = CouchbaseStore(settings)
    await store.open()
    keyspace = store.keyspace(collection)
    documents, spans, key_of, id_of = await load_corpus(store, collection)
    print(f"{corpus}: {len(documents)} chunks -> ~{len(documents) // 1000 + 1} centroids "
          f"at auto-density")

    queries, dense_q = [], []
    for row in truth:
        relevant = relevant_for(spans, row["answerPath"], row["answerStartLine"])
        if relevant and row["query"] in cache:
            queries.append(Query(row["query"], relevant))
            dense_q.append(cache[row["query"]])

    oracle = evaluate("bf", [DenseIndex(documents).ranking(v, limit=ARM_K)
                             for v in dense_q], queries)
    print(f"  {len(queries)} queries; brute force MRR {oracle.mrr:.4f} "
          f"r@10 {oracle.recall[10]:.3f}\n")
    print(f"  {'nprobes':>8} {'MRR':>8} {'delta':>8} {'r@10':>6} {'p50 ms':>7}")

    for nprobes in NPROBES_SWEEP:
        statement = (f'SELECT RAW {{"id": META(d).id}} FROM {keyspace} AS d '
                     f'ORDER BY APPROX_VECTOR_DISTANCE(d.dense_vector, $qv, "COSINE", '
                     f'{nprobes}, true, {ARM_K}) ASC LIMIT {ARM_K}')
        rankings, times = [], []
        for vector in dense_q:
            t0 = time.monotonic()
            rows = await store.query(statement, named_parameters={"qv": vector})
            times.append((time.monotonic() - t0) * 1000)
            rankings.append([id_of[r["id"]] for r in rows if r["id"] in id_of])
        ann = evaluate(f"np{nprobes}", rankings, queries)
        print(f"  {nprobes:>8} {ann.mrr:>8.4f} {ann.mrr - oracle.mrr:>+8.4f} "
              f"{ann.recall[10]:>6.3f} {statistics.median(times):>7.1f}")

    await store.close()


asyncio.run(main())
