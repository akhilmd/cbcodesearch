"""Step 5.5: the Phase 5 benchmark gate, one corpus per run.

Five recorded results (spec §9 Phase 5):
  1. ANN ≡ brute force within ±0.005 MRR per leg: the eval-harness oracle against the
     live arms, same relevance, same truncated sparse query (P16's corollary).
  2. Latency: per-leg and fused p50 at or under the Phase 5 targets (dense ~18 ms,
     sparse ~6 ms, fused ~40 ms).
  3. Server and client fusion agree on ranking: 5.3's group comparison, re-run here for
     the record on ground-truth queries.
  4. The weight sweep: fused MRR per (dense weight : sparse 1.0), swept locally over the
     CACHED arm rankings. Rankings do not depend on weights, so one pass over the arms
     funds the whole grid.
  5. The sparse-cap validation: what P16's 10-term IDF truncation costs against an
     UNtruncated brute force, and what remains between truncated brute force and ANN.
     Split, because one number over both cannot say which of the two the loss belongs to.

Ground truth is whatever the corpus's builder spike extracted from its mirror.

    .venv/bin/python spikes/s55_gate.py <plasma|kv_engine>
"""
import asyncio
import json
import pickle
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.eval.harness import CUTOFFS, DenseIndex, Document, Query, SparseIndex, evaluate
from cbcodesearch.search.hybrid import fusion_statement, local_rrf, single_arm_statement
from cbcodesearch.sparse.bm25 import SparseVector, encode_query
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import DENSE_INDEX, SPARSE_INDEX, adaptive_nprobes
from cbcodesearch.store.stats import StatsStore

REPO = Path(__file__).resolve().parent.parent
#: Ground-truth sets live with the other spike output, one file per corpus.
GROUND_TRUTH = REPO / "spikes" / "out"
ARM_K = 100
TOLERANCE = 0.005
TARGET_MS = {"dense": 18.0, "sparse": 6.0, "fused": 40.0}
#: dense weight : sparse fixed at 1.0. Zero is the "sparse alone" end of the dial.
#: 0.002 and 0.01 are the "extend, never overturn" regime: RRF's adjacent-rank gap is
#: 1/(60+i) - 1/(61+i), so a dense weight under 60*(1/69 - 1/70) = 0.012 cannot reorder
#: any top-10 sparse result; it can only append to a sparse list shorter than the limit.
SWEEP = (0.0, 0.002, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0)


def load_ground_truth(corpus: str) -> list[dict]:
    """The corpus's query/answer rows, as its ground-truth builder wrote them.

    `answerPath` is relative to the corpus root, the convention the index stores under, so
    the rows match live chunks with no path rebasing. Paths relative to anything else
    match nothing, and that reads as a catastrophic regression rather than as the units
    mismatch it is.
    """
    path = GROUND_TRUTH / f"groundtruth-{corpus}.jsonl"
    if not path.exists():
        raise SystemExit(f"no ground truth at {path}: extract it from the {corpus} mirror "
                         f"first (spikes/s55_groundtruth_kv.py does this for kv_engine)")
    return [json.loads(line) for line in path.read_text().splitlines() if line]


async def load_corpus(store, collection):
    """Every live chunk: oracle documents, spans for relevance, key<->int maps."""
    keys = sorted(await store.scan_all_chunk_keys(collection))
    documents, spans, key_of = [], {}, []
    for start in range(0, len(keys), 2000):
        batch = await store.get_many(collection, keys[start:start + 2000])
        for key in keys[start:start + 2000]:
            doc = batch[key]
            identifier = len(documents)
            indices, values = doc["sparse_vector"]
            documents.append(Document(
                identifier, doc["relativePath"], doc["startLine"],
                doc["dense_vector"],
                SparseVector(tuple(indices), tuple(values))))
            spans[identifier] = (doc["relativePath"],
                                 [tuple(span) for span in doc["occurrences"]])
            key_of.append(key)
    id_of = {key: identifier for identifier, key in enumerate(key_of)}
    return documents, spans, key_of, id_of


def relevant_for(spans, path, line):
    return frozenset(identifier for identifier, (p, occ) in spans.items()
                     if p == path and any(s <= line <= e for s, e in occ))


async def main():
    corpus = sys.argv[1]
    root = Path(f"~/mirrors/{corpus}").expanduser()
    settings = load_settings(env_file=REPO / ".env.local")
    collection = k.collection_name(root)
    keyspace_name = None

    truth = load_ground_truth(corpus)
    cache_path = Path(f"/tmp/cbcodesearch-s55-{corpus}.pkl")
    cache = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}

    store = CouchbaseStore(settings)
    await store.open()
    async with OllamaEmbedder(settings) as embedder:
        keyspace_name = store.keyspace(collection)
        documents, spans, key_of, id_of = await load_corpus(store, collection)
        stats = await StatsStore(store, collection).read()
        print(f"{corpus}: {len(documents)} live chunks, {len(truth)} ground-truth rows, "
              f"df of {len(stats.df)} dimensions")

        # -- per-query inputs -----------------------------------------------------------
        queries, dense_q, sparse_q, sparse_q_full = [], [], [], []
        for row in truth:
            relevant = relevant_for(spans, row["answerPath"], row["answerStartLine"])
            if not relevant:
                continue
            text = row["query"]
            if text not in cache:
                cache[text] = await embedder.embed_query(text)
            queries.append(Query(text, relevant))
            dense_q.append(cache[text])
            sparse_q.append(encode_query(text, df=stats.df,
                                         document_count=stats.document_count))
            sparse_q_full.append(encode_query(text, df=stats.df,
                                              document_count=stats.document_count,
                                              budget=10**6))
        cache_path.write_bytes(pickle.dumps(cache))
        print(f"  {len(queries)} queries answerable in the live corpus "
              f"({len(truth) - len(queries)} dropped: answer file/line not indexed)")
        if not queries:
            print("  NOTHING TO SCORE: path mapping or corpus mismatch; stopping")
            await store.close()
            return

        # -- oracle ----------------------------------------------------------------------
        dense_index = DenseIndex(documents)
        sparse_index = SparseIndex(documents)
        oracle_dense = [dense_index.ranking(v, limit=ARM_K) for v in dense_q]
        oracle_sparse = [sparse_index.ranking(v, limit=ARM_K) for v in sparse_q]
        oracle_sparse_full = [sparse_index.ranking(v, limit=ARM_K) for v in sparse_q_full]

        # -- live arms (one pass; the sweep reuses these rankings) -----------------------
        nprobes = adaptive_nprobes(len(documents))
        print(f"  nprobes {nprobes} (adaptive)")
        dense_stmt = single_arm_statement(keyspace_name, index=DENSE_INDEX, limit=ARM_K,
                                          nprobes=nprobes)
        sparse_stmt = single_arm_statement(keyspace_name, index=SPARSE_INDEX, limit=ARM_K,
                                           nprobes=nprobes)

        async def arm(statement, name, value):
            rows = await store.query(statement, named_parameters={name: value})
            return [id_of[row["id"]] for row in rows if row["id"] in id_of]

        ann_dense, ann_sparse = [], []
        started = time.monotonic()
        for position in range(len(queries)):
            ann_dense.append(await arm(dense_stmt, "qv", dense_q[position]))
            ann_sparse.append(await arm(sparse_stmt, "sq", sparse_q[position].as_pair()))
        print(f"  arms scanned in {time.monotonic() - started:.0f}s")

        # -- 1. ANN ≡ brute force --------------------------------------------------------
        print("\n== 1. ANN vs brute force (tolerance ±0.005 MRR) ==")
        verdicts = []
        for name, oracle, live in (("dense", oracle_dense, ann_dense),
                                   ("sparse", oracle_sparse, ann_sparse)):
            bf = evaluate(f"bf-{name}", oracle, queries)
            ann = evaluate(f"ann-{name}", live, queries)
            delta = ann.mrr - bf.mrr
            verdicts.append(abs(delta) <= TOLERANCE)
            print(f"  {name:>6}: brute {bf.mrr:.4f}  ann {ann.mrr:.4f}  "
                  f"delta {delta:+.4f}  r@10 {bf.recall[10]:.3f}/{ann.recall[10]:.3f}  "
                  f"{'OK' if verdicts[-1] else 'FAIL'}")

        # -- 4. weight sweep over cached rankings ----------------------------------------
        print("\n== 4. weight sweep (dense weight : sparse 1.0), fused MRR ==")
        best_leg = max(evaluate("d", ann_dense, queries).mrr,
                       evaluate("s", ann_sparse, queries).mrr)
        print(f"  {'w_dense':>8} {'fused MRR':>10} {'r@1':>6} {'r@10':>7}   vs best leg "
              f"{best_leg:.4f}")
        from cbcodesearch.eval.harness import score_ranking
        sparse_rr = [score_ranking(r, q.relevant)[0]
                     for r, q in zip(ann_sparse, queries)]
        for weight in SWEEP:
            fused = [[identifier for identifier, _ in
                      local_rrf([ann_dense[i], ann_sparse[i]], (weight, 1.0))[:ARM_K]]
                     for i in range(len(queries))]
            score = evaluate("fused", fused, queries)
            fused_rr = [score_ranking(r, q.relevant)[0]
                        for r, q in zip(fused, queries)]
            better = sum(1 for f, s in zip(fused_rr, sparse_rr) if f > s + 1e-12)
            worse = sum(1 for f, s in zip(fused_rr, sparse_rr) if f < s - 1e-12)
            marker = " <= best leg" if score.mrr < best_leg - 1e-9 else ""
            print(f"  {weight:>8.2f} {score.mrr:>10.4f} {score.recall[1]:>6.3f} "
                  f"{score.recall[10]:>7.3f}   +{better}/-{worse} vs sparse{marker}")

        # -- 5. the sparse cap -----------------------------------------------------------
        print("\n== 5. sparse query cap (P16): untruncated vs 10-term vs ANN ==")
        full = evaluate("bf-full", oracle_sparse_full, queries)
        capped = evaluate("bf-capped", oracle_sparse, queries)
        ann = evaluate("ann", ann_sparse, queries)
        over = sum(1 for v in sparse_q_full if len(v.indices) > 10)
        print(f"  queries over 10 terms: {over}/{len(queries)}")
        print(f"  untruncated brute force  {full.mrr:.4f}")
        print(f"  10-term brute force      {capped.mrr:.4f}   "
              f"(cap costs {full.mrr - capped.mrr:+.4f})")
        print(f"  10-term ANN              {ann.mrr:.4f}   "
              f"(residual ANN gap {capped.mrr - ann.mrr:+.4f})")

        # -- 2. latency -------------------------------------------------------------------
        print("\n== 2. latency (search-side, embedding excluded) ==")
        sample = list(range(0, len(queries), max(1, len(queries) // 30)))[:30]
        fused_stmt = fusion_statement(keyspace_name, limit=10, arm_k=ARM_K,
                                      weight_dense=1.0, weight_sparse=1.0,
                                      nprobes=nprobes)

        async def timed(statement, parameters):
            t0 = time.monotonic()
            await store.query(statement, named_parameters=parameters)
            return (time.monotonic() - t0) * 1000

        for name, statement, params in (
                ("dense", dense_stmt, lambda i: {"qv": dense_q[i]}),
                ("sparse", sparse_stmt, lambda i: {"sq": sparse_q[i].as_pair()}),
                ("fused", fused_stmt, lambda i: {"qv": dense_q[i],
                                                 "sq": sparse_q[i].as_pair()})):
            times = [await timed(statement, params(i)) for i in sample for _ in (0, 1)]
            p50 = statistics.median(times)
            p90 = sorted(times)[int(len(times) * 0.9)]
            verdict = "OK" if p50 <= TARGET_MS[name] else "over target"
            print(f"  {name:>6}: p50 {p50:6.1f} ms  p90 {p90:6.1f} ms   "
                  f"(target {TARGET_MS[name]:.0f} ms) {verdict}")

        # -- 3. server vs client rank agreement -------------------------------------------
        print("\n== 3. server vs client fusion, rank agreement ==")
        disagreements = 0
        for i in sample:
            rows = await store.query(fused_stmt, named_parameters={
                "qv": dense_q[i], "sq": sparse_q[i].as_pair()})
            server = [(row["id"], round(row["score"], 12)) for row in rows]
            client = [(key_of[identifier], round(score, 12)) for identifier, score in
                      local_rrf([ann_dense[i], ann_sparse[i]], (1.0, 1.0))[:10]]

            def groups(scored):
                out = []
                for identifier, score in scored:
                    if out and out[-1][0] == score:
                        out[-1][1].add(identifier)
                    else:
                        out.append((score, {identifier}))
                return out
            s_groups, c_groups = groups(server), groups(client)
            comparable = min(len(s_groups), len(c_groups)) - 1
            if s_groups[:comparable] != c_groups[:comparable]:
                disagreements += 1
        print(f"  {len(sample)} queries, {disagreements} disagreements outside tie groups"
              f"  {'OK' if disagreements == 0 else 'FAIL'}")

    await store.close()


if __name__ == "__main__":
    asyncio.run(main())
