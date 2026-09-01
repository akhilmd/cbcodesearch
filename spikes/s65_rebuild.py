"""Step 6.5, the churn gate: forced churn rebuilds the codebook, and nothing re-embeds.

Four results against the live cluster:

  1. **An ordinary sync does not rebuild.** The gate is lax on purpose (P14), so the
     baseline is that it never fires on real work.
  2. **Forced churn rebuilds exactly once.** With `churnSinceBuild` written past the
     threshold, the next sync retrains the codebook, and the sync after that does not.
  3. **Nothing re-embeds.** The embedder counts every text it is asked for: across the
     rebuilding pass that number is the probe chunk and nothing else, because the
     documents and their vectors survive and only the index structure is retrained.
  4. **The collection is still servable, with the same top hit.**

The experiment is a *probe cycle*: write one small file, sync, delete it, sync. That gives
the gate the one real mutation it needs to run at all (an idle pass never reaches it), and
returns the corpus to where it started. The cycle runs **twice**, once without forced
churn for the baseline and once with, so the before and after searches are structurally
identical and any difference is attributable to the rebuild rather than the probe.

    .venv/bin/python spikes/s65_rebuild.py [--root ~/mirrors/nitro]

nitro by default: the smallest indexed corpus, since this gate is about *whether* the
rebuild happens, not how fast.
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.pipeline.churn import REBUILD_FACTOR, Churn
from cbcodesearch.pipeline.sync import sync_codebase
from cbcodesearch.search.hybrid import search
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import ALL_INDEXES, IndexManager
from cbcodesearch.store.stats import StatsStore

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"
QUERY = "how are pages split"
PROBE = "cbcodesearch_s65_probe.go"
PROBE_BODY = """package main

// s65Probe exists only while the step 6.5 gate is running: the churn gate is reached
// only after a pass that changed something, so the experiment needs one real mutation.
// It is deleted again before the run ends.
func s65Probe(input []byte) int {
\t_ = input
\treturn 65
}
"""


class CountingEmbedder(OllamaEmbedder):
    """The real client, counting the texts it is asked to embed: the number a rebuild
    must not move."""

    def __init__(self, settings):
        super().__init__(settings)
        self.embedded = 0

    async def embed_documents(self, texts):
        texts = list(texts)
        self.embedded += len(texts)
        return await super().embed_documents(texts)


async def probe_cycle(root: Path, settings, store, embedder) -> list:
    """Add one file, sync, remove it, sync. Leaves the corpus exactly as it found it."""
    runs = []
    probe = root / PROBE
    probe.write_text(PROBE_BODY)
    try:
        runs.append(await sync_codebase(root, settings, store=store, embedder=embedder))
    finally:
        probe.unlink(missing_ok=True)
    runs.append(await sync_codebase(root, settings, store=store, embedder=embedder))
    return runs


async def force_churn(store: CouchbaseStore, collection: str, corpus: int) -> Churn:
    """Write `churnSinceBuild` past the gate, the way months of editing would.

    Twice the factor, not just over it: the corpus grows while the pass runs, so a total
    computed to land exactly on the threshold falls back under it once the gate divides
    by the *new* size. (Measured: it did, twice.)
    """
    document, cas = await store.read_document(collection, k.SYNC_KEY)
    if document is None:
        raise SystemExit(f"{collection} has no __sync__; run a sync first")
    churn = Churn(inserts=int(corpus * REBUILD_FACTOR * 2))
    document["churnSinceBuild"] = churn.to_document()
    if not await store.write_document(collection, k.SYNC_KEY, document, cas):
        raise SystemExit("lost the __sync__ race while forcing churn")
    return churn


async def top_hit(store, embedder, root, settings) -> str:
    result = await search(QUERY, root=root, settings=settings, store=store,
                          embedder=embedder, limit=1)
    return result.hits[0].location if result.hits else "(no hits)"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="~/mirrors/nitro")
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    settings = load_settings(env_file=str(ENV_FILE))
    collection = k.collection_name(k.resolve_root(root))
    store, embedder = CouchbaseStore(settings), CountingEmbedder(settings)
    await store.open()
    await embedder.open()
    try:
        manager = IndexManager(store, collection, codebase_path=str(root))
        before = await manager.states()
        if not all(before.get(name) == "online" for name in ALL_INDEXES):
            raise SystemExit(f"{collection} is not fully indexed: {before}")

        await sync_codebase(root, settings, store=store, embedder=embedder)
        scanned = len(await store.scan_all_chunk_keys(collection))
        # The gate divides by `__stats__`, which is maintained by CAS deltas and is
        # approximate by design (P13), so the forced churn is computed from the same
        # number the gate reads, not from a KV scan that may differ by a document or two.
        corpus = (await StatsStore(store, collection).read()).document_count
        print(f"{collection}: __stats__ says {corpus} documents, "
              f"the KV scan finds {scanned}")

        print("\n1. a probe cycle with no forced churn (the baseline):")
        embedder.embedded = 0
        ordinary = await probe_cycle(root, settings, store, embedder)
        for run in ordinary:
            print(f"   {run.summary()}")
        baseline_embedded = embedder.embedded
        baseline_hit = await top_hit(store, embedder, str(root), settings)
        print(f"   embedded {baseline_embedded}; top hit for {QUERY!r} = {baseline_hit}")

        churn = await force_churn(store, collection, corpus)
        print(f"\n2. the same cycle with churnSinceBuild forced to {churn.total} "
              f"({churn.total / corpus:.0f}× the corpus):")
        embedder.embedded = 0
        started = time.monotonic()
        churned = await probe_cycle(root, settings, store, embedder)
        elapsed = time.monotonic() - started
        for run in churned:
            print(f"   {run.summary()}")
        rebuild_embedded = embedder.embedded
        after_hit = await top_hit(store, embedder, str(root), settings)
        stored = Churn.from_document(
            (await store.read_document(collection, k.SYNC_KEY))[0].get("churnSinceBuild"))
        states = await manager.states()
        rebuilt = [run for run in churned if run.codebook_rebuilt]

        print("\n== gate ==")
        gate1 = not any(run.codebook_rebuilt for run in ordinary)
        print(f"1. an ordinary sync does not rebuild:  {'PASS' if gate1 else 'FAIL'}")

        gate2 = len(rebuilt) == 1
        print(f"2. forced churn rebuilds exactly once: {len(rebuilt)} of "
              f"{len(churned)} passes -> {'PASS' if gate2 else 'FAIL'}")
        if rebuilt:
            print(f"   {rebuilt[0].codebook_rebuilt} in "
                  f"{rebuilt[0].rebuild_seconds:.1f}s; churnSinceBuild is now "
                  f"{stored.total}")

        gate3 = rebuild_embedded == baseline_embedded
        print(f"3. nothing re-embedded:                {rebuild_embedded} chunks vs "
              f"{baseline_embedded} without the rebuild -> {'PASS' if gate3 else 'FAIL'}")
        print(f"   the whole churned cycle took {elapsed:.1f}s")

        online = all(states.get(name) == "online" for name in ALL_INDEXES)
        gate4 = online and after_hit == baseline_hit
        print(f"4. still servable, same top hit:       {after_hit} "
              f"-> {'PASS' if gate4 else 'FAIL'}")

        if not (gate1 and gate2 and gate3 and gate4):
            raise SystemExit("gate FAILED")
        print("\nall gates pass")
    finally:
        (root / PROBE).unlink(missing_ok=True)
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
