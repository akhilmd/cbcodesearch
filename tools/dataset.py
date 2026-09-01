"""Dump indexed corpora to disk and load them back: embeddings without the embedding bill.

Chunking and vectorization are the expensive stage (kv_engine: 18.7 minutes; the whole
test fleet: over an hour). Their output is just documents, so a test run need not repeat
the work: dump every collection once, and a clean slate is drop + load + build indexes,
minutes rather than hours.

    .venv/bin/python tools/dataset.py --env-file .env.local dump ~/mirrors/plasma …
    .venv/bin/python tools/dataset.py --env-file .env.local clean --yes
    .venv/bin/python tools/dataset.py --env-file .env.local load plans/datasets/*.jsonl.gz
    .venv/bin/python tools/dataset.py --env-file .env.local list

Datasets live in `plans/datasets/` (gitignored with the rest of `plans/`): one gzipped
JSONL per corpus, a header line then every document as `{"key": …, "doc": …}`. Leases are
excluded (live state, not data); `__meta__`, `__stats__` and the manifests load back
exactly, so search, stats and the Phase 6 sync all see a genuinely indexed collection.

Two sharp edges, by design:
- **Datasets are machine-local.** The collection name is recomputed from the dumped root
  at load time, and collection identity includes the machine: a dataset copied to another
  machine would load into a collection whose `__meta__` names the wrong machine.
- **A foreign dump is refused.** When the recomputed collection name disagrees with the
  dumped one, the dataset came from another machine; --force loads it anyway (searchable
  by explicit codebase, but never listed as this machine's).
"""

import argparse
import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cbcodesearch.config import load_settings
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import IndexManager

DATASETS = REPO / "plans" / "datasets"
BATCH = 2000


async def dump(store: CouchbaseStore, root: Path, out_dir: Path) -> Path:
    root = k.resolve_root(root)
    collection = k.collection_name(root)
    keys = sorted(key for key in await store.scan_keys(collection, "")
                  if not key.startswith("__lease"))
    meta = await store.read_meta(collection)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{root.name}.jsonl.gz"
    started = time.monotonic()
    counts: dict[str, int] = {}
    with gzip.open(path, "wt", encoding="utf-8") as sink:
        sink.write(json.dumps({
            "type": "dataset-header", "corpus": root.name, "root": str(root),
            "collection": collection, "fingerprint": meta.fingerprint if meta else "",
            "documents": len(keys), "dumpedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                              time.gmtime()),
        }) + "\n")
        for start in range(0, len(keys), BATCH):
            batch = await store.get_many(collection, keys[start:start + BATCH])
            for key in keys[start:start + BATCH]:
                doc = batch[key]
                counts[doc.get("type", "?")] = counts.get(doc.get("type", "?"), 0) + 1
                sink.write(json.dumps({"key": key, "doc": doc},
                                      separators=(",", ":")) + "\n")
    size = path.stat().st_size / 1e6
    print(f"  {root.name}: {len(keys)} documents ({counts}) -> {path.name} "
          f"{size:.1f} MB in {time.monotonic() - started:.0f}s")
    return path


async def load(store: CouchbaseStore, path: Path, *, build: bool = True,
               force: bool = False) -> None:
    started = time.monotonic()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        header = json.loads(source.readline())
        assert header.get("type") == "dataset-header", f"{path} is not a dataset"
        root = Path(header["root"])
        collection = k.collection_name(root)  # recomputed: identity includes the machine
        # No fingerprint gate here: `__meta__` loads back verbatim, and P4's compatibility
        # check runs where it always runs, on connect and on search.
        if header["collection"] != collection and not force:
            raise SystemExit(
                f"{path.name} was dumped as {header['collection']} but this machine "
                f"derives {collection} for {root}: a dataset from another machine. "
                f"--force loads it anyway (searchable, but not listed as this machine's).")

        await store.create_collection(collection)
        stored = skipped = 0
        batch: dict[str, dict] = {}

        async def flush():
            nonlocal stored, skipped
            if batch:
                result = await store.insert_many(collection, batch)
                result.raise_for_failures()
                stored += len(result.stored)
                skipped += len(result.skipped)
                batch.clear()

        dimension = None
        for line in source:
            row = json.loads(line)
            vector = row["doc"].get("dense_vector")
            if vector is not None and dimension is None:
                dimension = len(vector)
            batch[row["key"]] = row["doc"]
            if len(batch) >= BATCH:
                await flush()
        await flush()

    line = (f"  {header['corpus']}: {stored} loaded"
            + (f", {skipped} already present" if skipped else "")
            + f" in {time.monotonic() - started:.0f}s")
    if build and dimension:
        outcome = await IndexManager(store, collection,
                                     codebase_path=str(root)).ensure(dimension=dimension)
        line += (f"; indexes {'built' if outcome.built else 'already online'} "
                 f"in {outcome.duration_seconds:.0f}s")
    print(line)


async def clean(store: CouchbaseStore, *, yes: bool) -> None:
    targets = [name for name in await store.list_collections()
               if name.startswith((k.COLLECTION_PREFIX, "test_"))]
    if not targets:
        print("  nothing to drop")
        return
    if not yes:
        raise SystemExit(f"would drop {len(targets)} collections "
                         f"({', '.join(targets)}); pass --yes to actually do it")
    for name in targets:
        await store.drop_collection(name)
        print(f"  dropped {name}")


def dumped_meta(path: Path) -> dict | None:
    """The `__meta__` document of a dump. Keys are dumped sorted and `__meta__` sorts
    before every chunk and manifest key, so it is within the first rows; scan a few lines
    rather than assume line 2, so a dump without one degrades to None."""
    with gzip.open(path, "rt", encoding="utf-8") as source:
        source.readline()
        for _ in range(5):
            line = source.readline()
            if not line:
                break
            row = json.loads(line)
            if row.get("doc", {}).get("type") == "meta":
                return row["doc"]
    return None


async def list_state(store: CouchbaseStore, directory: Path, settings) -> None:
    from cbcodesearch.config import diff_payloads

    print(f"datasets in {directory}:")
    for path in sorted(directory.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as source:
            header = json.loads(source.readline())
        line = (f"  {path.name:>24}  {header['documents']:>6} docs  "
                f"{header['fingerprint']}  dumped {header['dumpedAt']}")
        meta = dumped_meta(path)
        if meta:
            # Would loading this dump match what the pipeline would produce TODAY? The
            # dumped dimension stands in for the probe: same model text, same vector.
            recorded = {"embedding": meta["embedding"], "chunking": meta["chunking"],
                        "sparse": meta["sparse"]}
            current = settings.meta_payload(meta["embedding"].get("dimension"))
            drift = diff_payloads(current, recorded)
            line += ("" if not drift else
                     "  STALE: " + ", ".join(f"{field} {theirs!r} -> {ours!r}"
                                             for field, ours, theirs in drift))
        print(line)
    print("collections live:")
    for name in await store.list_collections():
        if name.startswith(k.COLLECTION_PREFIX):
            meta = await store.read_meta(name)
            chunks = len(await store.scan_all_chunk_keys(name))
            print(f"  {name}  {chunks:>6} chunks  "
                  f"{meta.codebase_path if meta else '<no meta>'}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--env-file", default=str(REPO / ".env.local"),
                        help="cluster credentials (default: <repo>/.env.local)")
    commands = parser.add_subparsers(dest="command", required=True)

    p_dump = commands.add_parser("dump", help="dump indexed corpora to disk")
    p_dump.add_argument("roots", nargs="+", help="codebase roots (must be indexed)")
    p_dump.add_argument("--out", default=str(DATASETS))

    p_load = commands.add_parser("load", help="load datasets into the cluster")
    p_load.add_argument("files", nargs="+")
    p_load.add_argument("--no-index", action="store_true",
                        help="load documents only; skip the index build")
    p_load.add_argument("--force", action="store_true",
                        help="load a dataset dumped on another machine")

    p_clean = commands.add_parser("clean", help="drop every code_*/test_* collection")
    p_clean.add_argument("--yes", action="store_true")

    p_list = commands.add_parser("list",
                                 help="datasets on disk and collections live")
    p_list.add_argument("--dir", default=str(DATASETS),
                        help="where the datasets live (default: plans/datasets)")

    args = parser.parse_args()
    settings = load_settings(env_file=args.env_file)
    store = CouchbaseStore(settings)
    await store.open()
    try:
        if args.command == "dump":
            for root in args.roots:
                await dump(store, Path(root).expanduser(), Path(args.out))
        elif args.command == "load":
            for file in args.files:
                await load(store, Path(file), build=not args.no_index, force=args.force)
        elif args.command == "clean":
            await clean(store, yes=args.yes)
        else:
            await list_state(store, Path(args.dir).expanduser(), settings)
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
