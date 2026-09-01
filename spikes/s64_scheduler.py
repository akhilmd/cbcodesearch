"""Step 6.4, the scheduler gate: a multi-root workspace, and a redundant sync.

Two results, both against the live cluster and a real Ollama:

  1. **A multi-root workspace keeps every root current.** Three real repositories on one
     server's root list; edit a file in each; one scheduler tick; every root reflects its
     edit and no root was touched that did not change.
  2. **A redundant `index` call returns the in-flight run in milliseconds.** A second call
     for a codebase already being synced by this process must come back with that run's
     progress rather than starting a second pass or waiting out the first.

    .venv/bin/python spikes/s64_scheduler.py [--roots ~/mirrors/plasma ~/mirrors/nitro]

The roots must already be indexed; `tools/dataset.py load` is the two-minute way.
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.pipeline.scheduler import Coordinator, RootList, Scheduler
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"
MARKER = "// cbcodesearch s64 scheduler probe\n"


async def chunk_count(store: CouchbaseStore, root: Path) -> int:
    return len(await store.scan_all_chunk_keys(k.collection_name(k.resolve_root(root))))


def touch(root: Path) -> Path:
    """Append a marker comment to the first Go/C++ source file we find under `root`."""
    for pattern in ("**/*.go", "**/*.cc", "**/*.cpp", "**/*.h", "**/*.py"):
        for path in sorted(root.glob(pattern)):
            if path.is_file() and ".git" not in path.parts:
                path.write_text(path.read_text() + "\n" + MARKER)
                return path
    raise SystemExit(f"no source file to edit under {root}")


def untouch(path: Path) -> None:
    text = path.read_text()
    if text.endswith("\n" + MARKER):
        path.write_text(text[: -len("\n" + MARKER)])


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--roots", nargs="+",
                        default=["~/mirrors/plasma", "~/mirrors/nitro",
                                 "~/mirrors/magma"])
    args = parser.parse_args()

    roots = [Path(p).expanduser() for p in args.roots]
    settings = load_settings(env_file=str(ENV_FILE))
    store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)
    await store.open()

    async def clients():
        await embedder.open()
        return store, embedder

    root_list = RootList(settings)
    root_list.from_client([root.as_uri() for root in roots])
    coordinator = Coordinator(settings, clients=clients)
    scheduler = Scheduler(coordinator, root_list, settings)

    edited: list[Path] = []
    try:
        print(f"sync list: {root_list.describe()}\n")

        # A first tick, so every root starts from a current snapshot and the measured
        # tick below reflects the edits alone.
        print("settling every root first...")
        for run in await scheduler.tick():
            print(f"  {run.summary()}")

        before = {root: await chunk_count(store, root) for root in roots}
        print("\nediting one file in each root:")
        for root in roots:
            path = touch(root)
            edited.append(path)
            print(f"  {path.relative_to(root)}")

        print("\none scheduler tick:")
        started = time.monotonic()
        runs = await scheduler.tick()
        tick_seconds = time.monotonic() - started
        for run in runs:
            print(f"  {run.summary()}")

        after = {root: await chunk_count(store, root) for root in roots}
        changed = [run for run in runs if run.ran and run.result.changed]

        print("\nredundant sync while a sync is in flight:")
        slow = roots[0]
        in_flight = asyncio.ensure_future(coordinator.sync(slow, rehash=True))
        await asyncio.sleep(0.2)
        started = time.monotonic()
        second = await coordinator.sync(slow)
        joined_ms = (time.monotonic() - started) * 1000
        print(f"  {second.summary()}")
        print(f"  answered in {joined_ms:.1f} ms")
        first = await in_flight
        print(f"  the run it joined: {first.summary()}")

        print("\n== gate ==")
        gate1 = len(changed) == len(roots)
        print(f"1. every root picked up its edit:  {len(changed)}/{len(roots)} "
              f"-> {'PASS' if gate1 else 'FAIL'}  [tick {tick_seconds:.1f}s]")
        for root in roots:
            print(f"   {root.name}: {before[root]} -> {after[root]} chunks")

        gate2 = second.joined and joined_ms < 100
        print(f"2. the redundant sync joined:   joined={second.joined}, "
              f"{joined_ms:.1f} ms -> {'PASS' if gate2 else 'FAIL'}")

        if not (gate1 and gate2):
            raise SystemExit("gate FAILED")
        print("\nall gates pass")
    finally:
        for path in edited:
            untouch(path)
        print("\nreverting the edits and re-syncing...")
        for run in await scheduler.tick():
            print(f"  {run.summary()}")
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
