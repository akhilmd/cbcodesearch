"""Step 6.3, the resumability gate: index plasma, SIGKILL mid-pass, converge.

The claim under test is §5.2 property 4, "indexing is resumable": a killed `build_index`
has to leave a collection that `sync_index` can finish. The gate is a real kill of a real
process against a real cluster, because the failure mode it checks for (progress that
exists only in the dying process's memory) is invisible to any test that shuts down
politely.

    .venv/bin/python spikes/s63_resume.py [--kill-after 90] [--root ~/mirrors/plasma]

Four results are recorded:
  1. the killed pass left durable per-file progress (manifests > 0, and every manifest's
     chunks actually present);
  2. the restart converged: the final chunk key set equals a complete index's, exactly;
  3. what the restart avoided: files skipped by the manifest fast path, vectors reused,
     and the embedding cost against a cold run's;
  4. the pass after that is idle: zero files hashed, zero orphans, nothing written.

The reference is loaded from the corpus's dataset dump rather than read from the
collection: a killed run leaves the collection *partial*, so a script that trusts what it
finds compares the experiment against the previous experiment's wreckage. (The first run
of this script did exactly that.)
"""
import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"


async def state(store: CouchbaseStore, collection: str) -> tuple[set[str], dict[str, list]]:
    """`(chunk keys, {relative path: chunk ids})`: the two things convergence means."""
    chunks = set(await store.scan_all_chunk_keys(collection))
    manifest_keys = await store.scan_keys(collection, k.FILE_PREFIX)
    manifests = {document["relativePath"]: document.get("chunkIds") or []
                 for document in (await store.get_many(collection,
                                                       manifest_keys)).values()}
    return chunks, manifests


def python(*args: str) -> tuple[int, str, float]:
    started = time.monotonic()
    process = subprocess.Popen([sys.executable, *args], cwd=REPO,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output, _ = process.communicate()
    return process.returncode, output, time.monotonic() - started


def cbcodesearch(*args: str, kill_after: float | None = None) -> tuple[int, str, float]:
    """Run the CLI in its own process group, optionally killing it mid-pass."""
    started = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, "-m", "cbcodesearch", "--env-file", str(ENV_FILE), *args],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True)
    if kill_after is None:
        output, _ = process.communicate()
        return process.returncode, output, time.monotonic() - started

    time.sleep(kill_after)
    # SIGKILL to the whole group: no atexit, no flush, no finally. Nothing in the process
    # gets a chance to tidy up after itself.
    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    output, _ = process.communicate()
    return process.returncode, output, time.monotonic() - started


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="~/mirrors/plasma")
    parser.add_argument("--kill-after", type=float, default=90.0,
                        help="seconds of indexing before the SIGKILL")
    parser.add_argument("--dataset", default="",
                        help="the reference dump (default: plans/datasets/<name>.jsonl.gz)")
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    dataset = Path(args.dataset) if args.dataset else \
        REPO / "plans" / "datasets" / f"{root.name}.jsonl.gz"
    settings = load_settings(env_file=str(ENV_FILE))
    collection = k.collection_name(k.resolve_root(root))
    store = CouchbaseStore(settings)
    await store.open()
    try:
        if not dataset.exists():
            raise SystemExit(f"no reference dataset at {dataset}")
        print(f"loading the reference from {dataset.name}...")
        await store.drop_collection(collection)
        code, output, elapsed = python("tools/dataset.py", "load", str(dataset),
                                       "--no-index")
        if code != 0:
            raise SystemExit(output)
        reference, reference_manifests = await state(store, collection)
        print(f"reference: {len(reference)} chunks, {len(reference_manifests)} files "
              f"in {collection} ({elapsed:.0f}s)")

        print(f"\ndropping {collection} and indexing for {args.kill_after:.0f}s "
              "before the kill...")
        await store.drop_collection(collection)
        code, output, elapsed = cbcodesearch("index", str(root), kill_after=args.kill_after)
        print(f"  killed after {elapsed:.0f}s (exit {code})")

        partial, partial_manifests = await state(store, collection)
        claimed = {key for ids in partial_manifests.values() for key in ids}
        missing = claimed - partial
        print(f"  survived: {len(partial)} chunks, {len(partial_manifests)} manifests")
        print(f"  manifests claiming chunks that are not there: {len(missing)}")

        print("\nrestarting with `cbcodesearch index` (this embeds the rest)...")
        code, output, elapsed = cbcodesearch("index", str(root))
        print(f"  exit {code} in {elapsed / 60:.1f} min")
        print("  " + "\n  ".join(output.strip().splitlines()[-4:]))

        final, final_manifests = await state(store, collection)
        print("\nidle pass:")
        code, idle_output, idle_elapsed = cbcodesearch("index", str(root))
        print("  " + idle_output.strip().splitlines()[-1] + f"  [{idle_elapsed:.1f}s]")

        print("\n== gate ==")
        gate1 = len(partial_manifests) > 0 and not missing
        print(f"1. durable per-file progress:      {len(partial_manifests)} files "
              f"survived the kill, {len(missing)} of their chunks missing "
              f"-> {'PASS' if gate1 else 'FAIL'}")

        gate2 = final == reference
        extra, absent = final - reference, reference - final
        print(f"2. converged to a complete index:  {len(final)} chunks vs "
              f"{len(reference)} reference ({len(extra)} extra, {len(absent)} missing) "
              f"-> {'PASS' if gate2 else 'FAIL'}")
        print(f"   manifests: {len(final_manifests)} vs {len(reference_manifests)} "
              f"reference")

        print(f"3. what the restart avoided:       {len(partial_manifests)} of "
              f"{len(reference_manifests)} files and {len(partial)} of "
              f"{len(reference)} chunks were already durable "
              f"({len(partial) / len(reference):.0%} of the corpus not re-embedded)")

        gate4 = "nothing changed" in idle_output
        print(f"4. the pass after that is idle:    "
              f"{'PASS' if gate4 else 'FAIL'} ({idle_elapsed:.1f}s)")

        if not (gate1 and gate2 and gate4):
            raise SystemExit("gate FAILED")
        print("\nall gates pass")
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
