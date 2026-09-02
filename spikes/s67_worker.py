"""Step 6.7's worker: one server, optionally killed at a named write point.

Run as a child of `s67_concurrency.py`, never by hand. Two jobs:

  * `--mode sync|index`: one pass over a codebase, driving the **library** entry points
    rather than the CLI, so no sync lease is taken. §6.1 says correctness must not depend
    on the lease, and the only way to test that is to remove the lease and let real
    processes collide on real documents.
  * `--crash-at <point>`: `SIGKILL` this process at one of the five windows §5.2
    documents. The kill is `os.kill(getpid(), SIGKILL)` from inside the patched call, so
    nothing unwinds: no `finally`, no lease release, no flush. A cooperative exit would
    test the shutdown path, which is not what goes wrong in the field.

The patches live here rather than behind a production flag: fault injection that ships
is fault injection that fires by accident.

Prints one JSON object on stdout when it survives; prints nothing when killed.
"""
import argparse
import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.pipeline.indexer import build_index
from cbcodesearch.pipeline.sync import sync_codebase
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import IndexManager
from cbcodesearch.store.stats import StatsStore

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"

#: The five windows, in write order. `embed` is before any write at all; `stats` is after
#: every write, which is why its damage is a wrong number rather than a wrong corpus.
POINTS = ("embed", "insert", "manifest", "build", "stats")


def die() -> None:
    sys.stderr.write("*** SIGKILL ***\n")
    sys.stderr.flush()
    os.kill(os.getpid(), signal.SIGKILL)


def arm(point: str, after: int) -> None:
    """Patch one call so that its `after`-th invocation is the process's last."""
    countdown = {"left": after}

    def maybe_die() -> None:
        countdown["left"] -= 1
        if countdown["left"] <= 0:
            die()

    if point == "embed":
        # Before any write: the pass dies holding vectors nobody has stored.
        original = OllamaEmbedder.embed_documents

        async def embed_documents(self, texts):
            maybe_die()
            return await original(self, texts)

        OllamaEmbedder.embed_documents = embed_documents

    elif point == "insert":
        # Between insert and the manifest claim: chunks exist that nothing claims, and
        # no manifest says the file is done. The next pass must redo the file.
        original = CouchbaseStore.insert_many

        async def insert_many(self, collection_name, documents, *args, **kwargs):
            outcome = await original(self, collection_name, documents, *args, **kwargs)
            if documents:  # the reconcile calls this only when there is something to add
                maybe_die()
            return outcome

        CouchbaseStore.insert_many = insert_many

    elif point == "manifest":
        # Between the claim and the deletes: the one window no per-file pass can repair,
        # because the manifest now says the file is current while its superseded chunks
        # are still there. Only the collection-wide sweep (P24) finds these.
        original = CouchbaseStore.write_manifest

        async def write_manifest(self, collection_name, key, document, cas):
            claimed = await original(self, collection_name, key, document, cas)
            # `cas != 0` means this claim *replaced* a manifest: a file that already had
            # chunks, and so has superseded ones still waiting to be deleted. A newly
            # added file has nothing to strand, so killing on one would look like a pass
            # and prove nothing.
            if claimed and cas:
                maybe_die()
            return claimed

        CouchbaseStore.write_manifest = write_manifest

    elif point == "build":
        # During BUILD INDEX: the data is loaded and the indexes are mid-build. P-INV-3
        # means nothing but another `ensure` will ever finish them.
        original = IndexManager._wait_online

        async def _wait_online(self, names, **kwargs):
            maybe_die()
            return await original(self, names, **kwargs)

        IndexManager._wait_online = _wait_online

    elif point == "stats":
        # During the stats CAS, which runs last: the corpus is correct and only the
        # bookkeeping is wrong. P13 says this drifts until a full-hash sweep recounts.
        original = StatsStore.apply_delta

        async def apply_delta(self, document_delta, df_delta, *args, **kwargs):
            maybe_die()
            return await original(self, document_delta, df_delta, *args, **kwargs)

        StatsStore.apply_delta = apply_delta

    else:  # pragma: no cover - guarded by argparse
        raise SystemExit(f"unknown crash point {point!r}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--mode", choices=("sync", "index"), default="sync")
    parser.add_argument("--crash-at", choices=POINTS, default=None)
    parser.add_argument("--crash-after", type=int, default=1,
                        help="fire on the Nth call, so the kill lands mid-corpus")
    parser.add_argument("--rehash", action="store_true")
    parser.add_argument("--label", default="worker")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="sleep before starting, to stagger or align workers")
    args = parser.parse_args()

    if args.crash_at:
        arm(args.crash_at, args.crash_after)

    settings = load_settings(env_file=str(ENV_FILE))
    started = time.monotonic()
    if args.mode == "index":
        result = await build_index(args.root, settings)
        report = {"label": args.label, "mode": "index",
                  "chunks": result.chunks, "stored": result.stored,
                  "already_present": result.already_present,
                  "indexes_built": list(result.indexes_built),
                  "summary": result.summary()}
    else:
        result = await sync_codebase(args.root, settings, rehash=args.rehash)
        report = {"label": args.label, "mode": "sync",
                  "inserted": result.inserted, "deleted": result.deleted,
                  "revectored": result.revectored, "retagged": result.retagged,
                  "embedded": result.embedded, "files_current": result.files_current,
                  "files_lost": result.files_lost, "files_failed": result.files_failed,
                  "orphans_swept": result.orphans_swept,
                  "stats_rebuilt": result.stats_rebuilt,
                  "stats_corrected": result.stats_corrected,
                  "summary": result.summary()}
    report["seconds"] = time.monotonic() - started
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    # The delay is served before the loop exists: it staggers process *start*, and a
    # sleep inside the loop would be a blocking sleep in async code for no reason.
    for flag, value in zip(sys.argv, sys.argv[1:], strict=False):
        if flag == "--delay" and float(value) > 0:
            time.sleep(float(value))
    asyncio.run(main())
