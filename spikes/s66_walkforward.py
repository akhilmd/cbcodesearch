"""Step 6.6, the walk-forward gate: 250 commits of plasma in 5-commit hops.

The `wb5-N` branches (master~5N, cut 2026-08-20) are still on the mirror and master has
not moved since (verified before anything runs), so this walk covers the same 250
commits. First index at wb5-50, then 50 sync hops: wb5-49 ... wb5-1, master.

Gate 1: every hop's `{added, modified, removed}` is held against two oracles at once:
`git diff --no-renames --name-status` (content truth) and the scan-set algebra between
consecutive checkouts (eligibility truth: the tree must reproduce the previous scan
exactly). At the end, a drift check against a from-scratch index of master compares chunk
keys AND span metadata. Content-addressed keys cannot drift by construction, so what is
under test is P10's retag keeping `startLine`/`endLine`/`occurrences` honest across 250
commits of line shifts.

Gate 2: chunk-level churn, against the honest worst case: without content-derived
identity a sync re-inserts every chunk at every hop. P2 claims >70% of that away, and the
comparator is computed from this walk rather than remembered.

    .venv/bin/python spikes/s66_walkforward.py [--root ~/mirrors/plasma] [--hops 50]
"""
import argparse
import asyncio
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.pipeline.sync import SyncResult, sync_codebase
from cbcodesearch.scan.walk import scan
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.stats import StatsStore

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"

REDUCTION_TARGET = 0.70


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def git_changes(root: Path, before: str, after: str) -> dict[str, set[str]]:
    """`{A|M|D: paths}` between two commits, renames split, typechange folded into M."""
    changes: dict[str, set[str]] = {"A": set(), "M": set(), "D": set()}
    output = git(root, "diff", "--no-renames", "--name-status", before, after)
    for line in output.splitlines():
        status, _, path = line.partition("\t")
        status = "M" if status == "T" else status
        if status not in changes:
            raise SystemExit(f"unhandled git status {status!r} for {path}")
        changes[status].add(path)
    return changes


def blobs_differ(root: Path, before: str, after: str, path: str) -> bool:
    """Mode-only edits show as M in --name-status; the scanner rightly sees nothing."""
    return git(root, "rev-parse", f"{before}:{path}") != \
        git(root, "rev-parse", f"{after}:{path}")


def eligible(root: Path, settings) -> set[str]:
    """The files the scanner would index at this checkout: its view, not git's."""
    scanned = scan(root, max_file_bytes=settings.max_file_bytes,
                   custom_patterns=settings.custom_ignore_patterns)
    return {f.relative_path for f in scanned.files}


def cbcodesearch_index(root: Path) -> tuple[int, str, float]:
    started = time.monotonic()
    process = subprocess.run(
        [sys.executable, "-m", "cbcodesearch", "--env-file", str(ENV_FILE), "index", str(root)],
        cwd=REPO, capture_output=True, text=True)
    return process.returncode, process.stdout + process.stderr, time.monotonic() - started


async def capture(store: CouchbaseStore, collection: str):
    """Everything drift can hide in: chunk keys, per-chunk span metadata, manifests."""
    chunk_keys = set(await store.scan_all_chunk_keys(collection))
    documents = await store.get_many(collection, chunk_keys)
    spans = {key: (doc["relativePath"], doc["startLine"], doc["endLine"],
                   tuple(tuple(span) for span in (doc.get("occurrences") or [])),
                   # Vector *presence*, not bytes: re-embedding the same content is not
                   # guaranteed bit-identical, but a chunk that lost its vector is drift.
                   "dense_vector" in doc, "sparse_vector" in doc)
             for key, doc in documents.items()}
    manifest_keys = await store.scan_keys(collection, k.FILE_PREFIX)
    manifests = {doc["relativePath"]: frozenset(doc.get("chunkIds") or [])
                 for doc in (await store.get_many(collection, manifest_keys)).values()}
    return chunk_keys, spans, manifests


class Hop:
    def __init__(self, number: int, name: str, sha: str):
        self.number, self.name, self.sha = number, name, sha
        self.problems: list[str] = []
        self.result: SyncResult | None = None

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_hop(hop: Hop, result: SyncResult, changes: dict[str, set[str]],
               previous: set[str], current: set[str], root: Path,
               before: str, after: str) -> None:
    """Hold one sync's detection against git and against the scan-set algebra."""
    expected_added = current - previous
    expected_removed = previous - current
    expected_modified = changes["M"] & current & previous
    # Mode-only changes: git says M, the bytes are identical, the scanner sees nothing.
    for path in sorted(expected_modified - set(result.modified_paths)):
        if not blobs_differ(root, before, after, path):
            expected_modified.discard(path)

    for label, got, expected in (("added", set(result.added_paths), expected_added),
                                 ("modified", set(result.modified_paths), expected_modified),
                                 ("removed", set(result.removed_paths), expected_removed)):
        if got != expected:
            sample = sorted(got ^ expected)[:5]
            hop.problems.append(f"{label}: sync {sorted(got)[:5]} vs expected "
                                f"{sorted(expected)[:5]} (diff {sample})")

    # Membership changes must be *explained* by git, unless this hop touched an ignore
    # file, in which case eligibility itself legitimately moved.
    ignore_touched = any(Path(p).name in (".gitignore", ".contextignore")
                         for paths in changes.values() for p in paths)
    unexplained = (expected_added - changes["A"] - changes["M"]) | \
                  (expected_removed - changes["D"] - changes["M"])
    if unexplained and not ignore_touched:
        hop.problems.append(f"membership changed without a git change: "
                            f"{sorted(unexplained)[:5]}")

    for field, value in (("files_failed", result.files_failed),
                         ("files_poisoned", result.files_poisoned),
                         ("files_lost", result.files_lost),
                         ("manifests_removed", result.manifests_removed),
                         ("orphans_swept", result.orphans_swept),
                         ("indexes_built", len(result.indexes_built)),
                         ("rebuild_pending", int(result.rebuild_pending))):
        if value:
            hop.problems.append(f"{field} = {value}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="~/mirrors/plasma")
    parser.add_argument("--hops", type=int, default=50)
    parser.add_argument("--prefix", default="wb5-")
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    if git(root, "status", "--porcelain"):
        raise SystemExit(f"{root} has uncommitted changes; refusing to walk over them")
    original = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if original == "HEAD":
        original = git(root, "rev-parse", "HEAD")
    above = git(root, "rev-list", "--first-parent", "--count", "master",
                f"^{args.prefix}1")
    if above != "5":
        raise SystemExit(f"master is {above} commits above {args.prefix}1, not 5; "
                         "it moved since the walk was frozen; this is no longer the same walk")

    baseline_ref = f"{args.prefix}{args.hops}"
    targets = [(f"{args.prefix}{n}", git(root, "rev-parse", f"{args.prefix}{n}"))
               for n in range(args.hops - 1, 0, -1)]
    targets.append(("master", git(root, "rev-parse", "master")))

    settings = load_settings(env_file=str(ENV_FILE))
    collection = k.collection_name(k.resolve_root(root))
    store = CouchbaseStore(settings)
    embedder = OllamaEmbedder(settings)
    await store.open()
    try:
        print(f"baseline: fresh index at {baseline_ref} "
              f"({git(root, 'rev-parse', '--short', baseline_ref)})...")
        git(root, "checkout", "--quiet", git(root, "rev-parse", baseline_ref))
        await store.drop_collection(collection)
        code, output, elapsed = cbcodesearch_index(root)
        if code != 0:
            raise SystemExit(output)
        baseline_chunks = len(await store.scan_all_chunk_keys(collection))
        print(f"  {baseline_chunks} chunks in {elapsed:.0f}s")

        # `index` loads data and writes manifests but no `__sync__` tree; the first sync
        # establishes it, as the scheduler would minutes later in production. It must
        # cost nothing: every file lands on the manifest fast path.
        priming = await sync_codebase(root, settings, store=store, embedder=embedder)
        if (priming.inserted or priming.deleted or priming.revectored
                or priming.embedded or priming.files_current != priming.files_scanned):
            raise SystemExit(f"the priming pass was not free: {priming.summary()}")
        print(f"  primed the snapshot: {priming.files_current} files current, "
              f"0 churned, in {priming.duration_seconds:.1f}s\n")

        previous_eligible = eligible(root, settings)
        previous_sha = git(root, "rev-parse", "HEAD")
        hops: list[Hop] = []
        rebuilds: list[tuple[int, float]] = []
        walk_started = time.monotonic()

        for number, (name, sha) in enumerate(targets, start=1):
            git(root, "checkout", "--quiet", sha)
            changes = git_changes(root, previous_sha, sha)
            current_eligible = eligible(root, settings)

            hop = Hop(number, name, sha)
            result = await sync_codebase(root, settings, store=store, embedder=embedder)
            hop.result = result
            verify_hop(hop, result, changes, previous_eligible, current_eligible,
                       root, previous_sha, sha)
            hops.append(hop)
            if result.codebook_rebuilt:
                rebuilds.append((number, result.rebuild_seconds))

            flags = "" if hop.ok else "  <-- " + "; ".join(hop.problems)
            rebuilt = (f" | codebook retrained {result.rebuild_seconds:.1f}s"
                       if result.codebook_rebuilt else "")
            print(f"hop {number:2d} {name:>8s} {sha[:8]}: "
                  f"+{result.files_added} ~{result.files_modified} "
                  f"-{result.files_removed} files | "
                  f"+{result.inserted} -{result.deleted} chunks, "
                  f"{result.retagged} retagged | "
                  f"{result.embedded} embedded, {result.reused} reused | "
                  f"{result.duration_seconds:.1f}s"
                  f"{' full-hash' if result.full_hash else ''}{rebuilt}"
                  f"{flags}", flush=True)

            previous_eligible = current_eligible
            previous_sha = sha

        walk_seconds = time.monotonic() - walk_started
        results = [h.result for h in hops]
        inserted = sum(r.inserted for r in results)
        deleted = sum(r.deleted for r in results)
        revectored = sum(r.revectored for r in results)
        retagged = sum(r.retagged for r in results)
        embedded = sum(r.embedded for r in results)
        reused = sum(r.reused for r in results)

        print("\ncapturing the walked state...")
        walked = await capture(store, collection)
        stats = await StatsStore(store, collection).read()
        stats_drift = stats.document_count - len(walked[0])

        print("drift reference: from-scratch index at master...")
        await store.drop_collection(collection)
        code, output, elapsed = cbcodesearch_index(root)
        if code != 0:
            raise SystemExit(output)
        reference = await capture(store, collection)
        print(f"  {len(reference[0])} chunks in {elapsed:.0f}s")

        walked_keys, walked_spans, walked_manifests = walked
        reference_keys, reference_spans, reference_manifests = reference
        extra = walked_keys - reference_keys
        missing = reference_keys - walked_keys
        stale_spans = {key: (walked_spans[key], reference_spans[key])
                       for key in walked_keys & reference_keys
                       if walked_spans[key] != reference_spans[key]}
        manifest_drift = {path for path in walked_manifests.keys() | reference_manifests.keys()
                          if walked_manifests.get(path) != reference_manifests.get(path)}

        bad_hops = [h for h in hops if not h.ok]
        churn = inserted + deleted + revectored
        # The worst case, from this walk: every chunk of the end state, re-inserted once
        # per hop, which is what a sync without content-derived identity costs.
        full_churn = len(reference_keys) * len(hops)
        reduction = 1 - churn / full_churn if full_churn else 0.0

        print("\n== gate ==")
        gate1_hops = not bad_hops
        print(f"1. every hop matches git diff:     {len(hops) - len(bad_hops)}/{len(hops)} "
              f"-> {'PASS' if gate1_hops else 'FAIL'}")
        for hop in bad_hops[:5]:
            print(f"     hop {hop.number} ({hop.name}): {'; '.join(hop.problems)}")

        gate1_drift = not (extra or missing or stale_spans or manifest_drift)
        print(f"   zero end-state drift:           {len(walked_keys)} chunks vs "
              f"{len(reference_keys)} fresh ({len(extra)} extra, {len(missing)} missing, "
              f"{len(stale_spans)} stale spans, {len(manifest_drift)} manifest diffs) "
              f"-> {'PASS' if gate1_drift else 'FAIL'}")
        for key, (got, want) in list(stale_spans.items())[:5]:
            print(f"     {key}: walked {got} vs fresh {want}")
        print(f"   (__stats__ drift {stats_drift:+d} of {len(walked_keys)}; retag fired "
              f"{retagged} times{'' if retagged else ': SUSPICIOUS at 250 commits'})")

        gate2 = reduction > REDUCTION_TARGET
        print(f"2. churn vs a full re-index:       {inserted}+{deleted} "
              f"(+{revectored} revectored) = {churn} vs {full_churn} "
              f"-> {reduction:.1%} reduction "
              f"-> {'PASS' if gate2 else 'FAIL'}")

        share = reused / (embedded + reused) if embedded + reused else 1.0
        print(f"   embedding: {embedded} embedded, {reused} reused ({share:.0%})")
        print(f"   codebook rebuilds: {len(rebuilds)}"
              + (f" (hops {', '.join(str(n) for n, _ in rebuilds)}; "
                 f"{sum(s for _, s in rebuilds):.1f}s total)" if rebuilds else ""))
        print(f"   the walk: {walk_seconds / 60:.1f} min for 250 commits "
              f"({walk_seconds / len(hops):.1f}s per hop mean)")

        if not (gate1_hops and gate1_drift and gate2 and retagged):
            raise SystemExit("gate FAILED")
        print("\nall gates pass")
    finally:
        git(root, "checkout", "--quiet", original)
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
