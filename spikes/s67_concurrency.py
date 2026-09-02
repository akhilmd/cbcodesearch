"""Step 6.7, the concurrency and crash-injection gate (§6, §5.2, Phase 6 gates 3 and 4).

Two experiments against a real cluster, on a controlled copy of a real corpus:

**Gate 3, concurrency.** Four servers hit one collection at once: three whose timers
fired together, plus a manual `index` mid-flight, plus one started first and working from
a *stale* view of the disk after an edit lands underneath it. They run **without the sync
lease**: §6.1 claims correctness comes from content-addressed keys, manifest CAS and
insert-before-delete, and a lease that coalesced them into one worker would test the
coalescing instead of the claim. The end state must equal what one server alone produces,
with no orphans and an exact `__stats__`. A second, smaller arm runs the three servers
*as deployed* (CLI → coordinator → lease) to measure what the lease is for.

**Gate 4, crash injection.** `SIGKILL` at each of the five documented windows (mid embed,
between insert and the manifest claim, between the claim and the deletes, during
`BUILD INDEX`, during the stats CAS), with the wreckage audited before recovery, so the
report says what each crash left behind rather than only that it healed.

    .venv/bin/python spikes/s67_concurrency.py [--corpus ~/mirrors/nitro] [--only A|B]
"""
import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import ALL_INDEXES, ONLINE, IndexManager
from cbcodesearch.store.stats import StatsStore

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = REPO / ".env.local"
WORKER = REPO / "spikes" / "s67_worker.py"


# -- the corpus under test -----------------------------------------------------------------


def revision_a(source: Path, work: Path) -> None:
    """A pristine copy. Its own path, so its own collection: this experiment must not
    touch a collection anything else is using."""
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(source, work, ignore=shutil.ignore_patterns(".git"))


def revision_b(work: Path) -> dict[str, int]:
    """Move the corpus on by one plausible commit: edit at the *top* of some files (so
    every chunk below shifts and the retag path is exercised), add some, delete one."""
    sources = sorted(p for p in work.rglob("*")
                     if p.is_file() and p.suffix in (".go", ".cc", ".h", ".cpp"))
    edited = sources[: max(1, len(sources) // 2)]
    for path in edited:
        text = path.read_text(errors="replace")
        path.write_text("// revision B\nfunc addedAtTheTop() int { return 42 }\n\n" + text)

    added = 0
    for index in range(3):
        target = work / f"added_b_{index}.go"
        target.write_text(
            "package nitro\n\n"
            f"// AddedInRevisionB{index} exists to make this pass insert real chunks.\n"
            f"func AddedInRevisionB{index}(input []byte) int {{\n"
            "\ttotal := 0\n"
            "\tfor _, b := range input {\n\t\ttotal += int(b)\n\t}\n"
            "\treturn total\n}\n")
        added += 1

    removed = 0
    if len(sources) > 4:
        sources[-1].unlink()
        removed = 1
    return {"edited": len(edited), "added": added, "removed": removed}


# -- observing the collection ---------------------------------------------------------------


@dataclass
class State:
    chunks: set[str]
    spans: dict[str, tuple]
    manifests: dict[str, frozenset]
    document_count: int
    df_terms: int
    df_total: int

    @property
    def orphans(self) -> set[str]:
        """Chunks no manifest claims: what a crash after the claim leaves behind."""
        claimed = set().union(*self.manifests.values()) if self.manifests else set()
        return self.chunks - claimed

    @property
    def phantoms(self) -> set[str]:
        """Manifests claiming chunks that are not there. The direction that loses data,
        and the one insert-before-delete exists to make impossible."""
        claimed = set().union(*self.manifests.values()) if self.manifests else set()
        return claimed - self.chunks

    @property
    def stats_exact(self) -> bool:
        return self.document_count == len(self.chunks)


async def capture(store: CouchbaseStore, collection: str) -> State:
    chunk_keys = set(await store.scan_all_chunk_keys(collection))
    documents = await store.get_many(collection, chunk_keys)
    spans = {key: (doc["relativePath"], doc["startLine"], doc["endLine"],
                   tuple(tuple(s) for s in (doc.get("occurrences") or [])),
                   doc.get("contentHash"))
             for key, doc in documents.items()}
    manifest_keys = await store.scan_keys(collection, k.FILE_PREFIX)
    manifests = {doc["relativePath"]: frozenset(doc.get("chunkIds") or [])
                 for doc in (await store.get_many(collection, manifest_keys)).values()}
    stats = await StatsStore(store, collection).read()
    return State(chunks=chunk_keys, spans=spans, manifests=manifests,
                 document_count=stats.document_count if stats else 0,
                 df_terms=len(stats.df) if stats else 0,
                 df_total=sum(stats.df.values()) if stats else 0)


def differences(got: State, want: State) -> list[str]:
    """Everything that would make two collections not interchangeable."""
    problems = []
    if got.chunks != want.chunks:
        problems.append(f"chunks: {len(got.chunks - want.chunks)} extra, "
                        f"{len(want.chunks - got.chunks)} missing")
    span_only, hash_only, both = [], [], []
    for key in got.chunks & want.chunks:
        mine, theirs = got.spans[key], want.spans[key]
        if mine == theirs:
            continue
        spans_differ = mine[:4] != theirs[:4]
        hash_differs = mine[4] != theirs[4]
        (both if spans_differ and hash_differs else
         span_only if spans_differ else hash_only).append((key, mine, theirs))
    for label, group in (("spans", span_only), ("contentHash", hash_only),
                         ("spans+contentHash", both)):
        if group:
            problems.append(f"{len(group)} chunks differ in {label}")
            for key, mine, theirs in group[:3]:
                problems.append(f"    {key[:24]}… {mine[0]}: got "
                                f"{mine[1]}-{mine[2]} h={str(mine[4])[:12]} "
                                f"want {theirs[1]}-{theirs[2]} h={str(theirs[4])[:12]}")
    if got.manifests != want.manifests:
        keys = set(got.manifests) | set(want.manifests)
        differing = [p for p in keys if got.manifests.get(p) != want.manifests.get(p)]
        problems.append(f"{len(differing)} manifests differ")
    if got.df_terms != want.df_terms or got.df_total != want.df_total:
        problems.append(f"df: {got.df_terms} terms/{got.df_total} total vs "
                        f"{want.df_terms}/{want.df_total}")
    return problems


# -- running servers -------------------------------------------------------------------------


@dataclass
class Ran:
    label: str
    returncode: int
    report: dict = field(default_factory=dict)
    stderr: str = ""
    seconds: float = 0.0

    @property
    def killed(self) -> bool:
        return self.returncode == -9

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def worker(root: Path, *, label: str, mode: str = "sync", crash_at: str | None = None,
           crash_after: int = 1, rehash: bool = False,
           delay: float = 0.0) -> subprocess.Popen:
    command = [sys.executable, "-u", str(WORKER), "--root", str(root),
               "--mode", mode, "--label", label, "--delay", str(delay)]
    if crash_at:
        command += ["--crash-at", crash_at, "--crash-after", str(crash_after)]
    if rehash:
        command.append("--rehash")
    return subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def collect(process: subprocess.Popen, label: str, started: float) -> Ran:
    out, err = process.communicate()
    report = {}
    for line in out.splitlines():
        if line.startswith("{"):
            report = json.loads(line)
    return Ran(label=label, returncode=process.returncode, report=report,
               stderr=err[-400:], seconds=time.monotonic() - started)


def run_worker(root: Path, **kwargs) -> Ran:
    started = time.monotonic()
    process = worker(root, **kwargs)
    return collect(process, kwargs.get("label", "worker"), started)


def cli(root: Path, *args: str) -> tuple[int, str, float]:
    started = time.monotonic()
    process = subprocess.run(
        [sys.executable, "-m", "cbcodesearch", "--env-file", str(ENV_FILE), *args, str(root)],
        cwd=REPO, capture_output=True, text=True, check=False)
    return process.returncode, process.stdout + process.stderr, time.monotonic() - started


# -- experiment A: concurrency ----------------------------------------------------------------


async def experiment_a(store, collection, source: Path, work: Path, settings) -> bool:
    print("\n=== A. concurrency: four servers, one collection, no lease ===\n")

    print("reference: one server alone, revision A then revision B...")
    revision_a(source, work)
    await store.drop_collection(collection)
    code, output, elapsed = cli(work, "index")
    if code != 0:
        raise SystemExit(output)
    shape = revision_b(work)
    reference_run = run_worker(work, label="reference", rehash=True)
    if not reference_run.ok:
        raise SystemExit(f"the reference sync failed: {reference_run.stderr}")
    reference = await capture(store, collection)
    print(f"  revision B is {shape['edited']} edited, {shape['added']} added, "
          f"{shape['removed']} removed -> {len(reference.chunks)} chunks, "
          f"{len(reference.manifests)} files ({elapsed:.0f}s + "
          f"{reference_run.seconds:.0f}s)")

    print("\nreplaying the same step with four servers racing...")
    revision_a(source, work)
    await store.drop_collection(collection)
    code, output, _ = cli(work, "index")
    if code != 0:
        raise SystemExit(output)

    started = time.monotonic()
    # The stale one starts first, against revision A...
    processes = [(worker(work, label="stale"), "stale")]
    await asyncio.sleep(2.0)
    # ...and the disk moves under it. Everything launched now sees revision B.
    shape = revision_b(work)
    processes += [(worker(work, label=f"timer{n}"), f"timer{n}") for n in (1, 2, 3)]
    processes += [(worker(work, label="manual", mode="index"), "manual")]

    runs = [collect(process, label, started) for process, label in processes]
    for ran in runs:
        detail = ran.report.get("summary", ran.stderr.strip().splitlines()[-1:] or "")
        print(f"  {ran.label:>8s}: exit {ran.returncode} in {ran.seconds:5.1f}s | {detail}")

    print("\nquiescing with one full-hash sync...")
    final_run = run_worker(work, label="quiesce", rehash=True)
    print(f"  {final_run.report.get('summary', final_run.stderr)}")
    final = await capture(store, collection)

    crashed = [r for r in runs if not r.ok]
    problems = differences(final, reference)
    gate3 = (not problems and not final.orphans and not final.phantoms
             and final.stats_exact and not crashed)
    print("\n-- gate 3 --")
    print(f"  every server exited cleanly:   {len(runs) - len(crashed)}/{len(runs)}"
          + (f"  FAILURES: {[r.label for r in crashed]}" if crashed else ""))
    print(f"  end state == one server alone: {len(final.chunks)} chunks, "
          f"{len(final.manifests)} files"
          + (f"  DIFFERENCES: {problems}" if problems else "  (identical)"))
    print(f"  orphan audit:                  {len(final.orphans)} unclaimed chunks, "
          f"{len(final.phantoms)} manifest claims with no chunk")
    print(f"  __stats__ exact:               documentCount {final.document_count} vs "
          f"{len(final.chunks)} chunks; df {final.df_terms} terms")
    print(f"  -> {'PASS' if gate3 else 'FAIL'}")

    # The deployed arm: the same three timers, through the CLI, where the lease coalesces.
    print("\n-- the lease, as deployed (three CLI syncs at once) --")
    revision_b_again = revision_b(work)
    started = time.monotonic()
    commands = [subprocess.Popen(  # noqa: ASYNC220 - real processes are the point
        [sys.executable, "-m", "cbcodesearch", "--env-file", str(ENV_FILE), "index", str(work)],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(3)]
    outputs = [(p.wait(), p.communicate()[0], time.monotonic() - started) for p in commands]
    for index, (code, output, elapsed) in enumerate(outputs, start=1):
        last = output.strip().splitlines()[-1:] or [""]
        print(f"  sync {index}: exit {code} in {elapsed:5.1f}s | {last[0][:90]}")
    print(f"  (revision B applied again: {revision_b_again})")
    return gate3


# -- experiment B: crash injection ---------------------------------------------------------


async def experiment_b(store, collection, source: Path, work: Path, settings) -> bool:
    print("\n\n=== B. crash injection: SIGKILL at each documented window ===\n")

    print("reference: one server alone, revision A then revision B...")
    revision_a(source, work)
    await store.drop_collection(collection)
    code, output, _ = cli(work, "index")
    if code != 0:
        raise SystemExit(output)
    revision_b(work)
    run_worker(work, label="reference", rehash=True)
    reference = await capture(store, collection)
    print(f"  {len(reference.chunks)} chunks, {len(reference.manifests)} files\n")

    results = []
    for point in ("embed", "insert", "manifest", "build", "stats"):
        print(f"-- {point} --")
        revision_a(source, work)
        await store.drop_collection(collection)

        if point == "build":
            # The kill has to land during the *first* build, which only the bulk path runs.
            killed = run_worker(work, label=point, mode="index", crash_at="build")
        else:
            code, output, _ = cli(work, "index")
            if code != 0:
                raise SystemExit(output)
            revision_b(work)
            # Fire a few calls in, so the kill lands mid-corpus rather than on file one.
            killed = run_worker(work, label=point, crash_at=point, crash_after=3)

        wreckage = await capture(store, collection)
        states = await IndexManager(store, collection).states()
        online = sum(1 for name in ALL_INDEXES if states.get(name) == ONLINE)
        print(f"  killed: exit {killed.returncode} "
              f"({'SIGKILL' if killed.killed else 'DID NOT CRASH'}) | left "
              f"{len(wreckage.chunks)} chunks, {len(wreckage.manifests)} manifests, "
              f"{len(wreckage.orphans)} unclaimed, {len(wreckage.phantoms)} phantom, "
              f"{online}/{len(ALL_INDEXES)} indexes online, "
              f"count {wreckage.document_count} vs {len(wreckage.chunks)}")

        if point == "build":
            # Nothing has revision B yet: the crash happened during the initial load.
            revision_b(work)
        recovery = run_worker(work, label=f"{point}-recovery")
        after = await capture(store, collection)
        sweep = run_worker(work, label=f"{point}-sweep", rehash=True)
        healed = await capture(store, collection)
        states = await IndexManager(store, collection).states()
        online = sum(1 for name in ALL_INDEXES if states.get(name) == ONLINE)

        problems = differences(healed, reference)
        ok = (killed.killed and recovery.ok and sweep.ok and not problems
              and not healed.orphans and not healed.phantoms and healed.stats_exact
              and online == len(ALL_INDEXES))
        results.append((point, ok, problems, wreckage, after, healed))

        print(f"  recovery sync: {recovery.report.get('summary', recovery.stderr)[:120]}")
        print(f"  after recovery: {len(after.chunks)} chunks, "
              f"{len(after.orphans)} unclaimed, {len(after.phantoms)} phantom, "
              f"count {after.document_count} vs {len(after.chunks)}"
              f"{'  <- drifted, as P13 allows' if not after.stats_exact else ''}")
        print(f"  after the sweep: {len(healed.chunks)} chunks vs "
              f"{len(reference.chunks)} reference, count {healed.document_count}, "
              f"{online}/{len(ALL_INDEXES)} indexes online -> "
              f"{'PASS' if ok else 'FAIL ' + str(problems)}\n")

    gate4 = all(ok for _, ok, *_ in results)
    print("-- gate 4 --")
    for point, ok, problems, wreckage, after, healed in results:
        print(f"  {point:>8s}: crash left {len(wreckage.orphans):>3d} unclaimed / "
              f"{len(wreckage.phantoms)} phantom | recovery exact: "
              f"{'yes' if not differences(healed, reference) else 'NO'} | "
              f"stats {after.document_count}->{healed.document_count} "
              f"(want {len(healed.chunks)}) -> {'PASS' if ok else 'FAIL'}")
    print(f"  -> {'PASS' if gate4 else 'FAIL'}")
    return gate4


async def experiment_c(store, collection, source: Path, work: Path) -> bool:
    """P13's actual window, which experiment B cannot show.

    A crash never leaves a `__sync__` snapshot (the tree is written last), so the pass
    that recovers from one is *always* a full pass, and so always sweeps and recounts. The
    drift the sweep exists for is the quiet kind: a CAS delta lost in ordinary operation,
    which no crash or recovery ever notices. So: put a wrong number in `__stats__` by
    hand, and watch which pass fixes it.
    """
    print("\n\n=== C. the drift a sweep exists for (P13) ===\n")
    revision_a(source, work)
    await store.drop_collection(collection)
    code, output, _ = cli(work, "index")
    if code != 0:
        raise SystemExit(output)
    run_worker(work, label="settle", rehash=True)

    stats = StatsStore(store, collection)
    truth = len(await store.scan_all_chunk_keys(collection))
    document, cas = await store.read_document(collection, k.STATS_KEY)
    document["documentCount"] = truth + 137  # a delta that was counted twice
    await store.write_document(collection, k.STATS_KEY, document, cas)
    print(f"  corrupted the count to {truth + 137} against {truth} real chunks")

    ordinary = run_worker(work, label="ordinary")
    after_ordinary = (await stats.read()).document_count
    swept = run_worker(work, label="sweep", rehash=True)
    after_sweep = (await stats.read()).document_count

    print(f"  an ordinary sync:   count {after_ordinary} "
          f"({'still wrong, as designed' if after_ordinary != truth else 'UNEXPECTEDLY FIXED'})"
          f" | {ordinary.report.get('summary', '')[:60]}")
    print(f"  a full-hash sync:   count {after_sweep} vs {truth} real "
          f"| corrected by {swept.report.get('stats_corrected')}")
    ok = after_ordinary != truth and after_sweep == truth
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", default="~/mirrors/nitro",
                        help="copied, never touched; the copy is what gets indexed")
    parser.add_argument("--work", default="",
                        help="where the copy lives (default: a sibling of the corpus)")
    parser.add_argument("--only", choices=("A", "B", "C"), default=None)
    args = parser.parse_args()

    source = Path(args.corpus).expanduser().resolve()
    work = Path(args.work).expanduser().resolve() if args.work else \
        source.parent / f"{source.name}-s67"
    if not source.is_dir():
        raise SystemExit(f"no corpus at {source}")

    settings = load_settings(env_file=str(ENV_FILE))
    collection = k.collection_name(k.resolve_root(work))
    store = CouchbaseStore(settings)
    await store.open()
    print(f"corpus {source} -> {work}\ncollection {collection}")
    try:
        only = args.only
        gate3 = await experiment_a(store, collection, source, work, settings) \
            if only in (None, "A") else True
        gate4 = await experiment_b(store, collection, source, work, settings) \
            if only in (None, "B") else True
        drift = await experiment_c(store, collection, source, work) \
            if only in (None, "C") else True
        print("\n== summary ==")
        print(f"gate 3 (concurrency):     {'PASS' if gate3 else 'FAIL'}")
        print(f"gate 4 (crash injection): {'PASS' if gate4 else 'FAIL'}")
        print(f"P13 drift and recount:    {'PASS' if drift else 'FAIL'}")
        if not (gate3 and gate4 and drift):
            raise SystemExit("gate FAILED")
        print("\nall gates pass")
    finally:
        await store.drop_collection(collection)
        if work.exists():
            shutil.rmtree(work)
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
