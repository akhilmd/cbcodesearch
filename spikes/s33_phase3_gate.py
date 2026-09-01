"""The Phase 3 structural gate, plus the P12 boundary-stability measurement.

Run:  .venv/bin/python spikes/s33_phase3_gate.py

Gate (spec §9 Phase 3): on plasma and kv_engine:
  * zero exact-duplicate chunks,
  * <5% of chunks below 200 characters,
  * the AST path taken for >95% of bytes.

Each criterion stands on its own. A duplicate chunk pays to embed and store the same text
twice and returns the same hit twice. A chunk under 200 characters is mostly signature and
punctuation, too little text for an embedding to mean anything. Characters that miss the
AST path were split on line counts instead of structure, so their chunks straddle
construct boundaries.

Boundary stability (P12): apply single-line edits at random points in a file and measure
what fraction of its chunk *keys* survive. That decides whether keeping overlap out of
identity is doing its job, and is the leading indicator for Phase 6's churn gate.
"""

from __future__ import annotations

import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.chunk import SplitCounters, pack, split  # noqa: E402
from cbcodesearch.chunk.packer import PackCounters  # noqa: E402
from cbcodesearch.scan import scan  # noqa: E402
from cbcodesearch.store import keys as k  # noqa: E402

#: The two corpora the gate is defined over. `CBCODESEARCH_GATE_CORPORA` adds more as
#: `name=path` pairs, for a local run against another checkout.
CORPORA = {
    "plasma": Path("~/mirrors/plasma").expanduser(),
    "kv_engine": Path("~/mirrors/kv_engine").expanduser(),
}
for _entry in filter(None, os.environ.get("CBCODESEARCH_GATE_CORPORA", "").split(",")):
    _name, _, _path = _entry.partition("=")
    CORPORA[_name.strip()] = Path(_path.strip()).expanduser()


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def chunk_corpus(root: Path):
    """Run scan → split → pack over a corpus, returning counters and every chunk."""
    splits, packs = SplitCounters(), PackCounters()
    chunks = []
    for scanned in scan(root).files:
        content = read_text(root / scanned.relative_path)
        if content is None:
            continue
        result = split(scanned.relative_path, content)
        splits.record(result.stats)
        packed = pack(scanned.relative_path, result.units)
        packs.record(packed)
        chunks.extend(packed.chunks)
    return splits, packs, chunks


def exact_duplicates(chunks) -> int:
    seen = Counter((chunk.relative_path, chunk.content) for chunk in chunks)
    return sum(count - 1 for count in seen.values() if count > 1)


def report_corpus(name: str, root: Path) -> dict:
    print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
    splits, packs, chunks = chunk_corpus(root)

    duplicates = exact_duplicates(chunks)
    under_200 = packs.fraction_under(200)
    ast_fraction = splits.ast_char_fraction

    print(f"  files            {splits.files}")
    print(f"  chunks           {packs.chunks}")
    print(f"  chunk chars      p50={packs.percentile(0.5)}  p90={packs.percentile(0.9)}  "
          f"max={max(packs.sizes) if packs.sizes else 0}")
    print(f"  under 200 chars  {under_200:.2%}   (gate: <5%)")
    print(f"  exact duplicates {duplicates}          (gate: 0)")
    print(f"  AST characters   {ast_fraction:.2%}   (gate: >95%)")
    print(f"  collapsed/dropped/line-split  {packs.duplicates_collapsed} / "
          f"{packs.degenerate_dropped} / {packs.oversized_split}")

    return {
        "name": name,
        "duplicates": duplicates,
        "under_200": under_200,
        "ast_fraction": ast_fraction,
        "chunks": packs.chunks,
    }


# -- boundary stability (P12) ----------------------------------------------------------


def chunk_state(relative_path: str, content: str, overlap: int) -> dict[str, str]:
    """chunk key -> embedded text. The key is identity; the text decides re-embedding."""
    units = split(relative_path, content).units
    return {k.chunk_key(relative_path, chunk.content): chunk.embedded_text
            for chunk in pack(relative_path, units, overlap=overlap).chunks}


def edit_one_line(content: str, rng: random.Random) -> str:
    """Change a single line, the way a person editing code would."""
    lines = content.split("\n")
    candidates = [i for i, line in enumerate(lines) if line.strip()]
    if not candidates:
        return content
    index = rng.choice(candidates)
    lines[index] = lines[index] + "  // touched"
    return "\n".join(lines)


def boundary_stability(root: Path, overlap: int, samples: int = 60,
                       seed: int = 20260901) -> dict:
    """After one single-line edit: what fraction of chunk keys survive, and of those,
    what fraction need re-embedding anyway.

    Files that produce a single chunk are excluded. Their survival is always 0% (no
    neighbour to preserve), so including them reports a "worst case" that is arithmetic
    rather than a property of the chunker.

    The comparison that matters is against the *ideal*: if an edit changed only the chunk
    it landed in, survival would be (n-1)/n. Anything below that is neighbour churn.
    """
    rng = random.Random(seed)
    files = [scanned for scanned in scan(root).files
             if scanned.size > 2000 and scanned.relative_path.endswith(
                 (".go", ".cc", ".h", ".ts", ".py"))]
    rng.shuffle(files)

    survival, ideal, revector = [], [], []
    for scanned in files[:samples]:
        content = read_text(root / scanned.relative_path)
        if content is None:
            continue
        before = chunk_state(scanned.relative_path, content, overlap)
        if len(before) < 2:
            continue
        after = chunk_state(scanned.relative_path, edit_one_line(content, rng), overlap)
        kept = set(before) & set(after)
        survival.append(len(kept) / len(before))
        ideal.append((len(before) - 1) / len(before))
        revector.append(sum(1 for key in kept if before[key] != after[key]) / len(before))

    if not survival:
        return {"files": 0, "mean": 0.0, "ideal": 0.0, "revector": 0.0}
    return {
        "files": len(survival),
        "mean": statistics.mean(survival),
        "ideal": statistics.mean(ideal),
        "revector": statistics.mean(revector),
    }


def main() -> int:
    results = []
    for name, root in CORPORA.items():
        if not root.is_dir():
            print(f"skipping {name}: {root} is missing")
            continue
        results.append(report_corpus(name, root))

    print(f"\n{'=' * 78}\nboundary stability after one single-line edit (P12)\n{'=' * 78}")
    print("  keys surviving vs the ideal of churning only the edited chunk, and the "
          "share\n  of chunks that keep their key but still need re-embedding.\n")
    for name, root in CORPORA.items():
        if not root.is_dir():
            continue
        for overlap in (0, 300):
            s = boundary_stability(root, overlap)
            print(f"  {name:16s} overlap={overlap:3d}  {s['files']:3d} files: "
                  f"keys survive {s['mean']:.1%} (ideal {s['ideal']:.1%}), "
                  f"revector {s['revector']:.1%}")

    print(f"\n{'=' * 78}\nGATE\n{'=' * 78}")
    gated = [r for r in results if r["name"] in ("plasma", "kv_engine")]
    failures = []
    for result in gated:
        for label, ok in (
            (f"{result['name']}: zero exact duplicates", result["duplicates"] == 0),
            (f"{result['name']}: <5% under 200 chars", result["under_200"] < 0.05),
            (f"{result['name']}: >95% of characters via AST", result["ast_fraction"] > 0.95),
        ):
            print(f"  {'PASS' if ok else 'FAIL'}  {label}")
            if not ok:
                failures.append(label)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
