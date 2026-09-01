"""Step 5.5: the kv_engine ground-truth set, extracted from the corpus mirror itself.

Query/answer pairs come out of the source. A doc comment immediately followed by a
declaration is prose written to describe that symbol, so query = the comment prose with
the symbol's own name removed (otherwise the answer leaks into the question) and answer =
the declaration's file:line. The walk is over the working tree rather than over our own
chunks, so the answer line is the real declaration line and relevance mapping stays
span-containment like everywhere else.

The queries are written by the people who wrote the code, not by the people measuring the
search, which is what makes the set worth scoring against. It is still our own
construction, so numbers from it are comparable across our own runs and nowhere else.

    .venv/bin/python spikes/s55_groundtruth_kv.py
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.scan.walk import scan

ROOT = Path("~/mirrors/kv_engine").expanduser()
OUT = Path(__file__).resolve().parent / "out" / "groundtruth-kv_engine.jsonl"
MOST = 900  # cap the gate's embedding bill: every query kept costs one live embedding

#: A C++ declaration the comment above plausibly documents. Deliberately conservative:
#: a missed pair costs nothing, a wrong pair poisons a query/answer row.
DECL = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?"
    r"(?:class\s+(?P<n1>\w+)|struct\s+(?P<n2>\w+)|enum\s+(?:class\s+)?(?P<n3>\w+)|"
    r"(?:[\w:<>,~&*\[\]\s]+?[\s&*])?(?P<n4>~?\w+)\s*\()")
STOP = {"the", "a", "an", "is", "are", "to", "of", "for", "and", "or", "in", "on", "it",
        "this", "that", "with", "if", "we", "be", "as", "by", "from", "its", "was"}
LINE_COMMENT = re.compile(r"^\s*(?://+\s?(.*)|\*\s?(.*))$")


def pairs_in(relative: str, text: str):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        comment: list[str] = []
        if stripped.startswith("/*"):
            while i < len(lines):
                raw = lines[i].strip()
                body = re.sub(r"^/\*+|\*/$", "", raw).strip()
                body = re.sub(r"^\*\s?", "", body).strip()
                if not body.startswith("@") and not body.startswith("\\"):
                    comment.append(body)
                i += 1
                if raw.endswith("*/"):
                    break
        elif stripped.startswith("//"):
            while i < len(lines):
                m = LINE_COMMENT.match(lines[i])
                if not m or not lines[i].lstrip().startswith("//"):
                    break
                comment.append((m.group(1) or "").strip())
                i += 1
        else:
            i += 1
            continue

        comment = [c for c in comment if c]
        if not comment:
            continue
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            return
        dm = DECL.match(lines[i])
        if not dm:
            continue
        name = next((g for g in dm.groupdict().values() if g), None)
        if not name or name.lstrip("~") in ("if", "for", "while", "switch", "return",
                                            "sizeof", "defined", "TEST", "TEST_F",
                                            "TEST_P", "EXPECT_EQ", "ASSERT_EQ"):
            continue
        yield " ".join(comment), name, i + 1  # 1-based declaration line


def make_query(text: str, symbol: str) -> str | None:
    parts = {symbol.lower().lstrip("~")}
    parts |= {p.lower() for p in re.findall(r"[A-Z]?[a-z0-9]+", symbol) if len(p) > 2}
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", text)
             if w.lower() not in parts and w.lower() not in STOP]
    if len(words) < 4:
        return None
    return " ".join(words[:40])  # a paragraph is a query; a page is not


def main():
    scanned = scan(ROOT)
    pairs, seen = [], set()
    for scanned_file in scanned.files:
        if not scanned_file.relative_path.endswith((".cc", ".h", ".cpp", ".hpp")):
            continue
        try:
            text = (ROOT / scanned_file.relative_path).read_text("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for comment, symbol, line in pairs_in(scanned_file.relative_path, text):
            query = make_query(comment, symbol)
            if not query or query.lower() in seen:
                continue
            seen.add(query.lower())
            pairs.append({"query": query, "symbol": symbol,
                          "answerPath": scanned_file.relative_path,
                          "answerStartLine": line})

    random.Random(55).shuffle(pairs)  # deterministic sample, not the first N files
    kept = sorted(pairs[:MOST], key=lambda p: (p["answerPath"], p["answerStartLine"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(p) for p in kept) + "\n")
    print(f"{len(pairs)} pairs found, {len(kept)} kept -> {OUT}")
    for row in kept[:3]:
        print(f"  {row['answerPath']}:{row['answerStartLine']} [{row['symbol']}] "
              f"{row['query'][:70]}…")


if __name__ == "__main__":
    main()
