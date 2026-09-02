"""Where does an exclusion predicate land: inside the vector scan, or after its LIMIT?

Step 7.0e's make-or-break question. Findings 0.5 measured that *inclusion* filters push
down into the ANN scan, but an exclusion is a different, non-sargable shape: a leading
wildcard `NOT LIKE '%_test.go'` cannot use an index span. If the engine applies it after
the arm's `LIMIT arm_k`, exclusions starve the result set (ask for 12, the scan returns
12 including tests, the filter leaves 3) and the feature needs `arm_k` inflation.

Two probes, because reading a plan and believing it is exactly what P-INV-24 forbids:

- **EXPLAIN**: where the predicate appears relative to the IndexScan and its limit.
- **Behavioural, and decisive**: run the real arm at a fixed limit under exclusions of
  rising selectivity. Inside the scan, the arm keeps returning `limit` rows (it scans
  deeper). After the scan's limit, the row count collapses in proportion to what was
  excluded.

Read-only: SELECT and EXPLAIN only. Creates nothing, drops nothing.
"""

from __future__ import annotations

import asyncio
import json
import sys

sys.path.insert(0, ".")

from cbcodesearch.config import load_settings
from cbcodesearch.embed.ollama import OllamaEmbedder
from cbcodesearch.search.hybrid import indexed_codebases
from cbcodesearch.store import keys as k
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.indexes import DENSE_INDEX, dense_arm

LIMIT = 12
QUERY = "page compaction and delta chain handling"


def probes() -> list[tuple[str, str]]:
    """(label, WHERE fragment): inclusion baselines first, then the exclusions."""
    return [
        ("no filter", ""),
        ("INCL prefix  relativePath LIKE 'lss%'", "d.relativePath LIKE 'lss%' ESCAPE '!'"),
        ("INCL ext     fileExtension IN ['.go']", "d.fileExtension IN ['.go']"),
        ("EXCL ext     fileExtension NOT IN ['.md']", "d.fileExtension NOT IN ['.md']"),
        ("EXCL suffix  NOT LIKE '%_test.go'",
         "NOT (d.relativePath LIKE '%!_test.go' ESCAPE '!')"),
        ("EXCL harsh   NOT LIKE '%.go'  (kills most of a Go repo)",
         "NOT (d.relativePath LIKE '%.go' ESCAPE '!')"),
        ("EXCL total   NOT LIKE '%'     (kills everything)",
         "NOT (d.relativePath LIKE '%' ESCAPE '!')"),
    ]


def walk(node, found: list, depth: int = 0) -> None:
    """Collect every operator dict in a plan tree, with its depth."""
    if isinstance(node, dict):
        if "#operator" in node:
            found.append((depth, node))
            depth += 1
        for value in node.values():
            walk(value, found, depth)
    elif isinstance(node, list):
        for item in node:
            walk(item, found, depth)


def describe_plan(rows) -> str:
    """The operators that decide the question: the scan, its limit, and any outer filter."""
    found: list = []
    walk(rows, found)
    lines = []
    for depth, op in found:
        name = op["#operator"]
        if name not in ("IndexScan3", "IndexScan", "Filter", "Limit", "Fetch",
                        "PrimaryScan3", "Order"):
            continue
        detail = ""
        if name.startswith("IndexScan"):
            detail = f" index={op.get('index')}"
            for key in ("limit", "nprobes", "index_conditions", "covers"):
                if key in op:
                    value = op[key]
                    if key == "covers":
                        value = f"{len(value)} covered exprs"
                    detail += f" {key}={json.dumps(value)[:160]}"
            # The load-bearing one: a predicate carried *by the scan*.
            for key in ("filter", "index_filter", "post_filter", "condition"):
                if key in op:
                    detail += f" {key}={json.dumps(op[key])[:200]}"
        elif name == "Filter":
            detail = f" condition={json.dumps(op.get('condition'))[:200]}"
        elif name == "Limit":
            detail = f" value={op.get('value')}"
        lines.append(f"    {'  ' * depth}{name}{detail}")
    return "\n".join(lines) or "    (no operators recognised)"


async def main() -> None:
    settings = load_settings(env_file=".env.local")
    store, embedder = CouchbaseStore(settings), OllamaEmbedder(settings)
    await store.open()
    await embedder.open()
    try:
        metas = await indexed_codebases(store)
        target = next((m for m in metas if m.codebase_path.endswith("plasma")), metas[0])
        collection = k.collection_name(target.codebase_path)
        keyspace = store.keyspace(collection)
        print(f"probing {target.codebase_path}\n  collection {collection}\n")

        vector = await embedder.embed_query(QUERY)

        for label, where in probes():
            statement = dense_arm(keyspace, vector="$qv", limit=LIMIT, where=where)
            print(f"== {label}")
            try:
                explained = await store.query("EXPLAIN " + statement,
                                              named_parameters={"qv": vector})
                print(describe_plan(explained))
            except Exception as exc:  # noqa: BLE001 - a probe reports, never raises
                print(f"    EXPLAIN failed: {exc}")
            try:
                rows = await store.query(statement, named_parameters={"qv": vector})
                verdict = "FULL" if len(rows) == LIMIT else "SHORT"
                print(f"    rows returned: {len(rows)}/{LIMIT}  <-- {verdict}")
            except Exception as exc:  # noqa: BLE001
                print(f"    query failed: {exc}")
            print()
    finally:
        await embedder.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
