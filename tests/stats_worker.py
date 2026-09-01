"""A separate process that folds deltas into one collection's `__stats__`.

Used by the Phase 2 gate's contention test. Two connections inside one event loop
exercise the same server-side CAS path, but they share this process's existence cache,
handle cache and identity, so only a real second process proves that nothing in the
delta path depends on state a single process happens to hold.

    python tests/stats_worker.py <collection> <count> <term>
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cbcodesearch.config import load_settings
from cbcodesearch.store.couchbase import CouchbaseStore
from cbcodesearch.store.stats import StatsStore


async def main() -> int:
    collection, count, term = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    settings = load_settings(env_file=Path(__file__).resolve().parent.parent / ".env.local")
    store = CouchbaseStore(settings)
    await store.open()
    try:
        stats = StatsStore(store, collection)
        # All at once, not in sequence: the point is to contend, not to take turns.
        await asyncio.gather(*[stats.apply_delta(1, {"shared": 1, term: 1})
                               for _ in range(count)])
    finally:
        await store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
