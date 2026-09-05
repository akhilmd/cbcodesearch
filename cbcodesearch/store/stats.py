"""BM25 corpus statistics with CAS deltas and exact rebuild. [spec §4.5, P13, R7]

**P13: approximately maintained, exactly rebuilt.** Exact `df` was a single-writer
property. With idempotent, self-healing, multi-writer writes, exactness by increments is
unachievable: a crash between the chunk insert and the delta fold loses terms; a lost
manifest CAS leaves inserted orphans whose terms were never counted, and whose later
self-heal deletion "gives back" terms that were never added.

So increments keep `df` close (query-side IDF tolerates small drift, since it enters the
score through a logarithm), and the periodic full-hash sweep rebuilds the document exactly
under the sync lease. Drift has a bounded lifetime instead of accumulating forever.

The delta loop is read → fold → replace-with-CAS, retried. Folding makes it correct: a
writer that loses the CAS re-reads the winner's document and applies the same delta to
it, so concurrent writers compose instead of clobbering.

The rebuild enumerates keys through `scan_all_chunk_keys` and reads the chunks with
batched KV gets. The enumeration is the same one the reconcile trusts (P-INV-9): a bounded
SQL++ key range at REQUEST_PLUS, since the KV range scan it replaced deadlocked the
interpreter (see `CouchbaseStore.scan_keys`). The chunk bodies still come over KV.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from . import keys as k
from .couchbase import CouchbaseStore, StoreError
from .schema import Stats, utc_now

log = logging.getLogger(__name__)

#: Attempts before a delta gives up (§4.5). Contention is between a handful of servers,
#: so ten is generous; exhausting it means something is wrong, not merely busy.
MAX_CAS_ATTEMPTS = 10

#: Backoff between CAS attempts. Without it every loser re-reads and re-writes at the same
#: instant, collides again, and the collision rate barely falls with retries. Measured over
#: 20 concurrent writers on one document, three runs each: no backoff lost 1, 0 and 3
#: deltas of 20; with backoff, 0 of 20 every time. Randomized, because a fixed delay
#: re-synchronizes exactly the writers it was meant to separate.
CAS_BACKOFF_BASE_SECONDS = 0.005
CAS_BACKOFF_CAP_SECONDS = 0.25

#: Couchbase's hard limit on a document value.
VALUE_LIMIT_BYTES = 20 * 1024 * 1024

#: R7's guardrail. The `df` map is one document, and a C++-heavy 130k-chunk corpus
#: plausibly reaches several MB (measured: ~130 KB at 1.4k chunks). Past this, shard into
#: `df::<2-hex prefix>` side-documents; Phase 8 records the real size and decides.
SHARD_THRESHOLD_BYTES = 5 * 1024 * 1024

#: How many chunk documents to pull per round during a rebuild. Bounds memory on a
#: 130k-chunk corpus without making the scan chatty.
REBUILD_PAGE = 1000


class StatsContention(StoreError):
    """The CAS loop exhausted its attempts. Not a normal outcome: with a handful of
    servers this means something is rewriting `__stats__` continuously."""


def sparse_index_keys(chunk: dict[str, Any]) -> Iterable[str]:
    """Rebuild extractor: the sparse dimensions a chunk occupies.

    **`df` is keyed by dimension, not by term; settled in step 4.3** (P18), on three
    measurements. The map has a hard ceiling of 65,536 entries, so it can never approach
    the value limit and R7's sharding guardrail below is unreachable in practice; a rebuild
    is an aggregation over stored vectors rather than a re-tokenization of every chunk;
    and, decisively, it is the more *correct* denominator. The document side sums
    colliding terms into one dimension, so a match there cannot tell them apart, and
    keying `df` by term would hand a rare term's high IDF to a dimension a common term
    also occupies. Measured: `stats` (df 1,082) shares a bucket with `present` (df 78), and
    58% of terms collide with something at corpus scale.

    The store stays agnostic: it counts whatever keys the extractor yields, so a future
    encoder can change its mind without touching the CAS and rebuild machinery.
    """
    vector = chunk.get("sparse_vector")
    if not vector or len(vector) != 2:
        return ()
    return (str(index) for index in vector[0])


def document_size(stats: Stats) -> int:
    """Serialized size of the `__stats__` document, for R7's guardrail."""
    return len(json.dumps(stats.to_document(), separators=(",", ":")).encode("utf-8"))


class StatsStore:
    """`__stats__` for one collection."""

    def __init__(self, store: CouchbaseStore, collection: str) -> None:
        self.store = store
        self.collection = collection

    async def read(self, *, with_cas: bool = False) -> Stats | tuple[Stats | None, int]:
        from couchbase.exceptions import DocumentNotFoundException

        collection = await self.store.collection(self.collection)
        try:
            result = await collection.get(k.STATS_KEY)
        except DocumentNotFoundException:
            return (None, 0) if with_cas else Stats()
        stats = Stats.from_document(result.content_as[dict])
        return (stats, result.cas) if with_cas else stats

    async def apply_delta(self, document_delta: int, df_delta: dict[str, int],
                          attempts: int = MAX_CAS_ATTEMPTS) -> Stats:
        """Fold a batch delta into `__stats__`, composing with concurrent writers.

        Deltas are accumulated per batch, not per document (§4.5): one write per embedding
        batch rather than one per chunk, which keeps contention low enough for ten attempts
        to be generous.
        """
        from couchbase.exceptions import (
            CasMismatchException,
            DocumentExistsException,
            DocumentNotFoundException,
        )
        from couchbase.options import ReplaceOptions

        collection = await self.store.collection(self.collection)
        for attempt in range(attempts):
            if attempt:
                await asyncio.sleep(_backoff(attempt))
            current, cas = await self.read(with_cas=True)

            if current is None:
                folded = Stats().fold(document_delta, df_delta)
                # Checked before the write, on this branch as well as the replace one: a
                # create-path that skips the guardrail is absent exactly when a collection
                # is first filled.
                self._warn_if_large(folded)
                try:
                    await collection.insert(k.STATS_KEY, folded.to_document())
                except DocumentExistsException:
                    continue  # someone created it first; re-read and fold onto theirs
                return folded

            folded = current.fold(document_delta, df_delta)
            folded.updated_at = utc_now()
            try:
                await collection.replace(k.STATS_KEY, folded.to_document(),
                                         ReplaceOptions(cas=cas))
            except CasMismatchException:
                continue  # the winner's document is now current; fold onto that instead
            except DocumentNotFoundException:
                continue  # rebuilt or dropped under us
            if attempt:
                log.debug("stats delta landed after %d retries", attempt)
            # After the write, never inside the retry loop. Serializing `df` on every
            # attempt widens the read-to-write window; with 20 concurrent writers that alone
            # exhausted all ten attempts. A size check must not cause the contention it
            # measures.
            self._warn_if_large(folded)
            return folded

        raise StatsContention(
            f"__stats__ for {self.collection} lost {attempts} CAS attempts in a row")

    async def rebuild(self, extract: Callable[[dict], Iterable[str]] = sparse_index_keys,
                      page: int = REBUILD_PAGE) -> Stats:
        """Recompute `__stats__` exactly from the chunks that actually exist (P13).

        Called from the full-hash sweep under the sync lease. Written with `upsert`, not
        CAS: this is the authority, and a concurrent delta that loses here would have been
        folded into a stale base anyway. The sweep's lease keeps two rebuilds from racing.
        """
        collection = await self.store.collection(self.collection)
        chunk_keys = await self.store.scan_all_chunk_keys(self.collection)

        counts: Counter[str] = Counter()
        documents = 0
        for start in range(0, len(chunk_keys), page):
            batch = chunk_keys[start:start + page]
            fetched = await self.store.get_many(self.collection, batch)
            documents += len(fetched)
            for chunk in fetched.values():
                # a term occurring twice in one chunk counts once: df is document frequency,
                # and counting occurrences would silently become tf
                counts.update(set(extract(chunk)))

        rebuilt = Stats(document_count=documents, df=dict(counts), rebuilt_at=utc_now())
        await collection.upsert(k.STATS_KEY, rebuilt.to_document())
        self._warn_if_large(rebuilt)
        log.info("rebuilt __stats__ for %s: %d chunks, %d distinct terms, %s",
                 self.collection, documents, len(counts), _human(document_size(rebuilt)))
        return rebuilt

    def _warn_if_large(self, stats: Stats) -> None:
        """R7. One document against a 20 MB cap, so the approach has to be checked at real
        corpus sizes rather than assumed to fit.

        Gated on a cheap estimate first: serializing `df` is O(vocabulary), and doing it on
        every write of a healthy small corpus would be pure waste.
        """
        # ~24 bytes per entry is a generous over-estimate for `"12345":678,`
        if len(stats.df) * 24 < min(SHARD_THRESHOLD_BYTES, VALUE_LIMIT_BYTES) / 2:
            return
        size = document_size(stats)
        if size >= VALUE_LIMIT_BYTES:
            raise StoreError(
                f"__stats__ is {_human(size)}, past Couchbase's {_human(VALUE_LIMIT_BYTES)} "
                "value limit: df must be sharded into df::<prefix> documents (R7)")
        if size >= SHARD_THRESHOLD_BYTES:
            log.warning("__stats__ for %s is %s, past the %s sharding threshold (R7): "
                        "df should be split into df::<prefix> documents before it reaches "
                        "the %s value limit", self.collection, _human(size),
                        _human(SHARD_THRESHOLD_BYTES), _human(VALUE_LIMIT_BYTES))


def _backoff(attempt: int) -> float:
    """Randomized exponential backoff, full-jitter."""
    ceiling = min(CAS_BACKOFF_CAP_SECONDS, CAS_BACKOFF_BASE_SECONDS * 2 ** attempt)
    return random.uniform(0, ceiling)


def _human(size: int) -> str:
    for unit in ("B", "KB", "MB"):
        if size < 1024 or unit == "MB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} MB"  # pragma: no cover


def df_delta_for(term_sets: Iterable[Iterable[str]], sign: int = 1) -> dict[str, int]:
    """Build a batch delta from the term sets of the chunks written or removed.

    Each chunk contributes at most one to a term's document frequency: the difference
    between df and tf, easy to get wrong at the call site.
    """
    counts: Counter[str] = Counter()
    for terms in term_sets:
        counts.update(set(terms))
    return {term: sign * count for term, count in counts.items()}
