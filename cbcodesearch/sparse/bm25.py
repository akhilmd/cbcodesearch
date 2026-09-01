"""BM25 sparse vectors: doc-side `tf`, query-side IDF. [P5, P16, P-INV-11, P-INV-15, P-INV-22]

**The factorization is the whole design (P-INV-15).** BM25 is `idf(t) * tfWeight(t, d)`,
and the two halves are computed in different places at different times. Only the `tf`
half is baked into a stored vector; IDF is applied at query time. That makes a chunk's
sparse vector a **pure function of its own text**, so indexing a new file or deleting an
old one never invalidates a stored vector. Baking IDF in would make every vector go stale
whenever the corpus changes: a re-embed of the entire index on every sync.

`avgdl` is the one corpus-wide quantity in the doc-side half, and **P5 fixes it as a
constant** rather than a live average, which would smuggle "when was this written" back
into the vector. Measured under our chunker across 14,104 chunks of plasma and kv_engine:
mean 268 tokens, so the configured 250 is right to within 7%. That gap moves the
length-normalization term by about 5% almost uniformly across documents and cannot
reorder them, which is what a fixed constant has to be able to claim.

**FNV-1a 32-bit** maps a term to a dimension: fast, well spread, and trivial to
reimplement in any language that has to write or read these vectors. The choice is not
free to revisit, though: the hash *is* part of what a vector means, so changing it
invalidates every stored sparse vector and must bump `SPARSE_ENCODER_VERSION`. See
`tests/test_sparse_bm25.py`.

**Colliding terms sum.** The vocabulary hash space is 65,536 (P-INV-11: larger panicked
the indexer), and at 57,372 distinct terms 58% of terms share a dimension with another, so
collisions are the rule and not an edge case. A dimension's weight is the total evidence of
the terms that landed on it, so the weights add. Keeping the larger or the last would
discard term frequency outright: a chunk that says both `stats` and `present` would score
exactly like one that says only whichever of them won.

That collision rate is also why **`df` is keyed by dimension, not by term** (settling the
question §4.5 left open). Three reasons, in increasing order of importance:

1. *Size.* By dimension the map has a hard ceiling of 65,536 entries (about 1.5 MB), so
   it can never approach Couchbase's 20 MB value limit and R7's sharding guardrail is
   unreachable. By term it grows with the corpus without bound (57k entries on two
   mid-size repos alone).
2. *Rebuild cost.* P13 requires `__stats__` to be exactly rebuildable. By dimension that
   is an aggregation over the stored vectors' `indices`; by term it means re-tokenizing
   every chunk's content.
3. *Correctness.* The real reason. The document side already sums colliding terms into
   one dimension, so a match there cannot distinguish them: the discriminating power of a
   match is a property of the *dimension*. Measured: `stats` (df 1082) shares a bucket
   with `present` (df 78). Keyed by term, a query for `present` earns a high IDF and
   applies it to a dimension that 1,082 documents light up through `stats`, inflating
   every one of them. Keyed by dimension the IDF says what is true: a match here is not
   very discriminative. Per-term df is precision the dot product cannot use.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..config import SPARSE_AVGDL, SPARSE_B, SPARSE_HASH_SPACE, SPARSE_K1
from .tokenizer import tokenize

#: FNV-1a, 32-bit: fast, well spread over the vocabulary space, and short enough to
#: reimplement from memory in another language. Not interchangeable with another hash of
#: equal quality: the hash *is* part of the vector's meaning, so changing it invalidates
#: every stored sparse vector and must bump SPARSE_ENCODER_VERSION.
FNV_OFFSET_BASIS = 0x811C9DC5
FNV_PRIME = 0x01000193
_UINT32 = 0xFFFFFFFF

#: How many dimensions a query vector may carry (P16). Not a quality knob: the server
#: truncates a sparse query to its top 10 dimensions by weight regardless (P-INV-22), and
#: brutally (at 11 terms it dropped documents ranked 1, 5 and 7). Capping here changes no
#: result; it makes the executed query *visible and deterministic*, so a brute-force
#: baseline can score the same query the index actually ran.
QUERY_TERM_BUDGET = 10


def dimension(term: str, *, hash_space: int = SPARSE_HASH_SPACE) -> int:
    """FNV-1a 32-bit of `term`, folded into the vocabulary space (P-INV-11)."""
    digest = FNV_OFFSET_BASIS
    for character in term:
        digest = ((digest ^ ord(character)) * FNV_PRIME) & _UINT32
    return digest % hash_space


@dataclass(frozen=True)
class SparseVector:
    """Dimensions and weights, `indices` ascending. Immutable so a stored vector cannot be
    edited in place: it is content-addressed, and the key would no longer describe it."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.indices)

    def as_pair(self) -> list[list[float]]:
        """`[[indices…], [values…]]`: the wire shape SQL++ wants (P-INV-12)."""
        return [list(self.indices), list(self.values)]

    def as_document(self) -> dict[str, list[float]]:
        """`{"indices": …, "values": …}`: the shape stored on a chunk (§4.2)."""
        return {"indices": list(self.indices), "values": list(self.values)}


def _collapse(weights: Mapping[int, float]) -> SparseVector:
    ordered = sorted(weights)
    return SparseVector(tuple(ordered), tuple(weights[index] for index in ordered))


def tf_weight(frequency: int, length: int, *, k1: float = SPARSE_K1, b: float = SPARSE_B,
              avgdl: float = SPARSE_AVGDL) -> float:
    """The doc-side half of BM25: `tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`.

    `k1` bounds how much repetition can help: the weight saturates, so a term appearing
    fifty times does not outscore fifty distinct matching terms. `b` controls how hard long
    documents are penalized for having more chances to contain the term.
    """
    normalized = 1.0 - b + b * (length / avgdl)
    return frequency * (k1 + 1.0) / (frequency + k1 * normalized)


def encode_tokens(tokens: Sequence[str], *, k1: float = SPARSE_K1, b: float = SPARSE_B,
                  avgdl: float = SPARSE_AVGDL,
                  hash_space: int = SPARSE_HASH_SPACE) -> SparseVector:
    """The stored vector for an already-tokenized document.

    `dl` is the length of the whole token stream, duplicates included, not the number of
    distinct terms. A chunk that says `total` five times really is longer, and length is
    what `b` is normalizing against.
    """
    if not tokens:
        return SparseVector((), ())
    length = len(tokens)
    weights: dict[int, float] = {}
    for term, frequency in Counter(tokens).items():
        index = dimension(term, hash_space=hash_space)
        # Colliding terms add: a dimension's weight is the total evidence of the terms
        # that landed there. See the module docstring.
        weights[index] = weights.get(index, 0.0) + tf_weight(
            frequency, length, k1=k1, b=b, avgdl=avgdl)
    return _collapse(weights)


def encode_document(text: str, **options: float) -> SparseVector:
    """Tokenize `text` and encode it. `options` are `k1`, `b`, `avgdl`, `hash_space`."""
    return encode_tokens(tokenize(text), **options)  # type: ignore[arg-type]


def idf(document_frequency: int, document_count: int) -> float:
    """`ln(1 + (N - df + 0.5) / (df + 0.5))`: the query-side half (P-INV-15).

    The `1 +` is not decoration. Without it the classic form goes **negative** once a term
    is in more than half the corpus, so a query term would actively penalize the documents
    containing it. In code corpora that is real: `func`, `return` and `error` are in most
    chunks of a Go repository.

    A `df` above `N` cannot happen in a consistent snapshot, but `__stats__` is only
    *approximately* maintained between full-hash sweeps (P13), so it is clamped rather than
    allowed to produce a negative weight from a transient overcount.
    """
    frequency = max(0, min(document_frequency, document_count))
    return math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))


def query_dimensions(terms: Iterable[str], *,
                     hash_space: int = SPARSE_HASH_SPACE) -> dict[int, list[str]]:
    """Dimension → the query terms landing on it. Exposed for `doctor` and for explaining a
    result: "your query matched dimension 16548, which is `stats` *or* `present`"."""
    grouped: dict[int, list[str]] = {}
    for term in terms:
        grouped.setdefault(dimension(term, hash_space=hash_space), []).append(term)
    return grouped


def encode_query(text: str, *, df: Mapping[str, int], document_count: int,
                 budget: int = QUERY_TERM_BUDGET,
                 hash_space: int = SPARSE_HASH_SPACE) -> SparseVector:
    """The query vector: IDF per dimension, capped to `budget` dimensions by weight.

    `df` arrives in the shape `__stats__` stores it (decimal-string dimension keys), so a
    query does not pay to convert a 38,000-entry map on every call.

    **Terms the corpus has never seen are dropped, not merely down-weighted.** They have the
    highest IDF of all, so under a hard 10-dimension budget a single typo would evict a real
    term that could match, in exchange for a dimension no document occupies. A strictly
    losing trade, and invisible: the search still returns results, just worse ones.
    """
    if document_count <= 0:
        return SparseVector((), ())

    weights: dict[int, float] = {}
    for index, terms in query_dimensions(tokenize(text), hash_space=hash_space).items():
        frequency = df.get(str(index), 0)
        if frequency <= 0:
            continue
        weight = idf(frequency, document_count)
        # Two query terms colliding is rare, but the document side summed them, so summing
        # here keeps the dot product self-consistent.
        weights[index] = weights.get(index, 0.0) + weight * len(terms)

    if len(weights) > budget:
        # Ties broken by dimension so the encoded query is deterministic: P16's whole point
        # is that the encoded query IS the executed query.
        kept = sorted(weights, key=lambda index: (-weights[index], index))[:budget]
        weights = {index: weights[index] for index in kept}
    return _collapse(weights)
