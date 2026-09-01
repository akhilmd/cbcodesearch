"""Brute-force retrieval scoring: the reference every measured claim is checked against.

Deliberately the slow, obvious implementation: a full scan and an exact dot product. It is the
oracle for the ANN path, so it must have no chance of sharing a bug with it: Phase 5's gate,
"ANN ≡ brute force within ±0.005 MRR per leg", says nothing if both sides use the same index.

Three things are easy to get subtly wrong, and each flatters the results:

**Ties break deterministically.** Duplicate chunks give identical scores; left to sort
stability plus dictionary order, a "±0.005 MRR" comparison measures the tie-break. Ranking is
by `(-score, document id)` throughout.

**Query truncation applies here too** (P16). The server keeps the top 10 sparse dimensions by
weight (P-INV-22); scoring all of them scores a query the index never ran, so the oracle
and the ANN path answer different questions and the gap between them is the harness's own.
`encode_query` applies the cap; do not bypass it.

**Identical content is the same answer.** Ranking one verbatim copy above another is not a
retrieval difference, so relevance is a set (the labelled chunk plus anything byte-identical),
or duplicate-heavy corpora are penalised for a coin flip.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..sparse.bm25 import SparseVector

#: Reciprocal-rank fusion's damping constant. 0-based ranks, matching the engine's
#: `RECIPROCAL_FUSION` (P-INV-20): an off-by-one makes the client and server paths disagree
#: by a hair, exactly the kind of difference Phase 5 has to attribute.
RRF_K = 60

#: Cutoffs reported by default. 10 is the number that matters: it is what an agent sees.
CUTOFFS = (1, 5, 10)


@dataclass(frozen=True)
class Document:
    """One scored candidate. `identifier` is the row's position in the corpus, which is also
    how the frozen ground truth points at its answer."""

    identifier: int
    relative_path: str
    start_line: int
    dense: Sequence[float] | None = None
    sparse: SparseVector | None = None


@dataclass(frozen=True)
class Query:
    text: str
    #: Every document that counts as correct: the labelled one plus its duplicates.
    relevant: frozenset[int]


@dataclass
class LegScore:
    """One retrieval arm's results."""

    name: str
    mrr: float = 0.0
    recall: dict[int, float] = field(default_factory=dict)
    queries: int = 0
    unanswered: int = 0

    def line(self) -> str:
        recalls = "  ".join(f"r@{cut} {self.recall.get(cut, 0.0):.3f}" for cut in CUTOFFS)
        return (f"{self.name:<10} MRR@10 {self.mrr:.4f}   {recalls}   "
                f"({self.queries} queries, {self.unanswered} unanswered)")


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(y * y for y in right))
    return sum(x * y for x, y in zip(left, right)) / norm if norm else 0.0


def sparse_dot(query: SparseVector, document: SparseVector) -> float:
    """Dot product over shared dimensions.

    Walks the shorter side: a query carries at most 10 dimensions (P16) while a document
    carries hundreds, so scanning the query against a dict of the document is the only
    version that finishes on a real corpus.
    """
    if not query.indices or not document.indices:
        return 0.0
    weights = dict(zip(document.indices, document.values))
    return sum(value * weights[index]
               for index, value in zip(query.indices, query.values) if index in weights)


def rank(scored: Sequence[tuple[int, float]], limit: int | None = None) -> list[int]:
    """Document ids best-first. Ties break on the id, never on iteration order (see the
    module docstring). Zero scores are dropped: a document sharing no dimension with the
    query is not a worse match, it is not a match."""
    ordered = sorted((pair for pair in scored if pair[1] > 0.0),
                     key=lambda pair: (-pair[1], pair[0]))
    return [identifier for identifier, _ in ordered[:limit]]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]],
                           weights: Sequence[float] | None = None,
                           *, k: int = RRF_K, limit: int | None = None) -> list[int]:
    """Client-side RRF, the reference the server-side path is compared against (P8).

    0-based ranks: the first document of an arm contributes `weight / (k + 0)`.
    """
    weights = list(weights or [1.0] * len(rankings))
    fused: dict[int, float] = {}
    for arm, weight in zip(rankings, weights):
        for position, identifier in enumerate(arm):
            fused[identifier] = fused.get(identifier, 0.0) + weight / (k + position)
    return rank(list(fused.items()), limit)


def score_ranking(ranked: Sequence[int], relevant: frozenset[int],
                  cutoffs: Sequence[int] = CUTOFFS) -> tuple[float, dict[int, bool]]:
    """`(reciprocal rank, {cutoff: was it found})` for one query.

    Reciprocal rank is 0 when nothing relevant appears within the largest cutoff, not the
    whole ranking. Scoring a hit at position 400 as 1/400 makes a leg that never puts the
    answer on screen look merely mediocre.
    """
    horizon = max(cutoffs)
    found = {cutoff: False for cutoff in cutoffs}
    reciprocal = 0.0
    for position, identifier in enumerate(ranked[:horizon], start=1):
        if identifier in relevant:
            reciprocal = 1.0 / position
            for cutoff in cutoffs:
                found[cutoff] = position <= cutoff
            break
    return reciprocal, found


def evaluate(name: str, rankings: Sequence[Sequence[int]], queries: Sequence[Query],
             cutoffs: Sequence[int] = CUTOFFS) -> LegScore:
    """Aggregate one arm over a query set. `rankings[i]` is the ranking for `queries[i]`."""
    score = LegScore(name=name, queries=len(queries))
    if not queries:
        return score
    totals = {cutoff: 0 for cutoff in cutoffs}
    reciprocal_sum = 0.0
    for ranked, query in zip(rankings, queries):
        reciprocal, found = score_ranking(ranked, query.relevant, cutoffs)
        reciprocal_sum += reciprocal
        if reciprocal == 0.0:
            score.unanswered += 1
        for cutoff in cutoffs:
            totals[cutoff] += int(found[cutoff])
    score.mrr = reciprocal_sum / len(queries)
    score.recall = {cutoff: totals[cutoff] / len(queries) for cutoff in cutoffs}
    return score


def relevance_sets(contents: Sequence[str]) -> Mapping[int, frozenset[int]]:
    """Row index → every row with byte-identical content, itself included.

    Duplicate chunks are the same answer (see the module docstring); a corpus with 5.6%
    exact duplicates would otherwise lose marks to a coin flip.
    """
    groups: dict[str, list[int]] = {}
    for identifier, content in enumerate(contents):
        groups.setdefault(content, []).append(identifier)
    return {identifier: frozenset(groups[content])
            for identifier, content in enumerate(contents)}


def dense_ranking(query_vector: Sequence[float], documents: Sequence[Document],
                  limit: int | None = None) -> list[int]:
    """The definition: an exact cosine against every document, in plain Python.

    Correct at any size and far too slow at a real one; see `DenseIndex`, which computes
    the same thing and is checked against this.
    """
    return rank([(document.identifier, cosine(query_vector, document.dense))
                 for document in documents if document.dense is not None], limit)


class DenseIndex:
    """`dense_ranking` for a whole corpus, with the per-query work done once.

    The same cosine, with normalisation done once per corpus and the dot products as one
    matrix-vector product. 887 queries over 7,187 documents of 768 floats is 4.9 billion
    multiply-adds; the plain version does not finish in useful time and Phase 8's corpus is
    18× larger. `test_eval_harness` asserts document-for-document agreement with `dense_ranking`,
    so the readable implementation stays the definition and this stays an accelerator.
    """

    def __init__(self, documents: Sequence[Document]) -> None:
        import numpy

        self._numpy = numpy
        self.documents = [document for document in documents if document.dense is not None]
        self.identifiers = numpy.array([document.identifier for document in self.documents])
        matrix = numpy.array([document.dense for document in self.documents], dtype=numpy.float64)
        norms = numpy.linalg.norm(matrix, axis=1, keepdims=True)
        # A zero vector stays zero rather than becoming NaN: it should score 0 against
        # everything, and one NaN poisons an entire ranking through the sort.
        self._matrix = numpy.divide(matrix, norms, out=numpy.zeros_like(matrix),
                                    where=norms > 0)

    def ranking(self, query_vector: Sequence[float], limit: int | None = None) -> list[int]:
        numpy = self._numpy
        if not self.documents:
            return []
        query = numpy.asarray(query_vector, dtype=numpy.float64)
        norm = numpy.linalg.norm(query)
        if norm == 0:
            return []
        scores = self._matrix @ (query / norm)
        # Ties break on the document id, exactly as `rank` does: lexsort's last key is
        # primary, so this orders by descending score then ascending id.
        order = numpy.lexsort((self.identifiers, -scores))
        ranked = [int(self.identifiers[position]) for position in order
                  if scores[position] > 0.0]
        return ranked[:limit]


def sparse_ranking(query_vector: SparseVector, documents: Sequence[Document],
                   limit: int | None = None) -> list[int]:
    """The definition: an exact dot product against every document, in plain Python.

    See `SparseIndex` for the same computation arranged to finish on a real corpus.
    """
    return rank([(document.identifier, sparse_dot(query_vector, document.sparse))
                 for document in documents if document.sparse is not None], limit)


class SparseIndex:
    """`sparse_ranking` over an inverted index, built once for the corpus.

    Same score, not an approximation: the postings are the same weights, and the only
    documents skipped share no dimension with the query, which `rank` drops anyway.

    The plain version rebuilds a dict of every document's dimensions per query, O(queries ×
    documents) with a large constant: 179 s for one arm on plasma, and Phase 8's corpus is 18×
    larger. A query has at most 10 dimensions (P16), so their postings touch a small fraction
    of the corpus.
    """

    def __init__(self, documents: Sequence[Document]) -> None:
        self.postings: dict[int, list[tuple[int, float]]] = {}
        for document in documents:
            if document.sparse is None:
                continue
            for index, weight in zip(document.sparse.indices, document.sparse.values):
                self.postings.setdefault(index, []).append((document.identifier, weight))

    def ranking(self, query_vector: SparseVector, limit: int | None = None) -> list[int]:
        scores: dict[int, float] = {}
        for index, weight in zip(query_vector.indices, query_vector.values):
            for identifier, stored in self.postings.get(index, ()):
                scores[identifier] = scores.get(identifier, 0.0) + weight * stored
        return rank(list(scores.items()), limit)
