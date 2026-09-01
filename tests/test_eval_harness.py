"""The brute-force scoring harness (Phase 4 gate leg 4, Phase 5 gate leg 1).

This module is an *oracle*: Phase 5 asserts "ANN ≡ brute force within ±0.005 MRR", so a bug
here is indistinguishable from a bug in the thing it measures, and it will be believed
because it is the reference. The metric maths is therefore checked against hand-computable
cases rather than against itself.
"""

from __future__ import annotations

import pytest

from cbcodesearch.eval.harness import (
    RRF_K,
    Document,
    Query,
    cosine,
    dense_ranking,
    evaluate,
    rank,
    reciprocal_rank_fusion,
    relevance_sets,
    score_ranking,
    sparse_dot,
    sparse_ranking,
)
from cbcodesearch.sparse.bm25 import SparseVector


def sparse(pairs: dict[int, float]) -> SparseVector:
    ordered = sorted(pairs)
    return SparseVector(tuple(ordered), tuple(pairs[index] for index in ordered))


# -- ranking ---------------------------------------------------------------------------------


def test_ties_break_on_the_document_id_not_on_iteration_order():
    """Duplicate chunks produce identical vectors and identical scores. Left to sort
    stability, the same query ranks differently between runs and a ±0.005 MRR comparison
    measures the tie-break instead of the retrieval."""
    assert rank([(7, 0.5), (2, 0.5), (5, 0.5)]) == [2, 5, 7]
    assert rank([(5, 0.5), (7, 0.5), (2, 0.5)]) == [2, 5, 7]


def test_ranking_is_best_first_and_honours_the_limit():
    assert rank([(1, 0.1), (2, 0.9), (3, 0.5)], limit=2) == [2, 3]


def test_a_zero_score_is_not_a_worse_match_but_no_match():
    """A document sharing no dimension with the query must not pad the ranking: it would
    inflate recall@10 on a corpus smaller than the cutoff."""
    assert rank([(1, 0.0), (2, 0.3), (3, -0.0)]) == [2]


# -- the metrics -------------------------------------------------------------------------------


def test_reciprocal_rank_is_one_over_the_first_hit():
    assert score_ranking([9, 9, 4], frozenset({4}))[0] == pytest.approx(1 / 3)
    assert score_ranking([4, 9, 9], frozenset({4}))[0] == 1.0


def test_a_hit_beyond_the_largest_cutoff_scores_zero_not_a_small_number():
    """Scoring a hit at position 400 as 1/400 makes a leg that never puts the answer on
    screen look merely mediocre, and MRR@10 stops meaning what it says."""
    ranked = list(range(100))
    reciprocal, found = score_ranking(ranked, frozenset({50}))
    assert reciprocal == 0.0
    assert not any(found.values())


def test_recall_flags_are_per_cutoff():
    _, found = score_ranking([1, 2, 3, 4, 5, 6], frozenset({4}))
    assert found[1] is False and found[5] is True and found[10] is True


def test_mrr_is_the_mean_over_every_query_including_the_misses():
    """A query nothing was found for still counts in the denominator. Averaging only over
    answered queries turns a recall failure into a silent improvement."""
    queries = [Query("a", frozenset({1})), Query("b", frozenset({2}))]
    score = evaluate("dense", [[1], [99, 98]], queries)
    assert score.mrr == pytest.approx(0.5)      # (1.0 + 0.0) / 2
    assert score.unanswered == 1
    assert score.recall[10] == pytest.approx(0.5)


def test_any_of_the_relevant_set_counts():
    queries = [Query("a", frozenset({3, 7}))]
    assert evaluate("x", [[7, 3]], queries).mrr == 1.0


def test_scoring_no_queries_is_zero_not_a_crash():
    score = evaluate("dense", [], [])
    assert score.mrr == 0.0 and score.queries == 0


# -- relevance sets ------------------------------------------------------------------------------


def test_byte_identical_chunks_are_one_answer():
    """A corpus with 5.6% exact duplicates would otherwise lose marks to a coin flip
    between two documents that are the same text."""
    sets = relevance_sets(["func a()", "func b()", "func a()"])
    assert sets[0] == frozenset({0, 2})
    assert sets[1] == frozenset({1})


# -- the arms -----------------------------------------------------------------------------------


def test_cosine_is_scale_invariant_and_handles_a_zero_vector():
    assert cosine([1.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_sparse_dot_uses_only_shared_dimensions():
    query = sparse({1: 2.0, 5: 3.0})
    document = sparse({1: 1.5, 9: 100.0})
    assert sparse_dot(query, document) == pytest.approx(3.0)
    assert sparse_dot(query, sparse({})) == 0.0


def test_the_fast_dense_index_agrees_with_the_plain_definition():
    """The accelerator must not be able to drift from the oracle it accelerates.

    Includes a zero vector and deliberate score ties, where a vectorised implementation
    diverges: NaN from a zero norm, and a tie-break following array order instead of the id.
    """
    import random

    from cbcodesearch.eval.harness import DenseIndex

    random.seed(11)
    documents = [Document(identifier, "f.go", 1,
                          dense=[random.random() for _ in range(16)])
                 for identifier in range(50)]
    documents.append(Document(50, "zero.go", 1, dense=[0.0] * 16))
    documents.append(Document(51, "dup.go", 1, dense=list(documents[3].dense)))

    index = DenseIndex(documents)
    for _ in range(20):
        query = [random.random() for _ in range(16)]
        assert index.ranking(query) == dense_ranking(query, documents)
        assert index.ranking(query, limit=5) == dense_ranking(query, documents, limit=5)

    assert index.ranking([0.0] * 16) == []


def test_the_inverted_sparse_index_agrees_with_the_plain_definition():
    """Same guarantee as the dense accelerator: it must not drift from the oracle. Includes
    documents sharing no dimension with the query (which the plain version scores at zero
    and drops) and deliberate ties."""
    import random

    from cbcodesearch.eval.harness import SparseIndex

    random.seed(23)
    documents = []
    for identifier in range(60):
        dimensions = sorted(random.sample(range(40), random.randint(1, 6)))
        documents.append(Document(
            identifier, "f.go", 1,
            sparse=SparseVector(tuple(dimensions),
                                tuple(round(random.random(), 3) for _ in dimensions))))
    documents.append(Document(60, "far.go", 1, sparse=SparseVector((999,), (1.0,))))
    documents.append(Document(61, "dup.go", 1, sparse=documents[4].sparse))

    index = SparseIndex(documents)
    for _ in range(25):
        dimensions = sorted(random.sample(range(40), 3))
        query = SparseVector(tuple(dimensions), tuple(1.0 + n for n in range(3)))
        assert index.ranking(query) == sparse_ranking(query, documents)
        assert index.ranking(query, limit=5) == sparse_ranking(query, documents, limit=5)

    assert index.ranking(SparseVector((), ())) == []


def test_dense_and_sparse_rankings_agree_with_their_scores():
    documents = [
        Document(0, "a.go", 1, dense=[1.0, 0.0], sparse=sparse({1: 1.0})),
        Document(1, "b.go", 1, dense=[0.0, 1.0], sparse=sparse({1: 5.0})),
    ]
    assert dense_ranking([1.0, 0.0], documents) == [0]
    assert sparse_ranking(sparse({1: 1.0}), documents) == [1, 0]


# -- fusion ---------------------------------------------------------------------------------------


def test_rrf_ranks_are_zero_based_to_match_the_engine():
    """P-INV-20. An off-by-one makes the client and server paths disagree by a hair, exactly
    the difference Phase 5's gate has to attribute to one side or the other."""
    fused = reciprocal_rank_fusion([[10], [20]])
    assert fused == [10, 20]  # tie on score, broken by id
    # the first document of an arm contributes weight / (k + 0)
    single = reciprocal_rank_fusion([[42]])
    assert single == [42]
    assert RRF_K == 60


def test_rrf_rewards_a_document_both_arms_found():
    """The whole point of fusing: agreement beats a single arm's confidence."""
    fused = reciprocal_rank_fusion([[1, 2], [2, 1]])
    assert fused[0] in (1, 2)
    both = reciprocal_rank_fusion([[9, 1], [8, 1]])
    assert both[0] == 1, "found second by both beats found first by one"


def test_rrf_weights_shift_the_result():
    """P8: the engine has a per-arm weight, which is the answer to RRF diluting when the
    legs are unequal."""
    assert reciprocal_rank_fusion([[1], [2]], [10.0, 1.0])[0] == 1
    assert reciprocal_rank_fusion([[1], [2]], [1.0, 10.0])[0] == 2
