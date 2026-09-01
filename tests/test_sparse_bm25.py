"""BM25 sparse encoding (P5, P16, P-INV-11, P-INV-15, P-INV-22).

Two things here have an independent check: the hash, against a separate FNV-1a written out
in the test, and the hash space, against P-INV-11's hard limit. Everything else is a
property test, because a BM25 weight has no oracle to compare against and a wrong one is
never an error, only a worse ranking. So each test names the failure it guards against.
"""

from __future__ import annotations

from cbcodesearch.config import SPARSE_AVGDL, SPARSE_HASH_SPACE, SPARSE_K1
from cbcodesearch.sparse.bm25 import (
    QUERY_TERM_BUDGET,
    SparseVector,
    dimension,
    encode_document,
    encode_query,
    encode_tokens,
    idf,
    tf_weight,
)
from cbcodesearch.sparse.tokenizer import tokenize


# -- the hash ------------------------------------------------------------------------------


def test_dimension_is_fnv1a_32_folded_into_the_vocabulary_space():
    """Pinned against an independent FNV-1a implementation, not against itself.

    The hash is part of what a stored vector means: swapping it for another hash of equal
    quality silently invalidates every vector in every collection, with no error anywhere.
    """
    def fnv1a(text: str) -> int:
        digest = 0x811C9DC5
        for character in text:
            digest = ((digest ^ ord(character)) * 0x01000193) & 0xFFFFFFFF
        return digest

    for term in ("stats", "parseconfig", "int64", "", "a"):
        assert dimension(term) == fnv1a(term) % SPARSE_HASH_SPACE


def test_dimensions_stay_inside_the_uint16_space():
    """P-INV-11: the indexer panicked past 65,536."""
    assert SPARSE_HASH_SPACE == 65536
    assert all(0 <= dimension(f"term{n}") < 65536 for n in range(2000))


def test_known_term_dimensions():
    """Four dimensions written down as literals, including the ones the module docstring and
    the collision test name. A change to the hash or the fold then shows up as a diff here,
    rather than as queries that quietly stop matching."""
    assert dimension("stats") == 7404
    assert dimension("disk") == 16548
    assert dimension("second") == 54493
    assert dimension("duration") == 64781


# -- the document side ----------------------------------------------------------------------


def test_tf_weight_saturates_with_repetition():
    """The point of `k1`: fifty repeats of one term must not outweigh fifty distinct matching
    terms, or the top result is always the file that says the word most often."""
    weights = [tf_weight(n, length=200) for n in (1, 2, 5, 50, 500)]
    assert weights == sorted(weights)
    assert weights[-1] < SPARSE_K1 + 1.0  # the asymptote
    assert weights[3] / weights[0] < 2.0  # 50x the frequency, under 2x the weight


def test_longer_documents_are_penalized():
    """The point of `b`: a long chunk has more chances to contain a term by accident."""
    assert tf_weight(1, length=50) > tf_weight(1, length=500)


def test_length_is_the_token_stream_not_the_distinct_terms():
    """A chunk that says `total` five times really is longer, and `b` normalizes by length.
    Using the distinct count would make repetitive code look short and over-score it."""
    repetitive = ["total"] * 20 + ["disk"]
    assert len(encode_tokens(repetitive)) == 2
    # same distinct terms, much shorter document -> higher weight for `disk`
    short = encode_tokens(["total", "disk"])
    assert short.values[short.indices.index(dimension("disk"))] > \
        encode_tokens(repetitive).values[encode_tokens(repetitive).indices.index(
            dimension("disk"))]


def test_indices_are_ascending_and_aligned_with_values():
    vector = encode_document("func Compact() error { return s.lss.Trim() }")
    assert list(vector.indices) == sorted(vector.indices)
    assert len(vector.indices) == len(vector.values)
    assert len(set(vector.indices)) == len(vector.indices)


def test_colliding_terms_add_rather_than_replace():
    """Stated on a collision the corpus really has: `stats` (df 1,082) and `present` (df 78)
    both land on dimension 7404. A dimension's weight is the total evidence of the terms that
    landed there, so keeping the larger or the last would throw term frequency away."""
    left, right = "stats", "present"  # a real collision in the corpus
    assert dimension(left) == dimension(right)
    shared = dimension(left)
    both = encode_tokens([left, right])
    only_one = encode_tokens([left, "unrelatedxyz"])
    assert len(both) == 1
    assert both.values[0] > only_one.values[only_one.indices.index(shared)]


def test_an_empty_document_encodes_to_an_empty_vector():
    assert encode_tokens([]) == SparseVector((), ())
    assert len(encode_document("")) == 0
    assert len(encode_document("{ } ; //")) == 0  # tokenizes to nothing


def test_encoding_is_a_pure_function_of_the_text():
    """P5's whole purpose. Otherwise a chunk's stored vector would depend on when it was
    written, and content-addressed chunks could not be immutable."""
    text = "func (s *Store) Compact() error { return s.lss.Trim() }"
    assert encode_document(text) == encode_document(text)


def test_avgdl_is_a_constant_not_a_corpus_average():
    """A parameter with a fixed default; changing it changes every vector, which is why it is
    in the config fingerprint (P4)."""
    assert SPARSE_AVGDL == 250
    text = "func Compact() error"
    assert encode_document(text) != encode_document(text, avgdl=200)


# -- the query side -------------------------------------------------------------------------


def test_idf_never_goes_negative_for_a_ubiquitous_term():
    """Without the `1 +`, the classic form turns negative past df > N/2 and a query term would
    penalize the documents containing it. In Go, `func` and `return` are in most chunks, so
    this is the common case, not an edge case."""
    assert idf(999, 1000) > 0
    assert idf(1000, 1000) > 0
    assert idf(1, 1000) > idf(500, 1000) > idf(999, 1000)


def test_idf_clamps_an_overcounted_df():
    """`__stats__` is only approximately maintained between full sweeps (P13), so a transient
    df above N must not produce a negative weight."""
    assert idf(1500, 1000) > 0


def test_a_query_weights_dimensions_by_idf():
    df = {str(dimension("tombstone")): 5, str(dimension("purge")): 500}
    vector = encode_query("tombstone purge", df=df, document_count=1000)
    rare = vector.values[vector.indices.index(dimension("tombstone"))]
    common = vector.values[vector.indices.index(dimension("purge"))]
    assert rare > common


def test_terms_the_corpus_has_never_seen_are_dropped():
    """Not merely down-weighted. An unseen term has the highest IDF, so under a hard
    10-dimension budget one typo would evict a term that could match, in exchange for a
    dimension no document occupies. The search still returns results, just worse ones."""
    df = {str(dimension("compaction")): 10}
    vector = encode_query("compaction zzqqxxnotacorpusword", df=df, document_count=100)
    assert list(vector.indices) == [dimension("compaction")]


def test_the_query_is_capped_to_the_server_budget():
    """P-INV-22: the server truncates to 10 dimensions by weight regardless, and not
    gracefully: at 11 terms it dropped documents at true ranks 1, 5 and 7. Capping here makes
    the executed query visible instead of leaving it to the server."""
    words = [f"term{n}" for n in range(30)]
    df = {str(dimension(w)): n + 1 for n, w in enumerate(words)}
    vector = encode_query(" ".join(words), df=df, document_count=1000)
    assert len(vector) == QUERY_TERM_BUDGET == 10


def test_the_cap_keeps_the_rarest_terms():
    """Top-N by weight, which for a query vector is by IDF: discriminating terms survive,
    ubiquitous ones are dropped."""
    rare, common = "tombstone", "func"
    df = {str(dimension(rare)): 2, str(dimension(common)): 900}
    df.update({str(dimension(f"filler{n}")): 400 + n for n in range(20)})
    text = " ".join([rare, common] + [f"filler{n}" for n in range(20)])
    vector = encode_query(text, df=df, document_count=1000)
    assert dimension(rare) in vector.indices
    assert len(vector) == QUERY_TERM_BUDGET


def test_the_encoded_query_is_deterministic_under_ties():
    """P16's stated value is determinism: the encoded query IS the executed query, so a
    brute-force baseline must reproduce it exactly."""
    words = [f"tie{n}" for n in range(25)]
    df = {str(dimension(w)): 7 for w in words}  # all identical IDF
    text = " ".join(words)
    assert encode_query(text, df=df, document_count=500) == \
        encode_query(text, df=df, document_count=500)


def test_a_query_against_an_empty_corpus_is_empty():
    assert len(encode_query("anything", df={}, document_count=0)) == 0


def test_query_indices_are_ascending():
    df = {str(dimension(w)): 3 for w in tokenize("how are tombstones purged")}
    vector = encode_query("how are tombstones purged", df=df, document_count=900)
    assert list(vector.indices) == sorted(vector.indices)
