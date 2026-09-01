"""Packing, dedupe and degenerate drop (spec §5.1 stage 3, P11, P12).

The measure that matters is the size distribution. One chunk per construct, recursing
into oversized ones until each statement stands alone, gives a Go corpus a median chunk
of 163 characters with 57% under 200. Packing exists to fix that, so several tests assert
on *shape* (adjacent units travel together, small ones are never emitted alone) rather
than on exact output.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from cbcodesearch.chunk.packer import (
    MIN_CHUNK_CHARS,
    PackCounters,
    pack,
)
from cbcodesearch.chunk.units import Unit


def unit(start: int, end: int, text: str, symbol: str | None = None) -> Unit:
    return Unit(start_line=start, end_line=end, text=text, symbol=symbol)


def body(chars: int, marker: str = "x") -> str:
    """A block of roughly `chars` characters, distinct per `marker`.

    Each line carries its own index: a helper that returned the same bytes for every call
    made two "different" functions byte-identical, and P11's duplicate collapse merged
    them. That looked like a packing bug and was a fixture bug.
    """
    lines = [f"{marker}{i:03d}" + "y" * 34 for i in range(max(1, chars // 41))]
    return "\n".join(lines)


def packed(units, **kwargs):
    return pack("src/main.go", units, **kwargs).chunks


# -- packing: the shattering fix -------------------------------------------------------


def test_small_adjacent_units_travel_together():
    """Ten small functions become one chunk, not ten. This is why the packer exists: a
    corpus of fragments ranks one-line declarations against whole functions."""
    units = [unit(i * 3 + 1, i * 3 + 2, f"func f{i}() {{\n\treturn {i}\n}}", f"f{i}")
             for i in range(10)]
    chunks = packed(units)

    assert len(chunks) == 1
    assert chunks[0].start_line == 1 and chunks[0].end_line == 29
    assert chunks[0].symbols == tuple(f"f{i}" for i in range(10))


def test_packing_stops_at_the_budget():
    units = [unit(i * 30 + 1, i * 30 + 29, body(1200, f"m{i}"), f"f{i}")
             for i in range(6)]
    chunks = packed(units, chunk_size=2500)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 2500


def test_a_unit_that_would_overflow_starts_a_new_chunk_rather_than_being_split():
    """Boundaries land where the AST said something began, not mid-construct."""
    units = [unit(1, 20, body(2000, "a"), "big"), unit(21, 40, body(2000, "b"), "bigger")]
    chunks = packed(units, chunk_size=2500)

    assert len(chunks) == 2
    assert chunks[0].symbols == ("big",) and chunks[1].symbols == ("bigger",)


def test_a_run_below_the_minimum_keeps_growing_past_the_budget_boundary():
    """A two-line helper between two large functions must not become a chunk of its own
    just because the previous run happened to fill up."""
    units = [unit(1, 30, body(2400, "a"), "big"), unit(31, 32, "// tiny", None),
             unit(33, 60, body(2400, "b"), "other")]
    chunks = packed(units, chunk_size=2500)

    assert all(len(chunk.content.strip()) >= MIN_CHUNK_CHARS for chunk in chunks)


def test_chunks_stay_contiguous_when_the_units_are():
    """The splitter guarantees its units tile the file; packing must not open a hole in
    that. (The units here are contiguous on purpose: an earlier version of this fixture
    left a one-line gap between units and then blamed the packer for reproducing it.)"""
    units = [unit(i * 10 + 1, i * 10 + 10, body(900, f"m{i}"), f"f{i}") for i in range(8)]
    chunks = packed(units, chunk_size=2500)

    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 80
    for earlier, later in pairwise(chunks):
        assert later.start_line == earlier.end_line + 1


def test_packing_nothing_is_nothing():
    result = pack("a.go", [])
    assert result.chunks == () and result.stats.chunks == 0


# -- the budget, when the AST cannot help ----------------------------------------------


def test_a_single_oversized_unit_is_line_split_and_counted():
    """Reachable only when one *leaf* is bigger than the budget (a generated table, a huge
    string literal). The AST has nothing left to say, so lines are the honest answer, and
    it is counted rather than done quietly."""
    result = pack("gen.go", [unit(1, 400, body(9000), "generated")], chunk_size=2500)

    assert len(result.chunks) >= 4
    assert all(len(chunk) <= 2500 for chunk in result.chunks)
    assert result.stats.oversized_split == 1


def test_line_splitting_keeps_every_line():
    text = body(9000)
    result = pack("gen.go", [unit(1, len(text.split("\n")), text)], chunk_size=2500)
    assert "\n".join(chunk.content for chunk in result.chunks) == text


# -- degenerate chunks -----------------------------------------------------------------


def test_a_trailing_scrap_is_merged_back_rather_than_thrown_away():
    """It is real content; dropping it leaves a hole in the file nobody can search for."""
    units = [unit(1, 30, body(2400, "a"), "big"), unit(31, 31, "}")]
    chunks = packed(units, chunk_size=2500)

    assert len(chunks) == 1
    assert chunks[0].content.endswith("}")
    assert chunks[0].end_line == 31


def test_a_whole_file_too_small_to_embed_is_dropped_and_counted():
    result = pack("tiny.go", [unit(1, 1, "package main")])
    assert result.chunks == ()
    assert result.stats.degenerate_dropped == 1


def test_the_minimum_is_measured_on_stripped_content():
    """Ninety spaces are not eighty characters of code."""
    result = pack("blank.go", [unit(1, 3, "\n" + " " * 90 + "\n")])
    assert result.chunks == ()


# -- duplicate collapse (P11) ----------------------------------------------------------


def test_identical_content_collapses_to_one_chunk_recording_both_spans():
    """`sha256(path | content)` cannot tell two byte-identical chunks apart, so rather
    than pretend, one chunk records every span it was found at. Left alone this runs at
    ~6% exact duplicates on a TypeScript corpus, each embedded twice, each crowding
    the other."""
    repeated = body(600, "a")
    units = [unit(1, 15, repeated), unit(16, 30, body(600, "b")), unit(31, 45, repeated)]
    result = pack("dup.go", units, chunk_size=700)

    contents = [chunk.content for chunk in result.chunks]
    assert len(contents) == len(set(contents)), "no exact duplicates survive"
    assert result.stats.duplicates_collapsed == 1

    collapsed = next(chunk for chunk in result.chunks if chunk.content == repeated)
    assert collapsed.occurrences == ((1, 15), (31, 45))
    assert collapsed.start_line == 1, "the primary span is the first occurrence"


def test_a_chunk_seen_once_still_records_its_single_occurrence():
    chunks = packed([unit(1, 15, body(600))])
    assert chunks[0].occurrences == ((1, 15),)


def test_collapsing_keeps_the_first_chunks_overlap_so_one_hash_can_exist():
    """The collapsed chunk has one key *and* one embedded text. Keeping a later
    occurrence's overlap would give the same key two possible content hashes."""
    repeated = body(600, "a")
    units = [unit(1, 15, repeated), unit(16, 30, body(600, "b")), unit(31, 45, repeated)]
    result = pack("dup.go", units, chunk_size=700, overlap=200)

    collapsed = next(chunk for chunk in result.chunks if chunk.content == repeated)
    assert collapsed.overlap_prefix == "", "the first occurrence had no predecessor"


# -- overlap (P12) ---------------------------------------------------------------------


def test_overlap_rides_in_the_embedded_text_and_not_in_identity():
    """P12: an edit inside chunk N must not change chunk N+1's *key*, or one edit churns
    a neighbour that did not change and P2's payoff leaks away."""
    units = [unit(1, 30, body(2400, "a"), "first"), unit(31, 60, body(2400, "b"), "second")]
    chunks = packed(units, chunk_size=2500, overlap=300)

    assert chunks[1].overlap_prefix, "the second chunk carries a tail of the first"
    assert chunks[1].overlap_prefix not in chunks[1].content
    assert chunks[1].embedded_text.startswith(chunks[1].overlap_prefix)
    assert chunks[1].embedded_text.endswith(chunks[1].content)


def test_the_overlap_budget_is_a_hard_bound_even_for_one_enormous_line():
    """Regression found by the real pipeline in step 4.4, not by any unit test here.

    Taking one whole line unconditionally (the old reading of "never return an empty overlap")
    let a 2,500-character log line become the next chunk's overlap: 2,501 characters against a
    300 budget, a 5,058-character embedded text, and **17 of 640 chunks silently dropped** for
    exceeding the model's context. Quieter damage: the chunk's own meaning is outweighed by its
    predecessor's inside the same vector.
    """
    long_line = "x" * 2500
    units = [unit(1, 1, long_line, "first"), unit(2, 12, body(600, "b"), "second")]
    chunks = packed(units, chunk_size=2600, overlap=300)

    assert len(chunks) == 2, "the fixture must actually split, or there is no overlap"
    assert 0 < len(chunks[1].overlap_prefix) <= 300 + 1  # +1 for the trailing newline
    assert len(chunks[1].embedded_text) <= 2600 + 300 + 1
    assert chunks[1].overlap_prefix.strip("\n") == "x" * 300


def test_a_line_with_no_whitespace_still_gets_an_overlap():
    """Base64 or a minified bundle. Advancing to a token boundary must not consume the whole
    tail and return nothing."""
    units = [unit(1, 1, "A" * 2000, "first"), unit(2, 12, body(600, "b"), "second")]
    chunks = packed(units, chunk_size=2100, overlap=300)
    assert len(chunks) == 2, "the fixture must actually split"
    assert chunks[1].overlap_prefix.strip("\n") == "A" * 300


def test_the_first_chunk_has_nothing_to_carry():
    chunks = packed([unit(1, 30, body(2400, "a")), unit(31, 60, body(2400, "b"))],
                    overlap=300)
    assert chunks[0].overlap_prefix == ""
    assert chunks[0].embedded_text == chunks[0].content


def test_overlap_is_line_aligned():
    """A tail starting mid-token embeds a fragment of an identifier: noise in both the
    dense and the sparse leg."""
    first = "\n".join(f"line{i} = computeSomething({i})" for i in range(40))
    units = [unit(1, 40, first), unit(41, 80, body(2400, "b"))]
    chunks = packed(units, chunk_size=2500, overlap=100)

    prefix = chunks[1].overlap_prefix
    assert prefix.endswith("\n")
    for line in prefix.rstrip("\n").split("\n"):
        assert line in first, f"{line!r} is not a whole line of the previous chunk"


def test_overlap_can_be_switched_off():
    """Whether overlap earns its revector cost is a Phase 3 measurement, so zero has to
    be a real setting rather than a special case."""
    chunks = packed([unit(1, 30, body(2400, "a")), unit(31, 60, body(2400, "b"))],
                    overlap=0)
    assert all(chunk.overlap_prefix == "" for chunk in chunks)
    assert all(chunk.embedded_text == chunk.content for chunk in chunks)


def test_overlap_never_exceeds_its_budget_by_more_than_one_line():
    units = [unit(1, 30, body(2400, "a")), unit(31, 60, body(2400, "b"))]
    prefix = packed(units, chunk_size=2500, overlap=300)[1].overlap_prefix
    assert len(prefix) <= 300 + 41


# -- corpus counters -------------------------------------------------------------------


def test_counters_report_what_the_gate_measures():
    # Explicit budget: this test is about the counters, not the default chunk size, and it
    # silently changed meaning when the default moved.
    counters = PackCounters()
    counters.record(pack("a.go", [unit(1, 15, body(600, "a"))], chunk_size=2500))
    counters.record(pack("b.go", [unit(1, 15, body(1800, "b"))], chunk_size=2500))

    assert counters.files == 2 and counters.chunks == 2
    assert counters.percentile(0.5) > 0
    assert 0.0 <= counters.fraction_under(200) <= 1.0
    assert "p50=" in counters.summary()


def test_an_empty_counter_does_not_divide_by_zero():
    counters = PackCounters()
    assert counters.percentile(0.5) == 0 and counters.fraction_under(200) == 0.0


@pytest.mark.parametrize("size", [200, 800, 2500, 5000])
def test_no_chunk_ever_exceeds_the_configured_budget(size):
    units = [unit(i * 10 + 1, i * 10 + 9, body(700, f"m{i}"), f"f{i}") for i in range(12)]
    for chunk in packed(units, chunk_size=size):
        assert len(chunk) <= size, f"chunk of {len(chunk)} exceeds budget {size}"
