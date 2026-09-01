"""The code-aware sparse tokenizer (P-INV-16).

Each test states one rule on an example small enough to argue about. That is how a reader
learns what the tokenizer does, and it is what catches a rule being changed by accident,
which matters because every rule is part of the encoding: change one and stored vectors
stop being comparable.

The rules interact, so the identifiers where two of them meet (`AES256GCM`, `aHTTPb`) get
their own cases rather than being left implied by the parametrised list.
"""

from __future__ import annotations

import pytest

from cbcodesearch.sparse.tokenizer import (
    MIN_TOKEN_LENGTH,
    intact_form,
    split_identifier,
    tokenize,
)


# -- the central rule --------------------------------------------------------------------


def test_an_identifier_yields_its_intact_form_and_its_parts():
    """P-INV-16. Parts alone lose exact-symbol search, the one thing the sparse leg is
    unambiguously better at than the dense one. The intact form alone makes it a grep."""
    assert tokenize("parseConfig") == ["parseconfig", "parse", "config"]


def test_a_word_that_does_not_split_is_emitted_once():
    """Not twice. An unsplittable term counting double would quietly outweigh a split one
    of the same true frequency in every BM25 score."""
    assert tokenize("duration") == ["duration"]
    assert tokenize("int64") == ["int64"]


def test_the_stream_keeps_order_and_duplicates():
    """`tf` is a count, so this is a stream and not a set. Deduplicating here would flatten
    every term frequency to 1 and there would be no visible error."""
    assert tokenize("total total disk") == ["total", "total", "disk"]


# -- splitting rules ---------------------------------------------------------------------


@pytest.mark.parametrize("identifier, expected", [
    ("parseConfig", ["parse", "Config"]),
    ("UsageStats", ["Usage", "Stats"]),
    ("lastMeasureTime", ["last", "Measure", "Time"]),
    # snake_case: the underscore is a boundary for the parts...
    ("plasma_dump", ["plasma", "dump"]),
    ("SCREAMING_SNAKE_CASE", ["SCREAMING", "SNAKE", "CASE"]),
    # ...the acronym pass: without it `HTTPServer` never yields `server`
    ("HTTPServer", ["HTTP", "Server"]),
    ("parseHTTPResponse", ["parse", "HTTP", "Response"]),
    # digits stay with their segment
    ("int64", ["int64"]),
    ("page1to5", ["page1to5"]),
    ("10d", ["10d"]),
    # ...but a digit run still closes an uppercase acronym
    ("S3Client", ["S3", "Client"]),
    ("AES256GCM", ["AES256", "GCM"]),
    ("keyRegistryV2", ["key", "Registry", "V2"]),
])
def test_split_identifier(identifier, expected):
    assert split_identifier(identifier) == expected


def test_underscores_vanish_from_the_intact_form():
    """So `plasma_dump` and `plasmaDump` land on one vocabulary entry rather than two."""
    assert intact_form("plasma_dump") == "plasmadump"
    assert intact_form("plasmaDump") == "plasmadump"
    assert tokenize("plasma_dump") == ["plasmadump", "plasma", "dump"]


def test_the_acronym_pass_is_load_bearing():
    """A lower->upper split alone leaves `HTTPServer` whole, so a search for "server"
    misses it. Stated separately from the parametrised case because this is the reason the
    splitter has a second pass at all."""
    assert "server" in tokenize("HTTPServer")
    assert "http" in tokenize("HTTPServer")


def test_a_digit_run_closes_an_acronym_but_does_not_split_a_word():
    """The two digit rules pull in opposite directions and meet inside one identifier."""
    assert tokenize("AES256GCM") == ["aes256gcm", "aes256", "gcm"]
    assert tokenize("int64") == ["int64"]


# -- filtering ---------------------------------------------------------------------------


def test_single_characters_are_dropped_everywhere():
    """Go receiver names (`s`, `t`, `w`) appear in nearly every chunk of a file, so as BM25
    terms they are noise at maximum document frequency. Keeping them would also lengthen
    every chunk's token stream, which `b` normalizes against, and let a single letter take
    one of a query's ten dimensions."""
    assert tokenize("func (s *Store) f(t int) {}") == ["func", "store", "int"]
    assert tokenize("gCleanerAutoTuner") == ["gcleanerautotuner", "cleaner", "auto", "tuner"]


def test_the_minimum_applies_to_the_intact_form_too():
    assert MIN_TOKEN_LENGTH == 2
    assert tokenize("x") == []
    assert tokenize("_x_") == []  # intact form is one character once `_` is removed


def test_nothing_is_stopworded_or_stemmed():
    """IDF already discounts a term that is everywhere (P-INV-15). A stopword list would be
    a second, cruder mechanism doing that job worse, and it would gut a query made mostly
    of common words."""
    assert tokenize("how are the tombstones purged") == [
        "how", "are", "the", "tombstones", "purged"]
    assert tokenize("purged purges purge") == ["purged", "purges", "purge"]


def test_punctuation_separates_and_disappears():
    assert tokenize("write-ahead") == ["write", "ahead"]
    assert tokenize("a.b(c)[d]{e}") == []
    assert tokenize("store.Compact()") == ["store", "compact"]


def test_non_ascii_separates():
    """Documented consequence, not an accident: an identifier in another script does not
    tokenize, and the dense leg is what covers it."""
    assert tokenize("caféBar") == ["caf", "bar"]
    assert tokenize("变量名") == []


def test_empty_and_blank_text():
    assert tokenize("") == []
    assert tokenize("   \n\t  ") == []


# -- hazards the plan names --------------------------------------------------------------


def test_inherited_object_keys_are_ordinary_terms():
    """The `constructor` bug class (plan §10). In a language where a term dictionary is a
    plain object, a term named `constructor` or `toString` collides with an inherited
    member and reads back as a function instead of a count. A Python dict's keys are not
    attribute lookups, so the bug cannot occur here, but the terms still have to tokenize
    and count like any other, and `__proto__` in particular goes through the underscore
    rule rather than surviving verbatim."""
    assert tokenize("constructor") == ["constructor"]
    assert tokenize("toString") == ["tostring", "to", "string"]
    assert tokenize("__proto__") == ["proto"]
    assert tokenize("hasOwnProperty") == ["hasownproperty", "has", "own", "property"]

    counts: dict[str, int] = {}
    for term in tokenize("constructor constructor __proto__ toString"):
        counts[term] = counts.get(term, 0) + 1
    assert counts["constructor"] == 2
    assert counts["proto"] == 1


def test_acronym_runs_of_every_shape():
    assert tokenize("IOError") == ["ioerror", "io", "error"]
    assert tokenize("HTTP") == ["http"]
    assert tokenize("parseXMLToJSON") == ["parsexmltojson", "parse", "xml", "to", "json"]


def test_a_capital_run_followed_by_a_lowercase_splits_before_its_last_capital():
    """A known quirk of the two-pass rule, recorded rather than fixed.

    The acronym pass assumes a capital run ending in capital+lowercase is an acronym
    followed by a word, which is right for `HTTPServer` and wrong for `aHTTPb`: the
    trailing `b` makes it cut `HTT` + `Pb`. It only bites when a lowercase letter directly
    follows an acronym without starting a real word, which is vanishingly rare in code.

    Making it cleverer would change what every stored vector means, for a case no real
    identifier hits. The intact form still matches regardless.
    """
    assert tokenize("aHTTPb") == ["ahttpb", "htt", "pb"]


def test_the_tokenizer_is_a_pure_function():
    text = "func (s *Store) parseHTTPConfig(v2 int64) error"
    assert tokenize(text) == tokenize(text)
