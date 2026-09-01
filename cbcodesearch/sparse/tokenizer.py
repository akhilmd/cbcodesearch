"""Code-aware tokenizer for the sparse leg. [P-INV-16, spec §5.1]

The dense and sparse legs want opposite things from the same text. The dense model was
trained on code as people write it, so it gets the text verbatim (P-INV-16, "code-naive
dense input"). BM25 matches literal terms, so `parseConfig` must be findable by someone
who typed "parse config" and *also* by someone who typed the symbol.

Hence the central rule: **an identifier contributes both its intact form and its parts.**
`parseConfig` yields `parseconfig`, `parse`, `config`. Parts alone would lose exact-symbol
search, the one thing the sparse leg is unambiguously better at; the intact form alone
would make it a glorified grep.

Every rule below decides what a term *is*, so all of them are part of the encoding rather
than tuning: two chunks are only comparable if the same rules produced their vectors.
Changing any rule means bumping `SPARSE_TOKENIZER_VERSION` in `config` and re-indexing,
which is the reason each rule is argued for here instead of adjusted later.

The rules:

- **Words are `[A-Za-z0-9_]+`.** Everything else separates, so `write-ahead` is two words
  and punctuation vanishes. Non-ASCII separates too: an identifier in another script does
  not tokenize, and the dense leg covers those.
- **Underscore is *inside* the identifier, not a separator.** `plasma_dump` is one
  identifier: intact `plasmadump`, parts `plasma` and `dump`. Treating `_` as punctuation
  would lose the intact form, leaving snake_case languages searchable only by fragment.
- **Digits belong to the segment they sit in.** `int64` is one token, never `int` + `64`;
  so are `10d` and `page1to5`. Splitting them would lose the type name and mint a bare
  `64` that every unrelated numeric literal also produces. But a digit run *does* close an
  uppercase acronym, so `S3Client` gives `s3` + `client` and `AES256GCM` gives `aes256` +
  `gcm`, because those really are two words and `client` has to be findable.
- **Splitting is two passes, and the second is the acronym pass.** A naive lower->upper
  split turns `HTTPServer` into `h`, `t`, `t`, `p`, `server`. The second pass cuts an
  uppercase run before its last capital when a lowercase follows, giving `http` + `server`.
- **Tokens shorter than two characters are dropped**, intact forms included. In Go most
  single letters are receiver names (`s`, `t`, `w`) appearing in nearly every chunk of a
  file: pure BM25 noise at maximum document frequency. Keeping them is not free either,
  since they inflate `dl` for every chunk and can occupy dimensions in a query capped at
  ten (P-INV-22).
- **No stopwords and no stemming.** `the`, `is`, `how` and `with` survive in documents and
  queries alike. IDF already discounts a term that appears everywhere (P-INV-15); a
  stopword list would do the same job worse and silently break a query made mostly of
  common words.

Order and duplicates are preserved: this is a token *stream*, not a set, because BM25's
`tf` is a count. Deduplicating here would silently flatten every term frequency to 1.

**Document side and query side are the same function**, deliberately: a term that
tokenizes one way in a document and another way in a query cannot match, and nothing in
the pipeline would report it.
"""

from __future__ import annotations

import re

#: What counts as one word. Underscore is included deliberately (see the module docstring);
#: everything outside this class (punctuation, whitespace, non-ASCII) separates.
WORD = re.compile(r"[A-Za-z0-9_]+")

#: Pass 1: a lowercase letter or digit followed by a capital starts a new part.
#: `parseConfig` -> `parse Config`, `keyRegistryV2` -> `key Registry V2`.
LOWER_TO_UPPER = re.compile(r"([a-z0-9])([A-Z])")

#: Pass 2: the acronym rule. In a run of capitals followed by a capital+lowercase, the last
#: capital begins the next word: `HTTPServer` -> `HTTP Server`. Without this pass, pass 1
#: leaves `HTTPServer` whole; pass 1 applied character-wise would instead shatter it into
#: single letters. Both failures are silent: the term just never matches.
ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")

#: Below this, a token is noise rather than signal. See the docstring: single letters are
#: overwhelmingly receiver names and loop variables, present in almost every chunk.
MIN_TOKEN_LENGTH = 2


def split_identifier(word: str) -> list[str]:
    """The parts of one identifier, in source order, before length filtering.

    Case is preserved here so the caller can see what the split decided; `tokenize`
    lowercases. Underscores become boundaries, which is why `_` must be stripped
    separately for the intact form rather than reusing this.
    """
    spaced = ACRONYM_BOUNDARY.sub(r"\1 \2", LOWER_TO_UPPER.sub(r"\1 \2", word.replace("_", " ")))
    return spaced.split()


def intact_form(word: str) -> str:
    """The whole identifier as one term: lowercased, underscores removed.

    `plasma_dump` and `plasmaDump` therefore land on the same term, which is the point:
    the same concept spelled two ways should not be two vocabulary entries.
    """
    return word.replace("_", "").lower()


def tokenize(text: str) -> list[str]:
    """The ordered token stream for `text`, document side or query side.

    Each identifier contributes its intact form and, when it actually splits, its parts.
    A word that does not split (`duration`, `int64`) contributes one token, not two
    identical ones; otherwise every unsplittable term would carry double the frequency of
    a split one, a silent thumb on the BM25 scale.
    """
    tokens: list[str] = []
    for match in WORD.finditer(text):
        word = match.group()
        intact = intact_form(word)
        if len(intact) >= MIN_TOKEN_LENGTH:
            tokens.append(intact)
        parts = split_identifier(word)
        if len(parts) > 1:
            tokens.extend(part.lower() for part in parts if len(part) >= MIN_TOKEN_LENGTH)
    return tokens
