"""Document shapes (spec §4.2-4.6, §6.2), round-trips, and the reserved-word audit.

The audit runs twice: against a fixed list of SQL++ reserved words, and against the live
cluster, the only authority on what this build rejects. The live one skips when no
cluster is up.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cbcodesearch.config import SPARSE_HASH_SPACE, Settings, diff_payloads
from cbcodesearch.store import schema as s

REPO = Path(__file__).resolve().parent.parent


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    return Settings(**kw)


# -- round trips -----------------------------------------------------------------------


def sample_chunk() -> s.Chunk:
    return s.Chunk(
        relative_path="storage/plasma/lss.go",
        start_line=412, end_line=468,
        content="func (s *lssCtx) trim() {}",
        content_hash="9f2c",
        language="go",
        dense_vector=[0.1, 0.2, 0.3],
        sparse_vector=[[7, 4095], [1.5, 0.25]],
    )


ROUND_TRIPS = [
    ("chunk", sample_chunk, s.Chunk),
    ("file", lambda: s.FileManifest(relative_path="a/b.go", file_hash="ab", size=48211,
                                    mtime_ns=1756500000000000000, chunk_ids=["c::1::2"],
                                    fingerprint="cfg:7c1e", generation=12), s.FileManifest),
    ("meta", lambda: s.Meta.from_settings(settings(), "/repo", dimension=768), s.Meta),
    ("stats", lambda: s.Stats(document_count=3, df={"trim": 2}), s.Stats),
    ("sync", lambda: s.SyncState(root_hash="r", tree={"": {"h": "x"}}, file_count=9,
                                 full_hash_counter=3), s.SyncState),
    ("lease", lambda: s.Lease(holder="pid@host:uuid", host="h", pid=42, stage="embedding",
                              files_done=312, files_total=1204), s.Lease),
]


@pytest.mark.parametrize("name, make, cls", ROUND_TRIPS, ids=[r[0] for r in ROUND_TRIPS])
def test_round_trip_through_json(name, make, cls):
    """Through real JSON, not just a dict: Couchbase stores JSON, and a tuple or datetime
    that survives a dict comparison would not survive the wire."""
    original = make()
    document = original.to_document()
    assert document["type"] == name

    decoded = json.loads(json.dumps(document))
    assert decoded == document, "the document must already be JSON-native"

    restored = cls.from_document(decoded)
    assert restored.to_document() == document


def test_timestamps_are_filled_in_and_sortable():
    document = s.Stats().to_document()
    assert document["updatedAt"].endswith("Z")
    assert document["updatedAt"] > "2020-01-01T00:00:00.000Z"


@pytest.mark.parametrize("name, make, cls", ROUND_TRIPS, ids=[r[0] for r in ROUND_TRIPS])
def test_to_document_is_pure(name, make, cls):
    """Timestamps are filled at construction, never inside `to_document()`.

    Serializing a value the object does not hold has two consequences, both seen in a live
    test: the returned object disagrees with what was stored, and two calls produce
    different bytes, so comparing a document to itself finds a difference.
    """
    original = make()
    assert original.to_document() == original.to_document()
    assert cls.from_document(original.to_document()).to_document() == original.to_document()


# -- only chunks carry vectors ---------------------------------------------------------


def test_vectors_appear_on_chunks_and_nowhere_else():
    """The BHIVE indexes cover exactly the documents that have the fields, so a vector on a
    system document would silently pull it into the index."""
    chunk = sample_chunk().to_document()
    assert all(field in chunk for field in s.VECTOR_FIELDS)

    for name, make, _ in ROUND_TRIPS:
        if name == "chunk":
            continue
        document = make().to_document()
        for field in s.VECTOR_FIELDS:
            assert field not in document, f"{name} document carries {field}"


def test_a_chunk_without_vectors_omits_the_fields_entirely():
    """A null vector field is not an absent one: it would make the document a candidate
    for the index with nothing to index."""
    document = s.Chunk(relative_path="a.go", start_line=1, end_line=2, content="x",
                       content_hash="h", language="go").to_document()
    for field in s.VECTOR_FIELDS:
        assert field not in document


# -- P-INV-11: the uint16 vocabulary ---------------------------------------------------


def test_sparse_index_above_the_vocabulary_is_refused():
    """Exceeding 65,536 panics the indexer (a server crash, not a rejected write), so it
    has to fail before anything is sent."""
    with pytest.raises(ValueError, match="uint16"):
        s.Chunk(relative_path="a.go", start_line=1, end_line=2, content="x",
                content_hash="h", language="go",
                sparse_vector=[[SPARSE_HASH_SPACE], [1.0]])

    ok = s.Chunk(relative_path="a.go", start_line=1, end_line=2, content="x",
                 content_hash="h", language="go",
                 sparse_vector=[[SPARSE_HASH_SPACE - 1], [1.0]])
    assert ok.sparse_vector == [[65535], [1.0]]


@pytest.mark.parametrize("bad", [
    [[1, 2], [1.0]],          # length mismatch
    [[1]],                    # not a pair
    [[-1], [1.0]],            # negative index
    "not a vector",
])
def test_malformed_sparse_vectors_are_refused(bad):
    with pytest.raises(ValueError):
        s.validate_sparse_vector(bad)


# -- P11 occurrences, P10 retag --------------------------------------------------------


def test_occurrences_defaults_to_the_primary_span():
    chunk = sample_chunk()
    assert chunk.occurrences == [[412, 468]]


def test_repeated_identical_content_records_every_span():
    """P11: identical content collapses to ONE document; the other places it appears are
    recorded rather than lost."""
    chunk = s.Chunk(relative_path="gen.go", start_line=10, end_line=12, content="x",
                    content_hash="h", language="go",
                    occurrences=[[10, 12], [40, 42], [77, 79]])
    assert chunk.to_document()["occurrences"] == [[10, 12], [40, 42], [77, 79]]


def test_occurrences_must_start_with_the_primary_span():
    """Otherwise a search result's headline span is not among the places it occurs."""
    with pytest.raises(ValueError, match="primary span"):
        s.Chunk(relative_path="a.go", start_line=10, end_line=12, content="x",
                content_hash="h", language="go", occurrences=[[40, 42], [10, 12]])


def test_retag_moves_the_span_without_touching_identity():
    """P10: a chunk that moved must not be re-embedded or re-keyed; only its display
    metadata changes, which is why retag is a sub-document write."""
    before = sample_chunk()
    after = before.retagged(500, 556)

    assert (after.start_line, after.end_line) == (500, 556)
    assert after.occurrences == [[500, 556]]
    assert after.content == before.content
    assert after.content_hash == before.content_hash
    assert after.dense_vector == before.dense_vector

    changed = {k for k in after.to_document()
               if after.to_document()[k] != before.to_document()[k]}
    assert changed <= set(s.RETAG_FIELDS) | {"indexedAt"}


def test_file_extension_is_derived_when_absent():
    assert sample_chunk().file_extension == ".go"
    assert s.Chunk(relative_path="Makefile", start_line=1, end_line=1, content="x",
                   content_hash="h", language="make").file_extension == ""


# -- meta and the fingerprint (P4) -----------------------------------------------------


def test_meta_carries_the_fingerprint_of_its_own_payload():
    meta = s.Meta.from_settings(settings(), "/repo", dimension=768)
    assert meta.fingerprint == settings().fingerprint(768)
    assert meta.schema_version == s.SCHEMA_VERSION


def test_meta_payload_diffs_against_a_live_config():
    """The stored document has to be comparable to a running server's settings, or P4
    cannot name the differing field."""
    recorded = s.Meta.from_settings(settings(), "/repo", dimension=768)
    mine = settings(chunk_size=1000).meta_payload(768)
    assert diff_payloads(mine, recorded.comparability_payload()) == [
        ("chunking.chunkSize", 1000, 2500)]


# -- stats folding (P13) ---------------------------------------------------------------


def test_fold_composes_so_a_cas_loser_can_retry():
    """The CAS loop re-reads the winner's document and folds the same delta onto it, so
    concurrent writers compose instead of clobbering."""
    base = s.Stats(document_count=10, df={"trim": 5, "lss": 2})
    folded = base.fold(3, {"trim": 1, "new": 4})
    assert folded.document_count == 13
    assert folded.df == {"trim": 6, "lss": 2, "new": 4}
    assert base.df == {"trim": 5, "lss": 2}, "fold must not mutate its input"


def test_fold_removes_terms_that_reach_zero_and_never_goes_negative():
    """Deletions decrement; drift from a lost CAS must not leave negative counts, which
    would corrupt IDF far more visibly than a missing term."""
    folded = s.Stats(document_count=1, df={"gone": 1}).fold(-5, {"gone": -3})
    assert folded.document_count == 0
    assert folded.df == {}


# -- P-INV-10: reserved words ----------------------------------------------------------

#: SQL++ reserved words that could plausibly appear as a field name in this data model.
#: Measured on the live build (8.5.0-enterprise), not recited: each was projected
#: unbackticked and rejected. Notably `type` and `user` are NOT reserved, though they look
#: like they should be; every document here carries `type`.
#: `test_reserved_word_audit_against_the_live_cluster` re-derives this set and fails if
#: the build's answer changes.
SQLPP_RESERVED = {
    "bucket", "cluster", "collection", "groups", "hash", "index", "keyspace",
    "language", "namespace", "role", "scope", "value", "values", "window",
}


def test_every_reserved_field_we_write_is_declared():
    """P-INV-10. `language` is kept as a name on purpose (renaming it would make every
    stored document read oddly forever), so it must be declared, and the query builders
    backtick what is declared. This catches a new reserved field name arriving undeclared."""
    written = s.document_field_names()
    reserved_in_use = written & SQLPP_RESERVED

    undeclared = reserved_in_use - s.RESERVED_FIELDS
    assert undeclared == set(), (
        f"these field names are SQL++ reserved words but are not in RESERVED_FIELDS: "
        f"{sorted(undeclared)}")

    assert s.RESERVED_FIELDS <= written, "RESERVED_FIELDS lists a field nobody writes"


def test_the_known_traps_are_not_used_as_field_names():
    """`bucket`, `groups` and `hash` are the other three P-INV-10 names. Nothing forces us
    to use them, so we do not (`fileHash` rather than `hash`, and so on)."""
    written = s.document_field_names()
    assert written & {"bucket", "groups", "hash"} == set()


async def test_reserved_word_audit_against_the_live_cluster():
    """The only authority on what this build rejects is this build.

    Each field name is projected in a statement; a reserved word fails to parse unless
    backticked. Asserts both halves: unbackticked reserved names fail, and every name we
    write is safe once backticked.
    """
    env_file = REPO / ".env.local"
    if not env_file.is_file():
        pytest.skip("no .env.local with local settings")

    from cbcodesearch.config import load_settings
    from cbcodesearch.doctor import ClusterProbe

    probe = ClusterProbe(load_settings(env_file=env_file))
    try:
        await probe.open()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cluster not reachable: {type(exc).__name__}")

    try:
        # 1. Backticked, every field name we write parses and returns.
        for name in sorted(s.document_field_names()):
            outcome = await probe.query(f'SELECT RAW d.`{name}` FROM [{{"{name}": 1}}] AS d')
            assert outcome.ok, f"`{name}` failed even backticked: {outcome.message}"
            assert outcome.rows == [1]

        # 2. Unbackticked, the declared reserved names really are rejected; otherwise
        #    RESERVED_FIELDS would be cargo cult.
        for name in sorted(s.RESERVED_FIELDS):
            outcome = await probe.query(f'SELECT RAW {name} FROM [{{"{name}": 1}}] AS d')
            assert not outcome.ok, f"{name} parsed unbackticked; is it still reserved?"

        # 3. The names chosen instead are fine unbackticked, which is why they were chosen.
        for name in ("fileHash", "relativePath", "contentHash", "chunkIds", "type"):
            outcome = await probe.query(f'SELECT RAW d.{name} FROM [{{"{name}": 1}}] AS d')
            assert outcome.ok, f"{name} is not safe unbackticked: {outcome.message}"

        # 4. The offline list must still match this build, or the deterministic test above
        #    audits a fiction.
        measured = set()
        for name in sorted(SQLPP_RESERVED | {"type", "user", "content", "name", "size"}):
            outcome = await probe.query(f'SELECT RAW d.{name} FROM [{{"{name}": 1}}] AS d')
            if not outcome.ok:
                measured.add(name)
        assert measured == SQLPP_RESERVED, (
            f"this build's reserved words have drifted from the recorded list: "
            f"newly reserved {sorted(measured - SQLPP_RESERVED)}, "
            f"no longer reserved {sorted(SQLPP_RESERVED - measured)}")
    finally:
        await probe.close()
