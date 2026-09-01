"""Key construction and path normalization (spec §4.1, P1, P2, §8.8).

At 64 bits collisions do not happen, so their absence proves nothing. The collision test
narrows the hash until they do happen and asserts what goes wrong; that is what P1 decides.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from cbcodesearch.store import keys as k

# -- identity (P2) ---------------------------------------------------------------------


def test_chunk_identity_is_path_and_content_only():
    a = k.chunk_key("pkg/lss.go", "func Trim() {}")
    assert a == k.chunk_key("pkg/lss.go", "func Trim() {}")
    assert a != k.chunk_key("pkg/other.go", "func Trim() {}")   # path matters
    assert a != k.chunk_key("pkg/lss.go", "func Trim()  {}")    # content matters


def test_line_numbers_cannot_enter_identity():
    """An edit at the top of a file must be a no-op for every chunk below it (P2), which
    only holds if position is nowhere in the key."""
    content = "func Trim() {}"
    assert k.chunk_key("a.go", content) == k.chunk_key("a.go", content)


def test_path_and_content_cannot_be_confused():
    """Without a separator ('ab', 'c') and ('a', 'bc') hash identically, so a file could be
    crafted to occupy another file's key."""
    assert k.chunk_hash("ab", "c") != k.chunk_hash("a", "bc")


def test_key_shapes():
    assert k.file_key("a/b.go").startswith("f::")
    assert k.chunk_key("a/b.go", "x").startswith("c::")
    assert k.chunk_key("a/b.go", "x").startswith(k.chunk_key_prefix("a/b.go"))
    assert k.chunk_key("a/b.go", "x").count("::") == 2
    assert k.collection_name("/tmp").startswith("code_")


def test_keys_stay_far_inside_the_couchbase_limit():
    """A long path must not make a long key: the hash is the whole point."""
    long_path = "/".join(["a-very-long-directory-name"] * 40) + "/file.go"
    for key in (k.file_key(long_path), k.chunk_key(long_path, "x" * 100_000)):
        assert len(key.encode()) < 60, key
        assert len(key.encode()) < k.MAX_KEY_BYTES


def test_system_keys_are_recognisable():
    for key in (k.META_KEY, k.STATS_KEY, k.SYNC_KEY, k.SYNC_LEASE_KEY, k.DDL_LEASE_KEY):
        assert k.is_system_key(key)
    assert not k.is_system_key(k.file_key("a.go"))
    assert not k.is_system_key(k.chunk_key("a.go", "x"))


# -- normalization (§8.8) --------------------------------------------------------------


def test_nfd_and_nfc_paths_hash_identically():
    """macOS hands back NFD, a Linux checkout NFC. Without normalization the same file is
    stored twice when two machines share one cluster."""
    nfc_name = unicodedata.normalize("NFC", "café/naïve.go")
    nfd_name = unicodedata.normalize("NFD", "café/naïve.go")
    assert nfc_name != nfd_name  # genuinely different byte sequences
    assert k.path_hash(nfc_name) == k.path_hash(nfd_name)
    assert k.chunk_hash(nfc_name, "x") == k.chunk_hash(nfd_name, "x")
    assert k.file_key(nfc_name) == k.file_key(nfd_name)


def test_case_is_preserved_and_significant():
    """Keys must not case-fold, or identity would depend on which machine wrote it. Not
    storing one file under two spellings is the walker's job."""
    assert k.path_hash("Foo.go") != k.path_hash("foo.go")


def test_relative_path_is_posix_nfc_and_root_relative(tmp_path):
    (tmp_path / "pkg").mkdir()
    target = tmp_path / "pkg" / "lss.go"
    target.write_text("x")
    assert k.relative_path(tmp_path, target) == "pkg/lss.go"
    assert k.relative_path(tmp_path, "pkg/lss.go") == "pkg/lss.go"
    assert k.relative_path(tmp_path, "./pkg/../pkg/lss.go") == "pkg/lss.go"


def test_paths_outside_the_root_are_refused(tmp_path):
    outside = tmp_path.parent / "elsewhere.go"
    with pytest.raises(ValueError, match="outside"):
        k.relative_path(tmp_path, outside)
    with pytest.raises(ValueError, match="outside"):
        k.relative_path(tmp_path, "../elsewhere.go")
    with pytest.raises(ValueError):
        k.relative_path(tmp_path, tmp_path)  # the root is not a file


def test_symlinked_paths_resolve_into_the_root(tmp_path):
    """A symlink inside the tree pointing at a file inside the tree is that file."""
    real = tmp_path / "real.go"
    real.write_text("x")
    link = tmp_path / "link.go"
    link.symlink_to(real)
    assert k.relative_path(tmp_path, link) == "real.go"


def test_symlink_escaping_the_root_is_refused(tmp_path):
    """Otherwise its chunks land under this collection's keys, where the walker never
    scans them again."""
    outside_dir = tmp_path.parent / "outside_root"
    outside_dir.mkdir(exist_ok=True)
    target = outside_dir / "secret.go"
    target.write_text("x")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.go").symlink_to(target)
    with pytest.raises(ValueError, match="outside"):
        k.relative_path(root, root / "link.go")


def test_collection_name_is_stable_across_spellings_of_one_root(tmp_path):
    real = tmp_path / "repo"
    real.mkdir()
    link = tmp_path / "repo-link"
    link.symlink_to(real)
    canonical = k.collection_name(real)
    assert k.collection_name(link) == canonical
    assert k.collection_name(str(real) + "/") == canonical
    assert k.collection_name(str(real) + "/./") == canonical


def test_different_roots_get_different_collections(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert k.collection_name(tmp_path / "a") != k.collection_name(tmp_path / "b")


# -- collection identity is (machine, physical codebase) --------------------------------


def test_a_full_copy_elsewhere_is_a_different_codebase(tmp_path):
    """The user's model: each physical codebase on the filesystem is its own collection, so
    a second checkout or a copy is indexed separately rather than fighting over one."""
    import shutil

    original = tmp_path / "repo"
    (original / "pkg").mkdir(parents=True)
    (original / "pkg" / "a.go").write_text("package pkg\n")
    copy = tmp_path / "elsewhere" / "repo"
    copy.parent.mkdir()
    shutil.copytree(original, copy)

    assert k.collection_name(original) != k.collection_name(copy)


def test_every_session_on_one_tree_shares_one_collection(tmp_path):
    """Many Claude Code windows, many MCP servers, one physical codebase: they must all
    land on the same collection, which is what the concurrency design assumes."""
    (tmp_path / "repo").mkdir()
    names = {k.collection_name(spelling) for spelling in (
        tmp_path / "repo",
        str(tmp_path / "repo") + "/",
        str(tmp_path / "repo") + "/./",
        Path(str(tmp_path / "repo")),
    )}
    assert len(names) == 1


def test_two_machines_never_share_a_collection(tmp_path):
    """A path is only unique within one filesystem. Two laptops with the same absolute
    path, pointed at one cluster, would otherwise collapse into one collection and their
    syncs would delete each other's chunks on every pass (user decision, 2026-09-01)."""
    (tmp_path / "repo").mkdir()
    here = k.collection_name(tmp_path / "repo")
    there = k.collection_name(tmp_path / "repo", machine="some-other-machine")
    assert here != there


def test_machine_identity_is_stable_within_a_process():
    """It is read once and cached: a value that changed mid-run would move the collection
    under a live sync."""
    assert k.machine_identity() == k.machine_identity()
    assert k.machine_identity()


def test_machine_identity_prefers_a_stable_id_over_the_hostname():
    """Hostnames move (renaming a Mac, a DHCP/VPN change). If identity followed the
    hostname, that would silently orphan the whole index and re-embed from scratch, with no
    error to explain it. Prefer /etc/machine-id or the hardware UUID."""
    import platform
    import socket

    identity = k.machine_identity()
    stable_source_available = (
        Path("/etc/machine-id").is_file() or platform.system() == "Darwin")
    if stable_source_available:
        assert identity != socket.gethostname(), (
            "a stable machine identifier was available but the hostname was used")


# -- P1: what a path-hash collision actually costs --------------------------------------


def find_colliding_paths(hex_len: int, limit: int = 500_000) -> tuple[str, str]:
    """Two distinct paths sharing a `ph` of `hex_len` hex digits."""
    seen: dict[str, str] = {}
    for i in range(limit):
        path = f"pkg/file{i}.go"
        digest = k.path_hash(path, hex_len=hex_len)
        if digest in seen and seen[digest] != path:
            return seen[digest], path
        seen[digest] = path
    raise AssertionError(f"no collision within {limit} paths at {hex_len} hex")


def test_a_path_hash_collision_merges_two_files_prefix_scans():
    """P1's failure mode, demonstrated at a width where it happens.

    The per-file prefix scan is the authority on what a file owns (P3). When two paths
    share `ph`, one file's scan returns the other's chunks and the reconcile diff deletes
    them as no longer belonging to the file being synced. Silent data loss; the reason 8
    hex was not enough.
    """
    narrow = 4  # 16 bits
    a, b = find_colliding_paths(narrow)

    assert k.chunk_key_prefix(a, hex_len=narrow) == k.chunk_key_prefix(b, hex_len=narrow)
    assert k.file_key(a, hex_len=narrow) == k.file_key(b, hex_len=narrow), (
        "the two files also share one manifest document")

    # The chunk keys themselves still differ, because the full path is inside the chunk
    # hash; so the damage is not overwriting, it is a scan that cannot tell them apart.
    assert k.chunk_key(a, "x", hex_len=narrow) != k.chunk_key(b, "x", hex_len=narrow)

    # At the shipped width the same two paths are unrelated.
    assert k.chunk_key_prefix(a) != k.chunk_key_prefix(b)
    assert k.file_key(a) != k.file_key(b)


def test_the_shipped_width_is_64_bits():
    """P1. A regression here is silent data loss at monorepo scale, so the number is
    asserted rather than assumed."""
    assert k.HASH_HEX == 16
    assert len(k.path_hash("a.go")) == 16
    assert len(k.chunk_hash("a.go", "x")) == 16


def test_no_collision_at_the_shipped_width_over_a_monorepo_sized_corpus():
    """~102k paths is the measured size of a large monorepo. The corpus is deterministic, so
    this is a regression test on the shipped width, not a probabilistic one."""
    digests = {k.path_hash(f"pkg/dir{i // 100}/file{i}.go") for i in range(102_000)}
    assert len(digests) == 102_000


def test_p1_rests_on_the_birthday_bound_not_on_a_lucky_corpus():
    """P1's justification is arithmetic, and the arithmetic is what gets asserted.

    A 32-bit hash over 102k paths collides with ~70% probability, so a corpus that does
    NOT collide is an ordinary outcome, one time in three (the 102k corpus above has no
    32-bit collision at all). "We ran it on a big repo and nothing broke" was therefore
    never evidence that 8 hex was safe; the width was raised on the bound, not on a trial.
    """
    import math

    def collision_probability(n: int, bits: int) -> float:
        return 1.0 - math.exp(-(n * n) / (2 * 2**bits))

    assert 0.68 < collision_probability(102_000, 32) < 0.72     # 8 hex
    # P1 cites the 50% bound "near 77k": it crosses at ~77,163 (1.1774 * sqrt(2^32)).
    assert 0.49 < collision_probability(77_000, 32) < 0.51
    assert collision_probability(78_000, 32) > 0.5
    assert collision_probability(102_000, 64) < 1e-9            # 16 hex: a non-event

    # At a width where the bound predicts near-certainty, it does happen.
    assert collision_probability(1_000, 16) > 0.99
    narrow = {k.path_hash(f"pkg/file{i}.go", hex_len=4) for i in range(1_000)}
    assert len(narrow) < 1_000
