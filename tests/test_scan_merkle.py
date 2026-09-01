"""The Merkle tree and the sync diff (spec §5.1 stage 2, §4.6, step 6.2).

These tests are about I/O avoided as much as answers produced: a diff that returns the
right file list while reading every byte of the corpus has failed at this module's one job.
So most of them count `hashed`.

The last test is the step's gate: replay real commits of a real repository and require the
diff to agree with `git diff --name-status`, file for file. A subtly wrong tree looks
plausible on synthetic fixtures; it does not survive 40 commits of somebody else's C++.
"""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import pytest

from cbcodesearch.scan.merkle import (
    EMPTY_HASH,
    FileEntry,
    build,
    diff,
    due_for_full_hash,
    from_documents,
    hash_file,
    next_counter,
    spill_keys,
    to_documents,
)
from cbcodesearch.scan.walk import ScannedFile


class CountingHasher:
    """`hash_file`, but it says how often it was called."""

    def __init__(self):
        self.paths: list[Path] = []

    def __call__(self, path: Path) -> str:
        self.paths.append(path)
        return hash_file(path)


def write(root: Path, files: dict[str, str]) -> list[ScannedFile]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return scan_of(root)


def scan_of(root: Path) -> list[ScannedFile]:
    out = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            out.append(ScannedFile(relative_path=str(path.relative_to(root)),
                                   size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return out


def touch(path: Path, mtime_ns: int) -> None:
    path.touch()
    import os
    os.utime(path, ns=(mtime_ns, mtime_ns))


# -- the tree ---------------------------------------------------------------------------


def entry(content_hash: str, size: int = 1, mtime_ns: int = 1) -> FileEntry:
    return FileEntry(size=size, mtime_ns=mtime_ns, content_hash=content_hash)


def test_an_empty_corpus_has_a_stable_root():
    assert build({}).root_hash == EMPTY_HASH
    assert build({}).file_count == 0


def test_the_root_changes_when_a_files_content_changes():
    before = build({"a/b.go": entry("h1")})
    after = build({"a/b.go": entry("h2")})
    assert before.root_hash != after.root_hash


def test_the_root_does_not_change_when_only_the_timestamp_changes():
    """The refinement of §5.1's sketch: with mtime in the hash, every `git checkout`
    would present as a corpus-wide change to everything downstream."""
    before = build({"a/b.go": entry("h1", mtime_ns=1)})
    after = build({"a/b.go": entry("h1", mtime_ns=999)})
    assert before.root_hash == after.root_hash


def test_the_root_changes_when_a_file_moves_between_directories():
    assert build({"a/b.go": entry("h1")}).root_hash != \
        build({"c/b.go": entry("h1")}).root_hash


def test_directory_nodes_carry_their_children():
    tree = build({"a/b/c.go": entry("h1"), "a/d.go": entry("h2"), "top.go": entry("h3")})
    assert set(tree.nodes) == {"", "a", "a/b"}
    assert set(tree.nodes[""].files) == {"top.go"}
    assert set(tree.nodes[""].dirs) == {"a"}
    assert tree.nodes["a"].dirs == {"b": tree.nodes["a/b"].hash}
    assert tree.file_count == 3


def test_entries_round_trip_through_the_tree():
    entries = {"a/b/c.go": entry("h1"), "top.go": entry("h2")}
    assert build(entries).entries() == entries


def test_a_subtree_hash_is_independent_of_the_rest_of_the_corpus():
    """What makes descending to the differing subtree possible at all."""
    one = build({"a/b.go": entry("h1"), "z/other.go": entry("h9")})
    two = build({"a/b.go": entry("h1"), "z/other.go": entry("changed")})
    assert one.nodes["a"].hash == two.nodes["a"].hash
    assert one.nodes["z"].hash != two.nodes["z"].hash
    assert one.root_hash != two.root_hash


# -- the diff ---------------------------------------------------------------------------


def test_a_first_sync_hashes_everything_and_reports_it_all_added(tmp_path):
    scanned = write(tmp_path, {"a.go": "package a", "sub/b.go": "package b"})
    hasher = CountingHasher()

    result = diff(tmp_path, scanned, None, hasher=hasher)
    assert result.added == ("a.go", "sub/b.go")
    assert result.hashed == 2 and len(hasher.paths) == 2
    assert not result.empty


def test_an_unchanged_corpus_reads_no_file_bytes(tmp_path):
    """The point of the module: the common case on a five-minute timer is that nothing
    changed, and it must cost no I/O beyond the stat the scan already did."""
    scanned = write(tmp_path, {"a.go": "package a", "sub/b.go": "package b"})
    first = diff(tmp_path, scanned, None)
    hasher = CountingHasher()

    second = diff(tmp_path, scan_of(tmp_path), first.tree, hasher=hasher)
    assert second.empty
    assert second.hashed == 0 and hasher.paths == []
    assert second.unchanged == 2
    assert second.tree.root_hash == first.tree.root_hash


def test_an_edited_file_is_modified_and_only_it_is_hashed(tmp_path):
    scanned = write(tmp_path, {"a.go": "package a", "b.go": "package b"})
    first = diff(tmp_path, scanned, None)

    (tmp_path / "a.go").write_text("package a // edited")
    hasher = CountingHasher()
    second = diff(tmp_path, scan_of(tmp_path), first.tree, hasher=hasher)

    assert second.modified == ("a.go",) and not second.added and not second.removed
    assert second.hashed == 1
    assert [path.name for path in hasher.paths] == ["a.go"]


def test_a_new_file_is_added_and_a_deleted_one_removed(tmp_path):
    write(tmp_path, {"a.go": "package a", "gone.go": "package gone"})
    first = diff(tmp_path, scan_of(tmp_path), None)

    (tmp_path / "gone.go").unlink()
    (tmp_path / "new.go").write_text("package new")
    second = diff(tmp_path, scan_of(tmp_path), first.tree)

    assert second.added == ("new.go",) and second.removed == ("gone.go",)
    assert second.hashed == 1  # the deleted file costs nothing to notice


def test_a_touched_but_identical_file_is_read_once_and_reported_as_nothing(tmp_path):
    """`git checkout` rewrites timestamps wholesale. Re-reading is unavoidable (only the
    short-circuit could have skipped it), but reporting a change would re-embed a corpus
    that did not change."""
    write(tmp_path, {"a.go": "package a"})
    first = diff(tmp_path, scan_of(tmp_path), None)

    touch(tmp_path / "a.go", 1_000_000_000_000_000_000)
    second = diff(tmp_path, scan_of(tmp_path), first.tree)

    assert second.empty and second.hashed == 1 and second.touched == 1
    assert second.tree.root_hash == first.tree.root_hash

    # ...and the new timestamp is recorded, so the *next* sync is free again.
    third = diff(tmp_path, scan_of(tmp_path), second.tree)
    assert third.hashed == 0


def test_a_size_change_is_caught_even_when_the_timestamp_is_preserved(tmp_path):
    """Both halves of the short-circuit matter. mtime alone would miss an edit that
    rewrites a file with its timestamp restored, which is what an archive extraction, a
    `cp -p`, or a timestamp-preserving build tool does."""
    write(tmp_path, {"a.go": "package a"})
    original = (tmp_path / "a.go").stat()
    first = diff(tmp_path, scan_of(tmp_path), None)

    import os
    (tmp_path / "a.go").write_text("package a with rather more content")
    os.utime(tmp_path / "a.go", ns=(original.st_mtime_ns, original.st_mtime_ns))

    second = diff(tmp_path, scan_of(tmp_path), first.tree)
    assert second.modified == ("a.go",) and second.hashed == 1


def test_a_size_and_mtime_preserving_edit_is_missed_until_the_full_hash_sweep(tmp_path):
    """The documented hazard, demonstrated rather than asserted away."""
    write(tmp_path, {"a.go": "package aaa"})
    original = (tmp_path / "a.go").stat()
    first = diff(tmp_path, scan_of(tmp_path), None)

    (tmp_path / "a.go").write_text("package bbb")  # same length
    import os
    os.utime(tmp_path / "a.go", ns=(original.st_mtime_ns, original.st_mtime_ns))

    missed = diff(tmp_path, scan_of(tmp_path), first.tree)
    assert missed.empty and missed.hashed == 0

    caught = diff(tmp_path, scan_of(tmp_path), first.tree, full_hash=True)
    assert caught.modified == ("a.go",) and caught.hashed == 1


def test_a_file_that_vanishes_mid_pass_is_not_a_failure(tmp_path):
    write(tmp_path, {"a.go": "package a", "b.go": "package b"})
    scanned = scan_of(tmp_path)
    (tmp_path / "b.go").unlink()

    result = diff(tmp_path, scanned, None)
    assert result.unreadable == ("b.go",)
    assert result.added == ("a.go",)


def test_a_file_that_vanishes_is_not_reported_as_removed(tmp_path):
    """Unreadable and removed are different claims: "not now" versus "delete its chunks".
    Confusing them would drop a whole file's index because a lock file was held briefly."""
    write(tmp_path, {"a.go": "package a"})
    first = diff(tmp_path, scan_of(tmp_path), None)

    # The stat has to differ, or the short-circuit carries the old hash forward and the
    # file is never opened. That is itself the right answer, just not this test.
    (tmp_path / "a.go").write_text("package a, edited")
    scanned = scan_of(tmp_path)
    (tmp_path / "a.go").unlink()

    second = diff(tmp_path, scanned, first.tree)
    assert second.unreadable == ("a.go",)
    assert second.removed == () and second.modified == ()


def test_changed_is_added_plus_modified_in_path_order(tmp_path):
    write(tmp_path, {"a.go": "a", "b.go": "b"})
    first = diff(tmp_path, scan_of(tmp_path), None)
    (tmp_path / "b.go").write_text("b edited")
    (tmp_path / "c.go").write_text("c")

    second = diff(tmp_path, scan_of(tmp_path), first.tree)
    assert second.changed == ("b.go", "c.go")
    assert "1 added, 1 modified, 0 removed" in second.summary()


# -- the full-hash counter ---------------------------------------------------------------


def test_the_full_hash_gate_counts_syncs_since_the_last_one():
    assert not due_for_full_hash(0, 20)
    assert not due_for_full_hash(19, 20)
    assert due_for_full_hash(20, 20)
    assert not due_for_full_hash(50, 0)  # disabled


def test_the_counter_resets_only_after_a_full_hash():
    assert next_counter(19, did_full_hash=False) == 20
    assert next_counter(20, did_full_hash=True) == 0


# -- persistence and the size guardrail ---------------------------------------------------


def test_a_tree_round_trips_through_its_document():
    entries = {"a/b/c.go": entry("h1", 10, 11), "top.go": entry("h2", 20, 21)}
    tree = build(entries)
    field, spilled = to_documents(tree)

    assert spilled == {}
    restored = from_documents(field)
    assert restored.entries() == entries
    assert restored.root_hash == tree.root_hash


def test_an_absent_tree_reads_as_none():
    assert from_documents(None) is None
    assert from_documents({}) is None


def test_an_oversized_tree_spills_its_biggest_directories(tmp_path):
    """R7: the tree is one document, and the value cap is 20 MB."""
    entries = {f"big/f{i}.go": entry(f"h{i}", i, i) for i in range(400)}
    entries |= {f"small/g{i}.go": entry(f"s{i}", i, i) for i in range(5)}
    tree = build(entries)

    field, spilled = to_documents(tree, max_inline=4000)
    assert len(spilled) == 1
    key = next(iter(spilled))
    assert field["big"] == {"h": tree.nodes["big"].hash, "$spill": key}
    assert spill_keys(field) == (key,)
    assert "f" in field["small"]  # the small node stayed inline

    restored = from_documents(field, spilled)
    assert restored.entries() == entries
    assert restored.root_hash == tree.root_hash


def test_a_missing_side_document_makes_the_tree_absent_rather_than_wrong():
    """§4.6: the tree is an accelerator. A hole in it costs one rescan; pretending the
    spilled directory is empty would cost a corpus-wide false delete."""
    tree = build({f"big/f{i}.go": entry(f"h{i}", i, i) for i in range(400)})
    field, _ = to_documents(tree, max_inline=4000)
    assert from_documents(field, {}) is None


def test_spill_keys_of_an_inline_tree_is_empty():
    field, _ = to_documents(build({"a.go": entry("h1")}))
    assert spill_keys(field) == ()


def test_the_spilled_tree_is_smaller_than_the_cap(tmp_path):
    import json

    entries = {f"big/f{i}.go": entry(f"h{i}" * 4, i, i) for i in range(2000)}
    field, spilled = to_documents(build(entries), max_inline=10_000)
    assert len(json.dumps(field)) <= 10_000
    assert spilled


# -- the gate: agree with git ------------------------------------------------------------


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                          check=True).stdout


@pytest.fixture
def plasma() -> Path:
    root = Path("~/mirrors/plasma").expanduser()
    if not (root / ".git").is_dir():
        pytest.skip("the plasma mirror is not on this machine")
    return root


def test_the_diff_agrees_with_git_across_real_commits(plasma, tmp_path):
    """The step's gate. A worktree is checked out at successive commits and the Merkle
    diff must name exactly the files `git diff --name-status` names.

    A worktree rather than the mirror itself, so this never touches a checkout the rest
    of the suite indexes. Every checkout rewrites timestamps wholesale, precisely the case
    a naive mtime-hashing tree gets wrong, so this also exercises the touched-but-identical
    path at scale.
    """
    commits = git(plasma, "log", "--format=%H", "-n", "40", "--first-parent").split()
    if len(commits) < 10:
        pytest.skip("not enough history in the mirror")
    commits.reverse()

    worktree = tmp_path / "wt"
    git(plasma, "worktree", "add", "--detach", str(worktree), commits[0])
    try:
        previous = diff(worktree, tracked_files(worktree), None).tree
        compared = 0
        for before, after in itertools.pairwise(commits):
            git(worktree, "checkout", "--quiet", "--detach", after)
            expected = git_changes(worktree, before, after)
            if not expected["added"] and not expected["modified"] \
                    and not expected["removed"]:
                continue

            result = diff(worktree, tracked_files(worktree), previous)
            assert set(result.added) == expected["added"], (before[:8], after[:8])
            assert set(result.modified) == expected["modified"], (before[:8], after[:8])
            assert set(result.removed) == expected["removed"], (before[:8], after[:8])
            previous = result.tree
            compared += 1
        assert compared >= 5, f"only {compared} commits actually changed files"
    finally:
        git(plasma, "worktree", "remove", "--force", str(worktree))


def tracked_files(root: Path) -> list[ScannedFile]:
    """Every tracked file, the way the scanner would present them."""
    out = []
    for relative in git(root, "ls-files").splitlines():
        path = root / relative
        if not path.is_file():
            continue
        stat = path.stat()
        out.append(ScannedFile(relative_path=relative, size=stat.st_size,
                               mtime_ns=stat.st_mtime_ns))
    return out


def git_changes(root: Path, before: str, after: str) -> dict[str, set[str]]:
    changes = {"added": set(), "modified": set(), "removed": set()}
    for line in git(root, "diff", "--name-status", "-M", before, after).splitlines():
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("R"):  # a rename is a delete plus an add (§5.3)
            changes["removed"].add(parts[1])
            changes["added"].add(parts[2])
        elif status.startswith("A"):
            changes["added"].add(parts[1])
        elif status.startswith("D"):
            changes["removed"].add(parts[1])
        elif status.startswith(("M", "T")):
            changes["modified"].add(parts[1])
        elif status.startswith("C"):
            changes["added"].add(parts[2])
    return changes
