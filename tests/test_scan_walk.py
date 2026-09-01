"""Corpus membership: enumerators and guards (spec §5.1 stage 1, §8.3, §8.8).

Every guard is tested in both directions: the thing it must drop, and the look-alike that
must survive. Over-exclusion is the failure that matters because it is silent: the file
never appears in a result and nothing says why.

The git and walk enumerators are cross-checked on one tree; two paths to the same answer
are only worth having if they agree.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from cbcodesearch.scan.walk import (
    MINIFIED_MEAN_LINE_BYTES,
    SNIFF_BYTES,
    ScanReport,
    Skipped,
    SkipReason,
    git_enumerate,
    inspect_content,
    mean_line_bytes,
    scan,
)
from cbcodesearch.store.keys import resolve_root


def write(root, relative: str, body: str | bytes = "package main\n") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(body, bytes):
        path.write_bytes(body)
    else:
        path.write_text(body)


@pytest.fixture
def tree(tmp_path):
    """A small tree with one of everything the guards care about."""
    write(tmp_path, "src/main.go", "package main\n\nfunc main() {}\n")
    write(tmp_path, "src/util.go", "package main\n")
    write(tmp_path, "docs/readme.md", "# Title\n")
    write(tmp_path, "node_modules/left-pad/index.js", "module.exports = 1\n")
    write(tmp_path, "assets/logo.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    write(tmp_path, "data/blob.dat", b"binary\x00content here\n")
    write(tmp_path, ".env", "PASSWORD=hunter2\n")
    write(tmp_path, "static/app.js", "x" * 5000 + "\n")
    write(tmp_path, "big.txt", "a" * 4096 + "\n")
    return tmp_path


def git_repo(root):
    """A real repository, because the enumerator under test is a real `git` invocation."""
    for command in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", "-C", str(root), *command], check=True,
                       capture_output=True)
    return root


def paths(result) -> set[str]:
    return set(result.paths())


# -- the shape of a pass ---------------------------------------------------------------


def test_scan_returns_files_with_the_stat_the_merkle_needs(tree):
    result = scan(tree, prefer_git=False)
    by_path = {f.relative_path: f for f in result.files}

    main = by_path["src/main.go"]
    assert main.size == (tree / "src/main.go").stat().st_size
    assert main.mtime_ns == (tree / "src/main.go").stat().st_mtime_ns


def test_results_are_sorted_so_two_runs_agree(tree):
    result = scan(tree, prefer_git=False)
    assert result.paths() == sorted(result.paths())
    assert scan(tree, prefer_git=False).paths() == result.paths()


def test_the_root_is_resolved_the_way_collection_identity_resolves_it(tree):
    """§8.5: the tree walked here must be the tree the collection is named after, or the
    scan and the collection name could disagree about which codebase this is."""
    assert scan(tree, prefer_git=False).root == resolve_root(tree)
    assert scan(str(tree) + "/", prefer_git=False).root == resolve_root(tree)


def test_scanning_something_that_is_not_a_directory_is_an_error(tmp_path):
    write(tmp_path, "a.go")
    with pytest.raises(NotADirectoryError):
        scan(tmp_path / "a.go")


# -- guards, each in both directions ---------------------------------------------------


def test_ignored_paths_are_dropped_and_counted(tree):
    result = scan(tree, prefer_git=False)
    assert "node_modules/left-pad/index.js" not in paths(result)
    assert "src/main.go" in paths(result)


def test_a_binary_file_is_dropped_by_the_nul_sniff(tree):
    result = scan(tree, prefer_git=False)
    assert "data/blob.dat" not in paths(result)
    assert result.report.skipped[SkipReason.BINARY] >= 1


def test_a_text_file_full_of_high_bytes_is_not_binary(tmp_path):
    """UTF-8 prose is not a binary; only a NUL decides."""
    write(tmp_path, "greek.md", "καλημέρα κόσμε\n" * 20)
    assert "greek.md" in paths(scan(tmp_path, prefer_git=False))


def test_a_file_over_the_size_limit_is_dropped(tree):
    result = scan(tree, prefer_git=False, max_file_bytes=1000)
    assert "big.txt" not in paths(result)
    assert result.report.skipped[SkipReason.TOO_LARGE] >= 1
    assert "src/main.go" in paths(result), "small files are unaffected"


def test_the_size_limit_is_inclusive_at_the_boundary(tmp_path):
    write(tmp_path, "exact.txt", "a" * 100)
    assert "exact.txt" in paths(scan(tmp_path, prefer_git=False, max_file_bytes=100))
    assert "exact.txt" not in paths(scan(tmp_path, prefer_git=False, max_file_bytes=99))


def test_a_minified_file_is_dropped_by_mean_line_length(tree):
    result = scan(tree, prefer_git=False)
    assert "static/app.js" not in paths(result)
    assert result.report.skipped[SkipReason.MINIFIED] >= 1


def test_ordinary_source_is_nowhere_near_the_minified_threshold(tmp_path):
    body = "".join(f"    if err != nil {{ return fmt.Errorf(\"step {i}: %w\", err) }}\n"
                   for i in range(200))
    write(tmp_path, "long.go", body)
    assert "long.go" in paths(scan(tmp_path, prefer_git=False))
    assert mean_line_bytes(body.encode()) < MINIFIED_MEAN_LINE_BYTES


def test_a_secret_filename_is_dropped_whatever_its_content(tree):
    result = scan(tree, prefer_git=False)
    assert ".env" not in paths(result)
    assert result.report.skipped[SkipReason.SECRET] >= 1


def test_a_bare_token_file_is_dropped_by_the_entropy_heuristic(tmp_path):
    write(tmp_path, "token", "AKIAIOSFODNN7EXAMPLEwJalrXUtnFEMIK7MDENGbPxRfiCY\n")
    result = scan(tmp_path, prefer_git=False)
    assert "token" not in paths(result)
    assert result.report.skipped[SkipReason.SECRET] == 1


def test_an_unreadable_file_is_counted_not_fatal(tmp_path):
    """One file with awkward permissions must not fail a 100k-file index."""
    write(tmp_path, "src/main.go")
    write(tmp_path, "locked.go")
    (tmp_path / "locked.go").chmod(0o000)
    try:
        result = scan(tmp_path, prefer_git=False)
        assert "src/main.go" in paths(result)
        assert "locked.go" not in paths(result)
        assert result.report.skipped[SkipReason.UNREADABLE] == 1
    finally:
        (tmp_path / "locked.go").chmod(0o644)


# -- symlinks (§8.8) -------------------------------------------------------------------


def test_symlinks_are_skipped_and_the_escape_is_named(tmp_path):
    outside = tmp_path.parent / "outside-the-root"
    outside.mkdir(exist_ok=True)
    (outside / "secret.go").write_text("package outside\n")

    inner = tmp_path / "repo"
    inner.mkdir()
    write(inner, "src/main.go")
    (inner / "escape.go").symlink_to(outside / "secret.go")
    (inner / "duplicate.go").symlink_to(inner / "src/main.go")

    result = scan(inner, prefer_git=False)
    assert paths(result) == {"src/main.go"}
    assert result.report.skipped[SkipReason.SYMLINK] == 2

    details = {s.relative_path: s.detail for s in result.report.examples[SkipReason.SYMLINK]}
    assert "outside root" in details["escape.go"]
    assert "inside root" in details["duplicate.go"]


def test_a_symlinked_directory_is_not_traversed(tmp_path):
    """Following one would index the same bytes twice under two paths, and a link out of
    the tree would index a codebase the user never named."""
    inner = tmp_path / "repo"
    write(inner, "src/main.go")
    (inner / "mirror").symlink_to(inner / "src")

    result = scan(inner, prefer_git=False)
    assert paths(result) == {"src/main.go"}


def test_a_symlinked_root_is_still_scanned(tmp_path):
    """The root itself is resolved rather than refused: `resolve_root` collapses the link
    before the walk begins, so a repo reached through a symlink indexes normally."""
    real = tmp_path / "real"
    write(real, "src/main.go")
    link = tmp_path / "link"
    link.symlink_to(real)

    result = scan(link, prefer_git=False)
    assert paths(result) == {"src/main.go"}
    assert result.root == resolve_root(real)


# -- the cheap/paid split --------------------------------------------------------------


def test_sniff_false_runs_only_the_free_guards(tree):
    """§5.1's promise for the 5-minute timer is a sync that reads zero file bytes when
    nothing changed; opening every file to re-answer 'is this binary?' would spend the
    saving before the Merkle compare could make it."""
    cheap = scan(tree, prefer_git=False, sniff=False)
    full = scan(tree, prefer_git=False, sniff=True)

    assert "data/blob.dat" in paths(cheap), "the binary survives the cheap pass"
    assert "data/blob.dat" not in paths(full)
    # the free guards still ran
    assert ".env" not in paths(cheap), "a secret filename needs no file read"
    assert "node_modules/left-pad/index.js" not in paths(cheap)


def test_the_cheap_pass_opens_no_files(tree, monkeypatch):
    """Asserted directly rather than inferred from timing: a wall-clock assertion here
    would pass or fail on machine load rather than on behaviour."""
    opened: list[str] = []
    real_open = os.open

    def counting_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", counting_open)
    scan(tree, prefer_git=False, sniff=False)
    source_reads = [p for p in opened if p.endswith((".go", ".md", ".js", ".dat", ".txt"))]
    assert source_reads == []


def test_inspect_content_classifies_each_kind(tmp_path):
    write(tmp_path, "binary", b"ok\x00then\n")
    write(tmp_path, "minified", "x" * (MINIFIED_MEAN_LINE_BYTES * 3) + "\n")
    write(tmp_path, "token", "AKIAIOSFODNN7EXAMPLEwJalrXUtnFEMIK7MDENGbPxRfiCY\n")
    write(tmp_path, "source", "package main\n\nfunc main() {}\n")

    def check(name):
        path = tmp_path / name
        return inspect_content(path, path.stat().st_size)

    assert check("binary") is SkipReason.BINARY
    assert check("minified") is SkipReason.MINIFIED
    assert check("token") is SkipReason.SECRET
    assert check("source") is None


def test_mean_line_bytes_treats_a_headless_blob_as_one_line():
    assert mean_line_bytes(b"") == 0.0
    assert mean_line_bytes(b"x" * SNIFF_BYTES) == SNIFF_BYTES
    assert mean_line_bytes(b"ab\ncd\n") == 3.0


# -- enumerators -----------------------------------------------------------------------


def test_a_git_repository_uses_the_git_enumerator(tree):
    git_repo(tree)
    assert scan(tree).report.enumerator == "git"


def test_a_plain_directory_falls_back_to_the_walk(tree):
    assert scan(tree).report.enumerator == "walk"


def test_the_two_enumerators_agree_on_the_same_tree(tree):
    """Two paths to one answer are only worth having if they give the same answer."""
    git_repo(tree)
    assert paths(scan(tree, prefer_git=True)) == paths(scan(tree, prefer_git=False))


def test_git_untracked_files_are_still_indexed(tree):
    """`-o` as well as `-c`: work in progress is exactly what an agent is asked about."""
    git_repo(tree)
    write(tree, "src/brand_new.go", "package main\n")
    assert "src/brand_new.go" in paths(scan(tree))


def test_git_ignored_files_are_not_indexed(tree):
    git_repo(tree)
    write(tree, ".gitignore", "secret_notes.md\n")
    write(tree, "secret_notes.md", "# private\n")
    assert "secret_notes.md" not in paths(scan(tree))


def test_a_tracked_file_deleted_from_the_working_tree_is_dropped(tree):
    """`ls-files -c` lists it; statting it fails; nothing downstream should ever try to
    read it."""
    git_repo(tree)
    (tree / "src/util.go").unlink()
    result = scan(tree)
    assert "src/util.go" not in paths(result)
    assert "src/main.go" in paths(result)


def test_git_enumerate_returns_none_outside_a_repository(tmp_path):
    assert git_enumerate(tmp_path) is None


def test_git_enumerate_returns_none_when_git_is_unusable(tree, monkeypatch):
    """The fallback must be reachable, or a broken git turns into a broken index."""
    def explode(*args, **kwargs):
        raise OSError("git not found")

    monkeypatch.setattr(subprocess, "run", explode)
    assert git_enumerate(tree) is None
    assert scan(tree).report.enumerator == "walk", "the scan still completes"


def test_the_walk_applies_nested_gitignore_files(tmp_path):
    """The git enumerator gets this free; the fallback has to do it, and do it scoped.

    `scratch/` rather than `build/`: the built-in defaults already exclude `build/` at
    every depth, so the obvious version of this test passes without any nested-rule
    handling at all.
    """
    write(tmp_path, "docs/scratch/page.md", "# generated\n")
    write(tmp_path, "docs/.gitignore", "scratch/\n")
    write(tmp_path, "src/scratch/main.go", "package main\n")

    found = paths(scan(tmp_path, prefer_git=False))
    assert "docs/scratch/page.md" not in found
    assert "src/scratch/main.go" in found, "a nested rule must not leak into a sibling tree"


def test_the_walk_prunes_ignored_directories_instead_of_descending(tmp_path, monkeypatch):
    """Rejecting `node_modules` file by file is the difference between a scan that takes
    a second and one that takes a minute."""
    for i in range(5):
        write(tmp_path, f"node_modules/pkg{i}/deep/nested/index.js", "x\n")
    write(tmp_path, "src/main.go")

    visited: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path=".", *args, **kwargs):
        visited.append(str(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    scan(tmp_path, prefer_git=False)

    assert not [entry for entry in visited if "node_modules" in entry]


def test_custom_patterns_reach_the_scan(tree):
    result = scan(tree, prefer_git=False, custom_patterns=("*.md",))
    assert "docs/readme.md" not in paths(result)


def test_a_custom_negation_can_rescue_an_ignored_tree(tmp_path):
    """The §8.4 monorepo workflow: bring one vendored fork back without editing the
    built-in defaults."""
    write(tmp_path, "vendor/ourfork/patch.go", "package fork\n")
    write(tmp_path, "vendor/other/dep.go", "package dep\n")

    found = paths(scan(tmp_path, prefer_git=False, custom_patterns=("!vendor/ourfork/",)))
    assert "vendor/ourfork/patch.go" in found
    assert "vendor/other/dep.go" not in found


# -- the report ------------------------------------------------------------------------


def test_the_report_counts_every_skip_and_keeps_a_few_examples(tree):
    report = scan(tree, prefer_git=False).report
    assert report.total_skipped == sum(report.skipped.values())
    assert report.total_skipped > 0
    for reason, examples in report.examples.items():
        assert 1 <= len(examples) <= 5
        assert all(e.reason is reason for e in examples)


def test_the_report_holds_at_most_five_examples_per_reason(tmp_path):
    for i in range(20):
        write(tmp_path, f"blob{i}.dat", b"x\x00y\n")
    report = scan(tmp_path, prefer_git=False).report
    assert report.skipped[SkipReason.BINARY] == 20
    assert len(report.examples[SkipReason.BINARY]) == 5


def test_the_summary_names_the_enumerator_and_the_reasons(tree):
    summary = scan(tree, prefer_git=False).report.summary()
    assert "walk" in summary and "files" in summary
    assert "binary" in summary and "skipped" in summary


def test_an_empty_report_summarises_without_a_skipped_clause():
    report = ScanReport(enumerator="git", files=3, total_bytes=300)
    assert "skipped" not in report.summary()
    report.record(Skipped("a.png", SkipReason.IGNORED))
    assert "skipped 1" in report.summary()


# -- pruning versus negation (the bug the enumerator cross-check caught) ----------------


def test_the_enumerators_agree_about_a_rescued_subtree(tmp_path):
    """The regression test for a real disagreement found in 3.1.

    `git ls-files` hands back a flat list that our layers filter file by file, so a
    `!vendor/ourfork/` negation was honoured there. The walk pruned `vendor/` unopened and
    never reached it. Same tree, same rules, two corpora: a repository's contents would have
    depended on whether git happened to be installed.
    """
    write(tmp_path, "vendor/ourfork/patch.go", "package fork\n")
    write(tmp_path, "vendor/other/dep.go", "package dep\n")
    write(tmp_path, "src/main.go")
    git_repo(tmp_path)

    rescue = ("!vendor/ourfork/",)
    from_git = paths(scan(tmp_path, prefer_git=True, custom_patterns=rescue))
    from_walk = paths(scan(tmp_path, prefer_git=False, custom_patterns=rescue))

    assert from_git == from_walk
    assert "vendor/ourfork/patch.go" in from_walk
    assert "vendor/other/dep.go" not in from_walk


def test_an_unanchored_negation_does_not_defeat_pruning(tmp_path, monkeypatch):
    """`!keep.log` says nothing about *where* it lives, so honouring it would mean
    walking every excluded tree on the off-chance. git refuses such a re-inclusion
    outright; we do too, and keep the pruning that makes a big repository quick."""
    for i in range(5):
        write(tmp_path, f"node_modules/pkg{i}/keep.log", "x\n")
    write(tmp_path, "src/main.go")

    visited: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path=".", *args, **kwargs):
        visited.append(str(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    found = paths(scan(tmp_path, prefer_git=False, custom_patterns=("!keep.log",)))

    assert not [entry for entry in visited if "node_modules" in entry]
    assert found == {"src/main.go"}


def test_a_rescue_only_opens_the_directories_on_its_path(tmp_path, monkeypatch):
    """Descending into an ignored tree is the exception, so it must stay narrow: the
    sibling that no negation names is still pruned."""
    write(tmp_path, "vendor/ourfork/patch.go", "package fork\n")
    for i in range(5):
        write(tmp_path, f"vendor/huge{i}/deep/dep.go", "package dep\n")

    visited: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path=".", *args, **kwargs):
        visited.append(str(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    scan(tmp_path, prefer_git=False, custom_patterns=("!vendor/ourfork/",))

    assert any("vendor/ourfork" in entry for entry in visited), "the rescued path is opened"
    assert not [entry for entry in visited if "huge" in entry], "siblings stay pruned"


def test_a_repository_negation_survives_the_git_enumerator(tmp_path):
    """The second enumerator disagreement found in 3.1, and the more damaging one.

    A repository that writes `*.log` then `!logs/keep/**` is overruling our defaults
    deliberately. The git path used to skip `.gitignore` entirely (git had already applied
    it) and so re-dropped exactly the files the repository asked to keep, while the walk
    kept them. Found on a real repository whose `.gitignore` carries such a negation.
    """
    write(tmp_path, "logs/keep/session.log", "kept on purpose\n")
    write(tmp_path, "logs/noise/debug.log", "noise\n")
    write(tmp_path, ".gitignore", "*.log\n!logs/keep/**\n")
    write(tmp_path, "src/main.go")
    git_repo(tmp_path)

    from_git = paths(scan(tmp_path, prefer_git=True))
    from_walk = paths(scan(tmp_path, prefer_git=False))

    assert "logs/keep/session.log" in from_git, "the repository's own negation must win"
    assert "logs/noise/debug.log" not in from_git
    assert from_git == from_walk


def test_a_nested_gitignore_is_honoured_by_the_git_enumerator(tmp_path):
    """Nested files come from git's own listing rather than from a walk, so they cost
    nothing to find and cannot be missed."""
    write(tmp_path, "sub/keep/data.log", "kept\n")
    write(tmp_path, "sub/.gitignore", "!keep/**\n")
    write(tmp_path, ".gitignore", "*.log\n")
    git_repo(tmp_path)

    assert "sub/keep/data.log" in paths(scan(tmp_path, prefer_git=True))


def test_the_walk_cannot_see_gits_global_excludes(tmp_path, monkeypatch):
    """A named boundary rather than a surprise.

    `git ls-files` honours the user's `core.excludesFile`; a walk that never runs git cannot
    know it exists. The difference is always over-inclusion (the walk keeps a file the
    user's global rules would hide), which is the safe direction, and the walk only runs
    when git is unavailable, where those rules arguably do not apply anyway.
    """
    global_ignore = tmp_path / "global-ignore"
    global_ignore.write_text("**/.claude/settings.local.json\n")
    config = tmp_path / "gitconfig"
    config.write_text(f"[core]\n\texcludesFile = {global_ignore}\n")

    repo = tmp_path / "repo"
    write(repo, "src/main.go")
    write(repo, ".claude/settings.local.json", "{}\n")
    git_repo(repo)

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    from_git = paths(scan(repo, prefer_git=True))
    from_walk = paths(scan(repo, prefer_git=False))

    assert ".claude/settings.local.json" not in from_git
    assert from_walk - from_git == {".claude/settings.local.json"}
    assert from_git - from_walk == set(), "the walk never drops what git keeps"
