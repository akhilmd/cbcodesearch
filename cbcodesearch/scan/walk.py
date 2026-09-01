"""Stage 1 of the sync: which files are in the corpus (spec §5.1, §8.3, §8.8).

Two enumerators. In a git repository `git ls-files -co --exclude-standard` is faster and
more correct than any walk: it applies every `.gitignore`, honours `.git/info/exclude` and
`core.excludesFile`, and stops at submodules. Otherwise (no repository, or git missing,
slow or unhappy) an `os.scandir` walk applies our own layered rules.

Guards sit on top, at two costs:

* **free**: from the name and the `stat` the enumerator already has: ignore rules, the
  secrets denylist by filename, symlinks, `max_file_bytes`.
* **paid**: needs the head read: the NUL sniff, the mean-line-length minified test, the
  secret-blob entropy heuristic.

`sniff=False` runs only the free half. §5.1 promises the 5-minute timer a sync that reads
zero file bytes when nothing changed, so the sync pipeline pays for the head read only on
files whose `(size, mtime_ns)` moved; a first index and the measurement runs pay for all.

Symlinks are never followed. Like git, we treat one as a blob holding its target path: an
inside-root link would index the same bytes twice, an outside-root link a tree the user
never named. Both are counted and reported.
"""

from __future__ import annotations

import logging
import os
import stat as stat_module
import subprocess
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from ..store.keys import resolve_root
from .ignore import (
    GITIGNORE_FILE,
    IgnoreRules,
    is_secret_name,
    looks_like_secret_blob,
    read_pattern_file,
)

log = logging.getLogger(__name__)

#: How much of a file's head decides "binary" and "minified".
SNIFF_BYTES = 8192

#: Mean bytes per line above which a file is treated as minified or otherwise
#: machine-written. Real source sits at 25–60; a bundle has no newlines at all.
MINIFIED_MEAN_LINE_BYTES = 400

DEFAULT_MAX_FILE_BYTES = 1024 * 1024

#: `git ls-files` on the largest corpus we target takes well under a second, so a
#: second-scale budget only trips on something pathological (a filesystem that has gone
#: away, an index lock held by another process), and the walk covers us.
GIT_TIMEOUT_SECONDS = 30.0

#: Per reason, in the report. Enough to recognise a pattern, few enough to log.
MAX_EXAMPLES = 5


class SkipReason(StrEnum):
    """Why a file the enumerator offered did not become part of the corpus."""

    IGNORED = "ignored"
    SECRET = "secret"
    SYMLINK = "symlink"
    TOO_LARGE = "too-large"
    BINARY = "binary"
    MINIFIED = "minified"
    UNREADABLE = "unreadable"


@dataclass(frozen=True, slots=True)
class ScannedFile:
    """A corpus member. `(size, mtime_ns)` is what stage 2's Merkle is built over."""

    relative_path: str
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class Skipped:
    relative_path: str
    reason: SkipReason
    detail: str = ""


@dataclass
class ScanReport:
    """What the scan did, in the terms `index` has to explain to a user."""

    enumerator: str = "walk"
    files: int = 0
    total_bytes: int = 0
    skipped: Counter[SkipReason] = field(default_factory=Counter)
    examples: dict[SkipReason, list[Skipped]] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def record(self, skip: Skipped) -> None:
        self.skipped[skip.reason] += 1
        held = self.examples.setdefault(skip.reason, [])
        if len(held) < MAX_EXAMPLES:
            held.append(skip)

    @property
    def total_skipped(self) -> int:
        return sum(self.skipped.values())

    def summary(self) -> str:
        parts = [(f"{self.files} files ({self.total_bytes / 1e6:.1f} MB) "
                  f"via {self.enumerator} in {self.elapsed_seconds:.1f}s")]
        if self.skipped:
            detail = ", ".join(f"{reason}={count}"
                               for reason, count in self.skipped.most_common())
            parts.append(f"skipped {self.total_skipped} ({detail})")
        return "; ".join(parts)


@dataclass(frozen=True, slots=True)
class ScanResult:
    root: Path
    files: tuple[ScannedFile, ...]
    report: ScanReport

    def paths(self) -> list[str]:
        return [scanned.relative_path for scanned in self.files]


# -- guards ----------------------------------------------------------------------------


def mean_line_bytes(head: bytes) -> float:
    """Bytes per line over the sniffed head. A head with no newline counts as one line,
    which is exactly the minified case we want to catch."""
    if not head:
        return 0.0
    return len(head) / (head.count(b"\n") or 1)


def inspect_content(path: Path, size: int) -> SkipReason | None:
    """The paid guards: one `open` and one read of at most `SNIFF_BYTES`."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(SNIFF_BYTES)
    except OSError:
        return SkipReason.UNREADABLE

    if b"\x00" in head:
        return SkipReason.BINARY
    if looks_like_secret_blob(head, size):
        return SkipReason.SECRET
    if mean_line_bytes(head) > MINIFIED_MEAN_LINE_BYTES:
        return SkipReason.MINIFIED
    return None


# -- enumerators -----------------------------------------------------------------------


def git_enumerate(root: Path, *, timeout: float = GIT_TIMEOUT_SECONDS) -> list[str] | None:
    """Root-relative paths from git, or None when git cannot answer.

    `-c` (cached) plus `-o` (others) is tracked-and-untracked; `--exclude-standard`
    applies the full ignore stack; `-z` keeps filenames with newlines or non-UTF-8 bytes
    intact. Paths come back relative to `-C`, which is what we want.
    """
    command = ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"]
    try:
        completed = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("git enumeration unavailable (%s); falling back to walk", exc)
        return None
    if completed.returncode != 0:
        log.debug("git ls-files exited %d; falling back to walk", completed.returncode)
        return None

    text = completed.stdout.decode("utf-8", errors="surrogateescape")
    return [unicodedata.normalize("NFC", entry) for entry in text.split("\0") if entry]


def walk_enumerate(root: Path, rules: IgnoreRules,
                   report: ScanReport) -> list[tuple[str, os.stat_result]]:
    """The fallback: `os.scandir`, pruning ignored directories as it descends.

    Pruning is not an optimisation detail: rejecting each file in `node_modules/`
    individually is the difference between a one-second scan and a one-minute one.
    """
    found: list[tuple[str, os.stat_result]] = []
    visited: set[tuple[int, int]] = set()

    def descend(directory: Path, prefix: str, active: IgnoreRules) -> None:
        try:
            stat = directory.stat()
        except OSError:
            return
        identity = (stat.st_dev, stat.st_ino)
        if identity in visited:  # hardlinked directory, bind mount, mount loop
            log.debug("skipping already-visited directory %s", directory)
            return
        visited.add(identity)

        nested = read_pattern_file(directory / GITIGNORE_FILE) if prefix else ()
        if nested:
            active = active.nested(prefix, nested)

        try:
            with os.scandir(directory) as entries:
                listing = sorted(entries, key=lambda entry: entry.name)
        except OSError as exc:
            report.record(Skipped(prefix or ".", SkipReason.UNREADABLE, str(exc)))
            return

        for entry in listing:
            name = unicodedata.normalize("NFC", entry.name)
            relative = f"{prefix}/{name}" if prefix else name
            try:
                is_link = entry.is_symlink()
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                report.record(Skipped(relative, SkipReason.UNREADABLE))
                continue

            if is_link:
                report.record(Skipped(relative, SkipReason.SYMLINK,
                                      link_detail(root, Path(entry.path))))
                continue
            if active.ignored(relative, is_dir=is_dir):
                if not is_dir:
                    report.record(Skipped(relative, SkipReason.IGNORED,
                                          str(active.check(relative))))
                    continue
                # An ignored directory is normally pruned unopened, which keeps a repository
                # with a large `node_modules/` quick. It is still descended into when a
                # path-anchored `!` pattern names something beneath it, or that re-inclusion
                # could never be reached.
                if not active.may_reinclude(relative):
                    continue
            if is_dir:
                descend(Path(entry.path), relative, active)
                continue
            try:
                found.append((relative, entry.stat(follow_symlinks=False)))
            except OSError:
                report.record(Skipped(relative, SkipReason.UNREADABLE))

    descend(root, "", rules)
    return found


def link_detail(root: Path, path: Path) -> str:
    """Whether a symlink escapes the root, the distinction §8.8 asks us to report.

    Both cases are skipped; only the explanation differs, and it is what lets a user tell
    "you are not indexing my vendored tree" from "this was a duplicate path".
    """
    try:
        target = path.resolve()
    except OSError:
        return "unresolvable target"
    if target.is_relative_to(root):
        return "target inside root"
    return f"target outside root: {target}"


# -- the pass --------------------------------------------------------------------------


def scan(
    root: str | Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    custom_patterns: tuple[str, ...] = (),
    sniff: bool = True,
    prefer_git: bool = True,
) -> ScanResult:
    """Every file that belongs to this root's corpus, and a report of what did not.

    The root is resolved exactly as collection identity resolves it (§8.5), so the tree
    walked here is the tree the collection is named after.
    """
    started = time.monotonic()
    root = resolve_root(root)
    report = ScanReport()

    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    from_git = git_enumerate(root) if prefer_git else None
    if from_git is not None:
        report.enumerator = "git"
        rules = _git_ignore_layers(
            root, from_git,
            IgnoreRules.build(root, custom_patterns=custom_patterns, read_gitignore=False))
        candidates = _stat_all(root, from_git, report)
    else:
        report.enumerator = "walk"
        rules = IgnoreRules.build(root, custom_patterns=custom_patterns)
        candidates = walk_enumerate(root, rules, report)

    files: list[ScannedFile] = []
    for relative, stat in candidates:
        if report.enumerator == "git":
            decision = rules.check(relative)
            if decision is not None and decision.ignored:
                report.record(Skipped(relative, SkipReason.IGNORED, str(decision)))
                continue
        if is_secret_name(relative):
            report.record(Skipped(relative, SkipReason.SECRET, "matched the §8.3 denylist"))
            continue
        if stat.st_size > max_file_bytes:
            report.record(Skipped(relative, SkipReason.TOO_LARGE,
                                  f"{stat.st_size} > {max_file_bytes} bytes"))
            continue
        if sniff:
            reason = inspect_content(root / relative, stat.st_size)
            if reason is not None:
                report.record(Skipped(relative, reason))
                continue
        files.append(ScannedFile(relative, stat.st_size, stat.st_mtime_ns))

    files.sort(key=lambda scanned: scanned.relative_path)
    report.files = len(files)
    report.total_bytes = sum(scanned.size for scanned in files)
    report.elapsed_seconds = time.monotonic() - started
    log.info("scan of %s: %s", root, report.summary())
    return ScanResult(root=root, files=tuple(files), report=report)


def _git_ignore_layers(root: Path, relatives: list[str], rules: IgnoreRules) -> IgnoreRules:
    """Layer in every `.gitignore` git listed, root and nested alike.

    Git already applied them, so their exclusions are no-ops here. Their negations are not:
    a repository that writes `*.log` then `!evaluation/**/*.log` overrules our defaults on
    purpose, and dropping those files again would silently lose content it asked to keep.
    Reading them from git's listing is cheap and gets the nested ones for free.
    """
    ignore_files = sorted(
        (relative for relative in relatives
         if relative == GITIGNORE_FILE or relative.endswith("/" + GITIGNORE_FILE)),
        key=lambda relative: relative.count("/"))
    for relative in ignore_files:
        base = relative.rsplit("/", 1)[0] if "/" in relative else ""
        rules = rules.nested(base, read_pattern_file(root / relative))
    return rules


def _stat_all(root: Path, relatives: list[str],
              report: ScanReport) -> list[tuple[str, os.stat_result]]:
    """`lstat` each path git named, dropping what is not a plain file.

    `ls-files -c` lists tracked files that have been deleted from the working tree, and
    lists symlinks as ordinary entries; both have to go before anything tries to read
    them.
    """
    found: list[tuple[str, os.stat_result]] = []
    for relative in relatives:
        path = root / relative
        try:
            stat = path.lstat()
        except OSError:
            continue  # tracked but deleted, or gone since git listed it
        if stat_module.S_ISLNK(stat.st_mode):
            report.record(Skipped(relative, SkipReason.SYMLINK, link_detail(root, path)))
            continue
        if not stat_module.S_ISREG(stat.st_mode):
            continue
        found.append((relative, stat))
    return found
