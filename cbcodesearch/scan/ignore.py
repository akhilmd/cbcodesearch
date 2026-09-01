"""Layered ignore rules in gitignore syntax (spec §5.1 stage 1, §8.3).

Four layers, lowest precedence first:

    1. `DEFAULT_IGNORE_PATTERNS`   build output, caches, lockfiles, binaries
    2. `.gitignore`                at every level, each scoped to its own directory
    3. `.contextignore`            the user's per-repo curation (§8.4)
    4. `CBCODESEARCH_CUSTOM_IGNORE_PATTERNS`

**Last match wins across layers.** A `.contextignore` line `!vendor/ourfork/` re-includes
a tree the defaults exclude; a custom pattern overrides both. Within a layer `pathspec`
implements gitignore's last-match-wins and `!` negation, which hand-rolled matching gets
wrong.

Every decision carries the layer and pattern that produced it, to answer "why is my file
not indexed?".

The secrets denylist (§8.3) is not a layer: it is refused for a different reason and
reported separately, so a user can see indexing declined to copy a private key into a
database.
"""

from __future__ import annotations

import logging
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pathspec import GitIgnoreSpec

log = logging.getLogger(__name__)

GITIGNORE_FILE = ".gitignore"

#: Both names are honoured: `.cbcodesearchignore` is what a user reaches for first;
#: `.contextignore` is the spec's name, kept for compatibility.
CONTEXT_IGNORE_FILES = (".contextignore", ".cbcodesearchignore")

#: Read at most this much of an ignore file. Anything larger is not a pattern file, and
#: reading it whole would be the bug.
MAX_IGNORE_FILE_BYTES = 256 * 1024

#: Layer precedence, highest last. Ranked rather than in insertion order: a nested
#: `.gitignore` is discovered late (the walk finds `a/b/.gitignore` on reaching `a/b`) but
#: must still rank below the user's `.contextignore` and env patterns. A plain append let a
#: subdirectory's `.gitignore` overrule what the user typed.
RANK_DEFAULTS = 0
RANK_GITIGNORE = 100  # + directory depth, so the deepest .gitignore decides
RANK_CONTEXTIGNORE = 1000
RANK_CUSTOM = 2000


DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    # -- version control ---------------------------------------------------------------
    ".git/",
    ".svn/",
    ".hg/",
    ".jj/",
    # -- dependencies and vendored trees (§8.8: exclude the obvious ones) ---------------
    "node_modules/",
    "bower_components/",
    "vendor/",
    "third_party/",
    "thirdparty/",
    "Godeps/",
    # -- build output ------------------------------------------------------------------
    "dist/",
    "build/",
    "out/",
    "target/",
    "cmake-build-*/",
    "CMakeFiles/",
    "*.egg-info/",
    # -- caches and environments -------------------------------------------------------
    ".cache/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".tox/",
    ".nox/",
    ".gradle/",
    ".terraform/",
    ".venv/",
    "venv/",
    "site-packages/",
    # -- editors and OS ----------------------------------------------------------------
    ".vscode/",
    ".idea/",
    ".DS_Store",
    "*.swp",
    "*.swo",
    "*~",
    # -- logs, coverage, scratch -------------------------------------------------------
    "logs/",
    "tmp/",
    "temp/",
    "coverage/",
    ".nyc_output/",
    "*.log",
    "*.out",
    # -- lockfiles: enormous, generated, and answer no question anyone asks -------------
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "go.sum",
    "Cargo.lock",
    "poetry.lock",
    "uv.lock",
    "Gemfile.lock",
    "composer.lock",
    # -- generated sources -------------------------------------------------------------
    "*.pb.go",
    "*.pb.cc",
    "*.pb.h",
    "*_pb2.py",
    "*_pb2_grpc.py",
    "*.generated.*",
    "*_generated.go",
    # -- minified and bundled ----------------------------------------------------------
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.bundle.css",
    "*.chunk.js",
    "*.map",
    # -- binary by extension, so the NUL sniff never has to open them ------------------
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.ico", "*.svg", "*.webp", "*.tif",
    "*.tiff", "*.icns",
    "*.pdf", "*.eps", "*.psd",
    "*.zip", "*.tar", "*.gz", "*.tgz", "*.bz2", "*.xz", "*.zst", "*.7z", "*.rar",
    "*.jar", "*.war", "*.ear", "*.class", "*.dex",
    "*.o", "*.obj", "*.a", "*.lib", "*.so", "*.so.*", "*.dylib", "*.dll", "*.exe",
    "*.bin", "*.wasm", "*.pyc", "*.pyo", "*.pdb",
    "*.woff", "*.woff2", "*.ttf", "*.otf", "*.eot",
    "*.mp3", "*.mp4", "*.mov", "*.avi", "*.mkv", "*.wav", "*.flac", "*.ogg", "*.webm",
    "*.db", "*.sqlite", "*.sqlite3", "*.mdb",
    "*.parquet", "*.avro", "*.pkl", "*.npy", "*.npz", "*.h5", "*.hdf5",
    "*.bak", "*.orig", "*.rej",
    # -- drawing formats: XML outside, an editor's private state inside. 28 `.graffle`
    # files turned up scanning kv_engine, none of them answerable content.
    "*.graffle", "*.drawio", "*.vsdx", "*.excalidraw",
)


SECRET_FILE_PATTERNS: tuple[str, ...] = (
    # dotenv, except committed examples that exist to be read. `*.env` matters as much as
    # `.env`: `prod.env` and `db.env` are the same file with a prefix, and the spec's two
    # patterns matched neither (found scanning plasma, findings 3.1).
    ".env",
    ".env.*",
    "*.env",
    "!.env.example",
    "!.env.sample",
    "!.env.template",
    "!.env.defaults",
    "!.env.dist",
    # keys and certificates
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.pkcs12",
    "*.jks",
    "*.keystore",
    "*.asc",
    "*.gpg",
    "*.ppk",
    # SSH private keys, named exactly rather than by prefix (see the note below)
    "id_rsa", "id_rsa.*",
    "id_dsa", "id_dsa.*",
    "id_ecdsa", "id_ecdsa.*",
    "id_ed25519", "id_ed25519.*",
    "*.ssh/id_*",
    # credential stores
    "credentials",
    "credentials.json",
    "credentials.yaml",
    "credentials.yml",
    "credentials.ini",
    ".npmrc",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".htpasswd",
    "service-account*.json",
    # infrastructure state, which embeds every secret the run touched
    "terraform.tfstate",
    "terraform.tfstate.*",
    "*.tfvars",
    "!*.tfvars.example",
)
# The spec's §8.3 list reads `id_*`, `*_rsa` and `credentials*`. Too broad to ship: they
# swallow `id_generator.go`, `verify_rsa.c` and `credentials.py`, a silent loss of real
# source (the file never appears in results and nothing says why), this module's worst
# failure. The patterns above name real filenames instead. Deviation recorded in findings
# 3.1.

#: Entropy heuristic: a file that is nothing but a high-entropy token. Deliberately narrow:
#: every constraint exists to make a false positive on source impossible, because one
#: deletes real code from the corpus without asking.
SECRET_BLOB_MAX_BYTES = 8 * 1024
SECRET_BLOB_MAX_LINES = 4
SECRET_BLOB_MIN_LENGTH = 40
SECRET_BLOB_MIN_ENTROPY = 3.5
_TOKEN_ALPHABET = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=_-.:")


@dataclass(frozen=True, slots=True)
class Layer:
    """One source of patterns, anchored at `base` (a root-relative directory, or "")."""

    source: str
    base: str
    spec: GitIgnoreSpec
    rank: int = RANK_DEFAULTS
    #: Root-relative directories beneath which a `!` pattern could still re-include
    #: something. Only the walk uses these; see `IgnoreRules.may_reinclude`.
    reinclusion_anchors: tuple[str, ...] = ()

    def scope(self, path: str) -> str | None:
        """`path` expressed relative to this layer's directory, or None if outside it.

        A nested `.gitignore` governs only its own subtree: `docs/.gitignore` saying
        `build/` must not hide `src/build/`.
        """
        if not self.base:
            return path
        prefix = self.base + "/"
        return path[len(prefix):] if path.startswith(prefix) else None


@dataclass(frozen=True, slots=True)
class Decision:
    """Why a path was kept or dropped: the layer and the pattern responsible."""

    ignored: bool
    source: str
    pattern: str

    def __str__(self) -> str:
        verb = "ignored" if self.ignored else "re-included"
        return f"{verb} by {self.pattern!r} in {self.source}"


def normalize(path: str) -> str:
    """NFC, forward slashes, no leading `./` (§8.8: macOS hands back NFD)."""
    text = unicodedata.normalize("NFC", path).replace("\\", "/")
    return text.removeprefix("./")


def read_pattern_file(path: Path) -> tuple[str, ...]:
    """Pattern lines from an ignore file. A missing or unreadable file is *no patterns*,
    never an error: an unreadable `.gitignore` must not stop a repository indexing."""
    try:
        if path.stat().st_size > MAX_IGNORE_FILE_BYTES:
            log.warning("ignoring %s: larger than %d bytes", path, MAX_IGNORE_FILE_BYTES)
            return ()
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    return tuple(line for line in text.splitlines() if line.strip())


def _layer(source: str, base: str, patterns: tuple[str, ...],
           rank: int = RANK_DEFAULTS) -> Layer | None:
    if not patterns:
        return None
    return Layer(source=source, base=base, spec=GitIgnoreSpec.from_lines(patterns),
                 rank=rank, reinclusion_anchors=_reinclusion_anchors(base, patterns))


def _depth(base: str) -> int:
    return len([segment for segment in base.split("/") if segment]) if base else 0


def _literal_prefix(pattern: str) -> str:
    """The leading path segments of a pattern that contain no wildcard."""
    segments: list[str] = []
    for segment in pattern.split("/"):
        if not segment or any(char in segment for char in "*?["):
            break
        segments.append(segment)
    return "/".join(segments)


def _reinclusion_anchors(base: str, patterns: tuple[str, ...]) -> tuple[str, ...]:
    """Directories a `!` pattern names explicitly, so the walk knows not to prune them.

    Only path-anchored negations count (`!vendor/ourfork/`, not `!keep.log`): a path says
    "descend here", a bare filename says nothing about where it lives, and honouring it
    would mean walking `node_modules/` in full. git refuses both; we honour the explicit
    half because the user meant it, and because the `git ls-files` path (filters, no
    pruning) already does. Disagreeing enumerators would be the worse bug.
    """
    anchors: list[str] = []
    for raw in patterns:
        line = raw.strip()
        if not line.startswith("!"):
            continue
        body = line[1:].strip()
        anchored = body.startswith("/") or "/" in body.rstrip("/")
        if not anchored:
            continue
        literal = _literal_prefix(body.lstrip("/"))
        if literal:
            anchors.append(f"{base}/{literal}" if base else literal)
    return tuple(anchors)


class IgnoreRules:
    """The layered rules for one root. Immutable; `nested()` returns a new instance."""

    def __init__(self, layers: tuple[Layer, ...]) -> None:
        # Sorted once here, not on every `check`: a scan calls `check` a hundred thousand
        # times and adds a layer once per directory. `sorted` is stable, so layers of equal
        # rank keep insertion order.
        self._layers = tuple(sorted(layers, key=lambda layer: layer.rank))

    @classmethod
    def build(
        cls,
        root: Path,
        *,
        custom_patterns: tuple[str, ...] = (),
        defaults: tuple[str, ...] = DEFAULT_IGNORE_PATTERNS,
        read_gitignore: bool = True,
    ) -> IgnoreRules:
        """Assemble the root's layers.

        `read_gitignore=False` means the caller supplies the `.gitignore` layers via
        `nested()`, as the `git ls-files` enumerator does from the files git listed. It
        does not mean "skip them": that was a real bug in 3.1. git honours a repository's
        `!evaluation/**/*.log` and hands the files over; our defaults then dropped them, so
        the enumerators disagreed depending on whether git was installed.
        """
        candidates = [_layer("defaults", "", tuple(defaults), RANK_DEFAULTS)]
        if read_gitignore:
            candidates.append(_layer(GITIGNORE_FILE, "",
                                     read_pattern_file(root / GITIGNORE_FILE),
                                     RANK_GITIGNORE))
        for name in CONTEXT_IGNORE_FILES:
            candidates.append(_layer(name, "", read_pattern_file(root / name),
                                     RANK_CONTEXTIGNORE))
        candidates.append(_layer("CBCODESEARCH_CUSTOM_IGNORE_PATTERNS", "",
                                 tuple(custom_patterns), RANK_CUSTOM))
        return cls(tuple(layer for layer in candidates if layer is not None))

    def nested(self, base: str, patterns: tuple[str, ...],
               source: str = GITIGNORE_FILE) -> IgnoreRules:
        """Add a `.gitignore` scoped to a subdirectory.

        Ranked by depth rather than appended: the deepest matching `.gitignore` decides
        (gitignore's own rule), but all of them rank below the user's `.contextignore` and
        `CBCODESEARCH_CUSTOM_IGNORE_PATTERNS`. Appending let a subdirectory's `.gitignore`
        overrule the setting the user typed.
        """
        layer = _layer(f"{base}/{source}" if base else source, base, patterns,
                       RANK_GITIGNORE + _depth(base))
        return self if layer is None else IgnoreRules(self._layers + (layer,))

    def check(self, relative_path: str, *, is_dir: bool = False) -> Decision | None:
        """The last layer that matches wins; None means no layer had an opinion."""
        probe = relative_path.rstrip("/") + "/" if is_dir else relative_path
        decision: Decision | None = None
        for layer in self._layers:
            scoped = layer.scope(probe)
            if scoped is None:
                continue
            result = layer.spec.check_file(scoped)
            if result.include is None:
                continue
            decision = Decision(ignored=bool(result.include), source=layer.source,
                                pattern=_pattern_text(layer.spec, result.index))
        return decision

    def ignored(self, relative_path: str, *, is_dir: bool = False) -> bool:
        decision = self.check(relative_path, is_dir=is_dir)
        return decision is not None and decision.ignored

    def may_reinclude(self, directory: str) -> bool:
        """Could a `!` pattern still rescue something inside this ignored directory?

        Pruning ignored directories is what keeps a scan with a large `node_modules/` fast,
        but pruning blindly would make an explicit `!vendor/ourfork/` unreachable. An
        ignored directory on the path of such a negation is descended into anyway, its
        contents judged file by file.
        """
        for layer in self._layers:
            for anchor in layer.reinclusion_anchors:
                if (anchor == directory
                        or anchor.startswith(directory + "/")
                        or directory.startswith(anchor + "/")):
                    return True
        return False

    @property
    def layers(self) -> tuple[Layer, ...]:
        return self._layers

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        sources = ", ".join(layer.source for layer in self._layers)
        return f"IgnoreRules({sources})"


def _pattern_text(spec: GitIgnoreSpec, index: int | None) -> str:
    if index is None:
        return ""
    try:
        return str(spec.patterns[index].pattern)
    except (IndexError, AttributeError):  # pragma: no cover - pathspec internals
        return ""


# -- the secrets denylist (§8.3) -------------------------------------------------------

_SECRET_SPEC = GitIgnoreSpec.from_lines(SECRET_FILE_PATTERNS)


def is_secret_name(relative_path: str) -> bool:
    """Does this *filename* name something that should never be copied into a database?"""
    return bool(_SECRET_SPEC.check_file(relative_path).include)


def shannon_entropy(text: str) -> float:
    """Bits per character. Uniform hex is 4.0; uniform base64 is 6.0; English prose ~4.1
    over a much larger alphabet, so this is only applied to a string already known to be a
    single unbroken token."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def looks_like_secret_blob(head: bytes, size: int) -> bool:
    """A file whose entire content is one high-entropy token: an API key, a bare credential,
    a token dump.

    Every condition narrows it on purpose. A source file has spaces, braces and punctuation,
    so it fails `_TOKEN_ALPHABET` on its first line; anything longer than a few lines or a
    few kilobytes fails outright. A false positive is a file silently missing from results,
    so the heuristic is built to almost never fire rather than to catch everything.
    """
    if size > SECRET_BLOB_MAX_BYTES or not head:
        return False
    try:
        text = head.decode("utf-8")
    except UnicodeDecodeError:
        return False

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or len(lines) > SECRET_BLOB_MAX_LINES:
        return False
    if not all(set(line) <= _TOKEN_ALPHABET for line in lines):
        return False

    longest = max(lines, key=len)
    return (len(longest) >= SECRET_BLOB_MIN_LENGTH
            and shannon_entropy(longest) >= SECRET_BLOB_MIN_ENTROPY)
