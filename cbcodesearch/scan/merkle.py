"""The Merkle tree over the corpus, and the diff that makes a sync cheap. [spec §5.1, §4.6]

Answering "did anything change?" by re-reading and re-hashing every file costs the whole
corpus on every pass, whether or not anything moved: fine at 10k files, painful at 100k
on a five-minute timer.

Here a directory-level tree has files as leaves. Comparing two trees compares one root
hash, and the `(size, mtime_ns)` recorded with each leaf decides whether a file's bytes
are read at all. The common case (nothing touched since the last sync) reads **zero file
bytes**.

**The tree hashes content, not mtime** (refining §5.1's sketch, which hashed
`(name, size, mtime_ns)`). With mtime in the hash, every `git checkout` that rewrites
timestamps would change the root, and every consumer of "did the tree change" (the churn
gate, the `__sync__` write, a future freshness check) would see a false positive. So mtime
lives only in the leaf metadata, where it decides whether to re-read the file; a
touched-but-identical file is re-hashed once, found equal, and drops out of the diff.
Re-reading it is unavoidable in any design that notices edits at all.

**The mtime hazard is handled by counting, not by hoping.** An edit that preserves both
size and mtime is invisible to the short-circuit; rare, but `git checkout` of an old
revision does exactly this. Every `FULL_HASH_EVERY_N_SYNCS` the pass ignores mtime and
hashes everything, so drift self-corrects within ~100 minutes at default settings;
`index(rehash=true)` corrects it immediately.

**Correctness never depends on any of this** (§4.6). The tree is an accelerator: losing it
costs one full rescan, and a wrong answer is corrected by the reconcile, whose authority is
the prefix scan rather than anything remembered here.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..store import keys as k

log = logging.getLogger(__name__)

#: Read files in 1 MiB slices: a 40 MB generated source file should not become 40 MB of
#: resident memory just to be hashed.
HASH_BLOCK_BYTES = 1 << 20

#: How large the serialized tree may be inside `__sync__` before directory nodes spill
#: into side documents (R7). The value cap is 20 MB; a corpus of ~100k files serializes
#: to roughly 6-8 MB, so this leaves the rest of the document (counts, timings, the
#: churn gate) room it will never need.
MAX_INLINE_TREE_BYTES = 8_000_000

ROOT = ""


@dataclass(frozen=True, slots=True)
class FileEntry:
    """One leaf: what the tree hashes (`content_hash`) and what decides whether to read
    the file at all (`size`, `mtime_ns`)."""

    size: int
    mtime_ns: int
    content_hash: str

    def to_row(self) -> list:
        return [self.size, self.mtime_ns, self.content_hash]

    @classmethod
    def from_row(cls, row: Sequence) -> FileEntry:
        return cls(size=int(row[0]), mtime_ns=int(row[1]), content_hash=str(row[2]))


@dataclass(frozen=True, slots=True)
class DirNode:
    path: str
    hash: str
    files: dict[str, FileEntry]
    dirs: dict[str, str]


@dataclass(frozen=True)
class Tree:
    """Directory nodes by path, `""` being the root. Files are reachable through the nodes
    rather than duplicated in a flat map, which would double the size of the one document
    this has to fit inside."""

    nodes: dict[str, DirNode] = field(default_factory=dict)

    @property
    def root_hash(self) -> str:
        node = self.nodes.get(ROOT)
        return node.hash if node else EMPTY_HASH

    @property
    def file_count(self) -> int:
        return sum(len(node.files) for node in self.nodes.values())

    def entries(self) -> dict[str, FileEntry]:
        """Every leaf as `relative_path -> FileEntry`."""
        return {f"{path}/{name}" if path else name: entry
                for path, node in self.nodes.items()
                for name, entry in node.files.items()}


EMPTY_HASH = hashlib.sha256(b"").hexdigest()[:32]


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:32]


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def build(entries: Mapping[str, FileEntry]) -> Tree:
    """The tree for one complete set of leaves.

    Directory hashes cover child names and child hashes only, so a directory whose files
    are byte-identical hashes the same regardless of timestamps.
    """
    files: dict[str, dict[str, FileEntry]] = {ROOT: {}}
    children: dict[str, set[str]] = {ROOT: set()}

    for relative_path, entry in entries.items():
        parts = relative_path.split("/")
        directory = ROOT
        for part in parts[:-1]:
            parent, directory = directory, f"{directory}/{part}" if directory else part
            children.setdefault(parent, set()).add(directory)
            children.setdefault(directory, set())
            files.setdefault(directory, {})
        files.setdefault(directory, {})[parts[-1]] = entry

    nodes: dict[str, DirNode] = {}

    def build_node(path: str) -> str:
        subdirectories = {}
        for child in sorted(children.get(path, ())):
            subdirectories[child.rsplit("/", 1)[-1]] = build_node(child)
        own = files.get(path, {})
        material = [f"{name}\0{entry.content_hash}" for name, entry in sorted(own.items())]
        material += [f"{name}/\0{digest}" for name, digest in sorted(subdirectories.items())]
        node_hash = _digest(*material) if material else EMPTY_HASH
        nodes[path] = DirNode(path=path, hash=node_hash, files=own, dirs=subdirectories)
        return node_hash

    build_node(ROOT)
    return Tree(nodes=nodes)


@dataclass
class Diff:
    """What changed, and what it cost to find out."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    unchanged: int = 0
    #: Files whose bytes were actually read. The number this whole module exists to keep
    #: near zero on an idle sync.
    hashed: int = 0
    #: Touched but identical: read, found equal, and *not* reported as a change.
    touched: int = 0
    unreadable: tuple[str, ...] = ()
    full_hash: bool = False
    tree: Tree = field(default_factory=Tree)

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.modified)

    @property
    def changed(self) -> tuple[str, ...]:
        """Files the reconcile must look at: added and modified, in path order."""
        return tuple(sorted((*self.added, *self.modified)))

    def summary(self) -> str:
        return (f"{len(self.added)} added, {len(self.modified)} modified, "
                f"{len(self.removed)} removed, {self.unchanged} unchanged "
                f"({self.hashed} hashed{', full' if self.full_hash else ''})")


def diff(root: Path, scanned: Iterable, previous: Tree | None, *,
         full_hash: bool = False,
         hasher: Callable[[Path], str] = hash_file) -> Diff:
    """Compare a fresh scan against the previous tree, reading as little as possible.

    `scanned` is the scan's `ScannedFile` list (anything with `relative_path`, `size` and
    `mtime_ns`). A file is read only when its `(size, mtime_ns)` differs from what the
    tree recorded, or when `full_hash` disables that short-circuit.
    """
    known = previous.entries() if previous else {}
    entries: dict[str, FileEntry] = {}
    added, modified, unreadable = [], [], []
    unchanged = hashed = touched = 0

    for scanned_file in scanned:
        relative_path = scanned_file.relative_path
        before = known.get(relative_path)
        stat_matches = (before is not None and before.size == scanned_file.size
                        and before.mtime_ns == scanned_file.mtime_ns)

        if stat_matches and not full_hash:
            # The cheap path, and the one that matters: no bytes read, hash carried over.
            entries[relative_path] = before
            unchanged += 1
            continue

        try:
            content_hash = hasher(root / relative_path)
        except OSError as exc:
            # Vanished or unreadable between the scan and here. Not an error: the file is
            # simply not part of the corpus this pass, and the next one will see it or
            # not. Dropping it from `entries` also means it will read as removed.
            log.debug("could not hash %s: %s", relative_path, exc)
            unreadable.append(relative_path)
            continue

        hashed += 1
        entries[relative_path] = FileEntry(size=scanned_file.size,
                                           mtime_ns=scanned_file.mtime_ns,
                                           content_hash=content_hash)
        if before is None:
            added.append(relative_path)
        elif before.content_hash != content_hash:
            modified.append(relative_path)
        else:
            # Touched, or restored to identical bytes. The new mtime is recorded so the
            # next sync short-circuits, but nothing downstream hears about it.
            touched += 1
            unchanged += 1

    removed = sorted(set(known) - set(entries) - set(unreadable))
    return Diff(added=tuple(sorted(added)), removed=tuple(removed),
                modified=tuple(sorted(modified)), unchanged=unchanged, hashed=hashed,
                touched=touched, unreadable=tuple(sorted(unreadable)),
                full_hash=full_hash, tree=build(entries))


def due_for_full_hash(counter: int, every: int) -> bool:
    """`counter` counts syncs since the last full hash, so the gate reads as itself."""
    return every > 0 and counter >= every


def next_counter(counter: int, *, did_full_hash: bool) -> int:
    return 0 if did_full_hash else counter + 1


# -- persistence (§4.6, R7) --------------------------------------------------------------


def _node_document(node: DirNode) -> dict:
    document: dict = {"h": node.hash}
    if node.files:
        document["f"] = {name: entry.to_row() for name, entry in node.files.items()}
    if node.dirs:
        document["d"] = dict(node.dirs)
    return document


def _node_from_document(path: str, document: Mapping) -> DirNode:
    return DirNode(
        path=path, hash=document.get("h", EMPTY_HASH),
        files={name: FileEntry.from_row(row)
               for name, row in (document.get("f") or {}).items()},
        dirs=dict(document.get("d") or {}))


def to_documents(tree: Tree, *,
                 max_inline: int = MAX_INLINE_TREE_BYTES) -> tuple[dict, dict[str, dict]]:
    """`(tree field for __sync__, {side-doc key: side-doc})`.

    A directory node is self-describing and its parent already stores its hash, so moving
    a node into its own document breaks no comparison: only its *contents* move. Largest
    first, until the inline part fits: the pathological corpus is one enormous directory,
    and spilling ten small ones would not help it.
    """
    documents = {path: _node_document(node) for path, node in tree.nodes.items()}
    sizes = {path: len(json.dumps(document, separators=(",", ":")))
             for path, document in documents.items()}
    total = sum(sizes.values())

    spilled: dict[str, dict] = {}
    for path in sorted(sizes, key=lambda p: (-sizes[p], p)):
        if total <= max_inline:
            break
        if not documents[path].get("f"):
            continue  # nothing to gain: the node is only child hashes
        key = k.sync_tree_key(path)
        spilled[key] = {"type": "syncTree", "path": path, "node": documents[path]}
        documents[path] = {"h": tree.nodes[path].hash, "$spill": key}
        total -= sizes[path] - len(json.dumps(documents[path], separators=(",", ":")))

    if spilled:
        log.info("sync tree spilled %d directory nodes into side documents", len(spilled))
    return documents, spilled


def from_documents(tree_field: Mapping | None,
                   side_documents: Mapping[str, Mapping] | None = None) -> Tree | None:
    """Rebuild a tree from `__sync__.tree` plus whatever it spilled.

    A missing side document does not fail the sync: the tree is an accelerator (§4.6), so
    a hole in it means treating the whole tree as absent and rescanning.
    """
    if not tree_field:
        return None
    side_documents = side_documents or {}
    nodes: dict[str, DirNode] = {}
    for path, document in tree_field.items():
        reference = document.get("$spill")
        if reference:
            side = side_documents.get(reference)
            if side is None:
                log.warning("sync tree references missing side document %s; rescanning",
                            reference)
                return None
            document = side.get("node", {})
        nodes[path] = _node_from_document(path, document)
    return Tree(nodes=nodes) if nodes else None


def spill_keys(tree_field: Mapping | None) -> tuple[str, ...]:
    """Side-document keys a stored tree refers to, so the caller can fetch them."""
    if not tree_field:
        return ()
    return tuple(sorted(document["$spill"] for document in tree_field.values()
                        if isinstance(document, Mapping) and document.get("$spill")))
