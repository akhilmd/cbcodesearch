"""Document key construction. [spec §4.1, P1, P2, §8.8]

Every key cbcodesearch writes is derived here, and the derivation is the data model:

    __meta__ __stats__ __sync__ __lease:sync__ __lease:ddl__   fixed system keys
    f::<ph16>                                                  file manifest
    c::<ph16>::<ch16>                                          chunk

`ph16` is 16 hex of `sha256(relativePath)` and `ch16` is 16 hex of
`sha256(relativePath | content)`.

Three decisions are load-bearing:

**P1: 64-bit path hashes, not 32.** At monorepo scale (~102k files) a 32-bit path hash
collides with ~70% probability, and a collision is not cosmetic: two files share the
`c::<ph16>::` prefix, so the per-file prefix scan that is the authority on which chunks
belong to a file (P3) returns both files' chunks and the reconcile diff deletes the other
file's data. 64 bits makes it a non-event.

**P2: chunk identity is `(relativePath, content)`, never line numbers.** That makes "is
this chunk already stored?" a KV lookup, and an edit at the top of a file a no-op for
every chunk below it. Line numbers live inside the document as display metadata (updated
by retag, P10); moving them does not change identity.

**§8.8: normalize to NFC before hashing.** macOS hands back NFD filenames and a Linux
checkout gives NFC, so without this the same file hashes to two keys on two machines
sharing one cluster, and every chunk is stored twice.

Case is preserved and significant: `Foo.go` and `foo.go` hash differently. On a
case-insensitive filesystem they may be one file, and not storing it twice is the walker's
job (it resolves each path and de-duplicates by identity). Keys must not guess: a
case-folding key would make identity depend on which machine wrote it.

**Collection identity is (machine, realpath).** One physical codebase is one collection,
shared by every session and MCP server looking at the same tree; a copy of that tree
elsewhere is a different codebase with its own. The machine component exists because a
path is only unique within one filesystem; see `machine_identity`.
"""

from __future__ import annotations

import functools
import hashlib
import platform
import socket
import subprocess
import unicodedata
from pathlib import Path, PurePosixPath

#: Hex digits of hash kept in keys. 16 hex = 64 bits (P1). Overridable per call so the
#: collision *behaviour* can be tested at a width where collisions actually happen; at
#: 64 bits their absence is the expectation, not a testable event.
HASH_HEX = 16

#: Separates path from content in the chunk hash. NUL cannot occur in either, so no path
#: can be crafted to collide with a different (path, content) split.
_SEPARATOR = b"\x00"

COLLECTION_PREFIX = "code_"
FILE_PREFIX = "f::"
CHUNK_PREFIX = "c::"

META_KEY = "__meta__"
STATS_KEY = "__stats__"
SYNC_KEY = "__sync__"
SYNC_TREE_PREFIX = "__sync:tree:"
SYNC_LEASE_KEY = "__lease:sync__"
DDL_LEASE_KEY = "__lease:ddl__"

SYSTEM_KEYS = frozenset({META_KEY, STATS_KEY, SYNC_KEY, SYNC_LEASE_KEY, DDL_LEASE_KEY})

#: Couchbase's limit is 250 bytes; ours are ~40. Asserted in tests so a future key shape
#: cannot quietly approach it.
MAX_KEY_BYTES = 250


def nfc(text: str) -> str:
    """Unicode NFC. Apply to every path before it is hashed or compared (§8.8)."""
    return unicodedata.normalize("NFC", text)


def _digest(*parts: bytes, hex_len: int = HASH_HEX) -> str:
    hasher = hashlib.sha256()
    for index, part in enumerate(parts):
        if index:
            hasher.update(_SEPARATOR)
        hasher.update(part)
    return hasher.hexdigest()[:hex_len]


def resolve_root(root: str | Path) -> Path:
    """Absolute, symlink-resolved, NFC-normalized root.

    The collection name is derived from this, so two spellings of one directory (a
    symlink, a relative path, an NFD name from macOS) must land on the same collection
    rather than silently indexing the same tree twice.
    """
    return Path(nfc(str(Path(root).expanduser().resolve())))


@functools.cache
def machine_identity() -> str:
    """Which machine this is: part of collection identity (user decision, 2026-09-01).

    A path is only unique within a filesystem. Two laptops sharing one cluster can hold
    different trees at the same absolute path; without a machine component they collapse
    into one collection and their syncs fight, each deleting the other's chunks and
    re-embedding its own. Content addressing means nothing is corrupted, but it wastes an
    embedding run per sync and results reflect whoever synced last.

    A stable identifier is preferred over the hostname, because hostnames move: renaming a
    Mac, or a DHCP/VPN change, would otherwise orphan the whole index and trigger a silent
    full re-embed.

    1. `/etc/machine-id`: Linux and most containers, stable across renames.
    2. `IOPlatformUUID`: macOS, tied to the hardware (~19 ms, read once per process).
    3. the hostname: last resort, and the case the volatility warning is about.
    """
    try:
        machine_id = Path("/etc/machine-id").read_text().strip()
        if machine_id:
            return machine_id
    except OSError:
        pass

    if platform.system() == "Darwin":
        try:
            output = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True, text=True, timeout=5, check=False).stdout
            for line in output.splitlines():
                if "IOPlatformUUID" in line and '"' in line:
                    value = line.split('"')[-2].strip()
                    if value:
                        return value
        except (OSError, subprocess.SubprocessError):
            pass

    return socket.gethostname()


def collection_name(root: str | Path, *, machine: str | None = None,
                    hex_len: int = HASH_HEX) -> str:
    """`code_<16 hex of sha256(machine | realpath(root))>`.

    The machine component means one physical codebase maps to one collection and two
    machines never share one; see `machine_identity`. Every session and MCP server looking
    at the same tree on the same machine therefore reads and writes the same collection,
    which the concurrency design (§6.1) is built around.
    """
    machine = machine_identity() if machine is None else machine
    return COLLECTION_PREFIX + _digest(
        machine.encode("utf-8"), str(resolve_root(root)).encode("utf-8"), hex_len=hex_len)


def relative_path(root: str | Path, path: str | Path) -> str:
    """The stored form of a path: NFC, forward slashes, relative to the root.

    Raises ValueError when the path escapes the root: a symlink pointing outside the
    tree must not be written under this collection's keys, where nothing would ever
    scan it again.
    """
    resolved_root = resolve_root(root)
    candidate = Path(path)
    resolved = (
        Path(nfc(str(candidate.resolve())))
        if candidate.is_absolute()
        else Path(nfc(str((resolved_root / candidate).resolve())))
    )
    try:
        relative = resolved.relative_to(resolved_root)
    except ValueError:
        raise ValueError(f"{resolved} is outside {resolved_root}") from None
    if not relative.parts:
        raise ValueError("the root itself is not a file")
    return PurePosixPath(*relative.parts).as_posix()


def path_hash(relative: str, *, hex_len: int = HASH_HEX) -> str:
    """`ph16`: identity of a file within its collection."""
    return _digest(nfc(relative).encode("utf-8"), hex_len=hex_len)


def chunk_hash(relative: str, content: str, *, hex_len: int = HASH_HEX) -> str:
    """`ch16`: identity of a chunk, its path and its bytes, nothing else (P2).

    `content` is the chunk proper, with no overlap and no path header (P12, P-INV-14):
    including a neighbour's tail would make one edit churn the keys either side of it.
    """
    return _digest(nfc(relative).encode("utf-8"), content.encode("utf-8"), hex_len=hex_len)


def file_key(relative: str, *, hex_len: int = HASH_HEX) -> str:
    return FILE_PREFIX + path_hash(relative, hex_len=hex_len)


def chunk_key(relative: str, content: str, *, hex_len: int = HASH_HEX) -> str:
    return (f"{CHUNK_PREFIX}{path_hash(relative, hex_len=hex_len)}::"
            f"{chunk_hash(relative, content, hex_len=hex_len)}")


def chunk_key_prefix(relative: str, *, hex_len: int = HASH_HEX) -> str:
    """`c::<ph16>::`: the prefix scanned to find every chunk of a file.

    This scan is the *authority* on what a file owns (P3), which is exactly why P1 cares
    about the width of `ph16`: two files sharing a prefix share their scan results.
    """
    return f"{CHUNK_PREFIX}{path_hash(relative, hex_len=hex_len)}::"


def sync_tree_key(directory: str) -> str:
    """Where an oversized directory node of the Merkle tree spills to (§4.6, R7).

    Keyed by a hash of the directory path, not the path itself: a path can exceed the key
    length limit and can contain characters a key is better off without.
    """
    return f"{SYNC_TREE_PREFIX}{_digest(nfc(directory).encode('utf-8'))}__"


def is_system_key(key: str) -> bool:
    """System documents carry no vectors and must never be treated as chunks."""
    return key in SYSTEM_KEYS or key.startswith("__")
