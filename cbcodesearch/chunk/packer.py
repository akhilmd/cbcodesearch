"""Units → chunks: packing, dedupe, degenerate drop (spec §5.1 stage 3, P11, P12).

The splitter produces one unit per construct; this turns them into what gets embedded and
stored, and decides chunk *size*.

**Packing is the whole point.** A chunk per construct, recursing into oversized ones,
fragments a file: most constructs are far smaller than any sane budget, so a one-line
declaration becomes a chunk that competes in the top-10 with a whole function, and a file
of small declarations costs an embedding each where one chunk would do. Here adjacent
units accumulate up to the budget, so a chunk is a *run* of constructs.

**Duplicate content collapses to one chunk (P11).** `sha256(path | content)` cannot tell
byte-identical chunks apart, so identical content becomes one chunk whose `occurrences`
records every span. Left alone, a licence header or a generated stub repeated across a
tree is embedded and stored once per copy, and the copies crowd each other in results.

**Overlap is carried, never owned (P12).** The stored `content` (identity is derived from
it) is the chunk proper; a tail of the previous chunk rides along in `embedded_text` only,
so an edit inside chunk N cannot change chunk N+1's *key*. It can still change N+1's
`contentHash`, the revector bucket; whether that cost is worth paying is what the Phase 3
boundary-stability measurement decides.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .units import Unit

log = logging.getLogger(__name__)

#: Target chunk size in characters (`CBCODESEARCH_CHUNK_SIZE`).
DEFAULT_CHUNK_SIZE = 2500

#: Characters of the previous chunk carried into this one's embedded text
#: (`CBCODESEARCH_CHUNK_OVERLAP`). Never part of identity.
DEFAULT_OVERLAP = 300

#: Below this a chunk is not worth an embedding: a closing brace, a lone `}` plus a blank
#: line, an `import` on its own. Packing means few of these survive to be dropped.
MIN_CHUNK_CHARS = 80


@dataclass(frozen=True, slots=True)
class PackedChunk:
    """One chunk, ready to be embedded and stored."""

    relative_path: str
    start_line: int
    end_line: int
    #: The chunk proper. Identity is derived from this, so it carries no overlap (P12).
    content: str
    #: Every span this exact content was found at, primary first (P11).
    occurrences: tuple[tuple[int, int], ...] = ()
    #: The symbols the packed units named, for display and debugging.
    symbols: tuple[str, ...] = ()
    #: A tail of the preceding chunk, for the embedded text only.
    overlap_prefix: str = ""

    @property
    def embedded_text(self) -> str:
        """What gets embedded: overlap included, path header added later (P-INV-14)."""
        return f"{self.overlap_prefix}{self.content}" if self.overlap_prefix else self.content

    def __len__(self) -> int:
        return len(self.content)


@dataclass
class PackStats:
    chunks: int = 0
    units_in: int = 0
    duplicates_collapsed: int = 0
    degenerate_dropped: int = 0
    oversized_split: int = 0

    def merge(self, other: PackStats) -> None:
        self.chunks += other.chunks
        self.units_in += other.units_in
        self.duplicates_collapsed += other.duplicates_collapsed
        self.degenerate_dropped += other.degenerate_dropped
        self.oversized_split += other.oversized_split


@dataclass(frozen=True, slots=True)
class PackResult:
    chunks: tuple[PackedChunk, ...]
    stats: PackStats


def pack(relative_path: str, units: tuple[Unit, ...] | list[Unit], *,
         chunk_size: int = DEFAULT_CHUNK_SIZE,
         overlap: int = DEFAULT_OVERLAP,
         min_chars: int = MIN_CHUNK_CHARS) -> PackResult:
    """Pack one file's units into chunks."""
    stats = PackStats(units_in=len(units))
    if not units:
        return PackResult(chunks=(), stats=stats)

    runs = _accumulate(units, chunk_size, min_chars)
    # Degenerate runs are merged back before the budget is enforced, not after: merging a
    # scrap into its predecessor adds characters, and doing it last pushed chunks back over
    # the budget that had just been split to fit.
    runs = _drop_degenerate(runs, min_chars, stats)
    pieces = _enforce_budget(runs, chunk_size, stats)
    chunks = _with_overlap(relative_path, pieces, overlap)
    chunks = _collapse_duplicates(chunks, stats)

    stats.chunks = len(chunks)
    return PackResult(chunks=tuple(chunks), stats=stats)


# -- packing ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Run:
    start_line: int
    end_line: int
    lines: list[str]
    symbols: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _accumulate(units, chunk_size: int, min_chars: int) -> list[_Run]:
    """Adjacent units, gathered up to the budget.

    A run still below `min_chars` keeps accumulating even though the next unit would be a
    reasonable boundary; otherwise a two-line helper between two large functions becomes
    a chunk of its own, the shattering this exists to prevent.
    """
    runs: list[_Run] = []
    current: _Run | None = None

    for unit in units:
        text = unit.text
        if current is not None:
            would_be = len(current.text) + 1 + len(text)
            if would_be > chunk_size and len(current.text.strip()) >= min_chars:
                runs.append(current)
                current = None

        if current is None:
            current = _Run(unit.start_line, unit.end_line, text.split("\n"), [])
        else:
            current.lines.extend(text.split("\n"))
            current.end_line = unit.end_line
        if unit.symbol:
            current.symbols.append(unit.symbol)

    if current is not None:
        runs.append(current)
    return runs


def _enforce_budget(runs: list[_Run], chunk_size: int, stats: PackStats) -> list[_Run]:
    """Break a run that is still over budget into line windows.

    Only reachable when a single *leaf* exceeded the budget (a generated table, a huge
    string literal, a function the grammar offers no children for). The AST has nothing
    left to say, so lines are the honest fallback, and it is counted.
    """
    out: list[_Run] = []
    for run in runs:
        if len(run.text) <= chunk_size:
            out.append(run)
            continue
        stats.oversized_split += 1
        window: list[str] = []
        start = run.start_line
        size = 0
        for offset, line in enumerate(run.lines):
            if window and size + len(line) + 1 > chunk_size:
                out.append(_Run(start, start + len(window) - 1, window, []))
                start, window, size = run.start_line + offset, [], 0
            for piece in _cut_long_line(line, chunk_size):
                if window and size + len(piece) + 1 > chunk_size:
                    out.append(_Run(start, run.start_line + offset, window, []))
                    start, window, size = run.start_line + offset, [], 0
                window.append(piece)
                size += len(piece) + 1
        if window:
            out.append(_Run(start, run.end_line, window, list(run.symbols)))
    return out


def _cut_long_line(line: str, chunk_size: int) -> list[str]:
    """A single line longer than the budget, cut into budget-sized pieces.

    Cutting mid-token is avoided everywhere else, but the budget stands in for the embedding
    model's hard input limit: a chunk over it is silently truncated by the server or
    rejected, so better to choose the cut than have one chosen.

    Reachable because the scanner's minified guard reads only the first 8 KB: a file whose
    head looks ordinary can hold a 71,595-character line further down, as one measured
    corpus's log fixture does.
    """
    if len(line) <= chunk_size:
        return [line]
    return [line[at:at + chunk_size] for at in range(0, len(line), chunk_size)]


def _drop_degenerate(runs: list[_Run], min_chars: int, stats: PackStats) -> list[_Run]:
    """Drop what is too small to be worth an embedding, after trying to keep it.

    A trailing scrap is merged back into its predecessor rather than thrown away: it is
    real content, and the alternative is a hole in the file nobody can search for.
    """
    kept: list[_Run] = []
    for run in runs:
        if len(run.text.strip()) >= min_chars:
            kept.append(run)
            continue
        if kept:
            kept[-1].lines.extend(run.lines)
            kept[-1].end_line = run.end_line
            kept[-1].symbols.extend(run.symbols)
        else:
            stats.degenerate_dropped += 1
    return kept


def _with_overlap(relative_path: str, runs: list[_Run], overlap: int) -> list[PackedChunk]:
    """Turn runs into chunks, each carrying a tail of the one before it."""
    chunks: list[PackedChunk] = []
    for index, run in enumerate(runs):
        prefix = ""
        if overlap > 0 and index > 0:
            prefix = _tail_lines(runs[index - 1].text, overlap)
        chunks.append(PackedChunk(
            relative_path=relative_path,
            start_line=run.start_line,
            end_line=run.end_line,
            content=run.text,
            occurrences=((run.start_line, run.end_line),),
            symbols=tuple(dict.fromkeys(run.symbols)),
            overlap_prefix=prefix,
        ))
    return chunks


def _tail_lines(text: str, budget: int) -> str:
    """The last whole lines of `text` fitting in `budget`, with a trailing newline.

    Line-aligned: a tail starting mid-token embeds an identifier fragment, noise in both legs.

    The budget is a hard bound even for a single oversized line. Always taking one whole line
    (the old reading of "never return an empty overlap") let a 2,500-character log line become
    the next chunk's overlap: 2,501 characters against a 300 budget, a 5,058-character embedded
    text, and 17 of 640 chunks silently dropped for exceeding the model's context (step 4.4).
    It also swamps the chunk's meaning with its predecessor's. Such a line is a log or minified
    blob, where cutting inside a token costs little; losing the chunk costs everything.
    """
    lines = text.split("\n")
    taken: list[str] = []
    size = 0
    for line in reversed(lines):
        size += len(line) + 1
        if taken and size > budget:
            break
        taken.append(line)
    if not taken:
        return ""
    tail = "\n".join(reversed(taken))
    if len(tail) > budget:
        tail = _tail_characters(tail, budget)
    return tail + "\n" if tail else ""


def _tail_characters(text: str, budget: int) -> str:
    """The last `budget` characters, advanced past a nearby token boundary if there is one.

    Only reached for a single line longer than the whole overlap budget. Skipping to the next
    whitespace keeps the tail from opening mid-identifier, but only when that costs a small
    part of the budget; otherwise a line with no whitespace (base64, a minified bundle) would
    return nothing and lose the overlap entirely.
    """
    tail = text[-budget:]
    boundary = tail.find(" ")
    return tail[boundary + 1:] if 0 <= boundary <= budget // 4 else tail


def _collapse_duplicates(chunks: list[PackedChunk], stats: PackStats) -> list[PackedChunk]:
    """P11: identical content in one file becomes one chunk, with every span recorded.

    The first occurrence keeps its overlap prefix, so the collapsed chunk has exactly one
    embedded text and therefore one `contentHash`, which is what makes the key and the hash
    agree about how many documents exist.
    """
    by_content: dict[str, PackedChunk] = {}
    order: list[str] = []
    extra: dict[str, list[tuple[int, int]]] = {}

    for chunk in chunks:
        if chunk.content in by_content:
            stats.duplicates_collapsed += 1
            extra.setdefault(chunk.content, []).append((chunk.start_line, chunk.end_line))
            continue
        by_content[chunk.content] = chunk
        order.append(chunk.content)

    out: list[PackedChunk] = []
    for content in order:
        chunk = by_content[content]
        spans = chunk.occurrences + tuple(extra.get(content, ()))
        out.append(chunk if len(spans) == 1 else _with_occurrences(chunk, spans))
    return out


def _with_occurrences(chunk: PackedChunk, spans: tuple[tuple[int, int], ...]) -> PackedChunk:
    return PackedChunk(
        relative_path=chunk.relative_path,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        content=chunk.content,
        occurrences=spans,
        symbols=chunk.symbols,
        overlap_prefix=chunk.overlap_prefix,
    )


# -- corpus-level reporting ------------------------------------------------------------


@dataclass
class PackCounters:
    """What the Phase 3 structural gate measures."""

    files: int = 0
    chunks: int = 0
    duplicates_collapsed: int = 0
    degenerate_dropped: int = 0
    oversized_split: int = 0
    sizes: list[int] = field(default_factory=list)

    def record(self, result: PackResult) -> None:
        self.files += 1
        self.chunks += result.stats.chunks
        self.duplicates_collapsed += result.stats.duplicates_collapsed
        self.degenerate_dropped += result.stats.degenerate_dropped
        self.oversized_split += result.stats.oversized_split
        self.sizes.extend(len(chunk) for chunk in result.chunks)

    def percentile(self, fraction: float) -> int:
        if not self.sizes:
            return 0
        ordered = sorted(self.sizes)
        return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]

    def fraction_under(self, chars: int) -> float:
        if not self.sizes:
            return 0.0
        return sum(1 for size in self.sizes if size < chars) / len(self.sizes)

    def summary(self) -> str:
        return (f"{self.chunks} chunks from {self.files} files; "
                f"p50={self.percentile(0.5)} p90={self.percentile(0.9)}; "
                f"under 200 chars={self.fraction_under(200):.1%}; "
                f"{self.duplicates_collapsed} duplicates collapsed, "
                f"{self.degenerate_dropped} dropped, "
                f"{self.oversized_split} runs line-split")
