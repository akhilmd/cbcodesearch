"""AST splitting: file → units (spec §5.1 stage 3, findings 0.6).

One pass over the top level of the tree. Each top-level node is a *symbol* worth its own
unit, or *other* material (imports, package clauses, stray semicolons) grouped with its
neighbours rather than becoming forty one-line chunks.

Three ways AST chunking fails, each handled here:

**Doc comments are attached, not orphaned.** In Go, C++, TypeScript, Java and Rust the
comment above a function is its *sibling*; split naively, comment and function become two
chunks that each rank worse than the whole. Rust also allows `#[attribute]` between them;
Python needs no attachment because its docstring is inside the definition's span.

**Fallbacks are counted.** A size limit that silently sends large files to the line
splitter can go unnoticed indefinitely. Every unit list carries a `SplitStats` naming the
strategy and, when it fell back, why.

**Parse errors are counted per file.** 6 of 40 large C++ files contain `ERROR` nodes
(findings 0.6); their chunk boundaries are untrustworthy, and a climbing fraction means
quietly degrading search, so the number is reported rather than inferred.

Parsing runs on the event loop deliberately: findings 0.6 (P-INV-28) measured that
py-tree-sitter does not release the GIL, threads buy nothing, processes are 4.5x worse, and
parsing is 0.1% of indexing cost. The caller yields between files, so a `search` arriving
mid-index waits at most one file's parse.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .fallback import DEFAULT_MAX_CHARS, line_windows
from .languages import LanguageRules, get_parser, language_for, rules_for
from .units import Unit

log = logging.getLogger(__name__)

#: Node types that name something, in rough order of how specific they are. Used only
#: when a grammar does not expose a `name` field.
_NAME_NODE_SUFFIXES = ("identifier", "name", "word")

#: A symbol whose doc comment is separated from it by more than this many blank lines is
#: not being documented by it. One blank line is a common house style; three means the
#: comment belongs to the section, not the function.
MAX_DOC_GAP_LINES = 1


@dataclass
class SplitStats:
    """What happened to one file, in the terms the Phase 3 gate reports."""

    language: str | None = None
    #: "ast" or "fallback".
    strategy: str = "fallback"
    #: Why the fallback was taken, when it was. None on the AST path.
    fallback_reason: str | None = None
    error_nodes: int = 0
    units: int = 0
    symbols: int = 0
    documented_symbols: int = 0
    total_chars: int = 0

    @property
    def used_ast(self) -> bool:
        return self.strategy == "ast"


@dataclass
class SplitCounters:
    """Aggregate over many files: what `index` reports and the gate checks."""

    files: int = 0
    ast_files: int = 0
    fallback_files: int = 0
    empty_files: int = 0
    fallback_reasons: dict[str, int] = field(default_factory=dict)
    files_with_errors: int = 0
    error_nodes: int = 0
    ast_chars: int = 0
    fallback_chars: int = 0
    languages: dict[str, int] = field(default_factory=dict)

    def record(self, stats: SplitStats) -> None:
        self.files += 1
        if stats.language:
            self.languages[stats.language] = self.languages.get(stats.language, 0) + 1
        if stats.strategy == "empty":
            self.empty_files += 1
        elif stats.used_ast:
            self.ast_files += 1
            self.ast_chars += stats.total_chars
        else:
            self.fallback_files += 1
            self.fallback_chars += stats.total_chars
            reason = stats.fallback_reason or "unknown"
            self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        if stats.error_nodes:
            self.files_with_errors += 1
            self.error_nodes += stats.error_nodes

    @property
    def ast_char_fraction(self) -> float:
        """The Phase 3 gate's ">95% of bytes down the AST path" measure."""
        total = self.ast_chars + self.fallback_chars
        return self.ast_chars / total if total else 0.0

    def summary(self) -> str:
        parts = [f"{self.files} files, {self.ast_char_fraction:.1%} of characters via AST"]
        if self.empty_files:
            parts.append(f"{self.empty_files} empty")
        if self.fallback_files:
            reasons = ", ".join(f"{reason}={count}" for reason, count
                                in sorted(self.fallback_reasons.items(),
                                          key=lambda item: -item[1]))
            parts.append(f"{self.fallback_files} fell back ({reasons})")
        if self.files_with_errors:
            parts.append(f"{self.files_with_errors} files contain "
                         f"{self.error_nodes} parse errors")
        return "; ".join(parts)


@dataclass(frozen=True, slots=True)
class SplitResult:
    units: tuple[Unit, ...]
    stats: SplitStats


def split(relative_path: str, content: str, *,
          max_chars: int = DEFAULT_MAX_CHARS) -> SplitResult:
    """Split one file into units, by AST where possible and line windows otherwise."""
    lines = content.split("\n")
    stats = SplitStats(total_chars=len(content))
    stats.language = language_for(relative_path)

    # An empty or whitespace-only file is neither an AST success nor a fallback; saying
    # "fallback" is a small lie that adds up (three empty `__init__.py` files moved a
    # corpus's reported AST coverage). It must not produce a unit either: `"".split("\n")`
    # is one empty line, and a chunk of nothing gets embedded, stored and ranked against
    # real code.
    if not content.strip():
        stats.strategy = "empty"
        return SplitResult(units=(), stats=stats)

    language = stats.language
    if language is None:
        return _fallback(lines, stats, "no-grammar-for-extension", max_chars)

    rules = rules_for(language)
    parser = get_parser(language)
    if parser is None or rules is None:
        return _fallback(lines, stats, "grammar-unavailable", max_chars)

    source = content.encode("utf-8")
    try:
        tree = parser.parse(source)
    except Exception as exc:  # noqa: BLE001 - a grammar can raise anything
        log.debug("parse failed for %s: %s", relative_path, exc)
        return _fallback(lines, stats, "parse-raised", max_chars)

    root = tree.root_node
    stats.error_nodes = count_error_nodes(root)

    # A root that does not reach the last line means the parser gave up part way; the tail
    # would be silently missing from the corpus, exactly what the fallback exists to prevent.
    if root.end_point[0] < len(lines) - 1 and content[root.end_byte:].strip() != "":
        return _fallback(lines, stats, "incomplete-parse", max_chars)

    units = _units_from_tree(root, lines, rules)
    if not units:
        return _fallback(lines, stats, "no-top-level-nodes", max_chars)

    stats.strategy = "ast"
    stats.units = len(units)
    stats.symbols = sum(1 for unit in units if unit.kind == "symbol")
    stats.documented_symbols = sum(1 for unit in units if unit.has_doc)
    return SplitResult(units=tuple(units), stats=stats)


def _fallback(lines: list[str], stats: SplitStats, reason: str,
              max_chars: int) -> SplitResult:
    stats.strategy = "fallback"
    stats.fallback_reason = reason
    units = line_windows(lines, max_chars=max_chars)
    stats.units = len(units)
    return SplitResult(units=tuple(units), stats=stats)


# -- reading the tree ------------------------------------------------------------------


def count_error_nodes(root) -> int:
    """`ERROR` and missing nodes anywhere in the tree.

    Clean subtrees are pruned via `has_error`, so a cleanly parsed file costs one check
    rather than a full walk. An error node's own guts are not descended into, since
    everything under it is noise from the same failure.
    """
    if not root.has_error:
        return 0

    found = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            found += 1
            continue
        if node.has_error:
            stack.extend(node.children)
    return found


def _units_from_tree(root, lines: list[str], rules: LanguageRules) -> list[Unit]:
    """Top-level children into units, tiling the file exactly.

    Each unit is stretched back to the line after its predecessor ends, so blank lines,
    stray comments and anything the grammar did not surface still land in the corpus
    attached to the construct that follows them. Nothing falls between two units.
    """
    spans = _top_level_spans(root, rules)
    if not spans:
        return []

    units: list[Unit] = []
    cursor = 1
    for span in spans:
        # Tiling is enforced here rather than trusted: a unit begins where the last ended,
        # and a span already wholly consumed is dropped. Grammars produce overlapping
        # top-level siblings more often than one would like (markdown sections, C++
        # declarations followed by a bare `;`), and an overlap silently duplicates content
        # into two chunks: real text embedded twice, ranking against itself.
        if span.end_line < cursor:
            continue
        start = cursor
        end = max(span.end_line, cursor)
        doc_lines = span.doc_lines + (span.start_line - start) if span.doc_lines else 0
        units.append(Unit(
            start_line=start,
            end_line=end,
            text="\n".join(lines[start - 1:end]),
            symbol=span.symbol,
            node_type=span.node_type,
            kind=span.kind,
            doc_lines=max(0, doc_lines),
        ))
        cursor = end + 1

    # Whatever trails the last top-level node (a closing comment, a blank line) belongs to
    # the file too.
    if cursor <= len(lines):
        last = units[-1]
        units[-1] = Unit(
            start_line=last.start_line,
            end_line=len(lines),
            text="\n".join(lines[last.start_line - 1:]),
            symbol=last.symbol,
            node_type=last.node_type,
            kind=last.kind,
            doc_lines=last.doc_lines,
        )
    return units


@dataclass(frozen=True, slots=True)
class _Span:
    start_line: int
    end_line: int
    symbol: str | None
    node_type: str | None
    kind: str
    doc_lines: int


def _top_level_spans(root, rules: LanguageRules) -> list[_Span]:
    """One span per top-level construct, with doc comments folded in.

    Comments and interveners are *held* rather than emitted: a comment is only a doc
    comment once something documentable follows it closely enough. Held nodes that turn
    out to document nothing are flushed as ordinary material, so no line is lost either
    way.
    """
    spans: list[_Span] = []
    held: list = []          # comments and interveners waiting for something to document
    other: list = []         # top-level material that is not a symbol

    def flush_other() -> None:
        if other:
            spans.append(_Span(other[0].start_point[0] + 1, _end_line(other[-1]),
                               None, other[0].type, "other", 0))
            other.clear()

    def hold_becomes_other() -> None:
        other.extend(held)
        held.clear()

    for node in root.children:
        if node.type in rules.comments and not rules.doc_is_internal:
            if held and _line_gap(held[-1], node) > MAX_DOC_GAP_LINES:
                hold_becomes_other()
            held.append(node)
            continue
        if node.type in rules.interveners and held:
            held.append(node)
            continue

        if _is_symbol(node, rules):
            doc_lines = 0
            start = node.start_point[0] + 1
            if held and _line_gap(held[-1], node) <= MAX_DOC_GAP_LINES:
                start = held[0].start_point[0] + 1
                doc_lines = node.start_point[0] - held[0].start_point[0]
                held.clear()
            else:
                hold_becomes_other()
            flush_other()
            spans.append(_Span(start, _end_line(node), symbol_name(node, rules),
                               node.type, "symbol", doc_lines))
            continue

        hold_becomes_other()
        other.append(node)

    hold_becomes_other()
    flush_other()
    spans.sort(key=lambda span: (span.start_line, span.end_line))
    return spans


def _end_line(node) -> int:
    """The last line a node actually has content on, 1-based.

    A node that ends at column 0 of a row ends before that row, not on it: tree-sitter
    reports the position after the final character. Taking `end_point[0] + 1` at face
    value made consecutive siblings share a line, so units overlapped instead of tiling
    and every such file came out longer than it went in (906 of kv_engine's files).
    """
    row = node.end_point[0]
    if node.end_point[1] == 0 and row > node.start_point[0]:
        row -= 1
    return row + 1


def _line_gap(earlier, later) -> int:
    """Blank lines between the end of one node and the start of the next."""
    return later.start_point[0] - earlier.end_point[0] - 1


def _is_symbol(node, rules: LanguageRules) -> bool:
    if node.type in rules.symbols:
        return True
    # A wrapper counts when what it wraps does: `export const x = 1` is a symbol,
    # `export { a, b }` is a re-export and can be grouped with its neighbours.
    return node.type in rules.wrappers and any(
        child.type in rules.symbols for child in node.named_children)


def symbol_name(node, rules: LanguageRules) -> str | None:
    """The name of the construct, or None when the grammar does not offer one.

    Wrappers are unwrapped first: TypeScript's `export_statement` and Python's
    `decorated_definition` own the span we want but not the name.
    """
    target = _unwrap(node, rules)

    named = target.child_by_field_name("name")
    if named is not None and named.text:
        return named.text.decode("utf-8", errors="replace")

    declarator = target.child_by_field_name("declarator")
    if declarator is not None:
        found = _first_identifier(declarator, rules)
        if found:
            return found
    return _first_identifier(target, rules)


def _unwrap(node, rules: LanguageRules):
    seen = 0
    while node.type in rules.wrappers and seen < 4:
        inner = next((child for child in node.named_children
                      if child.type in rules.symbols), None)
        if inner is None:
            break
        node, seen = inner, seen + 1
    return node


def _first_identifier(node, rules: LanguageRules) -> str | None:
    """The first identifier-ish node, without descending into bodies.

    The body guard is what stops a C++ function being named after the first local
    variable declared inside it.
    """
    stack = list(node.named_children)
    while stack:
        current = stack.pop(0)
        if current.type in rules.bodies:
            continue
        if current.type.endswith(_NAME_NODE_SUFFIXES) and current.text:
            return current.text.decode("utf-8", errors="replace")
        stack.extend(current.named_children)
    return None
