"""The unit of splitting: a line-aligned span with what the AST knew about it.

A *unit* is not yet a chunk. Step 3.2 produces units (one per top-level construct, doc
comment attached, symbol named); step 3.3 packs them into chunks against the size budget,
prefers leaves, collapses duplicates and drops degenerate ones. Keeping them apart lets the
packing rules change without touching the per-language tree reading.

Units of one file **tile it exactly**: unit *n* ends on the line before unit *n+1* starts,
from line 1 to the final line. That lets the Phase 3 gate say what fraction of a corpus's
bytes took the AST path, and makes a dropped unit a visible hole rather than a silent one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Unit:
    """One line-aligned span of a file. Lines are 1-based and inclusive at both ends."""

    start_line: int
    end_line: int
    text: str
    #: The name the AST gave this construct, when it named one.
    symbol: str | None = None
    #: The tree-sitter node type behind it, for debugging and for language-aware packing.
    node_type: str | None = None
    #: "symbol": a named construct; "other": top-level material between symbols (imports,
    #: package clauses); "window": produced by the line-window fallback.
    kind: str = "symbol"
    #: Leading lines of `text` before the construct's own first line: its attached doc
    #: comment plus any blank lines folded in with it. 0 when no doc comment was attached,
    #: which is what makes `has_doc` trustworthy.
    doc_lines: int = 0

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1

    @property
    def has_doc(self) -> bool:
        return self.doc_lines > 0

    def __len__(self) -> int:
        return len(self.text)
