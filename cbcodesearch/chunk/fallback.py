"""Line-window splitting, for when there is no AST to split by (spec §5.1 stage 3).

Used when the language has no grammar, the grammar cannot be loaded, or the parse is
unusable. A real outcome, not an error, but it must be **counted**: an uncounted fallback
means inputs quietly stop taking the AST path and search results get gradually worse for
no visible reason.

Windows break on line boundaries, never mid-line, so `start_line`/`end_line` stay
meaningful for jumping to the source.
"""

from __future__ import annotations

from .units import Unit

#: A window is closed once adding the next line would cross this. A single line longer
#: than the budget becomes its own oversized window rather than being cut in half.
DEFAULT_MAX_CHARS = 2500


def line_windows(lines: list[str], *, max_chars: int = DEFAULT_MAX_CHARS,
                 start_line: int = 1) -> list[Unit]:
    """Consecutive windows of at most `max_chars`, aligned to line boundaries.

    No overlap here: overlap belongs to packing (§5.1 stage 3, P12), where it is added to
    the embedded text only and kept out of chunk identity.
    """
    if not lines:
        return []

    units: list[Unit] = []
    window: list[str] = []
    window_start = start_line
    size = 0

    for offset, line in enumerate(lines):
        length = len(line) + 1  # the newline that `splitlines` removed
        if window and size + length > max_chars:
            units.append(_window(window, window_start))
            window, size = [], 0
            window_start = start_line + offset
        window.append(line)
        size += length

    if window:
        units.append(_window(window, window_start))
    return units


def _window(lines: list[str], start_line: int) -> Unit:
    return Unit(
        start_line=start_line,
        end_line=start_line + len(lines) - 1,
        text="\n".join(lines),
        kind="window",
    )
