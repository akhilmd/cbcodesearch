"""Splitting a file into the units that become chunks."""

from .fallback import line_windows
from .languages import EXTENSION_LANGUAGE, LanguageRules, language_for, rules_for
from .packer import (
    MIN_CHUNK_CHARS,
    PackCounters,
    PackedChunk,
    PackResult,
    PackStats,
    pack,
)
from .splitter import SplitCounters, SplitResult, SplitStats, count_error_nodes, split
from .units import Unit

__all__ = [
    "EXTENSION_LANGUAGE",
    "MIN_CHUNK_CHARS",
    "LanguageRules",
    "PackCounters",
    "PackResult",
    "PackStats",
    "PackedChunk",
    "SplitCounters",
    "SplitResult",
    "SplitStats",
    "Unit",
    "count_error_nodes",
    "language_for",
    "line_windows",
    "pack",
    "rules_for",
    "split",
]
