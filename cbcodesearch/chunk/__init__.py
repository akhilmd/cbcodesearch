"""Splitting a file into the units that become chunks."""

from .fallback import line_windows
from .languages import EXTENSION_LANGUAGE, LanguageRules, language_for, rules_for
from .splitter import SplitCounters, SplitResult, SplitStats, count_error_nodes, split
from .units import Unit

__all__ = [
    "EXTENSION_LANGUAGE",
    "LanguageRules",
    "SplitCounters",
    "SplitResult",
    "SplitStats",
    "Unit",
    "count_error_nodes",
    "language_for",
    "line_windows",
    "rules_for",
    "split",
]
