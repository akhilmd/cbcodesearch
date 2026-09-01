"""Stderr-only logging, installed before anything else. [P-INV-1]

stdout belongs to the MCP JSON-RPC framing. One stray `print`, banner, progress bar or
library warning corrupts the protocol, and the failure surfaces far from its cause: the
harness reports a parse error, not "your dependency printed".

Two defences, deliberately separable:

1. `install()` points the `logging` module at stderr and routes `warnings` through it.
   Always safe, always on.
2. `install(guard_stdout=True)` also *replaces* `sys.stdout` with a proxy onto stderr and
   hands the real stream to `protocol_stdout()`. Only the stdio transport gets the true
   stdout; accidental writes land on stderr, visible but harmless. This is the Python
   form of a console redirect, which existed for exactly this reason.

The guard is off for ordinary CLI commands, where writing to stdout is the point.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import TextIO

_installed = False
_protocol_stdout: TextIO | None = None

_LEVELS = {"debug", "info", "warning", "error", "critical"}

#: Libraries that log a line per HTTP request or connection at INFO. At our INFO they
#: bury our output; at our DEBUG they are exactly what you want, so raise their floor
#: rather than silencing them.
_NOISY = ("httpx", "httpcore", "urllib3")


class _StderrProxy:
    """Stand-in for `sys.stdout` that forwards everything to the real stderr.

    Not a TextIOWrapper subclass on purpose: it must survive whatever a careless library
    does to it (`.write`, `.flush`, `.isatty`, `print(file=...)`) without ever holding a
    handle on the protocol stream.
    """

    def __init__(self, target: TextIO) -> None:
        self._target = target

    def write(self, s: str) -> int:
        return self._target.write(s)

    def writelines(self, lines) -> None:
        self._target.writelines(lines)

    def flush(self) -> None:
        self._target.flush()

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._target.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._target, "encoding", "utf-8")

    @property
    def buffer(self):
        return getattr(self._target, "buffer", None)

    def __getattr__(self, name):
        return getattr(self._target, name)


def resolve_level() -> int:
    """CBCODESEARCH_LOG_LEVEL -> a logging level.

    Read from the process environment, not `config.py`: this module must be importable
    and installable *before* config, which imports pydantic and a good deal else.
    """
    raw = (os.environ.get("CBCODESEARCH_LOG_LEVEL") or "info").strip().lower()
    if raw not in _LEVELS:
        raw = "info"
    return getattr(logging, raw.upper())


def install(*, guard_stdout: bool = False, force: bool = False) -> None:
    """Configure logging to stderr. Idempotent; call it first, from every entry point."""
    global _installed

    if _installed and not force:
        if guard_stdout:
            _guard()
        return

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.addHandler(handler)
    root.setLevel(resolve_level())

    # `warnings` defaults to stderr already, but only when nothing has captured it;
    # routing it through logging keeps one destination and one format.
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    _quiet_noisy_libraries(root.level)

    _installed = True
    if guard_stdout:
        _guard()


def _quiet_noisy_libraries(our_level: int) -> None:
    for name in _NOISY:
        logging.getLogger(name).setLevel(max(logging.WARNING, our_level))


def set_level(level: str | int) -> None:
    """Re-apply the level once `Settings` is built.

    `install()` runs before anything else imports, so it reads the process environment
    directly and cannot see a `CBCODESEARCH_LOG_LEVEL` in `~/.cbcodesearch/.env`. Commands that
    build `Settings` call this to close the gap.
    """
    if isinstance(level, str):
        level = getattr(logging, level.strip().upper(), logging.INFO)
    logging.getLogger().setLevel(level)
    _quiet_noisy_libraries(level)


def _guard() -> None:
    global _protocol_stdout
    if _protocol_stdout is not None:
        return
    _protocol_stdout = sys.stdout
    sys.stdout = _StderrProxy(sys.stderr)  # type: ignore[assignment]


def release_for_transport() -> TextIO:
    """Put the real stdout back on `sys.stdout`, and return it.

    The MCP stdio transport protects fd 1 only if `sys.stdout.buffer.fileno() == 1`. Our
    proxy answers 2, so the transport would serve the protocol on the passed stream's
    buffer (stderr) and never answer a request (measured, s11). Hand the real stream back
    before starting the transport; `reinstall_guard()` restores ours once the transport
    has claimed the descriptor.
    """
    real = protocol_stdout()
    sys.stdout = real
    return real


def reinstall_guard() -> None:
    """Re-point `sys.stdout` at stderr, after the transport has claimed fd 1.

    The transport's claim is fd-level: it catches raw `os.write(1)` and child processes
    but *not* a buffered Python `print`, which sits in stdout's BufferedWriter until
    interpreter exit, when the claim is released and fd 1 is the wire again. Measured in
    s11: the stray print reached the client as a JSON parse error. The two guards are
    complementary, not redundant.
    """
    if _protocol_stdout is None:  # nothing was ever guarded
        return
    sys.stdout = _StderrProxy(sys.stderr)  # type: ignore[assignment]


def protocol_stdout() -> TextIO:
    """The real stdout, reserved for MCP JSON-RPC framing.

    Only the stdio transport may write here. Returns the live `sys.stdout` when the
    guard is not installed, so non-serve callers still get something sensible.
    """
    return _protocol_stdout if _protocol_stdout is not None else sys.stdout


def is_guarded() -> bool:
    return _protocol_stdout is not None
