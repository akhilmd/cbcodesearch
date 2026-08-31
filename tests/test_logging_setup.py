"""P-INV-1: stdout belongs to MCP JSON-RPC.

These run in subprocesses on purpose. Installing the guard mutates `sys.stdout` for the
whole interpreter, and pytest's own capture would both hide the effect and be corrupted
by it. A child process is the only honest way to assert "stdout received exactly zero
bytes".
"""

from __future__ import annotations

import subprocess
import sys

CHILD_GUARDED = """
import logging, sys, warnings
from cbcodesearch import logging_setup

logging_setup.install(guard_stdout=True)

log = logging.getLogger("cbcodesearch.test")
log.info("info-marker")
log.warning("warning-marker")
log.error("error-marker")

warnings.warn("warning-module-marker")

# the failure modes this guard exists for: a stray print, a library writing straight
# to sys.stdout, and something that kept a reference to it before we swapped it
print("stray-print-marker")
sys.stdout.write("direct-write-marker\\n")
sys.stdout.flush()
"""

CHILD_PROTOCOL = """
from cbcodesearch import logging_setup

logging_setup.install(guard_stdout=True)
print("stray-print-marker")                       # -> stderr
logging_setup.protocol_stdout().write("PROTOCOL")  # -> real stdout
logging_setup.protocol_stdout().flush()
"""

CHILD_UNGUARDED = """
import logging
from cbcodesearch import logging_setup

logging_setup.install()
logging.getLogger("cbcodesearch.test").warning("warning-marker")
print("cli-output-marker")
"""


def run_child(source: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        check=False,
        **kwargs,
    )


def test_guarded_stdout_receives_zero_bytes():
    proc = run_child(CHILD_GUARDED)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "", f"stdout was not empty: {proc.stdout!r}"

    for marker in ("info-marker", "warning-marker", "error-marker",
                   "warning-module-marker", "stray-print-marker", "direct-write-marker"):
        assert marker in proc.stderr, f"{marker} missing from stderr"


def test_protocol_stdout_still_reaches_the_real_stream():
    """The guard must not make stdout unusable: the transport needs it."""
    proc = run_child(CHILD_PROTOCOL)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "PROTOCOL"
    assert "stray-print-marker" in proc.stderr


def test_unguarded_leaves_stdout_alone_for_cli_commands():
    proc = run_child(CHILD_UNGUARDED)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "cli-output-marker"
    assert "warning-marker" in proc.stderr


def test_log_level_from_env():
    src = (
        "import logging\n"
        "from cbcodesearch import logging_setup\n"
        "logging_setup.install()\n"
        "logging.getLogger('cbcodesearch.test').debug('debug-marker')\n"
    )
    quiet = run_child(src)
    assert "debug-marker" not in quiet.stderr

    loud = run_child(src, env={"CBCODESEARCH_LOG_LEVEL": "debug", "PATH": "/usr/bin:/bin"})
    assert "debug-marker" in loud.stderr

    junk = run_child(src, env={"CBCODESEARCH_LOG_LEVEL": "chatty", "PATH": "/usr/bin:/bin"})
    assert junk.returncode == 0, junk.stderr  # unknown level falls back, never raises


def test_set_level_applies_a_level_that_install_could_not_see():
    """A level configured in ~/.cbcodesearch/.env only reaches logging via Settings."""
    src = (
        "import logging\n"
        "from cbcodesearch import logging_setup\n"
        "logging_setup.install()\n"
        "logging_setup.set_level('debug')\n"
        "logging.getLogger('cbcodesearch.test').debug('debug-marker')\n"
        "logging_setup.set_level('nonsense')\n"
        "logging.getLogger('cbcodesearch.test').info('info-marker')\n"
    )
    proc = run_child(src)
    assert proc.returncode == 0, proc.stderr
    assert "debug-marker" in proc.stderr
    assert "info-marker" in proc.stderr
