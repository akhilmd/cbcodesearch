"""Spike server for s11: a minimal MCPServer whose tool deliberately writes to stdout.

argv[1] picks how the stdout guard is handed over to the transport:
  proxy:    logging_setup's guard stays installed (sys.stdout is our stderr proxy)
  released: guard installed, then sys.stdout restored just before the transport starts
  none:     no guard at all
"""
import os
import sys
from contextlib import asynccontextmanager

from cbcodesearch import logging_setup

mode = sys.argv[1]
if mode in ("proxy", "released", "lifespan"):
    logging_setup.install(guard_stdout=True)
else:
    logging_setup.install()

from mcp.server.mcpserver import MCPServer  # noqa: E402


@asynccontextmanager
async def lifespan(_server):
    # runs INSIDE stdio_server(), i.e. after the transport has claimed fd 1
    logging_setup.reinstall_guard()
    yield {}


server = MCPServer(name="s11", version="0.0.0",
                   lifespan=lifespan if mode == "lifespan" else None)


@server.tool(description="A tool that misbehaves on purpose.")
async def noisy() -> str:
    print("PYTHON-LEVEL-PRINT")                       # via sys.stdout
    os.write(1, b"FD-LEVEL-WRITE\n")                  # bypasses sys.stdout entirely
    return "ok"


if mode in ("released", "lifespan"):
    # hand the real stream back, or _is_backed_by_fd(sys.stdout, 1) fails and the
    # transport serves the protocol on our proxy's target, stderr
    logging_setup.release_for_transport()

server.run("stdio")
