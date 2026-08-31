"""s11: how does our Python-level stdout guard interact with mcp 2.x's fd-level one?

Reading `mcp/server/stdio.py` showed something the plan did not know: `stdio_server()`
CLAIMS fd 1. It dups the real wire to a private high fd, then points fd 1 at a dup of
fd 2, so while serving, *every* stray write to fd 1 (Python, C library, or child process)
lands on stderr instead of the protocol.

That is strictly stronger than our proxy. But it decides by asking
`sys.stdout.buffer.fileno() == 1`, and our proxy answers 2. If that check fails,
`_claim_fd` returns the passed stream's buffer unclaimed, which for our proxy is STDERR's
buffer: the server would speak JSON-RPC on stderr and be silent on the wire.

Three modes, one question each:
  proxy:    does the guard actually break the transport, as the code reading predicts?
  released: does restoring sys.stdout before serving give us the SDK's fd-level claim?
  none:     what does the SDK do on its own?
"""
import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

HERE = Path(__file__).parent
REPO = HERE.parent


def ok(label, detail=""):
    print(f"  \033[32mOK\033[0m   {label:<52} {detail}")


def bad(label, detail=""):
    print(f"  \033[31mFAIL\033[0m {label:<52} {detail}")


def note(label, detail=""):
    print(f"  --   {label:<52} {detail}")


async def probe(mode: str) -> dict:
    errlog_path = HERE / f"s11-stderr-{mode}.log"
    result: dict = {"mode": mode}
    with errlog_path.open("w+") as errlog:
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(HERE / "s11_server.py"), mode],
            cwd=str(REPO),
            env={**os.environ},
        )
        try:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), timeout=15)
                    tools = await session.list_tools()
                    result["tools"] = [t.name for t in tools.tools]
                    called = await asyncio.wait_for(session.call_tool("noisy", {}), timeout=15)
                    result["call"] = called.content[0].text if called.content else None
        except Exception as exc:  # noqa: BLE001 (the failure mode IS the finding)
            result["error"] = f"{type(exc).__name__}: {exc}"
    result["stderr"] = errlog_path.read_text()
    return result


async def main():
    print("=" * 86)
    print("s11. Python-level stdout guard vs mcp 2.x's fd-level claim")
    print("=" * 86)

    for mode in ("proxy", "released", "none", "lifespan"):
        print(f"\n--- mode: {mode} ---")
        r = await probe(mode)
        stderr = r.get("stderr", "")

        if "error" in r:
            (bad if mode != "proxy" else ok)(
                "round trip", r["error"][:80])
        else:
            ok("round trip", f"tools={r.get('tools')} call={r.get('call')!r}")

        # Where did the tool's two stray writes land?
        for marker, kind in (("PYTHON-LEVEL-PRINT", "sys.stdout write"),
                             ("FD-LEVEL-WRITE", "raw os.write(1)")):
            if marker in stderr:
                ok(f"{kind} diverted to stderr")
            elif "error" in r:
                note(f"{kind}", "never got that far")
            else:
                bad(f"{kind} NOT on stderr", "it reached the wire or vanished")

        if "protocol on stderr" not in stderr and '"jsonrpc"' in stderr:
            bad("JSON-RPC found on STDERR", "the transport is speaking on the wrong stream")

    print("\nInterpretation: 'proxy' failing is the finding; the guard must be released "
          "before the transport starts.")


asyncio.run(main())
