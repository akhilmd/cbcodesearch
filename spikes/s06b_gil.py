"""0.6 follow-up: the first GIL test built a parser inside the timed function, which
may have dominated. Retest with per-thread parsers, timing parse() alone. Also: is
get_parser cached (shared across threads, hence unsafe), and does multiprocessing help
if the GIL really is held?"""
import concurrent.futures as cf, os, threading, time
from pathlib import Path
from tree_sitter_language_pack import get_parser

SRC = sorted((Path.home()/"mirrors/kv_engine").rglob("*.cc"),
             key=lambda p: p.stat().st_size, reverse=True)[0].read_bytes()
N = 24
print(f"source: {len(SRC)/1024:.0f}KB C++, {N} parses, {os.cpu_count()} cores\n")

a, b = get_parser("cpp"), get_parser("cpp")
print(f"get_parser returns the same object twice: {a is b}  "
      f"(shared parser across threads would be unsafe)\n")

_tl = threading.local()
def parse_only(_):
    p = getattr(_tl, "p", None)
    if p is None: p = _tl.p = get_parser("cpp")
    return p.parse(SRC).root_node.child_count

for _ in range(4): parse_only(0)
t0 = time.monotonic(); [parse_only(i) for i in range(N)]; serial = time.monotonic() - t0
print(f"serial                    {serial*1000:7.0f}ms   ({len(SRC)*N/serial/1e6:.1f} MB/s)")
for th in (2, 4, 8):
    with cf.ThreadPoolExecutor(th) as ex:
        t0 = time.monotonic(); list(ex.map(parse_only, range(N))); par = time.monotonic() - t0
    print(f"{th} threads (per-thread parser) {par*1000:7.0f}ms   speedup {serial/par:.2f}x")

def _mp(_):
    from tree_sitter_language_pack import get_parser as g
    return g("cpp").parse(SRC).root_node.child_count
if __name__ == "__main__":
    for w in (4,):
        with cf.ProcessPoolExecutor(w) as ex:
            t0 = time.monotonic(); list(ex.map(_mp, range(N))); par = time.monotonic() - t0
        print(f"{w} processes              {par*1000:7.0f}ms   speedup {serial/par:.2f}x "
              f"(includes process + grammar load)")

    print("\nwhere the time goes for one parse:")
    t0=time.monotonic(); p=get_parser("cpp"); print(f"  get_parser(): {(time.monotonic()-t0)*1000:.2f}ms")
    t0=time.monotonic(); p.parse(SRC);        print(f"  parse():      {(time.monotonic()-t0)*1000:.2f}ms")
