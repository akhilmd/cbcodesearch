"""Step 0.6: tree-sitter spike.

  1. Grammar coverage: Go, C++, Python, TypeScript, Java, Rust via tree-sitter-language-pack
  2. Real-file parse health: ERROR/MISSING nodes, does the root span the whole input?
  3. INPUT-SIZE LIMIT: where the AST path silently stops being taken above some size
  4. Does py-tree-sitter release the GIL during parse? (§3.3 assumes it)
  5. Node types we will need for symbol extraction, per language
"""
import concurrent.futures as cf, os, statistics, time
from pathlib import Path
from tree_sitter_language_pack import get_parser, get_language

HOME = Path.home()
LANGS = {
    "go":         (HOME/"mirrors/plasma", "*.go"),
    "cpp":        (HOME/"mirrors/kv_engine", "*.cc"),
    "python":     (Path(__file__).resolve().parent.parent
                   / ".venv/lib/python3.11/site-packages/couchbase", "*.py"),
    "typescript": (HOME/"mirrors/typescript-corpus", "*.ts"),
    "java":       (HOME/"projects/monorepo/analytics/java-dcp-client/src/main/java", "*.java"),
    "rust":       (HOME/"mirrors/rust-corpus", "*.rs"),
}
def ok(l,d=""):   print(f"  \033[32mOK\033[0m   {l:<44} {d}")
def bad(l,d=""):  print(f"  \033[31mFAIL\033[0m {l:<44} {d}")
def note(l,d=""): print(f"  --   {l:<44} {d}")

def health(tree, src):
    errs = miss = 0
    stack=[tree.root_node]
    while stack:
        n=stack.pop()
        if n.type=="ERROR" or n.is_error: errs+=1
        if n.is_missing: miss+=1
        stack.extend(n.children)
    spans = tree.root_node.end_byte >= len(src.rstrip(b"\n \t"))
    return errs, miss, spans

print("="*80, "\n1-2. GRAMMAR COVERAGE + REAL-FILE PARSE HEALTH\n" + "="*80)
biggest = {}
for lang,(root,glob) in LANGS.items():
    try:
        parser = get_parser(lang)
    except Exception as e:
        bad(f"{lang}: get_parser", str(e)[:80]); continue
    files = sorted(root.rglob(glob), key=lambda p: p.stat().st_size, reverse=True)[:40] if root.exists() else []
    if not files:
        bad(f"{lang}: no sample files", str(root)); continue
    tot_err=tot=0; sizes=[]
    for f in files:
        src=f.read_bytes(); sizes.append(len(src))
        e,m,spans = health(parser.parse(src), src)
        tot_err += 1 if e else 0; tot += 1
        if not spans: bad(f"{lang}: root does not span {f.name}", f"{len(src)}B")
    biggest[lang]=files[0]
    ok(f"{lang}: {tot} files parsed",
       f"clean {tot-tot_err}/{tot}, largest {max(sizes)/1024:.0f}KB ({files[0].name})")

print("\n" + "="*80, "\n3. INPUT-SIZE LIMIT\n" + "="*80)
go_parser = get_parser("go")
unit = b'func f%d(x int) int {\n\t// some comment padding here\n\treturn x + %d\n}\n\n'
for target in (8, 32, 64, 256, 1024, 4096):
    src=b""; i=0
    while len(src) < target*1024:
        src += unit % (i, i); i+=1
    t0=time.monotonic(); tree=go_parser.parse(src); dt=time.monotonic()-t0
    e,m,spans = health(tree, src)
    funcs=sum(1 for c in tree.root_node.children if c.type=="function_declaration")
    good = spans and e==0 and funcs==i
    (ok if good else bad)(f"{target:>5}KB synthetic Go",
        f"{funcs}/{i} funcs, errors={e}, root spans input={spans}, {dt*1000:.0f}ms")

print("\n  same test on the largest real file per language:")
for lang,f in biggest.items():
    src=f.read_bytes(); p=get_parser(lang)
    e,m,spans=health(p.parse(src), src)
    (ok if spans and e==0 else note)(f"{lang}: {f.name}", f"{len(src)/1024:.0f}KB, errors={e}, spans={spans}")

print("\n" + "="*80, "\n4. DOES parse() RELEASE THE GIL?\n" + "="*80)
src = biggest["cpp"].read_bytes() if "cpp" in biggest else b"int main(){}"
lang = "cpp" if "cpp" in biggest else "go"
N = 24
def work(_):
    return get_parser(lang).parse(src).root_node.child_count
for _ in range(4): work(0)                       # warm
t0=time.monotonic(); [work(i) for i in range(N)]; serial=time.monotonic()-t0
for threads in (2,4,8):
    with cf.ThreadPoolExecutor(threads) as ex:
        t0=time.monotonic(); list(ex.map(work, range(N))); par=time.monotonic()-t0
    speedup = serial/par
    verdict = "GIL RELEASED" if speedup > 1.5 else "GIL HELD (serialised)"
    (ok if speedup>1.5 else bad)(f"{threads} threads vs serial",
        f"{serial*1000:.0f}ms -> {par*1000:.0f}ms, speedup {speedup:.2f}x  [{verdict}]")
note("cores available", str(os.cpu_count()))

print("\n" + "="*80, "\n5. TOP-LEVEL NODE TYPES (symbol extraction targets)\n" + "="*80)
for lang,f in biggest.items():
    tree=get_parser(lang).parse(f.read_bytes())
    types={}
    for c in tree.root_node.children: types[c.type]=types.get(c.type,0)+1
    top=sorted(types.items(), key=lambda kv:-kv[1])[:6]
    note(lang, ", ".join(f"{t}({n})" for t,n in top))
