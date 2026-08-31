"""Step 0.7: Ollama spike.

  1. /api/show: served context length vs our 2500-char chunk budget
  2. dimension probe (never hardcode 768)
  3. /api/embed batch shape and batch-size limits
  4. THE SILENT TRUNCATION TRAP: where does input actually stop mattering?
  5. per-model task prefixes really differentiate doc vs query (P-INV-13)
  6. throughput, for the ETA story
"""
import asyncio, json, math, statistics, time
import httpx

HOST = "http://127.0.0.1:11434"
MODEL = "embeddinggemma"
DOC_P, QRY_P = "title: none | text: ", "task: search result | query: "
def ok(l,d=""):   print(f"  \033[32mOK\033[0m   {l:<46} {d}")
def bad(l,d=""):  print(f"  \033[31mFAIL\033[0m {l:<46} {d}")
def note(l,d=""): print(f"  --   {l:<46} {d}")
def cos(a,b):
    n=math.sqrt(sum(x*x for x in a))*math.sqrt(sum(y*y for y in b))
    return sum(x*y for x,y in zip(a,b))/(n or 1)

async def embed(c, texts, model=MODEL, **kw):
    r = await c.post(f"{HOST}/api/embed", json={"model":model,"input":texts,**kw}, timeout=300)
    r.raise_for_status(); return r.json()

async def main():
  async with httpx.AsyncClient() as c:
    print("="*80, "\n1. /api/show: context length vs our chunk budget\n" + "="*80)
    r = await c.post(f"{HOST}/api/show", json={"model":MODEL}, timeout=60)
    info = r.json()
    mi = info.get("model_info", {})
    ctx = next((v for k,v in mi.items() if k.endswith("context_length")), None)
    emb = next((v for k,v in mi.items() if k.endswith("embedding_length")), None)
    note("architecture", mi.get("general.architecture","?"))
    note("model_info context_length", str(ctx))
    note("model_info embedding_length", str(emb))
    note("parameters block", (info.get("parameters") or "(none)").replace("\n"," | ")[:100])
    budget_tokens = 2500/4 + 20
    (ok if ctx and ctx > budget_tokens else bad)(
        "served context vs 2500-char chunk (~645 tok)",
        f"{ctx} tokens: {'ample' if ctx and ctx>budget_tokens else 'TOO SMALL'}")

    print("\n" + "="*80, "\n2. DIMENSION PROBE\n" + "="*80)
    d = await embed(c, ["probe"])
    dim = len(d["embeddings"][0])
    (ok if dim==emb else note)("probe dimension", f"{dim}" + (f" (matches model_info {emb})" if dim==emb else f" (model_info says {emb})"))

    print("\n" + "="*80, "\n3. BATCH SHAPE AND LIMITS\n" + "="*80)
    d = await embed(c, ["alpha","beta","gamma"])
    note("response keys", str(sorted(d.keys())))
    ok("list input -> list output", f"3 in, {len(d['embeddings'])} out, dim {len(d['embeddings'][0])}")
    note("timing fields", ", ".join(k for k in d if "duration" in k) or "none")
    text = "func Example() error { return nil }\n" * 8      # ~290 chars
    for n in (1, 8, 32, 64, 128, 256):
        try:
            t0=time.monotonic(); dd=await embed(c, [text]*n); dt=time.monotonic()-t0
            ok(f"batch of {n:>4}", f"{len(dd['embeddings'])} vectors, {dt*1000:>6.0f}ms, {n/dt:>6.1f} texts/s")
        except Exception as e:
            bad(f"batch of {n:>4}", f"{type(e).__name__}: {str(e)[:90]}"); break

    print("\n" + "="*80, "\n4. SILENT TRUNCATION: where does input stop mattering?\n" + "="*80)
    base = "package storage\n\nfunc Reclaim(ctx context.Context) error {\n\treturn nil\n}\n"
    marker = "\n// SENTINEL zzqqxx unique trailing marker that should change the vector\n"
    prev=None
    for chars in (500, 1000, 2000, 4000, 8000, 16000, 32000):
        body = (base * ((chars // len(base)) + 1))[:chars]
        a = (await embed(c, [body]))["embeddings"][0]
        b = (await embed(c, [body + marker]))["embeddings"][0]
        sim = cos(a,b)
        changed = sim < 0.99999
        (ok if changed else bad)(f"{chars:>6} chars + trailing marker",
            f"cos={sim:.6f}  {'marker still affects vector' if changed else 'TRUNCATED, marker ignored'}")
        if not changed: break

    print("\n" + "="*80, "\n5. TASK PREFIXES DIFFERENTIATE (P-INV-13)\n" + "="*80)
    t = "func (s *Store) Compact() error { return s.lss.Trim() }"
    dv = (await embed(c, [DOC_P + t]))["embeddings"][0]
    qv = (await embed(c, [QRY_P + t]))["embeddings"][0]
    nv = (await embed(c, [t]))["embeddings"][0]
    s_dq, s_dn = cos(dv,qv), cos(dv,nv)
    (ok if s_dq < 0.99 else bad)("document-prefixed vs query-prefixed", f"cos={s_dq:.4f} (must be < 1.0)")
    note("document-prefixed vs unprefixed", f"cos={s_dn:.4f}")
    q = "how is compaction triggered"
    qq = (await embed(c, [QRY_P + q]))["embeddings"][0]
    note("realistic query vs that document", f"cos={cos(qq,dv):.4f}")

    print("\n" + "="*80, "\n6. THROUGHPUT (the ETA story)\n" + "="*80)
    chunk = ("func (l *lssCtx) trimTail(ctx context.Context, upto Offset) error {\n"
             "\t// Reclaim log space below the given offset.\n"
             "\tfor l.head < upto {\n\t\tif err := l.recycle(); err != nil { return err }\n\t}\n"
             "\treturn nil\n}\n") * 6
    note("realistic chunk size", f"{len(chunk)} chars ~ {len(chunk)//4} tokens")
    for bs in (1, 16, 64):
        n = 64
        t0=time.monotonic()
        for i in range(0, n, bs):
            await embed(c, [chunk]*min(bs, n-i))
        dt=time.monotonic()-t0
        ok(f"batch size {bs:>3}", f"{n} chunks in {dt:>5.1f}s = {n/dt:>5.1f} chunks/s")
    note("throughput baseline", "~25 chunks/s")
asyncio.run(main())
