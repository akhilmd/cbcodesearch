"""0.7 follow-up: exact batch limit + its error, truncation boundary in tokens,
and does concurrency help? (§8.2 assumes Ollama serialises, so default concurrency is 1)"""
import asyncio, math, time, httpx
HOST, MODEL = "http://127.0.0.1:11434", "embeddinggemma"
def cos(a,b):
    n=math.sqrt(sum(x*x for x in a))*math.sqrt(sum(y*y for y in b)); return sum(x*y for x,y in zip(a,b))/(n or 1)
async def embed(c, texts):
    r = await c.post(f"{HOST}/api/embed", json={"model":MODEL,"input":texts}, timeout=600)
    if r.status_code!=200: raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
    return r.json()

async def main():
  async with httpx.AsyncClient() as c:
    print("=== exact batch-size limit ===")
    t = "func f() {}\n"
    lo, hi = 128, 256
    try:
        await embed(c, [t]*hi); print(f"  {hi} OK; limit is higher")
    except Exception as e:
        print(f"  {hi} fails: {str(e)[:150]}")
        while lo < hi-1:
            mid=(lo+hi)//2
            try: await embed(c,[t]*mid); lo=mid
            except Exception: hi=mid
        print(f"  binary search -> max batch = {lo}, first failure at {hi}")

    print("\n=== is the limit a COUNT or a TOKEN budget? ===")
    big = "func f() {}\n"*40          # ~480 chars ~120 tok
    for n in (16, 32, 64):
        try:
            await embed(c,[big]*n); print(f"  {n} x ~120tok texts ({n*120} tok total): OK")
        except Exception as e:
            print(f"  {n} x ~120tok texts ({n*120} tok total): FAIL {str(e)[:100]}"); break

    print("\n=== truncation boundary (chars, then tokens) ===")
    base="package storage\nfunc Reclaim() error { return nil }\n"
    marker="\n// SENTINEL zzqqxx trailing marker\n"
    lo,hi=4000,8000
    while lo<hi-100:
        mid=(lo+hi)//2
        body=(base*((mid//len(base))+1))[:mid]
        a=(await embed(c,[body]))["embeddings"][0]
        b=(await embed(c,[body+marker]))["embeddings"][0]
        if cos(a,b)<0.99999: lo=mid
        else: hi=mid
    body=(base*((lo//len(base))+1))[:lo]
    r=await c.post(f"{HOST}/api/embed",json={"model":MODEL,"input":[body]},timeout=120)
    tok=r.json().get("prompt_eval_count")
    print(f"  marker still counts up to ~{lo} chars; ignored from ~{hi} chars")
    print(f"  prompt_eval_count at {lo} chars = {tok} tokens  (served context = 2048)")
    print(f"  our 2500-char chunk budget ~= {2500*tok/lo:.0f} tokens -> "
          f"{'SAFE' if 2500*tok/lo < 2048 else 'OVER LIMIT'}")

    print("\n=== does concurrency help? (§8.2 default is 1) ===")
    chunk="func (l *lss) trim() error { return nil }\n"*24    # ~1000 chars
    N, BS = 96, 16
    async def run(conc):
        batches=[[chunk]*BS for _ in range(N//BS)]
        sem=asyncio.Semaphore(conc)
        async def one(b):
            async with sem: await embed(c,b)
        t0=time.monotonic(); await asyncio.gather(*[one(b) for b in batches]); return time.monotonic()-t0
    await run(1)
    for conc in (1,2,4):
        dt=await run(conc)
        print(f"  concurrency {conc}: {N} chunks in {dt:5.1f}s = {N/dt:5.1f} chunks/s")
asyncio.run(main())
