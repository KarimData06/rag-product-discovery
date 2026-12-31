import re, json, time, html
from pathlib import Path
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer

DATA = Path("data")
OUT = DATA / "emb"; OUT.mkdir(exist_ok=True)
NAME = "BAAI/bge-small-en-v1.5"
CHUNK, MAX_LEN = 1024, 256
torch.set_num_threads(8)


def clean(v):
    if v is None: return None
    if isinstance(v, float) and np.isnan(v): return None
    if isinstance(v, str) and not v.strip(): return None
    return v

def to_list(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return []
    return list(v)

def ws(t):
    return re.sub(r"\s+", " ", html.unescape(str(t))).strip()

SYM = re.compile(r"[^\w\s\-\+\.,:;/&\(\)'\"%#@!?]")
def sym_clean(t):
    return ws(SYM.sub(" ", t))

def fix_compat(s):
    s = ws(str(s).replace("See more", "").replace(";", ","))
    h = len(s) // 2
    if len(s) > 40 and s[:h].strip() == s[h:].strip():
        s = s[:h].strip()
    return s


p = pd.read_parquet(DATA / "final_products.parquet")

def build(r):
    det = json.loads(clean(r.details_json) or "{}")
    brand = clean(r.brand) or clean(r.store) or clean(det.get("Manufacturer"))
    compat = clean(r.compat_clean) or clean(det.get("Compatible Devices"))
    compat = fix_compat(compat) if compat else None
    cats = " > ".join(str(c) for c in to_list(r.categories)[1:] if c)
    attrs = "; ".join(f"{k}: {ws(det[k])}" for k in ("Form Factor", "Material", "Color") if clean(det.get(k)))
    feats = [sym_clean(str(x)) for x in to_list(r.features)]
    title = ws(clean(r.title) or "")
    head = [f"Title: {title}"]
    if brand: head.append(f"Brand: {ws(brand)}")
    if cats: head.append(f"Category: {cats}")

    dense = list(head)
    if compat: dense.append(f"Compatible with: {compat[:300]}")
    if attrs: dense.append(attrs)
    if feats: dense.append("Features: " + " ".join(f[:150] for f in feats[:2]))

    bm = list(head)
    if compat: bm.append(f"Compatible with: {compat[:1500]}")
    if attrs: bm.append(attrs)
    if feats: bm.append("Features: " + " ".join(f[:200] for f in feats[:5]))
    desc = " ".join(str(clean(r.description) or "").split()[:100])
    if desc: bm.append(f"Description: {sym_clean(desc)}")
    return pd.Series({"dense_text": "\n".join(dense), "bm25_text": "\n".join(bm), "compat_fixed": compat})

p = pd.concat([p, p.apply(build, axis=1)], axis=1)
p["dlen"] = p.dense_text.str.len()
p = p.sort_values(["dlen", "parent_asin"], ascending=[False, True]).reset_index(drop=True)
keep = ["parent_asin", "title", "brand", "store", "price", "average_rating", "rating_number",
        "n_reviews", "cat1", "cat12", "first_year", "image_url", "compat_fixed",
        "dense_text", "bm25_text"]
p[keep].to_parquet(DATA / "index_products.parquet", index=False)   # row order == embedding order
print(f"products: {len(p):,} | dense_text chars p50/p90/max:",
      p.dlen.quantile([.5, .9]).round(0).tolist(), p.dlen.max())

model = SentenceTransformer(NAME, device="cpu")
model.max_seq_length = MAX_LEN
lens = np.array([len(model.tokenizer(t)["input_ids"]) for t in p.dense_text.sample(500, random_state=1)])
print(f"dense_text tokens p50/p90/p99: {np.percentile(lens, [50, 90, 99]).round(0)} | >256: {(lens > 256).mean():.1%}")

n = len(p); n_chunks = (n + CHUNK - 1) // CHUNK
t0, done = time.time(), 0
for c in range(n_chunks):
    f = OUT / f"chunk_{c:04d}.npy"
    if f.exists():
        continue
    texts = p.dense_text.iloc[c * CHUNK:(c + 1) * CHUNK].tolist()
    E = model.encode(texts, batch_size=32, normalize_embeddings=True)
    np.save(f, E.astype(np.float32))
    done += len(texts)
    el = time.time() - t0
    left = n - (c + 1) * CHUNK
    print(f"chunk {c+1}/{n_chunks} | {done/el:5.1f} docs/s | elapsed {el/60:5.1f} min | "
          f"ETA (conservative) {max(left, 0) / (done / el) / 60:5.1f} min", flush=True)

emb = np.concatenate([np.load(OUT / f"chunk_{c:04d}.npy") for c in range(n_chunks)])
assert emb.shape[0] == n, (emb.shape, n)
np.save(DATA / "embeddings.npy", emb)
print("embeddings:", emb.shape, f"{emb.nbytes/1e6:.0f} MB")

# ---- sanity check ----
for q in ["slim clear case for iPhone 13 Pro Max", "magnetic car phone mount", "cell phone cleaning kit"]:
    qe = model.encode(["Represent this sentence for searching relevant passages: " + q], normalize_embeddings=True)[0]
    top = np.argsort(-(emb @ qe))[:3]
    print(f"\nQ: {q}")
    for i in top:
        print(f"   {float(emb[i] @ qe):.3f}  {p.title.iloc[i][:100]}")