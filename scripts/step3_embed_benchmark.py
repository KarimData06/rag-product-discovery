import re, time, json
from pathlib import Path
import numpy as np, pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA = Path("data")
N_DOCS, N_REV_BENCH, SEED = 6000, 300, 1
MODELS = {
    "minilm-l6": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "bge-small": ("BAAI/bge-small-en-v1.5",
                  "Represent this sentence for searching relevant passages: ", ""),
    "e5-small": ("intfloat/e5-small-v2", "query: ", "passage: "),
}

prods_all = pd.read_parquet(DATA / "final_products.parquet")
revs_all = pd.read_parquet(DATA / "final_reviews.parquet", columns=["title", "text"])
prods = prods_all.sample(N_DOCS, random_state=SEED).reset_index(drop=True)


# ---- compat artifact fix (baked into final docs in Step 4) ----
def fix_compat(s):
    s = s.replace("See more", "").strip()
    h = len(s) // 2
    return s[:h].strip() if len(s) > 40 and s[:h].strip() == s[h:].strip() else s

def fix_doc(d):
    return "\n".join("Compatible with: " + fix_compat(l[17:]) if l.startswith("Compatible with: ") else l
                     for l in d.split("\n"))

texts = [fix_doc(d) for d in prods.doc]

# ---- text used for rule-based relevance (title + compat + features) ----
def feat_text(r):
    f = r.features
    f = " ".join(map(str, f)) if f is not None and not isinstance(f, float) else ""
    c = r.compat_clean if isinstance(r.compat_clean, str) else ""
    return f"{r.title} {c} {f}".lower()
rel_text = [feat_text(r) for r in prods.itertuples()]

# (query, [[alternatives], [alternatives], ...]) -> relevant if every group has >= 1 alternative present
Q = [
 ("slim clear case for iPhone 13 Pro Max", [["iphone 13 pro max"], ["case"], ["clear", "slim", "transparent"]]),
 ("wallet case with card slots for Samsung Galaxy S21", [["galaxy s21"], ["wallet", "card"], ["case"]]),
 ("fast car charger for iPhone", [["car charger", "car adapter"], ["iphone"]]),
 ("braided USB-C cable 6 ft", [["usb-c", "type-c", "type c"], ["braided", "nylon"], ["6ft", "6 ft", "6 feet", "6-foot"]]),
 ("phone armband for running", [["armband", "arm band"], ["running", "jogging", "gym", "workout", "sports"]]),
 ("replacement band for Apple Watch", [["apple watch"], ["band", "strap"]]),
 ("Fitbit Versa bands", [["fitbit versa"], ["band", "strap"]]),
 ("wireless charging stand", [["wireless"], ["charg"], ["stand", "dock"]]),
 ("tempered glass screen protector for Galaxy S9 Plus", [["s9 plus", "s9+"], ["tempered glass"], ["screen protector"]]),
 ("heavy duty rugged case for iPhone 11", [["iphone 11"], ["rugged", "heavy duty", "shockproof", "armor", "defender"], ["case"]]),
 ("waterproof pouch for phone", [["waterproof"], ["pouch", "bag"]]),
 ("belt clip holster for phone", [["holster", "belt clip"]]),
 ("phone grip or ring holder", [["grip", "popsocket", "pop socket", "finger ring", "ring holder"]]),
 ("magnetic car phone mount", [["magnetic"], ["car", "vehicle", "dashboard"], ["mount", "holder"]]),
 ("portable power bank 10000mAh", [["power bank", "portable charger"], ["10000mah", "10000 mah", "10,000mah"]]),
 ("lightning cable MFi certified", [["lightning"], ["mfi"], ["cable"]]),
 ("stylus pen for touch screen", [["stylus"]]),
 ("Samsung Galaxy S10 flip wallet case", [["galaxy s10"], ["flip", "folio", "wallet"], ["case"]]),
 ("cell phone cleaning kit", [["cleaning", "cleaner"], ["kit", "wipe", "spray"]]),
 ("case for Google Pixel 6", [["pixel 6"], ["case"]]),
 ("adjustable desk phone stand", [["stand", "holder"], ["desk", "adjustable"]]),
 ("20W fast USB wall charger", [["wall charger", "wall adapter", "charger"], ["20w", "pd"], ["fast"]]),
 ("2 pack screen protector for iPhone 14", [["iphone 14"], ["screen protector"], ["2 pack", "2-pack", "pack of 2", "2pack"]]),
 ("leather flip case for iPhone XR", [["iphone xr"], ["leather"], ["flip", "folio", "wallet"]]),
]
rel = {}
for q, groups in Q:
    rel[q] = {i for i, t in enumerate(rel_text) if all(any(a in t for a in g) for g in groups)}
usable = [q for q, _ in Q if len(rel[q]) >= 3]
print("=== QUERIES: relevant docs in the 6,000-product sample ===")
for q, _ in Q:
    print(f"  {len(rel[q]):>4}  {'OK ' if q in usable else 'SKIP'} {q}")


# ---- metrics ----
def metrics(ranked, R, k=10):
    top = ranked[:k]
    hits = [1 if i in R else 0 for i in top]
    rec = sum(hits) / min(k, len(R))
    dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1 / np.log2(r + 2) for r in range(min(k, len(R))))
    mrr = next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0)
    return rec, dcg / idcg, mrr

def rrf(rank_lists, k=60, n=100):
    s = {}
    for rl in rank_lists:
        for r, i in enumerate(rl[:n]):
            s[i] = s.get(i, 0) + 1 / (k + r + 1)
    return sorted(s, key=s.get, reverse=True)


# ---- BM25 ----
tok = lambda s: re.findall(r"\w+", s.lower())
bm25 = BM25Okapi([tok(t) for t in texts])
bm_rank = {q: list(np.argsort(-bm25.get_scores(tok(q)))[:100]) for q in usable}

results, per_query, speed = {}, {}, {}
def score(name, rank_by_q):
    m = np.array([metrics(rank_by_q[q], rel[q]) for q in usable])
    results[name] = m.mean(0)
    per_query[name] = m[:, 0]

score("bm25", bm_rank)

# ---- dense models ----
rev_sample = (revs_all.sample(N_REV_BENCH, random_state=SEED)
              .apply(lambda r: f"{r.title}. {r.text}", axis=1).tolist())
for key, (name, qp, dp) in MODELS.items():
    print(f"\n=== {key} ({name}) ===")
    model = SentenceTransformer(name, device="cpu")
    model.max_seq_length = 384
    t0 = time.time()
    E = model.encode([dp + t for t in texts], batch_size=32, normalize_embeddings=True,
                     show_progress_bar=True)
    doc_rate = len(texts) / (time.time() - t0)
    model.max_seq_length = 256
    t0 = time.time()
    model.encode([dp + t for t in rev_sample], batch_size=32, normalize_embeddings=True)
    rev_rate = len(rev_sample) / (time.time() - t0)
    speed[key] = {"docs_per_s": round(doc_rate, 1), "reviews_per_s": round(rev_rate, 1),
                  "est_min_products": round(len(prods_all) / doc_rate / 60, 1),
                  "est_min_reviews": round(298985 / rev_rate / 60, 1), "dim": E.shape[1]}
    print(speed[key])
    Q_E = model.encode([qp + q for q in usable], normalize_embeddings=True)
    dense = {q: list(np.argsort(-(E @ Q_E[i]))[:100]) for i, q in enumerate(usable)}
    score(f"{key} dense", dense)
    score(f"{key} hybrid", {q: rrf([bm_rank[q], dense[q]]) for q in usable})
    del model, E

# ---- report ----
print("\n=== RETRIEVAL (mean over usable queries, @10) ===")
res = pd.DataFrame(results, index=["recall", "ndcg", "mrr"]).T.round(3)
print(res.sort_values("ndcg", ascending=False))
print("\n=== SPEED (this machine) ===")
print(pd.DataFrame(speed).T)
print("\n=== PER-QUERY recall@10 ===")
pq_df = pd.DataFrame(per_query, index=usable).round(2)
pq_df.index = [q[:45] for q in pq_df.index]
print(pq_df.to_string())
json.dump({"retrieval": res.to_dict(), "speed": speed}, open(DATA / "bench_results.json", "w"), indent=1)