import re, json
from pathlib import Path
import numpy as np, pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA = Path("data")
P = pd.read_parquet(DATA / "index_products.parquet")
E = np.load(DATA / "embeddings.npy")
assert len(P) == len(E), (len(P), len(E))
PREFIX = "Represent this sentence for searching relevant passages: "


def norm(t):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        t = ""
    t = str(t).lower().replace("+", " plus ")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


norm_title = P.title.map(norm)
norm_tc = (P.title.fillna("") + " " + P.compat_fixed.fillna("")).map(norm)

# ---------- device-model extraction ----------
SUFX = r"(?: (?:pro max|pro|plus|mini|max|ultra|fe|lite|xl))?"
PATTERNS = [
    (r"iphone (?:se|xs max|xs|xr|x|\d{1,2})" + SUFX, True),
    (r"galaxy (?:s|note|a)\s?\d{1,2}" + SUFX, True),
    (r"pixel \d{1,2}a?" + SUFX, True),
    (r"apple watch", False),
    (r"fitbit versa(?: \d)?", False),
]
SUFFIX_END = re.compile(r"(pro max|pro|plus|mini|max|ultra|fe|lite|xl)$")


def extract_models(q):
    qn, out = norm(q), []
    for pat, strict in PATTERNS:
        for m in re.finditer(pat, qn):
            out.append((m.group(0).strip(), strict))
    return out


def model_regex(m, strict):
    variants = [m] + ([m[7:]] if m.startswith("galaxy ") else [])
    parts = []
    for v in variants:
        r = r"\b" + re.escape(v) + r"(?![a-z0-9])"
        if strict:
            if v.endswith(" pro"):
                r += r"(?! max\b)"
            if not SUFFIX_END.search(v):
                r += r"(?! (?:pro max|pro|plus|mini|max|ultra|fe|lite|xl)\b)"
        parts.append(r)
    return "(?:" + "|".join(parts) + ")"


def model_mask(q, texts):
    mask = np.ones(len(texts), bool)
    for m, strict in extract_models(q):
        mask &= texts.str.contains(model_regex(m, strict), regex=True).to_numpy()
    return mask


def alt_re(a):
    return r"\b" + re.escape(norm(a)) + r"(?:s|es)?\b"


# ---------- eval set: (type, query, [[alternatives], ...]) ----------
Q = [
 ("model", "slim clear case for iPhone 13 Pro Max", [["case"], ["clear", "transparent"]]),
 ("model", "wallet case with card slots for Samsung Galaxy S21", [["case"], ["wallet", "card"]]),
 ("model", "tempered glass screen protector for Galaxy S9 Plus", [["screen protector", "tempered glass", "glass protector"]]),
 ("model", "rugged case for iPhone 11", [["case"], ["rugged", "heavy duty", "shockproof", "armor", "defender"]]),
 ("model", "case for Google Pixel 6", [["case"]]),
 ("model", "leather flip case for iPhone XR", [["leather"], ["flip", "folio", "wallet"]]),
 ("model", "Samsung Galaxy S10 flip wallet case", [["flip", "folio", "wallet"], ["case"]]),
 ("model", "2 pack screen protector for iPhone 14", [["screen protector"], ["2 pack", "2pack", "pack of 2", "2 pcs"]]),
 ("model", "replacement band for Apple Watch", [["band", "strap"]]),
 ("model", "Fitbit Versa bands", [["band", "strap"]]),
 ("model", "clear case for iPhone 12", [["case"], ["clear", "transparent"]]),
 ("model", "armor case for Samsung Galaxy S20", [["case"], ["armor", "rugged", "heavy duty", "shockproof", "defender"]]),
 ("intent", "phone armband for running", [["armband", "arm band"], ["running", "jogging", "gym", "workout", "sports"]]),
 ("intent", "wireless charging stand", [["wireless"], ["charging", "charger"], ["stand", "dock"]]),
 ("intent", "magnetic car phone mount", [["magnetic"], ["car", "vehicle", "dashboard", "vent"], ["mount", "holder"]]),
 ("intent", "portable power bank 10000mAh", [["power bank", "portable charger"], ["10000mah", "10 000mah", "10000 mah"]]),
 ("intent", "braided USB-C cable 6 ft", [["usb c", "type c"], ["braided", "nylon"], ["6ft", "6 ft", "6 feet", "6 foot"]]),
 ("intent", "lightning cable MFi certified", [["lightning"], ["mfi"], ["cable"]]),
 ("intent", "waterproof pouch for phone", [["waterproof"], ["pouch", "bag"]]),
 ("intent", "belt clip holster for phone", [["holster", "belt clip"]]),
 ("intent", "phone grip or ring holder", [["grip", "popsocket", "pop socket", "finger ring", "ring holder"]]),
 ("intent", "stylus pen for touch screen", [["stylus"]]),
 ("intent", "cell phone cleaning kit", [["clean"], ["kit", "wipe", "spray", "cloth"]]),
 ("intent", "20W fast USB wall charger", [["wall charger", "wall adapter", "charger"], ["20w", "20 w"], ["fast"]]),
 ("intent", "something to keep my phone cool while gaming", [["cooler", "cooling", "fan", "heat sink", "radiator"]]),
 ("intent", "protect my phone from drops on a construction site", [["case"], ["heavy duty", "rugged", "shockproof", "military", "armor", "defender"]]),
 ("intent", "hands free phone holder for cycling", [["bike", "bicycle", "handlebar", "cycling"], ["mount", "holder"]]),
 ("intent", "keep my phone dry at the beach", [["waterproof", "water proof", "dry bag"], ["pouch", "bag", "case"]]),
 ("intent", "charge my phone while driving", [["car charger", "car adapter", "cigarette lighter", "car"], ["charging", "charger"]]),
]


def label_mask(q, groups):
    mask = model_mask(q, norm_title)                  # title-only for the model constraint
    for g in groups:
        gm = np.zeros(len(P), bool)
        for a in g:
            gm |= norm_title.str.contains(alt_re(a), regex=True).to_numpy()
        mask &= gm
    return mask


rel, types, rows = {}, {}, []
for t, q, groups in Q:
    ids = np.where(label_mask(q, groups))[0]
    rel[q], types[q] = set(map(int, ids)), t
    mm = model_mask(q, norm_tc)
    rows.append((t, q[:52], len(ids), int(mm.sum()) if extract_models(q) else "-"))
print("=== EVAL SET (relevant products among 37,386) ===")
print(pd.DataFrame(rows, columns=["type", "query", "n_relevant", "n_model_match(title+compat)"]).to_string(index=False))
usable = [q for _, q, _ in Q if len(rel[q]) >= 5]
print("usable queries:", len(usable), "of", len(Q))
json.dump({q: {"type": types[q], "relevant": sorted(rel[q])} for q in usable},
          open(DATA / "eval_set_v1.json", "w"))

# ---------- retrievers ----------
print("\nbuilding BM25 ...")
bm = BM25Okapi([norm(t).split() for t in P.bm25_text])
model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def top_k(scores, k=1000):
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])]


def fuse(lists, weights, k=60):
    s = {}
    for lst, w in zip(lists, weights):
        for r, i in enumerate(lst):
            s[i] = s.get(i, 0.0) + w / (k + r + 1)
    return np.array(sorted(s, key=s.get, reverse=True))


def with_filter(order, mask):
    m = mask[order]
    return np.concatenate([order[m], order[~m]])


def metrics(order, R):
    top = order[:10]
    hits = np.array([int(i) in R for i in top], float)
    n = min(10, len(R))
    dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1 / np.log2(r + 2) for r in range(n))
    mrr = next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0)
    return hits.mean(), hits.sum() / n, dcg / idcg, mrr


METHODS = ["bm25", "dense", "hybrid 1:1", "hybrid bm25x2", "hybrid dense x2",
           "hybrid 1:1 + model filter", "hybrid bm25x2 + model filter"]
res = {m: {} for m in METHODS}
tops = {}
for q in usable:
    b = top_k(bm.get_scores(norm(q).split()))
    qe = model.encode([PREFIX + q], normalize_embeddings=True)[0]
    d = top_k(E @ qe)
    h11, h21, h12 = fuse([b, d], [1, 1]), fuse([b, d], [2, 1]), fuse([b, d], [1, 2])
    mk = model_mask(q, norm_tc) if extract_models(q) else np.zeros(len(P), bool)
    use_f = extract_models(q) and mk.sum() >= 5
    orders = {"bm25": b, "dense": d, "hybrid 1:1": h11, "hybrid bm25x2": h21, "hybrid dense x2": h12,
              "hybrid 1:1 + model filter": with_filter(h11, mk) if use_f else h11,
              "hybrid bm25x2 + model filter": with_filter(h21, mk) if use_f else h21}
    for m in METHODS:
        res[m][q] = metrics(orders[m], rel[q])
    tops[q] = orders

# ---------- report ----------
def table(qs):
    return pd.DataFrame({m: np.mean([res[m][q] for q in qs], axis=0) for m in METHODS},
                        index=["P@10", "recall@10", "nDCG@10", "MRR"]).T.round(3)

mq = [q for q in usable if types[q] == "model"]
iq = [q for q in usable if types[q] == "intent"]
print(f"\n=== ALL ({len(usable)} queries) ===\n", table(usable).sort_values("nDCG@10", ascending=False))
print(f"\n=== MODEL-SPECIFIC ({len(mq)}) ===\n", table(mq).sort_values("nDCG@10", ascending=False))
print(f"\n=== INTENT ({len(iq)}) ===\n", table(iq).sort_values("nDCG@10", ascending=False))

print("\n=== PER-QUERY P@10 ===")
show = ["bm25", "dense", "hybrid 1:1", "hybrid 1:1 + model filter"]
pq = pd.DataFrame({m: [res[m][q][0] for q in usable] for m in show}, index=[q[:46] for q in usable]).round(2)
print(pq.to_string())

print("\n=== TOP-5 TITLES (eyeball check) ===")
for q in ["slim clear case for iPhone 13 Pro Max", "cell phone cleaning kit",
          "something to keep my phone cool while gaming", "keep my phone dry at the beach"]:
    if q not in tops:
        continue
    print(f"\nQ: {q}  (relevant by rule: {len(rel[q])})")
    for m in ("bm25", "dense", "hybrid 1:1 + model filter"):
        print(f"  [{m}]")
        for i in tops[q][m][:5]:
            print(f"     {'*' if int(i) in rel[q] else ' '} {P.title.iloc[i][:92]}")