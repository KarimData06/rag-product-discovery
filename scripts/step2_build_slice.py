import json
from pathlib import Path
import numpy as np, pandas as pd, orjson
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "McAuley-Lab/Amazon-Reviews-2023"
CAT = "Cell_Phones_and_Accessories"
DATA = Path("data")
MIN_REVIEWS, MIN_SUBST = 20, 8
CAP_PER_GROUP = 4000
K, CRIT_MAX, N_CRIT = 8, 3, 3   # reviews per product, "critical" = rating <= 3, target critical count
EXCLUDE_CAT1 = {"Wireless Trade-In Buy Box Widget", "Wireless Trade-In", "SIM Cards & Prepaid Minutes"}


# ---------- helpers (parquet gives NaN / numpy arrays, not None / lists) ----------
def clean(v):
    """None for None / NaN / empty string, else the value."""
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, str) and not v.strip():
        return None
    return v


def to_list(v):
    """Always return a plain Python list."""
    if v is None:
        return []
    if isinstance(v, float) and np.isnan(v):
        return []
    return list(v)


# ---------- 1. choose products ----------
stats = pd.read_parquet(DATA / "product_review_stats.parquet")
base = pd.read_parquet(DATA / "meta_slim.parquet",
                       columns=["parent_asin", "main_category", "categories"]).merge(stats, on="parent_asin")
cand = base[(base.main_category == "Cell Phones & Accessories")
            & (base.n_reviews >= MIN_REVIEWS) & (base.n_substantial >= MIN_SUBST)].copy()
cand["cat1"] = cand.categories.apply(lambda c: to_list(c)[1] if len(to_list(c)) > 1 else "(none)")
cand["cat12"] = cand.categories.apply(lambda c: " > ".join(to_list(c)[1:3]) if len(to_list(c)) > 2 else "(none)")
cand = cand[~cand.cat1.isin(EXCLUDE_CAT1)]
print("eligible products:", f"{len(cand):,}")

sl = cand.sample(frac=1, random_state=1).groupby("cat12").head(CAP_PER_GROUP)
ids = set(sl.parent_asin)
print("SLICE products:", f"{len(sl):,}")
print("slice by cat12 (top 15):\n", sl.cat12.value_counts().head(15))

tbl = pq.read_table(DATA / "meta_slim.parquet", filters=[("parent_asin", "in", list(ids))])
prods = tbl.to_pandas().merge(
    sl[["parent_asin", "cat1", "cat12", "n_reviews", "n_substantial", "n_negative", "n_verified"]],
    on="parent_asin")
del tbl, base, cand


# ---------- 2. select evidence reviews (stream cached file) ----------
rev_path = hf_hub_download(REPO, f"raw/review_categories/{CAT}.jsonl", repo_type="dataset")
crit, pos, seen = {}, {}, set()


def prune(lst):
    lst.sort(key=lambda r: (r[0], r[1]), reverse=True)
    del lst[40:]


with open(rev_path, "rb") as f:
    for i, line in enumerate(f):
        d = orjson.loads(line)
        p = d.get("parent_asin")
        if p not in ids:
            continue
        text = d.get("text") or ""
        nw = len(text.split())
        if nw < 20 or nw > 400:
            continue
        key = hash((p, text))
        if key in seen:
            continue
        seen.add(key)
        rating = d.get("rating") or 0
        rec = (d.get("helpful_vote") or 0, nw, rating, d.get("timestamp") or 0,
               (d.get("title") or "")[:200], text[:1800], bool(d.get("verified_purchase")))
        bucket = crit if rating <= CRIT_MAX else pos
        lst = bucket.setdefault(p, [])
        lst.append(rec)
        if len(lst) > 80:
            prune(lst)
        if (i + 1) % 5_000_000 == 0:
            print(f"  reviews scanned {i+1:,}")
del seen

rows = []
for p in ids:
    c = sorted(crit.get(p, []), key=lambda r: (r[0], r[1]), reverse=True)
    q = sorted(pos.get(p, []), key=lambda r: (r[0], r[1]), reverse=True)
    take_c = c[:N_CRIT]
    take_p = q[:K - len(take_c)]
    chosen = take_c + take_p
    if len(chosen) < K:  # backfill from leftover critical reviews
        chosen += c[len(take_c):len(take_c) + K - len(chosen)]
    for helpful, nw, rating, ts, title, text, ver in chosen:
        rows.append((p, rating, title, text, helpful, ver, ts, nw))
revs = pd.DataFrame(rows, columns=["parent_asin", "rating", "title", "text",
                                   "helpful_vote", "verified", "timestamp", "n_words"])
revs.to_parquet(DATA / "slice_reviews.parquet", index=False)   # checkpoint
print("saved slice_reviews.parquet:", f"{len(revs):,}", "reviews")


# ---------- 3. product documents ----------
def build_doc(r):
    det = json.loads(clean(r.details_json) or "{}")
    brand = clean(r.brand) or clean(r.store) or clean(det.get("Manufacturer"))
    compat = clean(r.compat_models) or clean(det.get("Compatible Devices"))
    cats = " > ".join(str(c) for c in to_list(r.categories)[1:] if c)
    attrs = [f"{k}: {det[k]}" for k in ("Form Factor", "Material", "Color") if clean(det.get(k))]
    feats = " ".join(str(x)[:200] for x in to_list(r.features)[:5])
    desc = " ".join(str(clean(r.description) or "").split()[:100])
    parts = [f"Title: {clean(r.title) or ''}"]
    if brand:
        parts.append(f"Brand: {brand}")
    if cats:
        parts.append(f"Category: {cats}")
    if compat:
        parts.append(f"Compatible with: {str(compat)[:200]}")
    if attrs:
        parts.append("; ".join(attrs))
    if feats:
        parts.append(f"Features: {feats}")
    if desc:
        parts.append(f"Description: {desc}")
    return "\n".join(parts)


prods["doc"] = prods.apply(build_doc, axis=1)
prods["doc_words"] = prods.doc.str.split().str.len()
prods.to_parquet(DATA / "slice_products.parquet", index=False)
print("saved slice_products.parquet:", f"{len(prods):,}", "products")

# ---------- 4. analysis ----------
print("\n=== SLICE QUALITY ===")
print("products:", f"{len(prods):,}", "| evidence reviews:", f"{len(revs):,}")
print("coverage:", {c: round(float(prods[c].notna().mean()), 3)
                    for c in ("price", "brand", "compat_models", "color", "material")})
print("brand/store fallback coverage:", round(float((prods.brand.notna() | prods.store.notna()).mean()), 3))
per = revs.groupby("parent_asin").size()
print("\nevidence reviews per product:\n", per.describe().round(1))
print("products with no critical evidence review:",
      round(float(1 - revs[revs.rating <= CRIT_MAX].parent_asin.nunique() / len(prods)), 3))
print("rating dist of chosen reviews:\n", revs.rating.value_counts(normalize=True).sort_index().round(3))
print("\nreview words:\n", revs.n_words.describe(percentiles=[.5, .9, .99]).round(0))
print("product doc words (x1.4 ~ tokens):\n", prods.doc_words.describe(percentiles=[.5, .9, .99]).round(0))
print("\nreal reviews per slice product:\n", prods.n_reviews.describe(percentiles=[.5, .9, .99]).round(0))
print("\ndocs containing the text 'nan':", int(prods.doc.str.contains(r"\bnan\b", case=False).sum()))

print("\n=== SAMPLE DOCS ===")
for d in prods.sample(3, random_state=7).doc:
    print(d[:900])
    print("-" * 60)
print("\n=== SAMPLE DOCS FROM THE '(none)' GROUP ===")
for d in prods[prods.cat12 == "(none)"].sample(3, random_state=7).doc:
    print(d[:600])
    print("-" * 60)
print("sample evidence review:", revs.sample(1, random_state=3).iloc[0][["rating", "title", "text"]].to_dict())