import json, itertools, random
import pandas as pd
from huggingface_hub import hf_hub_download, HfFileSystem

REPO = "McAuley-Lab/Amazon-Reviews-2023"
CAT = "Cell_Phones_and_Accessories"
MAX_REVIEWS = 1_000_000   # raise later; None = full pass
random.seed(1)

def nwords(s):
    return len(s.split()) if isinstance(s, str) else 0

def price_ok(p):
    try:
        return float(str(p).replace("$", "").replace(",", "")) > 0
    except (ValueError, TypeError):
        return False

# ---------- META (column-oriented lists = low memory) ----------
meta_path = hf_hub_download(REPO, f"raw/meta_categories/meta_{CAT}.jsonl", repo_type="dataset")
cols = {k: [] for k in ["parent_asin", "main_category", "n_title", "n_desc", "n_feat",
                        "has_store", "n_details", "has_bt", "n_img", "price_ok",
                        "avg_rating", "rating_number"]}
meta_samples = []
with open(meta_path, "r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        imgs = d.get("images")
        cols["parent_asin"].append(d.get("parent_asin"))
        cols["main_category"].append(d.get("main_category"))
        cols["n_title"].append(nwords(d.get("title")))
        cols["n_desc"].append(nwords(" ".join(d.get("description") or [])))
        cols["n_feat"].append(len(d.get("features") or []))
        cols["has_store"].append(bool(d.get("store")))
        cols["n_details"].append(len(d.get("details") or {}))
        cols["has_bt"].append(bool(d.get("bought_together")))
        cols["n_img"].append(len(imgs) if isinstance(imgs, list) else 0)
        cols["price_ok"].append(price_ok(d.get("price")))
        cols["avg_rating"].append(d.get("average_rating"))
        cols["rating_number"].append(d.get("rating_number"))
        if len(meta_samples) < 3 and random.random() < 0.0005:
            d.pop("images", None); d.pop("videos", None)
            meta_samples.append(d)
        del d
meta = pd.DataFrame(cols)
meta["main_category"] = meta["main_category"].astype("category")
del cols
meta_ids = set(meta["parent_asin"])

print("=== META ===")
print("products:", len(meta), "| unique parent_asin:", meta["parent_asin"].nunique())
print("\nmain_category (top 10):\n", meta["main_category"].value_counts(dropna=False).head(10))
print("\nfield coverage (share non-empty):")
print(pd.Series({
    "title>0": (meta.n_title > 0).mean(), "description>0": (meta.n_desc > 0).mean(),
    "features>0": (meta.n_feat > 0).mean(), "store": meta.has_store.mean(),
    "details>0": (meta.n_details > 0).mean(), "bought_together": meta.has_bt.mean(),
    "images>0": (meta.n_img > 0).mean(), "price": meta.price_ok.mean(),
}).round(3))
print("\ntext lengths:\n", meta[["n_title", "n_desc", "n_feat", "n_details"]]
      .describe(percentiles=[.5, .9, .99]).round(1))
print("\nrating_number (REAL reviews per product):\n",
      meta["rating_number"].describe(percentiles=[.5, .75, .9, .99]).round(1))
for n in (5, 10, 20, 50, 100, 500):
    c = (meta.rating_number >= n).sum()
    print(f"products with >= {n:>3} reviews: {c:>9,} ({c/len(meta):.1%})")
print("total reviews implied by rating_number:", int(meta["rating_number"].fillna(0).sum()))

# ---------- REVIEWS (streamed, light columns only) ----------
fs = HfFileSystem()
rv = {k: [] for k in ["parent_asin", "rating", "n_words", "verified", "helpful", "h", "ts"]}
rev_samples = []
with fs.open(f"datasets/{REPO}/raw/review_categories/{CAT}.jsonl", "r", encoding="utf-8") as f:
    it = f if MAX_REVIEWS is None else itertools.islice(f, MAX_REVIEWS)
    for line in it:
        d = json.loads(line)
        t = d.get("text")
        rv["parent_asin"].append(d.get("parent_asin"))
        rv["rating"].append(d.get("rating"))
        rv["n_words"].append(nwords(t))
        rv["verified"].append(bool(d.get("verified_purchase")))
        rv["helpful"].append(d.get("helpful_vote") or 0)
        rv["h"].append(hash(t) & 0xFFFFFFFFFFFF if t else 0)
        rv["ts"].append(d.get("timestamp") or 0)
        if len(rev_samples) < 5 and random.random() < 0.0005:
            rev_samples.append({k: d.get(k) for k in ("rating", "title", "text", "helpful_vote")})
rev = pd.DataFrame(rv); del rv
rev["year"] = pd.to_datetime(rev["ts"], unit="ms", errors="coerce").dt.year

print(f"\n=== REVIEWS (first {len(rev):,} lines, not a random sample) ===")
print("join coverage (parent_asin in meta):", rev["parent_asin"].isin(meta_ids).mean().round(4))
print("distinct products:", rev["parent_asin"].nunique())
print("\nwords per review:\n", rev["n_words"].describe(percentiles=[.1, .25, .5, .75, .9, .99]).round(1))
print("empty:", (rev.n_words == 0).mean().round(4), "| <10 words:", (rev.n_words < 10).mean().round(3),
      "| >=30 words:", (rev.n_words >= 30).mean().round(3))
print("\nrating dist:\n", rev["rating"].value_counts(normalize=True).sort_index().round(3))
print("verified:", rev.verified.mean().round(3), "| helpful_vote>0:", (rev.helpful > 0).mean().round(3))
print("duplicate texts:", rev.loc[rev.h != 0, "h"].duplicated().mean().round(4))
print("\nyear dist (last 10):\n", rev["year"].value_counts().sort_index().tail(10))

print("\n=== SAMPLES ===")
print(json.dumps(meta_samples, indent=2, default=str)[:3000])
for s in rev_samples:
    print(json.dumps(s, default=str)[:500])