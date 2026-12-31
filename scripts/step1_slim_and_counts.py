import shutil, time, json
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, orjson
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfFileSystem

REPO = "McAuley-Lab/Amazon-Reviews-2023"
CAT = "Cell_Phones_and_Accessories"
DATA = Path("data"); DATA.mkdir(exist_ok=True)
DROP_DETAIL_KEYS = {"Best Sellers Rank"}

# ---------- 0. size check ----------
fs = HfFileSystem()
size = fs.info(f"datasets/{REPO}/raw/review_categories/{CAT}.jsonl")["size"]
free = shutil.disk_usage(".").free
print(f"review file: {size/1e9:.1f} GB | free disk: {free/1e9:.1f} GB")
if input("Download/continue? [y/N] ").strip().lower() != "y":
    raise SystemExit

def s(v):
    return None if v in (None, "") else str(v)

def price_of(p):
    try:
        x = float(str(p).replace("$", "").replace(",", ""))
        return x if x > 0 else None
    except (ValueError, TypeError):
        return None

# ---------- 1. META -> slim parquet ----------
meta_path = hf_hub_download(REPO, f"raw/meta_categories/meta_{CAT}.jsonl", repo_type="dataset")
schema = pa.schema([
    ("parent_asin", pa.string()), ("title", pa.string()), ("main_category", pa.string()),
    ("categories", pa.list_(pa.string())), ("average_rating", pa.float32()),
    ("rating_number", pa.int32()), ("price", pa.float32()), ("store", pa.string()),
    ("brand", pa.string()), ("compat_models", pa.string()), ("color", pa.string()),
    ("material", pa.string()), ("features", pa.list_(pa.string())),
    ("description", pa.string()), ("image_url", pa.string()), ("details_json", pa.string()),
])
meta_out = DATA / "meta_slim.parquet"
writer = pq.ParquetWriter(meta_out, schema)
batch, ids, detail_keys = [], [], Counter()
t0 = time.time()
with open(meta_path, "rb") as f:
    for i, line in enumerate(f):
        d = orjson.loads(line)
        det = d.get("details") or {}
        if not isinstance(det, dict):
            det = {}
        detail_keys.update(det.keys())
        imgs = d.get("images")
        img = None
        if isinstance(imgs, list) and imgs and isinstance(imgs[0], dict):
            img = imgs[0].get("large") or imgs[0].get("hi_res") or imgs[0].get("thumb")
        slim_det = {k: v for k, v in det.items() if k not in DROP_DETAIL_KEYS}
        batch.append({
            "parent_asin": d.get("parent_asin"), "title": d.get("title"),
            "main_category": d.get("main_category"),
            "categories": [str(c) for c in (d.get("categories") or [])],
            "average_rating": d.get("average_rating"), "rating_number": d.get("rating_number"),
            "price": price_of(d.get("price")), "store": s(d.get("store")),
            "brand": s(det.get("Brand")), "compat_models": s(det.get("Compatible Phone Models")),
            "color": s(det.get("Color")), "material": s(det.get("Material")),
            "features": [str(x) for x in (d.get("features") or [])],
            "description": " ".join(d.get("description") or []) or None,
            "image_url": img, "details_json": json.dumps(slim_det, ensure_ascii=False),
        })
        ids.append(d.get("parent_asin"))
        if len(batch) >= 50_000:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema)); batch = []
            print(f"  meta {i+1:,} rows | {time.time()-t0:.0f}s")
if batch:
    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
writer.close()
print("meta_slim.parquet:", round(meta_out.stat().st_size / 1e6), "MB")

# ---------- 2. REVIEWS: download once, count per product ----------
rev_path = hf_hub_download(REPO, f"raw/review_categories/{CAT}.jsonl", repo_type="dataset")
idx = {p: i for i, p in enumerate(ids)}
n = len(ids)
cnt, sub, neg, ver = (np.zeros(n, np.int32) for _ in range(4))
total = unknown = 0
t0 = time.time()
with open(rev_path, "rb") as f:
    for i, line in enumerate(f):
        d = orjson.loads(line)
        total += 1
        j = idx.get(d.get("parent_asin"))
        if j is None:
            unknown += 1; continue
        cnt[j] += 1
        if len((d.get("text") or "").split()) >= 20: sub[j] += 1
        r = d.get("rating")
        if r is not None and r <= 2: neg[j] += 1
        if d.get("verified_purchase"): ver[j] += 1
        if (i + 1) % 2_000_000 == 0:
            print(f"  reviews {i+1:,} | {time.time()-t0:.0f}s")
stats = pd.DataFrame({"parent_asin": ids, "n_reviews": cnt, "n_substantial": sub,
                      "n_negative": neg, "n_verified": ver})
stats.to_parquet(DATA / "product_review_stats.parquet", index=False)

# ---------- 3. ANALYSIS ----------
m = pd.read_parquet(meta_out, columns=["parent_asin", "main_category", "categories",
                                       "price", "rating_number", "compat_models", "brand"])
m = m.merge(stats, on="parent_asin")
print("\n=== REVIEW FILE ===")
print("total review lines:", f"{total:,}", "| unknown parent_asin:", unknown)
print("sum rating_number / real reviews:", round(m.rating_number.sum() / max(total, 1), 1))
print("products with 0 reviews in file:", f"{(m.n_reviews == 0).sum():,}")
print("\nreal reviews per product:\n", m.n_reviews.describe(percentiles=[.5, .75, .9, .99]).round(1))
for k in (5, 10, 20, 50, 100):
    print(f"real reviews >= {k:>3}: {(m.n_reviews >= k).sum():>9,} ({(m.n_reviews >= k).mean():.1%})")
print("substantial(>=20 words) >= 5:", f"{(m.n_substantial >= 5).sum():,}",
      "| negative(<=2 stars) >= 3:", f"{(m.n_negative >= 3).sum():,}")

print("\n=== DETAIL KEYS (coverage over all products) ===")
for k, c in detail_keys.most_common(25):
    print(f"  {k:<35}{c/n:.1%}")

print("\n=== COVERAGE BY REVIEW TIER ===")
tier = pd.cut(m.n_reviews, [-1, 0, 4, 9, 19, 49, 99, 10**9],
              labels=["0", "1-4", "5-9", "10-19", "20-49", "50-99", "100+"])
g = m.groupby(tier, observed=True)
print(pd.DataFrame({"products": g.size(), "price%": g.price.apply(lambda x: x.notna().mean()).round(3),
                    "compat%": g.compat_models.apply(lambda x: x.notna().mean()).round(3),
                    "brand%": g.brand.apply(lambda x: x.notna().mean()).round(3)}))

print("\n=== CANDIDATE SLICES ===")
cp = m.main_category == "Cell Phones & Accessories"
cond = {
  "A: cell-phones main_category": cp,
  "B: A + reviews>=10": cp & (m.n_reviews >= 10),
  "C: B + substantial>=5": cp & (m.n_reviews >= 10) & (m.n_substantial >= 5),
  "D: C + negative>=2": cp & (m.n_reviews >= 10) & (m.n_substantial >= 5) & (m.n_negative >= 2),
  "E: D + price present": cp & (m.n_reviews >= 10) & (m.n_substantial >= 5) & (m.n_negative >= 2) & m.price.notna(),
  "F: reviews>=50 (cell-phones)": cp & (m.n_reviews >= 50),
}
for name, mask in cond.items():
    print(f"{name:<34}{mask.sum():>9,}")

sl = m[cond["C: B + substantial>=5"]].copy()
sl["cat1"] = sl.categories.apply(lambda c: c[1] if len(c) > 1 else "(none)")
sl["cat12"] = sl.categories.apply(lambda c: " > ".join(c[1:3]) if len(c) > 2 else "(none)")
print("\nslice C by level-1 category:\n", sl.cat1.value_counts().head(15))
print("\nslice C by level-1 > level-2:\n", sl.cat12.value_counts().head(20))