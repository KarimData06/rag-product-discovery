import json, re, html
from pathlib import Path
import numpy as np, pandas as pd

DATA = Path("data")
prods = pd.read_parquet(DATA / "slice_products.parquet")
revs = pd.read_parquet(DATA / "slice_reviews.parquet")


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
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return list(v)


def ws(t):
    """Unescape HTML entities and collapse whitespace (no tag stripping)."""
    return re.sub(r"\s+", " ", html.unescape(str(t))).strip()


TAG = re.compile(r"<[^>]+>")


def clean_review(t):
    return ws(TAG.sub(" ", t or ""))


# ---------- 1. clean reviews ----------
print("=== REVIEWS ===")
print("with HTML tags before cleaning:", f"{revs.text.str.contains('<', regex=False).mean():.1%}")
revs["text"] = revs.text.map(clean_review)
revs["title"] = revs.title.map(clean_review)
revs["n_words"] = revs.text.str.split().str.len()
before = len(revs)
revs = revs[revs.n_words >= 15]
print(f"dropped after cleaning (<15 words): {before - len(revs):,}")


# ---------- 2. product fields ----------
def norm_compat(c):
    c = clean(c)
    if not c:
        return None
    c = re.sub(r"\s*[;|]\s*", ", ", str(c))
    return ws(c)


def det_get(js, key):
    try:
        return clean(json.loads(clean(js) or "{}").get(key))
    except Exception:
        return None


prods["compat_clean"] = prods.compat_models.map(norm_compat)
prods["first_available"] = pd.to_datetime(
    prods.details_json.map(lambda j: det_get(j, "Date First Available")),
    errors="coerce", format="mixed")
prods["first_year"] = prods.first_available.dt.year


# ---------- 3. rebuild documents ----------
def build_doc(r):
    det = json.loads(clean(r.details_json) or "{}")
    brand = clean(r.brand) or clean(r.store) or clean(det.get("Manufacturer"))
    compat = clean(r.compat_clean) or norm_compat(det.get("Compatible Devices"))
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
        parts.append(f"Compatible with: {str(compat)[:500]}")
    if attrs:
        parts.append("; ".join(attrs))
    if feats:
        parts.append(f"Features: {feats}")
    if desc:
        parts.append(f"Description: {desc}")
    doc = "\n".join(ws(p) for p in parts)
    if len(doc.split()) > 350:               # outlier cap
        doc = " ".join(doc.split()[:350])
    return doc


prods["doc"] = prods.apply(build_doc, axis=1)
prods["doc_words"] = prods.doc.str.split().str.len()
prods["title_words"] = prods.title.fillna("").str.split().str.len()

# ---------- 4. quality filter: choose cutoffs from numbers ----------
print("\n=== QUALITY FILTER OPTIONS ===")
for t in (15, 20, 25, 30, 40):
    print(f"doc_words < {t}: removes {(prods.doc_words < t).sum():>6,}")
for t in (3, 4, 5, 6):
    print(f"title_words < {t}: removes {(prods.title_words < t).sum():>6,}")
n_low = int((prods.doc_words < 30).sum())
if n_low:
    print("\nsamples with doc_words < 30:")
    for t in prods[prods.doc_words < 30].sample(min(8, n_low), random_state=1).title:
        print("  -", str(t)[:110])

# ---------- 5. duplicates / variants ----------
key = prods.title.fillna("").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
dup = key.duplicated(keep=False)
print("\n=== DUPLICATES ===")
print("products sharing an identical normalized title:", f"{dup.sum():,}",
      f"({dup.mean():.1%}) in {key[dup].nunique():,} groups")
print("largest groups:\n", key[dup].value_counts().head(5))

# ---------- 6. apply the proposed filters and freeze ----------
MIN_DOC_WORDS, MIN_TITLE_WORDS = 25, 4
keep = (prods.doc_words >= MIN_DOC_WORDS) & (prods.title_words >= MIN_TITLE_WORDS)
final_p = prods[keep].copy()
final_r = revs[revs.parent_asin.isin(final_p.parent_asin)]
cnt = final_r.groupby("parent_asin").size()
ok = cnt[cnt >= 3].index
final_p = final_p[final_p.parent_asin.isin(ok)].reset_index(drop=True)
final_r = final_r[final_r.parent_asin.isin(ok)].reset_index(drop=True)

final_p.drop(columns=["first_available"]).to_parquet(DATA / "final_products.parquet", index=False)
final_r.to_parquet(DATA / "final_reviews.parquet", index=False)

print("\n=== FROZEN SLICE ===")
print(f"products: {len(final_p):,} (removed {len(prods) - len(final_p):,}) | reviews: {len(final_r):,}")
print("by category:\n", final_p.cat12.value_counts().head(12))
print("price:", f"{final_p.price.notna().mean():.1%}",
      "| compat:", f"{final_p.compat_clean.notna().mean():.1%}",
      "| first_year known:", f"{final_p.first_year.notna().mean():.1%}",
      "| before 2015:", f"{(final_p.first_year < 2015).mean():.1%}")
print("review words:\n", final_r.n_words.describe(percentiles=[.5, .9, .99]).round(0))
print("doc words:\n", final_p.doc_words.describe(percentiles=[.5, .9, .99]).round(0))
print("\nsample cleaned review:", final_r.sample(1, random_state=2).iloc[0].text[:400])
long_c = final_p[final_p.compat_clean.fillna("").str.len() > 300]
if len(long_c):
    print("\nsample doc with long compat list:\n", long_c.doc.iloc[0][:700])
print("\ndocs with literal 'nan' as a missing value (expect 0):",
      int(final_p.doc.str.contains(r":\s*nan\b", case=False).sum()))