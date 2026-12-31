"""Final retriever for the product-search RAG (Cell Phones & Accessories slice)."""
import re, pickle, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np, pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).resolve().parent.parent / "data"
PREFIX = "Represent this sentence for searching relevant passages: "
STOP = set("a an the for of to and or in on with my me i it its is are that this these those while when "
           "from at by be some something anything need want looking find get good best".split())


def norm(t):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        t = ""
    t = str(t).lower().replace("+", " plus ")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def tokens(t):
    return [w for w in norm(t).split() if w not in STOP]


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


def model_mask(models, texts):
    mask = np.ones(len(texts), bool)
    for m, strict in models:
        mask &= texts.str.contains(model_regex(m, strict), regex=True).to_numpy()
    return mask


# ---------- price / rating parsing ----------
_NUM = r"(\d+(?:\.\d+)?)"
_UNIT_GUARD = r"(?!\d|\s*(?:mah|w|watt|watts|ft|feet|foot|inch|inches|in|gb|mm|cm|pack|pcs|pieces)\b)"
PRICE_PATS = [
    re.compile(r"\b(?:under|below|less than|cheaper than|no more than|up to|within|max(?:imum)?(?: of)?)"
               r"\s*(?:us)?\s*\$?\s*" + _NUM + _UNIT_GUARD + r"(?:\s*(?:\$|usd|dollars?|bucks))?", re.I),
    re.compile(r"\$\s*" + _NUM + r"\s*(?:or less|or under|max|maximum)", re.I),
]
RATING_PAT = re.compile(r"(?:\b(?:at least|minimum|min|over|above)\s*)?\b(\d(?:\.\d)?)\s*\+?\s*stars?\b", re.I)


@dataclass
class Parsed:
    raw: str
    text: str
    max_price: float = None
    min_rating: float = None
    models: list = field(default_factory=list)


def parse_query(q):
    text, max_price, min_rating = q, None, None
    for pat in PRICE_PATS:
        m = pat.search(text)
        if m:
            max_price = float(m.group(1))
            text = text[:m.start()] + " " + text[m.end():]
            break
    m = RATING_PAT.search(text)
    if m and 1 <= float(m.group(1)) <= 5:
        min_rating = float(m.group(1))
        text = text[:m.start()] + " " + text[m.end():]
    text = re.sub(r"\s+", " ", text).strip(" ,.;")
    return Parsed(raw=q, text=text or q, max_price=max_price, min_rating=min_rating, models=extract_models(q))


# ---------- ranking helpers ----------
def top_k(scores, k=1000):
    k = max(1, min(k, len(scores) - 1))
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])]


def fuse(lists, weights=None, k=60):
    weights = weights or [1.0] * len(lists)
    s = {}
    for lst, w in zip(lists, weights):
        for r, i in enumerate(lst):
            s[int(i)] = s.get(int(i), 0.0) + w / (k + r + 1)
    return np.array(sorted(s, key=s.get, reverse=True))


def promote(order, mask):
    m = mask[order]
    return np.concatenate([order[m], order[~m]])


class Retriever:
    def __init__(self, rebuild_bm25=False):
        t0 = time.time()
        self.P = pd.read_parquet(DATA / "index_products.parquet")
        self.E = np.load(DATA / "embeddings.npy")
        assert len(self.P) == len(self.E), "index_products and embeddings are out of sync"
        self.norm_tc = (self.P.title.fillna("") + " " + self.P.compat_fixed.fillna("")).map(norm)
        cache = DATA / "bm25_v2.pkl"
        if cache.exists() and not rebuild_bm25:
            with open(cache, "rb") as f:
                self.bm25 = pickle.load(f)
        else:
            print("building BM25 index (one time, cached afterwards) ...")
            self.bm25 = BM25Okapi([tokens(t) for t in self.P.bm25_text])
            with open(cache, "wb") as f:
                pickle.dump(self.bm25, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
        print(f"Retriever ready: {len(self.P):,} products in {time.time() - t0:.0f}s")

    def search(self, query, k=10, filters=True, text=None):
        p = parse_query(query)
        qtext = text if text is not None else p.text
        P = self.P

        # 1) hard constraints become a mask applied BEFORE ranking
        allowed = np.ones(len(P), bool)
        if filters and p.min_rating is not None:
            allowed &= P.average_rating.fillna(0).to_numpy(dtype=float) >= p.min_rating
        if filters and p.max_price is not None:
            pr = P.price.to_numpy(dtype=float)
            allowed &= ~(~np.isnan(pr) & (pr > p.max_price))
        n_allowed = int(allowed.sum())

        # 2) score every product, blank out the disallowed ones, then rank
        qe = self.embedder.encode([PREFIX + qtext], normalize_embeddings=True)[0]
        sims = self.E @ qe
        bm = self.bm25.get_scores(tokens(qtext))
        kk = max(1, min(1000, n_allowed))
        b = top_k(np.where(allowed, bm, -np.inf), kk)
        d = top_k(np.where(allowed, sims, -np.inf), kk)
        order = fuse([b, d])

        # 3) promote products that really name the requested phone model
        mk = model_mask(p.models, self.norm_tc) if p.models else None
        model_used = mk is not None and int((mk & allowed).sum()) >= 5
        if model_used:
            order = promote(order, mk)
        order = order[allowed[order]]

        rows = []
        for rank, i in enumerate(order[:k], 1):
            r = P.iloc[int(i)]
            known = not pd.isna(r.price)
            note = "" if p.max_price is None else ("within budget" if known else "price not listed")
            rows.append(dict(rank=rank, row=int(i), parent_asin=r.parent_asin, title=r.title,
                             price=float(r.price) if known else float("nan"), price_known=known,
                             rating=round(float(r.average_rating), 1), n_reviews=int(r.n_reviews),
                             cat=r.cat12, dense=float(sims[i]),
                             model_match=bool(mk[i]) if model_used else None, price_note=note))
        info = dict(parsed=p, top_dense=float(sims.max()), model_filter_used=model_used,
                    n_allowed=n_allowed, n_candidates=len(order), order=order)
        return pd.DataFrame(rows), info