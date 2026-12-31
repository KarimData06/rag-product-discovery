"""Answer layer v7: the LLM only rewrites vague queries and picks the best candidate;
all evidence shown to the user is copied verbatim by code (embedding-ranked sentences)."""
import re, json, time, html
import numpy as np, pandas as pd
from llama_cpp import Llama, LlamaRAMCache
from retriever import DATA, PREFIX, parse_query

REPO, PAT = "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf"
SYM = re.compile(r"[^\w\s\-\+\.,:;/&\(\)'\"%#@!?\[\]]")
PROBLEM_Q = "The product broke, stopped working, does not fit properly, or was a disappointment."
NEG = set("broke broken stopped doesn't won't didn't can't not poor cheap flimsy returned disappointed "
          "disappointing fell cracked loose scratched defective faulty refund waste terrible worst useless "
          "died dead failed bad smell leaked scratches peeled overheats".split())
DETAIL_PREFIXES = ("Compatible with:", "Form Factor:", "Material:", "Color:")
TITLE_PENALTY = 0.12
MIN_SIM_NO_NEG = 0.62   # a complaint sentence without a negative word must be at least this similar


def _norm(t):
    t = str(t).lower().replace("\u2019", "'")
    return re.sub(r"[^a-z0-9']+", " ", t).strip()


def clean_text(t):
    return re.sub(r"\s+", " ", html.unescape(SYM.sub(" ", str(t)))).strip()


def to_list(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return list(v)


def split_sentences(text, min_w=5, max_w=30):
    """Sentences copied verbatim; over-long ones are cut at max_w words and marked with an ellipsis."""
    out = []
    for chunk in re.split(r"(?<=[.!?])\s+|\n+", str(text)):
        c = chunk.strip(" -\u2022*")
        w = c.split()
        if len(w) < min_w or c.endswith("?"):
            continue
        out.append(" ".join(w[:max_w]) + ("…" if len(w) > max_w else ""))
    return out


def listing_candidates(feats, desc, dense_text, title, limit=40):
    """Candidate evidence sentences from a product listing, plus each one's word overlap with the title."""
    cands = []
    for f in list(feats) + [desc or ""]:
        cands += split_sentences(clean_text(f), min_w=4, max_w=28)
    for line in str(dense_text).split("\n"):             # listing details: compatibility, material, form factor
        if line.startswith(DETAIL_PREFIXES):
            c = clean_text(line)
            w = c.split()
            cands.append(" ".join(w[:28]) + ("…" if len(w) > 28 else ""))
    title_words = set(_norm(title).split())
    keep, ov = [], []
    for c in dict.fromkeys(cands):                        # unique, order kept
        words = _norm(c).split()
        if not words:
            continue
        o = sum(w in title_words for w in words) / len(words)
        if o > 0.95:
            continue                                      # an exact repeat of the product name
        keep.append(c); ov.append(o)
    return keep[:limit], np.array(ov[:limit])


REWRITE_SCHEMA = {"type": "object", "properties": {"search_terms": {"type": "string"}}, "required": ["search_terms"]}
SYS_REWRITE = ("You rewrite a shopper's request into a short search query for an online store that sells phone "
               "accessories (cases, chargers, cables, mounts, stands, screen protectors, watch bands and similar). "
               "Name the product type the shopper needs, using words a product title would contain. "
               "Keep phone or watch model names exactly as written. Maximum 10 words.")
SHOT_Q = "I need something to hold my tablet while I cook"
SHOT_A = '{"search_terms": "tablet stand holder kitchen"}'

SYS_PICK = ("You help a shopper choose. The context lists up to 3 product names. best = the product whose TYPE "
            "matches the shopper's request (a case is not a holster, a charger is not a mount, a phone is not an "
            "accessory). fits = true only if that product is really the kind of product the shopper asked for, "
            "otherwise false.")


def pick_schema(ids):
    return {"type": "object", "properties": {"best": {"enum": ids}, "fits": {"type": "boolean"}},
            "required": ["best", "fits"]}


def block(src):
    return "\n".join(f"[{k}] {v}" for k, v in src.items())


class Grounded:
    def __init__(self, retriever, n_threads=4):
        self.r = retriever
        self.R = pd.read_parquet(DATA / "final_reviews.parquet",
                                 columns=["parent_asin", "rating", "text", "helpful_vote"])
        F = pd.read_parquet(DATA / "final_products.parquet", columns=["parent_asin", "features", "description"])
        self.feats = {a: [str(x) for x in to_list(f)] for a, f in zip(F.parent_asin, F.features)}
        self.desc = dict(zip(F.parent_asin, F.description.fillna("")))
        self.llm = Llama.from_pretrained(repo_id=REPO, filename=PAT, n_ctx=2048,
                                         n_threads=n_threads, verbose=False)
        self.llm.set_cache(LlamaRAMCache(capacity_bytes=1 << 30))   # reuse the start of repeated prompts

    # ---------- LLM parts ----------
    def _json(self, system, user, schema, max_tokens=40):
        t0 = time.time()
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0, max_tokens=max_tokens,
            response_format={"type": "json_object", "schema": schema})
        dt = time.time() - t0
        try:
            return json.loads(out["choices"][0]["message"]["content"]), dt
        except Exception:
            return None, dt

    def rewrite(self, text):
        msgs = [{"role": "system", "content": SYS_REWRITE}, {"role": "user", "content": SHOT_Q},
                {"role": "assistant", "content": SHOT_A}, {"role": "user", "content": text}]
        try:
            out = self.llm.create_chat_completion(messages=msgs, temperature=0.0, max_tokens=40,
                                                  response_format={"type": "json_object", "schema": REWRITE_SCHEMA})
            return json.loads(out["choices"][0]["message"]["content"])["search_terms"].strip() or text
        except Exception:
            return text

    def pick_best(self, query, rows, reason_query=None):
        """rows: results DataFrame (needs a 'row' column); the first 3 are shown to the model.
        reason_query: text used to rank the evidence sentences (defaults to the cleaned request)."""
        t0 = time.time()
        need = parse_query(query).text                       # without price / star words
        rq = reason_query or need
        rows = rows.head(3)
        names = {f"P{n+1}": " ".join(str(self.r.P.title.iloc[int(i)]).split()[:16]) for n, i in enumerate(rows.row)}
        d, dt = self._json(SYS_PICK, f"Products:\n{block(names)}\n\nShopper's request: {need}", pick_schema(list(names)))
        if d is None:
            return dict(ok=False, seconds=dt, src=names, reasons=[], best=None, best_row=None)
        if not d["fits"]:
            return dict(ok=True, best="none", closest=d["best"], best_row=None, reasons=[], seconds=dt, src=names)
        best_row = int(rows.row.iloc[int(d["best"][1:]) - 1])
        P = self.r.P
        reasons = self.reasons(rq, P.parent_asin.iloc[best_row], P.title.iloc[best_row], P.dense_text.iloc[best_row])
        return dict(ok=True, best=d["best"], best_row=best_row, reasons=reasons,
                    seconds=time.time() - t0, llm_seconds=dt, src=names)

    # ---------- extractive parts (no LLM) ----------
    def _enc(self, texts):
        return self.r.embedder.encode(texts, normalize_embeddings=True, batch_size=32)

    def _qenc(self, q):
        return self.r.embedder.encode([PREFIX + q], normalize_embeddings=True)[0]

    def reasons(self, query, asin, title, dense_text, n=2):
        keep, ov = listing_candidates(self.feats.get(asin, []), self.desc.get(asin, ""), dense_text, title)
        if not keep:
            return []
        E, q = self._enc(keep), self._qenc(query)
        sims = E @ q - TITLE_PENALTY * ov
        chosen = []
        for i in np.argsort(-sims):
            if all(float(E[i] @ E[j]) < 0.9 for j in chosen):
                chosen.append(int(i))
            if len(chosen) == n:
                break
        return [dict(quote=keep[i], source="listing", ok=True, why="ok", score=float(sims[i])) for i in chosen]

    def complaints(self, parent_asin, n=3):
        t0 = time.time()
        rv = self.R[(self.R.parent_asin == parent_asin) & (self.R.rating <= 3)]
        rv = rv.sort_values("helpful_vote", ascending=False).head(6)
        if rv.empty:
            return dict(ok=True, found=False, points=[], seconds=0.0, cached=False,
                        note="no critical reviews among the stored evidence reviews")
        cand = []                                             # (sentence, stars, review index)
        for j, x in enumerate(rv.itertuples()):
            for s in split_sentences(x.text, min_w=5, max_w=30):
                cand.append((s, int(x.rating), j))
        if not cand:
            return dict(ok=True, found=False, points=[], seconds=0.0, cached=False,
                        note="the critical reviews contain no usable sentences")
        sents = [c[0] for c in cand]
        E, q = self._enc(sents), self._qenc(PROBLEM_Q)
        sim = E @ q
        lex = np.array([min(3, sum(w in NEG for w in _norm(s).split())) for s in sents])
        score = sim + 0.04 * lex
        eligible = (lex >= 1) | (sim >= MIN_SIM_NO_NEG)       # drop neutral sentences that only look similar
        chosen, used = [], set()
        for i in np.argsort(-score):
            if not eligible[i] or cand[i][2] in used or any(float(E[i] @ E[j]) > 0.85 for j in chosen):
                continue
            chosen.append(int(i)); used.add(cand[i][2])
            if len(chosen) == n:
                break
        points = [dict(theme="", quote=cand[i][0], source=f"review {cand[i][2]+1}", stars=cand[i][1],
                       ok=True, why="ok", score=float(score[i])) for i in chosen]
        return dict(ok=True, found=bool(points), points=points, seconds=time.time() - t0, cached=False)