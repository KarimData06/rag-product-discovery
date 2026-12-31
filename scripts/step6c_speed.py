import time, json, textwrap, gc
from pathlib import Path
import numpy as np, pandas as pd
import llama_cpp
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer

DATA = Path("data")
REPO, PAT = "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf"
print("llama.cpp CPU features:\n ", llama_cpp.llama_print_system_info().decode().strip()[:400])

P = pd.read_parquet(DATA / "index_products.parquet",
                    columns=["parent_asin", "title", "price", "average_rating", "n_reviews", "dense_text"])
E = np.load(DATA / "embeddings.npy")
R = pd.read_parquet(DATA / "final_reviews.parquet", columns=["parent_asin", "rating", "text"])
PREFIX = "Represent this sentence for searching relevant passages: "
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def retrieve(q, k=3):
    qe = embedder.encode([PREFIX + q], normalize_embeddings=True)[0]
    return [int(i) for i in np.argsort(-(E @ qe))[:k]]

def price_s(r):
    return f"${r.price:.2f}" if pd.notna(r.price) else "price not listed"

def full_text(i):
    r = P.iloc[i]
    return r.dense_text.replace("\n", " | ")[:450] + f" | {price_s(r)} | rating {r.average_rating} ({int(r.n_reviews)} reviews)"

def compact_text(i):
    r = P.iloc[i]
    return " ".join(r.title.split()[:14]) + f" | {price_s(r)} | rating {r.average_rating} ({int(r.n_reviews)} reviews)"

def reviews_set(asin, compact):
    rv = R[R.parent_asin == asin].sort_values("rating")
    if compact:
        rv, words = pd.concat([rv.head(3), rv.tail(2)]), 25
    else:
        rv, words = rv.head(8), 40
    return {f"R{j+1}": f"({int(x.rating)} stars) " + " ".join(x.text.split()[:words])
            for j, x in enumerate(rv.itertuples())}

def block(src):
    return "\n".join(f"[{k}] {v}" for k, v in src.items())


# ---------- schemas ----------
def points_schema(ids, max_items=3):
    return {"type": "object", "properties": {
        "found": {"type": "boolean"},
        "points": {"type": "array", "maxItems": max_items, "items": {"type": "object", "properties": {
            "claim": {"type": "string"}, "source": {"enum": ids}}, "required": ["claim", "source"]}}},
        "required": ["found", "points"]}

def pick_schema(ids):
    return {"type": "object", "properties": {
        "best": {"enum": ids},
        "reasons": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {
            "claim": {"type": "string"}, "source": {"enum": ids}}, "required": ["claim", "source"]}}},
        "required": ["best", "reasons"]}

SYS_PICK = ("You help a shopper choose. Pick the single best product for the request using ONLY the context. "
            "Give up to 3 short reasons, each from the context and tagged with its source id.")
SYS_FACTS = ("Answer using ONLY the context. If the context does not answer, set found=false and points=[]. "
             "Each point is one short factual claim tagged with the source id it comes from.")

q = "slim clear case for iPhone 13 Pro Max"
ids = retrieve(q, 3)
asin = P.parent_asin.iloc[ids[0]]
src_full = {f"P{n+1}": full_text(i) for n, i in enumerate(ids)}
src_comp = {f"P{n+1}": compact_text(i) for n, i in enumerate(ids)}
rev_full, rev_comp = reviews_set(asin, False), reviews_set(asin, True)
cmp_comp = {k: src_comp[k] for k in ("P1", "P2")}

Q_PICK = f"Request: {q}"
Q_REV = "Question: What do buyers complain about? Merge similar complaints."
Q_FEAT = "Question: Name one distinguishing feature of each product."

PREFILL_TESTS = {
    "products FULL": (SYS_PICK, f"Context:\n{block(src_full)}\n\n{Q_PICK}"),
    "products COMPACT": (SYS_PICK, f"Context:\n{block(src_comp)}\n\n{Q_PICK}"),
    "reviews FULL (8x40w)": (SYS_FACTS, f"Context:\n{block(rev_full)}\n\n{Q_REV}"),
    "reviews COMPACT (5x25w)": (SYS_FACTS, f"Context:\n{block(rev_comp)}\n\n{Q_REV}"),
}


def load(tb):
    return Llama.from_pretrained(repo_id=REPO, filename=PAT, n_ctx=4096, n_threads=4,
                                 n_threads_batch=tb, verbose=False)

def prefill(llm, sys_p, user):
    llm.reset()
    t0 = time.time()
    llm.create_chat_completion(messages=[{"role": "system", "content": sys_p},
                                         {"role": "user", "content": user}], max_tokens=1, temperature=0)
    return len(llm.tokenize((sys_p + user).encode())), time.time() - t0


# ---------- A+B: thread settings x prompt sizes ----------
print("\n=== PREFILL SPEED (fresh prompt each time, no cache) ===")
rows = []
for tb in (4, 6, 8):
    llm = load(tb)
    prefill(llm, "warm up", "hello")
    for name, (s, u) in PREFILL_TESTS.items():
        n, t = prefill(llm, s, u)
        rows.append((tb, name, n, round(t, 1), round(n / t, 1)))
    del llm; gc.collect()
df = pd.DataFrame(rows, columns=["threads_batch", "prompt", "tokens", "seconds", "tok_per_s"])
print(df.to_string(index=False))
best_tb = int(df[df.prompt == "products FULL"].sort_values("tok_per_s").iloc[-1].threads_batch)
print("best threads_batch:", best_tb)


# ---------- C: improved questions on compact prompts ----------
def run(llm, name, sys_p, user, schema, src):
    llm.reset()
    t0, ttft, n, out = time.time(), None, 0, ""
    for ch in llm.create_chat_completion(
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user}],
            temperature=0.1, max_tokens=220, stream=True,
            response_format={"type": "json_object", "schema": schema}):
        piece = ch["choices"][0]["delta"].get("content") or ""
        if piece:
            ttft = ttft or (time.time() - t0)
            out += piece; n += 1
    tot = time.time() - t0
    d = json.loads(out)
    print(f"\n--- {name} | TTFT {ttft:.1f}s | {n} tok out | total {tot:.0f}s")
    if "best" in d:
        print("  BEST:", d["best"])
    if "found" in d:
        print("  found:", d["found"])
    for p in d.get("reasons", d.get("points", [])):
        print(f"  * {p['claim']}  [{p['source']}]")
        print(textwrap.fill("      EVIDENCE: " + src[p["source"]][:200], 110))
    return round(tot)

print("\n=== IMPROVED TASKS (compact prompts, threads_batch =", best_tb, ") ===")
llm = load(best_tb)
res = [
    ("pick_best", run(llm, "pick_best", SYS_PICK, f"Context:\n{block(src_comp)}\n\n{Q_PICK}",
                      pick_schema(list(src_comp)), src_comp)),
    ("review_complaints", run(llm, "review_complaints", SYS_FACTS, f"Context:\n{block(rev_comp)}\n\n{Q_REV}",
                              points_schema(list(rev_comp)), rev_comp)),
    ("feature_per_product", run(llm, "feature_per_product", SYS_FACTS, f"Context:\n{block(cmp_comp)}\n\n{Q_FEAT}",
                                points_schema(list(cmp_comp), 2), cmp_comp)),
]
print("\nSUMMARY total seconds:", dict(res))