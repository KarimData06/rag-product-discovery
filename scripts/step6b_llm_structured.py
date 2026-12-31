import re, json, time, textwrap
from pathlib import Path
import numpy as np, pandas as pd, psutil
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

DATA = Path("data")
N_THREADS, N_CTX, MAX_NEW = 4, 4096, 300

# each model: list of (repo, file glob) candidates tried in order
MODELS = [
    ("qwen3-4b-instruct-2507", [("bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf"),
                                ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf")]),
    ("llama3.2-3b", [("bartowski/Llama-3.2-3B-Instruct-GGUF", "*Q4_K_M.gguf")]),
]

P = pd.read_parquet(DATA / "index_products.parquet",
                    columns=["parent_asin", "title", "price", "average_rating", "n_reviews", "dense_text"])
E = np.load(DATA / "embeddings.npy")
R = pd.read_parquet(DATA / "final_reviews.parquet", columns=["parent_asin", "rating", "text"])
PREFIX = "Represent this sentence for searching relevant passages: "
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def retrieve(q, k=3):
    qe = embedder.encode([PREFIX + q], normalize_embeddings=True)[0]
    return [int(i) for i in np.argsort(-(E @ qe))[:k]]


def product_text(i):
    r = P.iloc[i]
    price = f"${r.price:.2f}" if pd.notna(r.price) else "not listed"
    return (r.dense_text.replace("\n", " | ")[:450]
            + f" | Price: {price} | Rating: {r.average_rating} ({int(r.n_reviews)} reviews)")


def review_texts(asin, n=8, words=40):
    rv = R[R.parent_asin == asin].sort_values("rating").head(n)
    return {f"R{j+1}": f"({int(x.rating)} stars) " + " ".join(x.text.split()[:words])
            for j, x in enumerate(rv.itertuples())}


def block(src):
    return "\n".join(f"[{k}] {v}" for k, v in src.items())


# ---------- schemas ----------
CATS = ["case", "screen_protector", "charger", "cable", "power_bank", "car_mount",
        "stand", "holster_armband", "watch_band", "stylus", "grip", "other"]
NUM_OR_NULL = {"anyOf": [{"type": "number"}, {"type": "null"}]}
STR_OR_NULL = {"anyOf": [{"type": "string"}, {"type": "null"}]}
QUERY_SCHEMA = {"type": "object", "properties": {
    "category": {"enum": CATS}, "device_model": STR_OR_NULL,
    "max_price": NUM_OR_NULL, "min_rating": NUM_OR_NULL,
    "keywords": {"type": "array", "items": {"type": "string"}, "maxItems": 5}},
    "required": ["category", "device_model", "max_price", "min_rating", "keywords"]}


def answer_schema(ids):
    return {"type": "object", "properties": {
        "found": {"type": "boolean"},
        "points": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
            "claim": {"type": "string"}, "source": {"enum": ids}}, "required": ["claim", "source"]}}},
        "required": ["found", "points"]}


SYS_JSON = ("Extract search constraints from the shopping query. "
            "category must be one of the allowed values. device_model is the phone/watch model if named, else null. "
            "Put style words (sturdy, slim, clear...) in keywords. Do not put price or rating in keywords.")
SYS_ANS = ("You are a shopping assistant. Use ONLY the context. Set found=true only if the context answers the question; "
           "otherwise found=false and points=[]. Each point is one short factual claim copied or paraphrased from the "
           "context, with the id of the source it comes from. Never add outside facts.")

# ---------- tasks ----------
q_rec = "slim clear case for iPhone 13 Pro Max"
ids = retrieve(q_rec, 3)
src_rec = {f"P{n+1}": product_text(i) for n, i in enumerate(ids)}
asin1 = P.parent_asin.iloc[ids[0]]
src_rev = review_texts(asin1)
src_cmp = {k: src_rec[k] for k in ("P1", "P2")}

print("=== COMPARISON TABLE (built by code, not by the LLM) ===")
rows = [{"id": f"P{n+1}", "title": P.title.iloc[i][:60], "price": P.price.iloc[i],
         "rating": P.average_rating.iloc[i], "reviews": int(P.n_reviews.iloc[i])} for n, i in enumerate(ids[:2])]
print(pd.DataFrame(rows).to_string(index=False))

TASKS = [
    ("json_1", SYS_JSON, "wireless charger under $30 for Galaxy S21, at least 4 stars", QUERY_SCHEMA, None, "charger"),
    ("json_2", SYS_JSON, "something sturdy for my iPhone 11 that isn't bulky", QUERY_SCHEMA, None, "case"),
    ("recommend", SYS_ANS, f"Context:\n{block(src_rec)}\n\nQuestion: Which product fits '{q_rec}' best and why?",
     answer_schema(list(src_rec)), src_rec, True),
    ("review_summary", SYS_ANS, f"Context (reviews of one product):\n{block(src_rev)}\n\nQuestion: What do buyers complain about?",
     answer_schema(list(src_rev)), src_rev, True),
    ("compare_verdict", SYS_ANS, f"Context:\n{block(src_cmp)}\n\nQuestion: Who is each product best for? One point per product.",
     answer_schema(list(src_cmp)), src_cmp, True),
    ("unanswerable", SYS_ANS, f"Context:\n{block(src_rec)}\n\nQuestion: What is the warranty period of P1?",
     answer_schema(list(src_rec)), src_rec, False),
]

proc = psutil.Process()
summary = []
for label, candidates in MODELS:
    print("\n" + "=" * 78 + f"\nMODEL: {label}\n" + "=" * 78)
    llm = None
    for repo, pat in candidates:
        try:
            t0 = time.time()
            llm = Llama.from_pretrained(repo_id=repo, filename=pat, n_ctx=N_CTX, n_threads=N_THREADS, verbose=False)
            print(f"loaded {repo} in {time.time()-t0:.0f}s | process RAM {proc.memory_info().rss/1e9:.2f} GB")
            break
        except Exception as e:
            print(f"  could not load {repo}: {type(e).__name__}: {str(e)[:120]}")
    if llm is None:
        print("NO CANDIDATE LOADED for", label); continue

    for name, sys_p, user, schema, src, expect in TASKS:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]
        n_prompt = len(llm.tokenize((sys_p + user).encode()))
        t0, ttft, n, out = time.time(), None, 0, ""
        for ch in llm.create_chat_completion(messages=msgs, temperature=0.1, max_tokens=MAX_NEW, stream=True,
                                             response_format={"type": "json_object", "schema": schema}):
            piece = ch["choices"][0]["delta"].get("content") or ""
            if piece:
                if ttft is None: ttft = time.time() - t0
                out += piece; n += 1
        tot = time.time() - t0
        try:
            d = json.loads(out)
        except Exception:
            d = None
        if d is None:
            verdict = "JSON INVALID"
        elif src is None:
            verdict = f"category={'OK' if d['category'] == expect else 'WRONG(' + d['category'] + ')'}"
        else:
            verdict = f"found={d['found']} ({'OK' if d['found'] == expect else 'WRONG'}) | {len(d['points'])} points"
        print(f"\n--- {name} | prompt {n_prompt} tok | TTFT {ttft:.1f}s (~{n_prompt/max(ttft,.01):.0f} tok/s prefill) "
              f"| {n} tok out | total {tot:.0f}s | {verdict}")
        if d is not None:
            if src is None:
                print(json.dumps(d, ensure_ascii=False))
            else:
                for p in d["points"]:
                    print(f"  * {p['claim']}  [{p['source']}]")
                    print(textwrap.fill("      EVIDENCE: " + src[p["source"]][:220], 110))
        summary.append((label, name, n_prompt, round(ttft, 1), round(tot), verdict))
    del llm

print("\n=== SUMMARY ===")
print(pd.DataFrame(summary, columns=["model", "task", "prompt_tok", "ttft_s", "total_s", "check"]).to_string(index=False))