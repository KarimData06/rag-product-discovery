import re, json, time, textwrap
from pathlib import Path
import numpy as np, pandas as pd, psutil
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

DATA = Path("data")
N_THREADS = 4          # physical cores
N_CTX = 4096
MAX_NEW = 350

# (label, HF repo, file glob). Qwen3.5-4B: confirm the exact GGUF repo name on Hugging Face, then uncomment.
MODELS = [
    ("qwen3-4b-instruct-2507", "Qwen/Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf"),
    ("llama3.2-3b", "bartowski/Llama-3.2-3B-Instruct-GGUF", "*Q4_K_M.gguf"),
    # ("qwen3.5-4b", "Qwen/Qwen3.5-4B-GGUF", "*Q4_K_M.gguf"),
]

P = pd.read_parquet(DATA / "index_products.parquet")
E = np.load(DATA / "embeddings.npy")
R = pd.read_parquet(DATA / "final_reviews.parquet")
PREFIX = "Represent this sentence for searching relevant passages: "
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def retrieve(q, k=3):
    qe = embedder.encode([PREFIX + q], normalize_embeddings=True)[0]
    return np.argsort(-(E @ qe))[:k]


def product_block(i, tag):
    r = P.iloc[i]
    price = f"${r.price:.2f}" if pd.notna(r.price) else "not listed"
    compat = (r.compat_fixed or "")[:200] if isinstance(r.compat_fixed, str) else "not listed"
    txt = r.dense_text.replace("\n", " | ")[:700]
    return f"[{tag}] {txt} | Price: {price} | Avg rating: {r.average_rating} ({int(r.n_reviews)} reviews) | Compatible: {compat}"


def review_blocks(asin, n=8, words=55):
    rv = R[R.parent_asin == asin].sort_values("rating").head(n)
    return [f"[R{j+1}] ({int(x.rating)} stars) " + " ".join(x.text.split()[:words]) for j, x in enumerate(rv.itertuples())]


SYS_RAG = ("You are a shopping assistant. Use ONLY the context provided. Cite sources inline like [P1] or [R2]. "
           "If the context does not contain the answer, say exactly: Not stated in the available information. "
           "Be concise (max 120 words).")
SYS_JSON = ("Extract search constraints from the shopping query. Reply with ONLY a JSON object with keys: "
            '"category" (string|null), "device_model" (string|null), "max_price" (number|null), '
            '"min_rating" (number|null), "keywords" (array of short strings). No explanation.')

q_rec = "slim clear case for iPhone 13 Pro Max"
ids = retrieve(q_rec, 3)
ctx_rec = "\n".join(product_block(int(i), f"P{n+1}") for n, i in enumerate(ids))
asin1 = P.parent_asin.iloc[int(ids[0])]
ctx_rev = product_block(int(ids[0]), "P1") + "\n" + "\n".join(review_blocks(asin1))
ctx_cmp = "\n".join(product_block(int(i), f"P{n+1}") for n, i in enumerate(ids[:2]))

TASKS = [
    ("json_1", SYS_JSON, "wireless charger under $30 for Galaxy S21, at least 4 stars", "json",
     {"max_price": 30, "min_rating": 4, "device_model": "galaxy s21"}),
    ("json_2", SYS_JSON, "something sturdy for my iPhone 11 that isn't bulky", "json",
     {"max_price": None, "min_rating": None, "device_model": "iphone 11"}),
    ("recommend", SYS_RAG, f"Context:\n{ctx_rec}\n\nQuestion: I want {q_rec}. Which product do you recommend and why?", "cite_P", None),
    ("review_summary", SYS_RAG, f"Context:\n{ctx_rev}\n\nQuestion: What do buyers complain about for P1?", "cite_R", None),
    ("compare", SYS_RAG, f"Context:\n{ctx_cmp}\n\nQuestion: Compare P1 and P2 on price, rating and who each is best for.", "cite_P", None),
    ("unanswerable", SYS_RAG, f"Context:\n{ctx_rec}\n\nQuestion: What is the warranty period of P1?", "refuse", None),
]


def check(kind, expect, out):
    if kind == "json":
        m = re.search(r"\{.*\}", out, re.S)
        try:
            d = json.loads(m.group(0))
        except Exception:
            return "JSON INVALID"
        bad = []
        for k, v in expect.items():
            got = d.get(k)
            if isinstance(v, str):
                if not (isinstance(got, str) and v in got.lower()): bad.append(f"{k}={got}")
            elif got != v: bad.append(f"{k}={got}")
        return "JSON OK" if not bad else "JSON WRONG: " + ", ".join(bad)
    if kind.startswith("cite"):
        tag = kind[-1]
        cited = set(re.findall(rf"\[{tag}(\d+)\]", out))
        valid = {"P": {"1", "2", "3"}, "R": {str(i) for i in range(1, 9)}}[tag]
        return f"cites={sorted(cited)}" + ("" if cited and cited <= valid else "  <-- NO/INVALID CITATION")
    if kind == "refuse":
        ok = re.search(r"not stated|no information|not (?:mentioned|provided|available)|doesn't (?:mention|say|state)", out, re.I)
        return "REFUSED OK" if ok else "<-- MAY HAVE HALLUCINATED"
    return ""


proc = psutil.Process()
summary = []
for label, repo, pat in MODELS:
    print("\n" + "=" * 78 + f"\nMODEL: {label}  ({repo})\n" + "=" * 78)
    try:
        t0 = time.time()
        llm = Llama.from_pretrained(repo_id=repo, filename=pat, n_ctx=N_CTX, n_threads=N_THREADS, verbose=False)
        load_s, rss = time.time() - t0, proc.memory_info().rss / 1e9
    except Exception as e:
        print("LOAD FAILED:", type(e).__name__, str(e)[:300]); continue
    print(f"loaded in {load_s:.0f}s | process RAM {rss:.2f} GB")
    for name, sys_p, user, kind, expect in TASKS:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]
        t0, ttft, n, out = time.time(), None, 0, ""
        for ch in llm.create_chat_completion(messages=msgs, temperature=0.2, max_tokens=MAX_NEW, stream=True):
            piece = ch["choices"][0]["delta"].get("content") or ""
            if piece:
                if ttft is None: ttft = time.time() - t0
                out += piece; n += 1
        tot = time.time() - t0
        tps = n / max(tot - (ttft or 0), 1e-6)
        verdict = check(kind, expect, out)
        print(f"\n--- {name} | TTFT {ttft:.1f}s | {n} tok @ {tps:.1f} tok/s | total {tot:.0f}s | {verdict}")
        print(textwrap.fill(out.strip(), 110))
        summary.append((label, name, round(ttft, 1), round(tps, 1), round(tot), verdict))
    del llm

print("\n=== SUMMARY ===")
print(pd.DataFrame(summary, columns=["model", "task", "ttft_s", "tok_s", "total_s", "check"]).to_string(index=False))