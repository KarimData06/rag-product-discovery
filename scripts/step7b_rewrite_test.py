import json, time
import numpy as np, pandas as pd
from llama_cpp import Llama
from retriever import Retriever, fuse, DATA

THRESH = 0.76
R = Retriever()
llm = Llama.from_pretrained(repo_id="bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", filename="*Q4_K_M.gguf",
                            n_ctx=2048, n_threads=4, verbose=False)

SCHEMA = {"type": "object", "properties": {"search_terms": {"type": "string"}}, "required": ["search_terms"]}
SYS = ("You rewrite a shopper's request into a short search query for an online store that sells phone "
       "accessories (cases, chargers, cables, mounts, stands, screen protectors, watch bands and similar). "
       "Name the product type the shopper needs, using words a product title would contain. "
       "Keep phone or watch model names exactly as written. Maximum 10 words.")
SHOT_Q = "I need something to hold my tablet while I cook"
SHOT_A = '{"search_terms": "tablet stand holder kitchen"}'


def rewrite(text):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": SHOT_Q},
            {"role": "assistant", "content": SHOT_A}, {"role": "user", "content": text}]
    t0 = time.time()
    out = llm.create_chat_completion(messages=msgs, temperature=0.0, max_tokens=40,
                                     response_format={"type": "json_object", "schema": SCHEMA})
    return json.loads(out["choices"][0]["message"]["content"])["search_terms"].strip(), time.time() - t0


def metrics(rows, rel):
    hits = np.array([int(r) in rel for r in rows[:10]], float)
    n = min(10, len(rel))
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(n))
    return hits.mean(), dcg / idcg


ev = json.load(open(DATA / "eval_set_v1.json"))
out, lat = [], []
for q, d in ev.items():
    rel = set(d["relevant"])
    res0, info0 = R.search(q, k=50)
    s, dt = rewrite(info0["parsed"].text)
    lat.append(dt)
    res1, _ = R.search(q, k=50, text=s)
    base, rw = list(res0.row[:10]), list(res1.row[:10])
    fused = [int(x) for x in fuse([res0.row.to_numpy(), res1.row.to_numpy()])[:10]]
    gated = fused if info0["top_dense"] < THRESH else base
    row = dict(type=d["type"], query=q[:42], rewrite=s[:38], top_dense=round(info0["top_dense"], 2))
    for name, rows in (("base", base), ("rewrite", rw), ("fused", fused), ("gated", gated)):
        row[name + "_P10"], row[name + "_nDCG"] = metrics(rows, rel)
    out.append(row)
df = pd.DataFrame(out)

print("\n=== nDCG@10 BY VARIANT ===")
summ = {}
for name, sub in (("all", df), ("model", df[df.type == "model"]), ("intent", df[df.type == "intent"])):
    summ[name] = {v: sub[v + "_nDCG"].mean() for v in ("base", "rewrite", "fused", "gated")}
print(pd.DataFrame(summ).round(3).T.to_string())
print("\nP@10 (all queries):", {v: round(df[v + "_P10"].mean(), 3) for v in ("base", "rewrite", "fused", "gated")})
print(f"LLM rewrite: mean {np.mean(lat):.1f}s per query (first call includes loading the shared prompt)")
print(f"gate triggers on {(df.top_dense < THRESH).sum()} of {len(df)} queries")

print("\n=== PER QUERY (nDCG@10) ===")
cols = ["type", "query", "rewrite", "top_dense", "base_nDCG", "rewrite_nDCG", "fused_nDCG", "gated_nDCG"]
print(df[cols].sort_values("top_dense").round(2).to_string(index=False))