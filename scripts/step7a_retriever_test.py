import json, time
from pathlib import Path
import numpy as np, pandas as pd
from retriever import Retriever, parse_query, DATA

# ---------- 1. parser unit tests ----------
TESTS = [
    ("wireless charger under $30 for Galaxy S21, at least 4 stars", dict(max_price=30, min_rating=4, models=["galaxy s21"])),
    ("iPhone 13 case under 15 dollars", dict(max_price=15, min_rating=None, models=["iphone 13"])),
    ("power bank 10000mAh under 25", dict(max_price=25, min_rating=None, models=[])),
    ("portable charger 20000mAh", dict(max_price=None, min_rating=None, models=[])),
    ("4+ stars phone stand", dict(max_price=None, min_rating=4, models=[])),
    ("braided USB-C cable 6 ft", dict(max_price=None, min_rating=None, models=[])),
    ("case for Pixel 6 below $12.50", dict(max_price=12.5, min_rating=None, models=["pixel 6"])),
    ("charger $20 or less", dict(max_price=20, min_rating=None, models=[])),
    ("something sturdy for my iPhone 11", dict(max_price=None, min_rating=None, models=["iphone 11"])),
]
print("=== PARSER TESTS ===")
ok_all = True
for q, exp in TESTS:
    p = parse_query(q)
    got = dict(max_price=p.max_price, min_rating=p.min_rating, models=[m for m, _ in p.models])
    ok = got == exp
    ok_all &= ok
    print(("PASS " if ok else "FAIL ") + q + ("" if ok else f"\n      expected {exp}\n      got      {got}"))
print("ALL PARSER TESTS PASS" if ok_all else "SOME PARSER TESTS FAILED")

# ---------- 2. regression on eval set v1 ----------
R = Retriever()
ev = json.load(open(DATA / "eval_set_v1.json"))


def metrics(rows, rel):
    hits = np.array([r in rel for r in rows[:10]], float)
    n = min(10, len(rel))
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(n))
    mrr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    return hits.mean(), dcg / idcg, mrr


out, times = [], []
for q, d in ev.items():
    t0 = time.time()
    res, info = R.search(q, k=10)
    times.append(time.time() - t0)
    p10, ndcg, mrr = metrics(list(res.row), set(d["relevant"]))
    out.append(dict(type=d["type"], query=q[:52], P10=p10, nDCG=ndcg, MRR=mrr, top_dense=info["top_dense"]))
df = pd.DataFrame(out)
PREV = {"all": 0.829, "model": 0.938, "intent": 0.752}   # step 5: hybrid 1:1 + model filter, nDCG@10
print("\n=== REGRESSION vs STEP 5 (nDCG@10) ===")
for name, sub in (("all", df), ("model", df[df.type == "model"]), ("intent", df[df.type == "intent"])):
    print(f"{name:<7} now {sub.nDCG.mean():.3f} | step5 {PREV[name]:.3f} | delta {sub.nDCG.mean() - PREV[name]:+.3f}"
          f" | P@10 {sub.P10.mean():.3f} | MRR {sub.MRR.mean():.3f}")
print(f"mean search latency: {np.mean(times) * 1000:.0f} ms")
print("\n=== PER QUERY (sorted by top dense similarity) ===")
print(df.sort_values("top_dense").round(3).to_string(index=False))

# ---------- 3. filter demo ----------
print("\n=== FILTER DEMO ===")
for q in ["wireless charger under $30 for Galaxy S21, at least 4 stars",
          "iPhone 13 case under 10 dollars",
          "car phone mount 4.5 stars",
          "something to keep my phone cool while gaming",
          "charge my phone while driving"]:
    res, info = R.search(q, k=5)
    p = info["parsed"]
    print(f"\nQ: {q}\n   parsed: price<={p.max_price} rating>={p.min_rating} models={[m for m, _ in p.models]} "
          f"| clean text: '{p.text}' | top_dense {info['top_dense']:.2f} | model filter: {info['model_filter_used']} "
          f"| candidates left: {info['n_candidates']}")
    for r in res.itertuples():
        price = f"${r.price:.2f}" if r.price is not None else "n/a"
        print(f"   {r.rank}. {r.title[:70]:<70} {price:>8} {r.rating}* ({r.n_reviews}) {r.price_note}")