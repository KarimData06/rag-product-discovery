import json, random
import numpy as np
from retriever import Retriever, DATA
from grounded import Grounded

R = Retriever()
G = Grounded(R)
ev = json.load(open(DATA / "eval_set_v1.json"))
queries = random.Random(1).sample(list(ev), 8)

tot = {"pick": [0, 0], "complaints": [0, 0]}
secs, bad = [], []
for q in queries:
    res, info = R.search(q, k=3)
    top = res.iloc[0]
    print("\n" + "=" * 90 + f"\nQ: {q}\nTOP-1: {top.title[:85]}  ({top.n_reviews} reviews)")

    pk = G.pick_best(q, res)
    secs.append(pk["seconds"])
    if pk["ok"]:
        print(f"\n  PICK: {pk['best']} | {res.title.iloc[int(pk['best'][1:]) - 1][:70]}   [{pk['seconds']:.0f}s]")
        for r in pk["reasons"]:
            tot["pick"][0] += 1; tot["pick"][1] += r["ok"]
            print(f"    {'OK ' if r['ok'] else 'REJECTED'} \"{r['quote']}\" [{r['source']}]" + ("" if r["ok"] else f"  <- {r['why']}"))
            if not r["ok"]:
                bad.append((q, "pick", r["quote"], r["why"]))
    else:
        print("  PICK: model output was not valid JSON")

    cp = G.complaints(top.parent_asin)
    secs.append(cp["seconds"])
    if cp["ok"]:
        print(f"\n  COMPLAINTS (found={cp['found']})   [{cp['seconds']:.0f}s]")
        for p in cp["points"]:
            tot["complaints"][0] += 1; tot["complaints"][1] += p["ok"]
            print(f"    {'OK ' if p['ok'] else 'REJECTED'} {p['theme']} -> \"{p['quote']}\" "
                  f"[{p['source']}, {p['stars']} stars]" + ("" if p["ok"] else f"  <- {p['why']}"))
            if not p["ok"]:
                bad.append((q, "complaints", p["quote"], p["why"]))
    else:
        print("  COMPLAINTS: no output")

print("\n" + "=" * 90 + "\n=== VERIFICATION SUMMARY ===")
for k, (n, ok) in tot.items():
    print(f"{k:<11} quotes: {n:>3} | verified: {ok:>3} | rejected: {n - ok:>3} | rate {ok / max(n, 1):.0%}")
print(f"mean LLM call: {np.mean(secs):.0f}s | max {np.max(secs):.0f}s")
if bad:
    print("\nREJECTED QUOTES (to see what the model does wrong):")
    for q, kind, quote, why in bad:
        print(f"  [{kind}] {q[:40]} | \"{quote}\" | {why}")