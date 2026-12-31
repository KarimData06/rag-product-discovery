import numpy as np, pandas as pd
from retriever import Retriever, PREFIX, DATA, parse_query
from grounded import listing_candidates, to_list, TITLE_PENALTY

R = Retriever()
F = pd.read_parquet(DATA / "final_products.parquet", columns=["parent_asin", "features", "description"])
feats = {a: [str(x) for x in to_list(f)] for a, f in zip(F.parent_asin, F.features)}
desc = dict(zip(F.parent_asin, F.description.fillna("")))

CASES = [
    ("Joebely Semiconductor Phone Cooler", ["something to keep my phone cool while gaming",
                                            "something to keep my phone cool while gaming. phone cooling pad gaming",
                                            "phone cooling"]),
    ("FOGEEK Case for iPhone 11", ["rugged case for iPhone 11"]),
    ("Wireless Charger for Samsung, 2 in 1 Wireless Charging Station", ["wireless charger for Galaxy S21",
                                                                         "charges Samsung Galaxy S21"]),
]
for name, queries in CASES:
    hit = R.P[R.P.title.str.contains(name, regex=False)]
    if hit.empty:
        print(f"\n!! product not found: {name}"); continue
    row = hit.iloc[0]
    asin = row.parent_asin
    keep, ov = listing_candidates(feats.get(asin, []), desc.get(asin, ""), row.dense_text, row.title)
    print("\n" + "=" * 90 + f"\n{row.title[:80]}\nfeature bullets stored: {len(feats.get(asin, []))} | "
          f"description chars: {len(desc.get(asin, ''))} | candidate sentences: {len(keep)}")
    print("dense_text:\n  " + row.dense_text.replace("\n", "\n  ")[:600])
    if not keep:
        continue
    E = R.embedder.encode(keep, normalize_embeddings=True)
    for q in queries:
        qe = R.embedder.encode([PREFIX + parse_query(q).text], normalize_embeddings=True)[0]
        sims = E @ qe
        print(f"\n  QUERY: {q}")
        print("  rank | raw sim | title overlap | final | sentence")
        order = np.argsort(-(sims - TITLE_PENALTY * ov))[:6]
        for rk, i in enumerate(order, 1):
            print(f"  {rk:>4} | {sims[i]:.3f}   | {ov[i]:.2f}          | {sims[i] - TITLE_PENALTY * ov[i]:.3f} | {keep[i][:95]}")
        order2 = np.argsort(-sims)[:3]
        print("  best 3 WITHOUT the title penalty: " + " || ".join(keep[i][:55] for i in order2))