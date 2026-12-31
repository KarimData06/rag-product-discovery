import sys
import pandas as pd
from assistant import Assistant, GATE, OUT_GATE

DEBUG = "--debug" in sys.argv


def cards(res, n=5):
    for r in res.head(n).itertuples():
        price = f"${r.price:.2f}" if pd.notna(r.price) else "price not listed"
        flag = f"  [{r.price_note}]" if r.price_note else ""
        print(f"  {r.rank}. {r.title[:80]}\n     {price} | {r.rating} stars ({r.n_reviews} reviews){flag}")


def show_complaints(A, asin, title):
    c = A.g.complaints(asin)
    print(f"\n  BUYER PROBLEMS for: {title[:60]}   [{c['seconds']:.1f}s]")
    if not c["ok"]:
        print("    (no output)"); return
    if c.get("note"):
        print("    " + c["note"]); return
    for p in c["points"]:
        extra = f"  (score {p['score']:.2f})" if DEBUG else ""
        print(f"    - ({p['stars']} stars) \"{p['quote']}\"{extra}")
    if not c["points"]:
        print("    no clear problems found in the stored critical reviews")


def answer(A, q, with_complaints=False):
    print("\n" + "=" * 88 + f"\nYOU: {q}")
    res0, info, ts = A.search_base(q)
    p = info["parsed"]
    print(f"[search {ts:.1f}s | price<={p.max_price} rating>={p.min_rating} models={[m for m, _ in p.models]} "
          f"| top similarity {info['top_dense']:.2f}]")
    if res0.empty:
        print("  No products match those filters."); return res0
    if info["top_dense"] < OUT_GATE:
        print("\n  This catalog covers phone and watch accessories (cases, chargers, cables, mounts, screen "
              "protectors, bands...)\n  and I found nothing close to this request. Closest items, probably not "
              "what you want:")
        cards(res0, 3)
        return res0
    cards(res0, 5)
    res, rw = res0.head(8), None
    if info["top_dense"] < GATE:
        print("\n  Low confidence in this match - refining with a rewritten query ...")
        res, rw, tr = A.refine(q, res0, info)
        print(f"  Refined results (search words: '{rw}')   [{tr:.0f}s]")
        cards(res, 5)

    cand = res                                              # with a budget, confirmed-price products go first
    if p.max_price is not None:
        cand = pd.concat([res[res.price_known == True], res[res.price_known == False]]).reset_index(drop=True)
    reason_q = f"{p.text}. {rw}" if rw else p.text
    pk = A.g.pick_best(q, cand, reason_query=reason_q)
    print(f"\n  RECOMMENDATION   [{pk['seconds']:.0f}s total" +
          (f", model {pk['llm_seconds']:.0f}s" if "llm_seconds" in pk else "") + "]")
    if not pk["ok"]:
        print("    (the model returned no usable output)")
    elif pk["best"] == "none":
        print("    I could not find a product that clearly fits this request. The closest results are listed above.")
        if DEBUG:
            print(f"      (model's closest: {pk['closest']} - {pk['src'][pk['closest']][:60]})")
    else:
        print(f"    Best fit: {pk['best']} - {cand.title.iloc[int(pk['best'][1:]) - 1][:75]}")
        for r in pk["reasons"]:
            extra = f"  (score {r['score']:.2f})" if DEBUG else ""
            print(f"      * \"{r['quote']}\"{extra}")
        if not pk["reasons"]:
            print("      (this listing has little detail beyond its title)")
        if with_complaints:
            show_complaints(A, A.r.P.parent_asin.iloc[pk["best_row"]], A.r.P.title.iloc[pk["best_row"]])
    return cand


if __name__ == "__main__":
    A = Assistant()
    if "--demo" in sys.argv:
        for q in ["something to keep my phone cool while gaming",
                  "rugged case for iPhone 11",
                  "wireless charger under $30 for Galaxy S21, at least 4 stars",
                  "do you sell laptops",
                  "running shoes for men",
                  "wireless earbuds",
                  "cell phone cleaning kit"]:
            answer(A, q, with_complaints=True)
    else:
        print("Type a request, 'c N' for buyer problems of result N, or 'q' to quit.")
        last = None
        while True:
            s = input("\nyou> ").strip()
            if s.lower() in ("q", "quit", "exit"):
                break
            if s.lower().startswith("c ") and last is not None and not last.empty:
                try:
                    n = int(s.split()[1]) - 1
                    show_complaints(A, last.parent_asin.iloc[n], last.title.iloc[n])
                except (ValueError, IndexError):
                    print("usage: c <result number>")
            elif s:
                last = answer(A, s)