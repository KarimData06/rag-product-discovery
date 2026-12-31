import numpy as np, pandas as pd
from retriever import Retriever

IN = ["case for Samsung Galaxy A14", "usb c to lightning cable 3 feet", "phone tripod for filming",
      "car phone holder for air vent", "apple watch series 8 band 45mm", "screen protector for iPhone 15",
      "magsafe wallet for iPhone", "fast charger for Pixel 7", "popsocket phone grip",
      "waterproof case for snorkeling", "phone stand for desk", "portable charger for travel",
      "charging cable for Samsung", "lens kit for iPhone camera", "phone ring light for selfies",
      "stylus for touch screen tablet", "belt holster for Galaxy S9", "armband for running iPhone",
      "gaming phone cooler fan", "iPhone 12 mini case with kickstand", "car charger usb c",
      "fitbit charge 4 band", "universal phone grip", "magnetic charging cable", "bumper case for Moto G Power",
      "screen cleaning wipes for phone", "phone lanyard strap", "waterproof pouch for kayaking",
      "OnePlus 9 case", "wireless charging pad for iPhone"]
OUT = ["running shoes for men", "gaming laptop 16gb ram", "coffee maker with grinder", "organic dog food",
       "robot vacuum cleaner", "winter jacket for women", "yoga mat non slip", "queen size mattress",
       "electric toothbrush", "cast iron skillet", "baby stroller lightweight", "acoustic guitar strings",
       "board game for family night", "sunscreen spf 50", "garden hose 50 ft", "protein powder chocolate",
       "office chair ergonomic", "paperback mystery novel", "air fryer 5 quart", "hiking backpack 40l",
       "dishwasher detergent pods", "men's dress shirt", "tennis racket", "memory foam pillow",
       "shampoo for dry hair", "kitchen knife set", "wall clock", "car tire inflator",
       "4k television 55 inch", "printer ink cartridges"]
BORDER = ["wireless earbuds", "bluetooth speaker", "tablet case for iPad", "smartwatch", "camera tripod",
          "selfie stick", "gaming controller for phone", "usb flash drive", "laptop sleeve",
          "headphone adapter lightning", "drone", "sim card"]

R = Retriever()
rows = []
for grp, qs in (("IN", IN), ("OUT", OUT), ("BORDER", BORDER)):
    for q in qs:
        res, info = R.search(q, k=5)
        rows.append(dict(group=grp, query=q, top1=info["top_dense"], mean5=float(res.dense.mean()),
                         best_title=res.title.iloc[0][:55]))
df = pd.DataFrame(rows)

print("=== TOP-1 SIMILARITY BY GROUP ===")
print(df.groupby("group").top1.describe(percentiles=[.05, .5, .95]).round(3).to_string())
print("\n=== MEAN OF TOP-5 BY GROUP ===")
print(df.groupby("group").mean5.describe(percentiles=[.05, .5, .95]).round(3).to_string())


def auc(pos, neg):
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))

for col in ("top1", "mean5"):
    print(f"\nAUC (IN vs OUT) using {col}: {auc(df[df.group == 'IN'][col], df[df.group == 'OUT'][col]):.3f}")

print("\n=== THRESHOLD TABLE (top1) ===")
tab = []
for t in np.arange(0.56, 0.84, 0.02):
    tab.append(dict(threshold=round(t, 2),
                    IN_kept=f"{(df[df.group == 'IN'].top1 >= t).mean():.0%}",
                    OUT_blocked=f"{(df[df.group == 'OUT'].top1 < t).mean():.0%}",
                    BORDER_kept=f"{(df[df.group == 'BORDER'].top1 >= t).mean():.0%}"))
print(pd.DataFrame(tab).to_string(index=False))

print("\n=== IN queries with the LOWEST top1 ===")
print(df[df.group == "IN"].sort_values("top1").head(6)[["query", "top1", "best_title"]].round(3).to_string(index=False))
print("\n=== OUT queries with the HIGHEST top1 ===")
print(df[df.group == "OUT"].sort_values("top1", ascending=False).head(6)[["query", "top1", "best_title"]].round(3).to_string(index=False))
print("\n=== BORDER (information only) ===")
print(df[df.group == "BORDER"].sort_values("top1")[["query", "top1", "best_title"]].round(3).to_string(index=False))