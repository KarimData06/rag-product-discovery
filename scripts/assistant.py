import time
import pandas as pd
from retriever import Retriever, fuse
from grounded import Grounded

OUT_GATE = 0.68   # below this top similarity: "this catalog doesn't cover that" (calibrated in step 10)
GATE = 0.76       # below this: also search with an LLM-rewritten query and fuse both lists


class Assistant:
    def __init__(self):
        self.r = Retriever()
        self.g = Grounded(self.r)

    def search_base(self, query, k=50):
        t0 = time.time()
        res, info = self.r.search(query, k=k)
        return res, info, time.time() - t0

    def refine(self, query, res0, info, k=8):
        t0 = time.time()
        rewrite = self.g.rewrite(info["parsed"].text)
        res1, _ = self.r.search(query, k=50, text=rewrite)
        pool = pd.concat([res0, res1]).drop_duplicates("row").set_index("row")
        rows = [int(x) for x in fuse([res0.row.to_numpy(), res1.row.to_numpy()])[:k]]
        res = pool.loc[rows].reset_index()
        res["rank"] = range(1, len(res) + 1)
        return res, rewrite, time.time() - t0