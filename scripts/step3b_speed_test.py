import time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer

DATA = Path("data")
NAME = "BAAI/bge-small-en-v1.5"
N = 256

def fix_compat(s):
    s = s.replace("See more", "").strip()
    h = len(s) // 2
    return s[:h].strip() if len(s) > 40 and s[:h].strip() == s[h:].strip() else s

def fix_doc(d):
    return "\n".join("Compatible with: " + fix_compat(l[17:]) if l.startswith("Compatible with: ") else l
                     for l in d.split("\n"))

texts = [fix_doc(d) for d in pd.read_parquet(DATA / "final_products.parquet", columns=["doc"])
         .doc.sample(N, random_state=3)]

# --- token length stats ---
base = SentenceTransformer(NAME, device="cpu")
lens = np.array([len(base.tokenizer(t)["input_ids"]) for t in texts])
print("=== DOC TOKEN LENGTHS ===")
print("p50/p90/p99:", np.percentile(lens, [50, 90, 99]).round(0), "| max:", lens.max())
print(f">256 tokens: {(lens > 256).mean():.1%} | >384: {(lens > 384).mean():.1%} | >512: {(lens > 512).mean():.1%}")
print("torch threads default:", torch.get_num_threads())

ref = {}
def run(label, model, max_len=384, threads=None):
    if threads: torch.set_num_threads(threads)
    model.max_seq_length = max_len
    model.encode(texts[:32], batch_size=32)                      # warm-up
    t0 = time.time()
    E = model.encode(texts, batch_size=32, normalize_embeddings=True)
    rate = N / (time.time() - t0)
    if "ref" not in ref: ref["ref"] = E
    cos = float((E * ref["ref"]).sum(1).mean())
    print(f"{label:<26} {rate:6.1f} docs/s | est full run {37386 / rate / 60:5.1f} min | cos vs ref {cos:.4f}")

print("\n=== SPEED ===")
run("torch 4 threads", base, 384, 4)
run("torch 8 threads", base, 384, 8)
run("torch 4 thr, max_len 256", base, 256, 4)
del base

for backend in ("onnx", "openvino"):
    try:
        m = SentenceTransformer(NAME, device="cpu", backend=backend)
        run(f"{backend}", m, 384)
        del m
    except Exception as e:
        print(f"{backend:<26} unavailable: {type(e).__name__}: {str(e)[:120]}")