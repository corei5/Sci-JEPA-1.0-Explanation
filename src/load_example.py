"""
Minimal example: load the export and look around. Needs only numpy + pandas (+ pyarrow).

    python src/load_example.py --data data
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def load(data="data"):
    d = lambda n: os.path.join(data, n)
    man = json.load(open(d("manifest.json")))
    E = {"manifest": man,
         "papers": pd.read_parquet(d("papers.parquet")),
         "kus": pd.read_parquet(d("kus.parquet")),
         "gte": np.load(d("text_gte.npy"), mmap_mode="r"),                  # (n_ku, 768)  model input
         "layers": np.load(d("layers_in_context.npy"), mmap_mode="r"),      # (n_ku, 10, 512)
         "layers_alone": np.load(d("layers_alone.npy"), mmap_mode="r"),
         "target": np.load(d("target_alone.npy"), mmap_mode="r")}           # (n_ku, 512)
    return E


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
    E = load(a.data)
    kus, pap, L = E["kus"], E["papers"], E["layers"]
    print("layers:", E["manifest"]["layer_names"])
    print(f"{len(pap)} papers, {len(kus)} knowledge units")

    last = L[:, -1].astype(np.float32)                       # final layer (= SciJEPA.embed())
    last5 = L[:, 4:9].astype(np.float32)                     # blocks 4..8 ("last 5 layers")
    print("final layer", last.shape, " last 5 blocks", last5.shape)

    # nearest KUs of one result unit, in the final layer
    r = int(kus.index[kus.ku_type == "result"][0])
    U = last - last.mean(0); U /= np.linalg.norm(U, axis=1, keepdims=True)
    top = np.argsort(-(U @ U[r]))[1:6]
    print("\nQUERY:", kus.paper_id[r], kus.ku_type[r], "|", kus.snippet[r][:120])
    for j in top:
        print(f"  {U[j] @ U[r]:.3f}  {kus.paper_id[j]:>12}  {kus.ku_type[j]:<12} {kus.snippet[j][:90]}")

    # how one paper's KUs change through the layers (cosine to their own final state)
    m = kus.paper_row.values == 0
    cos = [float(np.mean(np.sum(L[m, i] * L[m, -1], 1) / (np.linalg.norm(L[m, i], axis=1) * np.linalg.norm(L[m, -1], axis=1))))
           for i in range(L.shape[1])]
    print("\npaper 0, cos(layer, final):", np.round(cos, 3))


if __name__ == "__main__":
    main()
