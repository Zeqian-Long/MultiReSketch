"""Mean reference ink ratios on the TRAINING splits (used as the fixed fractions q of rank-based level selection;
never tuned on val / test). Writes data/meta/ink_ratios_train.json:
  controlsketch_k: {k: mean_i |G_k| / |G_32|} for k = 1..32 (cumulative stroke references)
  controlsketch:   {coarse: q_8, intermediate: q_16, fine: 1}
  photosketch:     {coarse: mean |coarse| / |fine|, intermediate: mean |intermediate| / |fine|, fine: 1}

    python scripts/ink_ratios.py
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

m = pd.read_csv("data/meta/manifest_cum.csv")
m = m[m.split == "train"]
r = []
for p in m.cum_path:
    c = np.load(p) > 0.5 * 255  # (32, H, W) uint8, ink = 255
    n = c.reshape(c.shape[0], -1).sum(1).astype(float)
    r.append(n / n[-1])
rk = np.mean(r, 0)
ps = pd.read_csv("data/meta/manifest_photosketch.csv", dtype={"image_id": str})
ps = ps[ps.split == "train"]
ink = lambda p: (np.asarray(Image.open(p).convert("L")) < 128).sum()  # noqa: E731  (black-on-white PNGs)
q = np.array([[ink(x.coarse_path), ink(x.intermediate_path), ink(x.fine_path)] for x in ps.itertuples()], float)
q = q[q[:, 2] > 0]
out = {"controlsketch_k": {int(k): round(float(rk[k - 1]), 4) for k in range(1, 33)},
       "controlsketch": {"coarse": round(float(rk[7]), 4), "intermediate": round(float(rk[15]), 4), "fine": 1.0},
       "photosketch": {"coarse": round(float((q[:, 0] / q[:, 2]).mean()), 4),
                       "intermediate": round(float((q[:, 1] / q[:, 2]).mean()), 4), "fine": 1.0},
       "n_train": {"controlsketch": len(r), "photosketch_drawings": len(q)}}
json.dump(out, open("data/meta/ink_ratios_train.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "controlsketch_k"}, indent=1))
