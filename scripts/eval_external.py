"""Score external baselines' drawings (black-on-white PNGs from scripts/external/run_*.py) with our metrics.

    python scripts/eval_external.py --name photosketch --dataset controlsketch --pred_dir outputs/external/photosketch/controlsketch_val --split val
    python scripts/eval_external.py --name photosketch --dataset controlsketch --pred_dir .../controlsketch_test --split test --thresh 0.5

Fine level only (the full drawing): ControlSketch fine = 32 strokes; Photo-Sketching fine = each of the
5 annotators' full drawings (averaged; the near-duplicate test photo is excluded). SwiftSketch also gives
8 / 16 / 32-stroke outputs (--levels n8 n16 n32 -> coarse / intermediate / fine on ControlSketch).
Line-F1 at 3 px exactly as for our models (src/metrics.line_f1 via CachedRef).
--thresh_grid: on the val split, report F1 for several binarisation thresholds; the best one is written to
outputs/external/{name}_{dataset}_thresh.json and must then be passed for test (never chosen on test).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.dataset import EXCLUDED_PS_TEST_PHOTOS, load_ink  # noqa: E402
from src.metrics import CachedRef, ink_density  # noqa: E402

OUT = "outputs/external"


def pred_ink(path):
    return 1.0 - np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def items(dataset, split):
    """List of (stem, {level: reference paths}) for the split."""
    if dataset == "controlsketch":
        df = pd.read_csv("data/meta/manifest.csv")
        df = df[df.split == split]
        return [(os.path.basename(r.image_path)[:-4], {lv: [getattr(r, f"{lv}_path")] for lv in
                ("coarse", "intermediate", "fine")}) for r in df.itertuples()]
    df = pd.read_csv("data/meta/manifest_photosketch.csv", dtype={"image_id": str})
    df = df[df.split == split]
    if split == "test":
        df = df[~df.image_id.isin(EXCLUDED_PS_TEST_PHOTOS)]
    out = []
    for pid, g in df.groupby("image_id"):
        out.append((os.path.basename(g.image_path.iloc[0])[:-4], {lv: list(g[f"{lv}_path"]) for lv in
                    ("coarse", "intermediate", "fine")}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", choices=["controlsketch", "photosketch"], required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--levels", nargs="+", default=None, help="sub-folders n8 n16 n32 for coarse/intermediate/fine")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--thresh_grid", type=float, nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    lv_dirs = dict(zip(("coarse", "intermediate", "fine"), a.levels)) if a.levels else {"fine": ""}
    threshs = a.thresh_grid or [a.thresh]
    res = {t: {} for t in threshs}
    missing = 0
    for stem, refs in items(a.dataset, a.split):
        for lv, sub in lv_dirs.items():
            p = os.path.join(a.pred_dir, sub, stem + ".png")
            if not os.path.exists(p):
                missing += 1
                continue
            pred = pred_ink(p)
            for rp in refs[lv]:  # PS: 5 annotators, averaged per photo then over photos (= item mean)
                ref = CachedRef(load_ink(rp)[0].numpy(), 3, 0.5)
                if ref.empty:
                    continue
                for t in threshs:
                    pr = (pred > t).astype(np.float32)
                    res[t].setdefault(f"{lv}_f1", []).append(ref.prf(pr)[2])
                    res[t].setdefault(f"{lv}_density_pred", []).append(ink_density(pred, t))
    summary = {str(t): {k: float(np.mean(v)) for k, v in d.items()} for t, d in res.items()}
    for t in summary:
        summary[t]["n_scored"] = len(res[float(t)].get("fine_f1", []))
    tag = f"{a.name}_{a.dataset}_{a.split}"
    out = {"name": a.name, "dataset": a.dataset, "split": a.split, "pred_dir": a.pred_dir, "missing_files": missing,
           "results_by_thresh": summary}
    if a.thresh_grid and a.split == "val":
        key = "fine_f1"
        best = max(summary, key=lambda t: summary[t].get(key, -1))
        json.dump({"thresh": float(best), "val": summary[best]}, open(f"{OUT}/{a.name}_{a.dataset}_thresh.json", "w"), indent=2)
        out["chosen_thresh"] = float(best)
    json.dump(out, open(f"{OUT}/{tag}.json", "w"), indent=2)
    print(tag, "missing", missing, {t: {k: round(v, 4) for k, v in d.items()} for t, d in summary.items()})


if __name__ == "__main__":
    main()
