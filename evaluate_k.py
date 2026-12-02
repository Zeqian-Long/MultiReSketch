"""Detail control on ControlSketch: line F1 against the k-stroke references, k in TEST_KS (Fig. 5 of the report).

    python evaluate_k.py --checkpoint outputs/runs/mrs_s42/best.pt     # ours: rank selection with q_k
    python evaluate_k.py --checkpoint outputs/runs/base_s42/best.pt    # baseline: best fixed head per k

MultiReSketch answers every k from ONE prediction of D and S: the top-q_k fraction of D's ink ranked by S, with
q_k = mean |G_k| / |G_32| on the training split (k controls the amount of ink, not a stroke count).
The three-head baseline answers k with the head (coarse / intermediate / fine) that has the best mean F1 against G_k
on the VALIDATION split; the choice is saved in level_map.json and then applied to test.
Needs data/meta/manifest_cum.csv (scripts/prepare_cumulative.py). Writes outputs/eval_k/{run}_{split}/summary.json.
"""
import argparse
import json
import os

import numpy as np
import torch

from evaluate import load_model
from src.dataset import LEVELS, TEST_KS, CumulativeSketchDataset
from src.inference import CS_INK_RATIO_K, rank_select
from src.metrics import CachedRef

MANIFEST = "data/meta/manifest_cum.csv"


@torch.no_grad()
def predictions(model, mt, loader, device, ks, level_map=None):
    """Yields (refs (n, H, W), preds (n, H, W)); without level_map the baseline returns its three heads."""
    for batch in loader:
        out = model(batch["image"].to(device))
        refs = batch["refs"][:, :, 0].numpy()
        if mt == "multiresketch":
            D, S = out["D"][:, 0].float().cpu().numpy(), out["S"][:, 0].float().cpu().numpy()
            for i in range(len(D)):
                yield refs[i], np.stack([rank_select(D[i], S[i], CS_INK_RATIO_K[k]) for k in ks])
        else:
            heads = {lv: out[lv][:, 0].float().cpu().numpy() for lv in LEVELS}
            for i in range(len(refs)):
                yield refs[i], np.stack([heads[lv][i] for lv in LEVELS] if level_map is None
                                        else [heads[level_map[k]][i] for k in ks])


def choose_level_map(model, mt, device, ks, tol, th):
    loader = torch.utils.data.DataLoader(CumulativeSketchDataset(MANIFEST, "val", ks), batch_size=16, num_workers=2)
    f1 = {(k, lv): [] for k in ks for lv in LEVELS}
    for refs, Y in predictions(model, mt, loader, device, ks):
        for j, k in enumerate(ks):
            ref = CachedRef(refs[j], tol, th)
            if not ref.empty:
                for li, lv in enumerate(LEVELS):
                    f1[(k, lv)].append(ref.prf(Y[li])[2])
    return {k: max(LEVELS, key=lambda lv: np.mean(f1[(k, lv)])) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", default="outputs/eval_k")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    mt, tol, th, ks = ckpt["model_type"], ckpt["config"]["eval"]["tolerance_px"], ckpt["config"]["eval"]["thresh"], TEST_KS
    run = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    out_dir = os.path.join(args.out_dir, f"{run}_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    level_map = None
    if mt == "baseline":
        level_map = choose_level_map(model, mt, device, ks, tol, th)
        json.dump(level_map, open(os.path.join(out_dir, "level_map.json"), "w"), indent=2)
        print("baseline head per k (chosen on val):", level_map)

    loader = torch.utils.data.DataLoader(CumulativeSketchDataset(MANIFEST, args.split, ks), batch_size=16, num_workers=2)
    f1 = {k: [] for k in ks}
    for refs, Y in predictions(model, mt, loader, device, ks, level_map):
        for j, k in enumerate(ks):
            ref = CachedRef(refs[j], tol, th)
            if not ref.empty:
                f1[k].append(ref.prf(Y[j])[2])
    summary = {"checkpoint": args.checkpoint, "model_type": mt, "split": args.split, "ks": ks, "level_map": level_map,
               **{f"k{k}_f1": float(np.mean(v)) for k, v in f1.items()}}
    summary["mean_f1"] = float(np.mean([summary[f"k{k}_f1"] for k in ks]))
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"{run} {args.split}: mean F1 over {len(ks)} k {summary['mean_f1']:.4f}  " +
          " ".join(f"k{k} {summary[f'k{k}_f1']:.3f}" for k in ks), "->", out_dir)


if __name__ == "__main__":
    main()
