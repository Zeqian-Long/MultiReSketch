"""Evaluate a checkpoint on three levels (Tables 1-3 of the report).

    # ControlSketch and zero-shot Photo-Sketching: rank-based selection with the ControlSketch training ink ratios
    python evaluate.py --checkpoint outputs/runs/mrs_s42/best.pt --dataset controlsketch --select rank --q cs
    python evaluate.py --checkpoint outputs/runs/mrs_s42/best.pt --dataset photosketch   --select rank --q cs
    # after Photo-Sketching fine-tuning: learned-threshold outputs (Eq. 1 binarised at 0.5)
    python evaluate.py --checkpoint outputs/runs/ft_mrs_s42/best.pt --dataset photosketch --select model
    # the three-head baseline always uses its own heads
    python evaluate.py --checkpoint outputs/runs/base_s42/best.pt --dataset controlsketch --select model

ControlSketch: the 300 256 x 256 test images. Photo-Sketching: the 99 test photos at full size (shorter side 256,
reflect-padded to a multiple of 32), each scored against all five reference triplets (495 items).
Reported per level and as means over the levels: line F1 (3 px), line distance (px), LPIPS (AlexNet, black lines on
white); a level whose reference has no ink is excluded. Nesting consistency (0 px, worst level pair) and the fraction
of images in which any coarser ink pixel is missing from a finer level.
Writes outputs/eval/{run}_{dataset}_{split}[_rank|_rankps]/{summary.json, per_sample.csv}.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.dataset import LEVELS, PhotoSketchDataset, SketchDataset
from src.inference import CS_INK_RATIO, PS_INK_RATIO, rank_levels
from src.metrics import MetricMeter, sample_metrics
from src.models import build_model

MANIFESTS = {"controlsketch": "data/meta/manifest.csv", "photosketch": "data/meta/manifest_photosketch.csv"}


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_type"], {**ckpt["config"]["model"], "pretrained": False})
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, image):
    """image (B, 3, H, W), normalised; padded to a multiple of 32 and cropped back."""
    H, W = image.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    x = F.pad(image, (0, pw, 0, ph), mode="reflect") if ph or pw else image
    return {k: v[..., :H, :W] for k, v in model(x).items()}


@torch.no_grad()
def predict_levels(model, image, select="model", q=CS_INK_RATIO):
    """coarse / intermediate / fine maps (numpy, H x W) of one image. select='rank' needs D and S (MultiReSketch)."""
    out = predict(model, image)
    if select == "rank":
        assert "S" in out, "rank selection needs the importance map S (MultiReSketch)"
        return rank_levels(out["D"][0, 0].float().cpu().numpy(), out["S"][0, 0].float().cpu().numpy(), q)
    return {lv: out[lv][0, 0].float().cpu().numpy() for lv in LEVELS}


class LPIPSMetric:
    def __init__(self, device):
        import lpips
        self.net, self.device = lpips.LPIPS(net="alex", verbose=False).to(device).eval(), device

    def _t(self, m):  # binary ink map -> black-on-white 3-channel tensor in [-1, 1]
        x = torch.from_numpy(1.0 - (m > 0.5).astype(np.float32)).to(self.device)
        return (x * 2 - 1)[None, None].expand(1, 3, *m.shape)

    @torch.no_grad()
    def __call__(self, pred, gt):
        return float(self.net(self._t(pred), self._t(gt)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", choices=list(MANIFESTS), default="controlsketch")
    ap.add_argument("--split", default="test")
    ap.add_argument("--select", choices=["model", "rank"], default="model",
                    help="model: the network's own levels; rank: top-q fraction of D's ink ranked by S")
    ap.add_argument("--q", choices=["cs", "ps"], default="cs",
                    help="ink ratios of the ControlSketch (default) or Photo-Sketching training split")
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--out_dir", default="outputs/eval")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    ecfg = ckpt["config"]["eval"]
    q = CS_INK_RATIO if args.q == "cs" else PS_INK_RATIO
    if args.dataset == "photosketch":
        ds = PhotoSketchDataset(MANIFESTS["photosketch"], args.split, crop_size=None)
    else:
        ds = SketchDataset(MANIFESTS["controlsketch"], args.split)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)  # photos differ in size
    lp = None if args.no_lpips else LPIPSMetric(device)

    meter, rows = MetricMeter(), []
    for batch in loader:
        pred = predict_levels(model, batch["image"].to(device), args.select, q)
        gt = {lv: batch[lv][0, 0].numpy() for lv in LEVELS}
        m = sample_metrics(pred, gt, ecfg["tolerance_px"], ecfg["thresh"])
        if lp is not None:
            m.update({f"{lv}_lpips": None if m[f"{lv}_ref_empty"] else lp(pred[lv], gt[lv]) for lv in LEVELS})
        meter.add(m)
        rows.append({"sample_id": batch["sample_id"][0], "class": batch["class_name"][0], **m})

    s = meter.means()
    for k in ("distance", "lpips"):
        if f"fine_{k}" in s:
            s[f"mean_{k}"] = float(np.mean([s[f"{lv}_{k}"] for lv in LEVELS]))
    s.update({"n_samples": len(rows), "checkpoint": args.checkpoint, "model_type": ckpt["model_type"],
              "dataset": args.dataset, "split": args.split, "select": args.select,
              "q": q if args.select == "rank" else None})
    run = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    suffix = "" if args.select == "model" else ("_rank" if args.q == "cs" else "_rankps")
    out_dir = os.path.join(args.out_dir, f"{run}_{args.dataset}_{args.split}{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "per_sample.csv"), index=False)
    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"{run} {args.dataset}/{args.split} ({len(rows)} items): F1 {s['mean_f1']:.4f}  "
          f"distance {s['mean_distance']:.2f}" + (f"  LPIPS {s['mean_lpips']:.3f}" if lp else "") +
          f"  nesting {s['nesting']:.3f}  images with lost pixels {100 * s['lost_pixels']:.1f}%  -> {out_dir}")


if __name__ == "__main__":
    main()
