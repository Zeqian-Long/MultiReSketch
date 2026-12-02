"""Cumulative k-stroke references for every ControlSketch sample (k = 1..32), for continuous-level training.

    python scripts/prepare_cumulative.py [--manifest data/meta/manifest.csv]

For each sample writes data/processed/{split}/{class}/{sample_id}_cum.npy: uint8 array (32, 256, 256)
where cum[k-1] = ink of the first k strokes (ink 0..255 = 255 - PNG value), rendered exactly like
the training levels (scripts/prepare_data.py: sorted 32-stroke SVG, 1.75 px, cairo anti-aliasing).
Check: cum[7], cum[15], cum[31] must equal the existing coarse / intermediate / fine PNGs exactly.
Adds a `cum_path` column -> data/meta/manifest_cum.csv. Existing files are skipped (re-checked).
Training loads them with np.load(mmap_mode="r"), so only the sampled k slices are read.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.raw_data import load_npz  # noqa: E402
from src.svg_utils import ink_to_pil, parse_svg, render_ink  # noqa: E402

N_STROKES = 32
CHECK = {8: "coarse", 16: "intermediate", 32: "fine"}


def raw_paths(cfg, r):
    """Parsed (canvas, stroke paths) of one manifest row, from the raw npz."""
    cls = r["class"]
    fn = cls + r["sample_id"][len(cls.replace(" ", "_")):] + ".npz"  # sample_id = slug(class) + "_<n>"
    s = load_npz(os.path.join(ROOT, cfg["raw_dir"], cfg["extra_split"], cls, fn), cfg["svg_key"])
    return parse_svg(s["svg"])


def cumulative_stack(paths, canvas, size, width):
    """(32, size, size) uint8 ink, cum[k-1] = first k strokes; identical to the saved PNGs (255 - L)."""
    out = np.zeros((N_STROKES, size, size), np.uint8)
    for k in range(1, N_STROKES + 1):
        out[k - 1] = 255 - np.asarray(ink_to_pil(render_ink(paths[:k], canvas, size, width)), dtype=np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out_manifest", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, args.data_config)))
    man = args.manifest or os.path.join(cfg["meta_dir"], "manifest.csv")
    df = pd.read_csv(os.path.join(ROOT, man))
    size, width = cfg["image_size"], cfg["stroke_width_px"]
    max_diff, cum_paths = 0, []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="cumulative"):
        path = r["image_path"][:-len("_image.png")] + "_cum.npy"
        full = os.path.join(ROOT, path)
        if os.path.exists(full):
            cum = np.load(full, mmap_mode="r")
        else:
            canvas, paths = raw_paths(cfg, r)
            assert len(paths) == N_STROKES, (r["sample_id"], len(paths))
            cum = cumulative_stack(paths, canvas, size, width)
            np.save(full, cum)
        for k, lv in CHECK.items():
            png = 255 - np.asarray(Image.open(os.path.join(ROOT, r[f"{lv}_path"])).convert("L"), dtype=np.int16)
            max_diff = max(max_diff, int(np.abs(png - cum[k - 1].astype(np.int16)).max()))
        cum_paths.append(path)
    df["cum_path"] = cum_paths
    out = args.out_manifest or os.path.join(cfg["meta_dir"], "manifest_cum.csv")
    df.to_csv(os.path.join(ROOT, out), index=False)
    print(f"{len(df)} samples -> {out}; cum[7/15/31] vs coarse/intermediate/fine PNGs: max abs diff {max_diff}")
    assert max_diff == 0, "cumulative renders differ from the training references"


if __name__ == "__main__":
    main()
