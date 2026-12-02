"""Build the processed dataset: class selection, inputs, 3-level references, split, manifest.

Usage:
    python scripts/prepare_data.py --config configs/data.yaml
    python scripts/prepare_data.py --config configs/data_dummy.yaml     # fake data

Outputs:
    {meta_dir}/class_counts.csv   per (split, class) sample counts in raw_dir
    {meta_dir}/classes.json       selected classes (+ SwiftSketch classes, candidates)
    {meta_dir}/manifest.csv       sample_id, class, split, image_path, coarse_path, ...
    {processed_dir}/{split}/{class}/{sample_id}_{image|coarse|intermediate|fine}.png
"""
import argparse
import csv
import json
import os
import random
import sys

import yaml
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.raw_data import count_raw, create_masked_image, load_npz, select_classes  # noqa: E402
from src.svg_utils import ink_to_pil, parse_svg, render_levels, sort_by_contour_and_attn  # noqa: E402


def slug(name):
    """Class names can contain spaces ('floor lamp'); use underscores in paths and ids."""
    return name.replace(" ", "_")


def split_ids(ids, ratios, rng):
    """Shuffle and cut one class's ids into train/val/test."""
    ids = list(ids)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(ratios["train"] * n))
    n_val = int(round(ratios["val"] * n))
    return {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}


def process_sample(npz_path, out_prefix, cfg):
    """Write {out_prefix}_{image,coarse,intermediate,fine}.png. Returns dict of paths."""
    s = load_npz(npz_path, cfg["svg_key"])
    if s["svg"] is None:
        raise ValueError(f"missing key {cfg['svg_key']}")
    size = cfg["image_size"]

    # Input: subject on white background (SwiftSketch's create_masked_image), then resize.
    img = create_masked_image(s["image"], s["mask"]).convert("RGB").resize((size, size), Image.BICUBIC)

    canvas, paths = parse_svg(s["svg"])
    n_needed = max(cfg["levels"].values())
    if len(paths) < n_needed:
        raise ValueError(f"only {len(paths)} strokes, need {n_needed}")
    if cfg.get("resort_strokes", False):
        order = sort_by_contour_and_attn(paths, canvas, s["mask"], s["attn_map"])
        paths = [paths[i] for i in order]
    refs = render_levels(paths, canvas, cfg["levels"], size, cfg["stroke_width_px"])

    out = {"image_path": f"{out_prefix}_image.png"}
    img.save(os.path.join(ROOT, out["image_path"]))
    for level, ink in refs.items():
        out[f"{level}_path"] = f"{out_prefix}_{level}.png"
        ink_to_pil(ink).save(os.path.join(ROOT, out[f"{level}_path"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    raw, meta, proc = cfg["raw_dir"], cfg["meta_dir"], cfg["processed_dir"]
    os.makedirs(meta, exist_ok=True)

    # 1. Count samples per class.
    counts = count_raw(raw)
    if not counts:
        sys.exit(f"No data found in {raw}. Run scripts/download_data.py.")
    train_classes, candidates, selected = select_classes(
        counts, cfg["swiftsketch_split"], cfg["extra_split"], cfg["num_classes"],
        cfg["min_samples_per_class"], cfg["seed"])
    with open(os.path.join(meta, "class_counts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "n_npz", "n_svg", "n_total", "role"])
        w.writeheader()
        for r in counts:
            role = ("swiftsketch_train" if r["class"] in train_classes else
                    "selected" if r["class"] in selected else
                    "candidate" if r["class"] in candidates else "ineligible")
            w.writerow({**r, "role": role})
    print(f"SwiftSketch training classes ({len(train_classes)}): {train_classes}")
    print(f"Eligible extra classes: {len(candidates)}; selected {len(selected)}: {selected}")
    if len(selected) < cfg["num_classes"]:
        print(f"WARNING: only {len(selected)} eligible classes (< {cfg['num_classes']})")
    with open(os.path.join(meta, "classes.json"), "w") as f:
        json.dump({"seed": cfg["seed"], "selected": selected, "swiftsketch_train_classes": train_classes,
                   "eligible_candidates": candidates}, f, indent=2)

    # 2. Pick samples per class and split them (stratified by class).
    rng = random.Random(cfg["seed"])
    jobs = []
    for cls in selected:
        cdir = os.path.join(raw, cfg["extra_split"], cls)
        files = sorted(f for f in os.listdir(cdir) if f.endswith(".npz")) if os.path.isdir(cdir) else []
        if not files:
            sys.exit(f"No .npz files for selected class '{cls}' in {cdir}. Run scripts/download_data.py.")
        if len(files) > cfg["samples_per_class"]:
            files = sorted(rng.sample(files, cfg["samples_per_class"]))
        elif len(files) < cfg["samples_per_class"]:
            print(f"WARNING: class '{cls}' has only {len(files)} samples")
        for split, fs in split_ids(files, cfg["split_ratios"], rng).items():
            for fn in fs:
                jobs.append((cls, split, os.path.join(cdir, fn), slug(os.path.splitext(fn)[0])))

    # 3. Render inputs and references.
    rows, failed = [], []
    for cls, split, npz_path, sid in tqdm(jobs, desc="processing"):
        out_dir = os.path.join(proc, split, slug(cls))
        os.makedirs(os.path.join(ROOT, out_dir), exist_ok=True)
        prefix = os.path.join(out_dir, sid).replace("\\", "/")
        try:
            paths = process_sample(npz_path, prefix, cfg)
        except Exception as e:  # noqa: BLE001 - keep going, report at the end
            failed.append((npz_path, str(e)))
            continue
        rows.append({"sample_id": sid, "class": cls, "split": split, **paths})

    with open(os.path.join(meta, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "class", "split", "image_path", "coarse_path",
                                          "intermediate_path", "fine_path"])
        w.writeheader()
        w.writerows(rows)

    by_split = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"Wrote {len(rows)} samples {by_split} -> {meta}/manifest.csv")
    if failed:
        print(f"{len(failed)} samples failed:")
        for p, e in failed[:20]:
            print(f"  {p}: {e}")


if __name__ == "__main__":
    main()
