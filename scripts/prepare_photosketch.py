"""Build three-level Photo-Sketching references from annotator consensus.

For every photo (official train/val/test lists) and every base annotator i = 1..5:
    fine         = all of annotator i's strokes
    intermediate = i's strokes agreed on by >= k_intermediate of the other 4 annotators
    coarse       = i's strokes agreed on by >= k_coarse of the other 4 annotators
Agreement: a stroke point "agrees" with annotator j if j's skeleton is within r px. In stroke
mode a stroke is kept if >= p of its visible points reach the count (see src/photosketch.py).

Photo and drawings are resized together so the shorter side is 256 (no crop).

Usage: python scripts/prepare_photosketch.py --config configs/data_photosketch.yaml
Outputs:
    data/processed_photosketch/{split}/{image_id}_image.png
    data/processed_photosketch/{split}/{image_id}_a{k}_{coarse|intermediate|fine}.png
    data/meta/manifest_photosketch.csv
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.photosketch import LEVEL_NAMES, build_levels_pixel, build_levels_stroke, load_photo  # noqa: E402
from src.svg_utils import ink_to_pil  # noqa: E402

CFG = None


def init(cfg):
    global CFG
    CFG = cfg


def process(job):
    image_id, split = job
    c = CFG["consensus"]
    photo, anns = load_photo(CFG["raw_dir"], image_id, CFG["short_side"], CFG["stroke_width_px"], CFG["n_annotators"])
    out_dir = f"{CFG['processed_dir']}/{split}"
    os.makedirs(os.path.join(ROOT, out_dir), exist_ok=True)
    image_path = f"{out_dir}/{image_id}_image.png"
    photo.save(os.path.join(ROOT, image_path))
    rows = []
    for i, base in enumerate(anns):
        others = [a["dist"] for j, a in enumerate(anns) if j != i]
        if c["mode"] == "stroke":
            levels = build_levels_stroke(base, others, c["r"], c["k_intermediate"], c["k_coarse"], c["p"],
                                         CFG["stroke_width_px"])
        elif c["mode"] == "pixel":
            levels = build_levels_pixel(base["ink"], others, c["r"], c["k_intermediate"], c["k_coarse"],
                                        c["min_component_px"])
        else:
            raise ValueError(f"unknown consensus mode {c['mode']}")
        row = {"image_id": image_id, "split": split, "annotator": i + 1, "image_path": image_path}
        for lv in LEVEL_NAMES:
            path = f"{out_dir}/{image_id}_a{i + 1}_{lv}.png"
            ink_to_pil(levels[lv]).save(os.path.join(ROOT, path))
            row[f"{lv}_path"] = path
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_photosketch.yaml")
    ap.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    jobs = []
    for split in ["train", "val", "test"]:
        with open(os.path.join(cfg["raw_dir"], "list", f"{split}.txt")) as f:
            jobs += [(line.strip(), split) for line in f if line.strip()]
    print(f"{len(jobs)} photos; consensus {cfg['consensus']}")

    with Pool(args.workers, initializer=init, initargs=(cfg,)) as pool:
        rows = [r for rs in tqdm(pool.imap(process, jobs, chunksize=4), total=len(jobs)) for r in rs]
    rows.sort(key=lambda r: (r["split"], r["image_id"], r["annotator"]))

    os.makedirs(os.path.dirname(cfg["manifest"]), exist_ok=True)
    with open(cfg["manifest"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "split", "annotator", "image_path", "coarse_path",
                                          "intermediate_path", "fine_path"])
        w.writeheader()
        w.writerows(rows)
    counts = {s: len({r["image_id"] for r in rows if r["split"] == s}) for s in ["train", "val", "test"]}
    print(f"wrote {len(rows)} rows (photos per split {counts}) -> {cfg['manifest']}")


if __name__ == "__main__":
    main()
