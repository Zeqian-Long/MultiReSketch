"""Reading the raw ControlSketch release: counting classes, selecting classes, loading samples.

Raw layout (verified against the real release):
    data/raw/{train,validation,test}/{class}/{class}_{idx}.npz
    data/raw/controlsketch_sketches/{train,validation,test}/{class}/{class}_{idx}.svg   (optional)

Each .npz holds: image (PNG bytes), mask (uint8 512x512), attn_map (float32 512x512),
caption (str), svg_32s (str).
"""
import io
import os
import random

import numpy as np
from PIL import Image

SPLITS = ["train", "validation", "test"]
SKETCH_DIR = "controlsketch_sketches"


def count_raw(raw_dir):
    """Count samples per (split, class).

    n_npz: .npz files actually present on disk.
    n_svg: .svg files in controlsketch_sketches/ (a cheap 72 MB archive that lists every
           sample of the full release, so we know the full counts before downloading npz).
    """
    rows = {}
    for split in SPLITS:
        for kind, root, ext in [("n_npz", os.path.join(raw_dir, split), ".npz"),
                                ("n_svg", os.path.join(raw_dir, SKETCH_DIR, split), ".svg")]:
            if not os.path.isdir(root):
                continue
            for cls in sorted(os.listdir(root)):
                cdir = os.path.join(root, cls)
                if not os.path.isdir(cdir):
                    continue
                n = sum(f.endswith(ext) for f in os.listdir(cdir))
                row = rows.setdefault((split, cls), {"split": split, "class": cls, "n_npz": 0, "n_svg": 0})
                row[kind] = n
    for r in rows.values():
        r["n_total"] = max(r["n_npz"], r["n_svg"])  # size of the class in the full release
    return sorted(rows.values(), key=lambda r: (r["split"], r["class"]))


def select_classes(counts, swiftsketch_split, extra_split, num_classes, min_samples, seed):
    """Return (swiftsketch_classes, eligible_candidates, selected).

    SwiftSketch's training classes are those in `swiftsketch_split` (~1000 samples each).
    Candidates are the classes of `extra_split` that are not training classes and have
    at least `min_samples` samples. We sample `num_classes` of them with a fixed seed.
    """
    train_classes = sorted({r["class"] for r in counts if r["split"] == swiftsketch_split})
    candidates = sorted(r["class"] for r in counts
                        if r["split"] == extra_split and r["class"] not in train_classes
                        and r["n_total"] >= min_samples)
    k = min(num_classes, len(candidates))
    selected = sorted(random.Random(seed).sample(candidates, k))
    return train_classes, candidates, selected


def load_npz(path, svg_key="svg_32s"):
    """Load one raw sample (same decoding as SwiftSketch's load_compressed_npz)."""
    data = np.load(path, allow_pickle=True)
    out = {
        "image": Image.open(io.BytesIO(data["image"].tobytes())).convert("RGB"),
        "mask": data["mask"].astype(np.float32),
        "attn_map": data["attn_map"].astype(np.float32) if "attn_map" in data.files else None,
        "caption": str(data["caption"]) if "caption" in data.files else "",
        "svg": data[svg_key].item() if svg_key in data.files else None,
    }
    return out


def create_masked_image(image, mask):
    """Paste the subject onto a white background.

    Same logic as SwiftSketch/utils/sketch_utils.py::create_masked_image.
    """
    im_np = np.array(image).astype(np.float64)
    im_np = im_np / im_np.max()
    im_np = np.expand_dims(mask, axis=-1) * im_np
    im_np[mask < mask.mean()] = 1
    im_final = (im_np / im_np.max() * 255).astype(np.uint8)
    return Image.fromarray(im_final)
