"""Download the parts of ControlSketch that we need.

The Google Drive release has four .tar.gz archives (not per-class folders):
    controlsketch_sketches.tar.gz   72 MB  - SVGs only, for every split/class
    train.tar.gz                  2.06 GB  - 15 SwiftSketch classes x 1000 (.npz)
    validation.tar.gz             0.41 GB  - same 15 classes x 200 (.npz)
    test.tar.gz                   2.33 GB  - 85 additional classes x 200 (.npz)

Steps:
  1. Download + extract the small sketches archive -> full per-class counts.
  2. Select the classes exactly like prepare_data.py does (same function, same seed).
  3. Stream test.tar.gz and extract only the .npz files of the selected classes
     (the archive is never written to disk).

Usage:
    python scripts/download_data.py                       # selected classes only
    python scripts/download_data.py --classes all         # every class in the split(s)
    python scripts/download_data.py --splits test validation
"""
import argparse
import os
import sys
import tarfile
import time
import urllib.request

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.raw_data import count_raw, select_classes, SKETCH_DIR  # noqa: E402

URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def open_drive(file_id):
    req = urllib.request.Request(URL.format(file_id), headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req, timeout=60)
    ctype = resp.headers.get("Content-Type", "")
    if "text/html" in ctype:  # quota page / virus-scan page instead of the file
        raise RuntimeError("Google Drive returned an HTML page (quota exceeded or link changed).")
    return resp


class Progress:
    """File-like wrapper that prints download progress."""

    def __init__(self, f, total):
        self.f, self.total, self.done, self.t0, self.last = f, total, 0, time.time(), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.done += len(b)
        if time.time() - self.last > 10:
            self.last = time.time()
            mb = self.done / 1e6
            print(f"  {mb:8.0f} / {self.total / 1e6:.0f} MB  ({mb / (self.last - self.t0 + 1e-9):.1f} MB/s)", flush=True)
        return b


def safe_target(out_root, member_name):
    """Map 'split/class/file.npz' to out_root/split/class/file.npz, rejecting odd paths."""
    parts = member_name.replace("\\", "/").split("/")
    if len(parts) != 3 or any(p in ("", ".", "..") for p in parts):
        return None
    return os.path.join(out_root, *parts)


def stream_extract(file_id, out_root, keep, strip_top=False):
    """Stream a .tar.gz from Drive, extracting files whose (split, class) satisfies keep().

    strip_top: drop the first path component (controlsketch_sketches.tar.gz has an extra
    top-level 'controlsketch_sketches/' folder).
    """
    resp = open_drive(file_id)
    total = int(resp.headers.get("Content-Length", 0))
    n = 0
    with tarfile.open(fileobj=Progress(resp, total), mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name.split("/", 1)[1] if strip_top else m.name
            target = safe_target(out_root, name)
            if target is None:
                continue
            split, cls, _ = name.split("/")
            if not keep(split, cls):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--splits", nargs="+", default=None, help="npz archives to fetch (default: extra_split)")
    ap.add_argument("--classes", default="selected", help="'selected' or 'all'")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    raw = cfg["raw_dir"]
    ids = cfg["drive_files"]
    os.makedirs(raw, exist_ok=True)

    # 1. SVG-only archive (small): gives the full class list and counts.
    if not os.path.isdir(os.path.join(raw, SKETCH_DIR)):
        print("Downloading controlsketch_sketches.tar.gz ...")
        n = stream_extract(ids["controlsketch_sketches"], os.path.join(raw, SKETCH_DIR),
                           keep=lambda s, c: True, strip_top=True)
        print(f"  extracted {n} svg files")
    else:
        print(f"{SKETCH_DIR}/ already present, skipping")

    # 2. Class selection (identical to prepare_data.py).
    counts = count_raw(raw)
    _, candidates, selected = select_classes(
        counts, cfg["swiftsketch_split"], cfg["extra_split"], cfg["num_classes"],
        cfg["min_samples_per_class"], cfg["seed"])
    print(f"{len(candidates)} eligible classes; selected: {selected}")

    # 3. npz archives.
    splits = args.splits or [cfg["extra_split"]]
    for split in splits:
        if args.classes == "all":
            keep = lambda s, c: True  # noqa: E731
        else:
            have = {r["class"] for r in counts if r["split"] == split and r["n_npz"] > 0}
            want = [c for c in selected if c not in have]
            if not want:
                print(f"[{split}] all selected classes already present, skipping")
                continue
            keep = lambda s, c, w=set(want): c in w  # noqa: E731
        print(f"Streaming {split}.tar.gz (only matching classes are written to disk) ...")
        try:
            n = stream_extract(ids[split], raw, keep)
        except Exception as e:  # noqa: BLE001
            print(f"Download of {split}.tar.gz failed: {e}\n"
                  f"Download it manually from the Drive folder and extract it into {raw}/ "
                  f"so that {raw}/{split}/<class>/*.npz exists (see README).")
            sys.exit(1)
        print(f"[{split}] extracted {n} npz files")


if __name__ == "__main__":
    main()
