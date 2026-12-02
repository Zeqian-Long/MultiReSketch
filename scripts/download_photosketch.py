"""Download the Photo-Sketching (ContourDrawing) dataset into data/raw/photosketch/.

The release (https://www.cs.cmu.edu/~mengtial/proj/sketch/) has the drawings but NOT the photos
("due to license issues"). Photos are Adobe Stock preview thumbnails listed in imagemeta.csv:
the official get_images.py fetches the "URL (Small)" column, e.g. .../240_F_<id>.jpg, which is
240 px tall (160x240 portrait, 360x240 landscape). The same URL with 360_F_ gives a 1.5x larger,
still un-watermarked preview (500_F_ / 1000_F_ are watermarked). We default to 360 so that the
"shorter side = 256" resize is close to 1x; use --photo_size 240 for the official files.

Result:
    data/raw/photosketch/
        image/{id:08d}.jpg              1000 photos (id = row index in imagemeta.csv, 1-based)
        list/{train,val,test}.txt       official split
        sketch/{id}_{01..05}.svg        vector drawings (one <path>/<polyline> per stroke)
        sketch-rendered/width-{1,3,5}/  official PNG renderings
        imagemeta.csv, LICENSE, Readme.txt

Usage: python scripts/download_photosketch.py [--photo_size 360]
"""
import argparse
import csv
import os
import time
import urllib.request
import zipfile

ALL_IN_ONE_ID = "1_AIxKnZXQms5Ezb-cEeVIDIoVG-eliHc"   # all-in-one.zip, 336 MB (no photos)
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def fetch(url, path, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(path + ".part", path)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  attempt {k + 1} failed for {url}: {e}")
            time.sleep(2)
    return False


def safe_extract(zip_path, out_dir):
    """Extract a zip, refusing absolute paths and '..' components."""
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            parts = m.filename.replace("\\", "/").split("/")
            if m.filename.startswith("/") or ".." in parts:
                continue
            z.extract(m, out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/photosketch")
    ap.add_argument("--photo_size", type=int, default=360, choices=[240, 360],
                    help="Adobe Stock preview size token (240 = official script)")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "_downloads"), exist_ok=True)

    # 1. Drawings, lists, metadata.
    if not os.path.isdir(os.path.join(args.out, "sketch")):
        zp = os.path.join(args.out, "_downloads", "all-in-one.zip")
        if not os.path.exists(zp):
            print("Downloading all-in-one.zip (336 MB) ...")
            if not fetch(DRIVE_URL.format(ALL_IN_ONE_ID), zp):
                raise SystemExit("Download failed; see README for manual download instructions.")
        print("Extracting ...")
        safe_extract(zp, args.out)
    else:
        print("sketch/ already present, skipping all-in-one.zip")

    # 2. Photos (same naming as the official get_images.py: %08d.jpg by 1-based row index).
    img_dir = os.path.join(args.out, "image")
    os.makedirs(img_dir, exist_ok=True)
    with open(os.path.join(args.out, "imagemeta.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    failed = []
    for i, row in enumerate(rows, start=1):
        path = os.path.join(img_dir, f"{i:08d}.jpg")
        if os.path.exists(path):
            continue
        url = row[2].replace("/240_F_", f"/{args.photo_size}_F_")
        if not fetch(url, path):
            failed.append((i, url))
        if i % 100 == 0:
            print(f"  {i}/{len(rows)} photos")
    n = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    print(f"{n} photos in {img_dir}; {len(failed)} failed")
    for i, url in failed:
        print(f"  FAILED {i:08d}: {url}")


if __name__ == "__main__":
    main()
