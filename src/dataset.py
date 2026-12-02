"""Datasets. PNGs on disk are black lines on white; tensors returned here use ink = 1, background = 0.

SketchDataset            ControlSketch (data/meta/manifest.csv): 256 x 256 image + coarse / intermediate / fine
                         references (first 8 / 16 / 32 strokes).
PhotoSketchDataset       Photo-Sketching (data/meta/manifest_photosketch.csv): consensus references per base annotator.
CumulativeSketchDataset  ControlSketch test references at any stroke count k (detail-control evaluation, Fig. 5).
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

LEVELS = ["coarse", "intermediate", "fine"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
TEST_KS = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32]   # stroke counts of the detail-control evaluation
# Test photo 00000925 nearly duplicates training photo 00000547; it is removed from the test split for every method.
EXCLUDED_PS_TEST_PHOTOS = {"00000925"}


def load_ink(path):
    """Black-on-white PNG -> 1 x H x W float tensor with ink = 1."""
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(1.0 - gray)[None]


def load_image(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


def normalize(image):
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def denormalize(image):
    return (image * IMAGENET_STD.to(image.device) + IMAGENET_MEAN.to(image.device)).clamp(0, 1)


class SketchDataset(Dataset):
    def __init__(self, manifest_csv, split, root=".", augment=False, subset=None, seed=42):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"] == split].reset_index(drop=True)
        if subset is not None and subset < len(df):
            df = df.sample(n=subset, random_state=seed).reset_index(drop=True)
        self.df, self.root, self.augment = df, root, augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = load_image(os.path.join(self.root, row["image_path"]))
        refs = {lv: load_ink(os.path.join(self.root, row[f"{lv}_path"])) for lv in LEVELS}
        if self.augment and torch.rand(1).item() < 0.5:  # same flip for the image and all three references
            image, refs = image.flip(-1), {lv: t.flip(-1) for lv, t in refs.items()}
        return {"image": normalize(image), **refs, "class_name": row["class"], "sample_id": row["sample_id"]}


class PhotoSketchDataset(Dataset):
    """Photos are stored with shorter side 256.
    train:    one item per photo, a random base annotator each time, random crop + horizontal flip (shared by the
              photo and its three references).
    val/test: one item per (photo, base annotator), centre crop (crop_size=None: full image, used for test)."""

    def __init__(self, manifest_csv, split, root=".", augment=False, subset=None, seed=42, crop_size=256):
        df = pd.read_csv(manifest_csv, dtype={"image_id": str})
        df = df[df["split"] == split]
        if split == "test":
            df = df[~df["image_id"].isin(EXCLUDED_PS_TEST_PHOTOS)]
        photos = sorted(df["image_id"].unique())
        if subset is not None and subset < len(photos):
            photos = sorted(np.random.RandomState(seed).choice(photos, subset, replace=False))
        df = df[df["image_id"].isin(photos)].sort_values(["image_id", "annotator"])
        self.by_photo = {pid: g.reset_index(drop=True) for pid, g in df.groupby("image_id")}
        self.photos, self.root, self.augment, self.crop = photos, root, augment, crop_size
        self.items = [(p, k) for p in photos for k in range(len(self.by_photo[p]))]

    def __len__(self):
        return len(self.photos) if self.augment else len(self.items)

    def __getitem__(self, i):
        if self.augment:
            pid = self.photos[i]
            k = torch.randint(len(self.by_photo[pid]), (1,)).item()
        else:
            pid, k = self.items[i]
        row = self.by_photo[pid].iloc[k]
        image = load_image(os.path.join(self.root, row["image_path"]))
        refs = {lv: load_ink(os.path.join(self.root, row[f"{lv}_path"])) for lv in LEVELS}
        if self.crop is not None:
            H, W = image.shape[1:]
            c = self.crop
            if self.augment:
                top, left = torch.randint(H - c + 1, (1,)).item(), torch.randint(W - c + 1, (1,)).item()
            else:
                top, left = (H - c) // 2, (W - c) // 2
            image = image[:, top:top + c, left:left + c]
            refs = {lv: t[:, top:top + c, left:left + c] for lv, t in refs.items()}
        if self.augment and torch.rand(1).item() < 0.5:
            image, refs = image.flip(-1), {lv: t.flip(-1) for lv, t in refs.items()}
        return {"image": normalize(image), **refs, "class_name": "photosketch",
                "sample_id": f"{pid}_a{int(row['annotator'])}"}


class CumulativeSketchDataset(Dataset):
    """ControlSketch with references G_k (first k strokes) for the stroke counts `ks`
    (data/meta/manifest_cum.csv, written by scripts/prepare_cumulative.py). Returns refs (n, 1, H, W)."""

    def __init__(self, manifest_csv, split, ks=TEST_KS, root="."):
        df = pd.read_csv(manifest_csv)
        self.df, self.ks, self.root = df[df["split"] == split].reset_index(drop=True), list(ks), root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = load_image(os.path.join(self.root, row["image_path"]))
        cum = np.load(os.path.join(self.root, row["cum_path"]), mmap_mode="r")  # (32, H, W) uint8, ink = 255
        refs = torch.from_numpy(cum[np.asarray(self.ks) - 1].astype(np.float32) / 255.0)[:, None]
        return {"image": normalize(image), "refs": refs, "class_name": row["class"], "sample_id": row["sample_id"]}
