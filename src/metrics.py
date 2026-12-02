"""Metrics on line drawings (ink = 1, background = 0). Per-image functions take H x W numpy arrays or tensors.

line_f1        predictions and references are binarised and thinned to 1-px skeletons; precision / recall count
               skeleton pixels within `tolerance_px` (3 px) of the other skeleton (no one-to-one matching).
line_distance  symmetric skeleton Chamfer distance: mean nearest-skeleton distance in both directions, each capped at
               32 px; an empty prediction scores 32.
nesting        fraction of a coarser level's ink pixels that are also ink in the finer level (0 px = strict pixel
               nesting; 1 if the coarser level is empty).
LPIPS is computed in evaluate.py (it needs the network).
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

LEVELS = ["coarse", "intermediate", "fine"]
PAIRS = [("coarse", "intermediate"), ("intermediate", "fine"), ("coarse", "fine")]
DIST_CAP = 32.0


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.squeeze(np.asarray(x, dtype=np.float32))


def _dist_to(mask):
    """Distance from every pixel to the nearest True pixel of mask (inf if the mask is empty)."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return distance_transform_edt(~mask)


def ink_density(img, thresh=0.5):
    return float((_np(img) > thresh).mean())


def line_f1(pred, gt, tolerance_px=3, thresh=0.5):
    """(precision, recall, f1). Both empty -> (1, 1, 1); exactly one empty -> (0, 0, 0)."""
    p, g = skeletonize(_np(pred) > thresh), skeletonize(_np(gt) > thresh)
    if not p.any() and not g.any():
        return 1.0, 1.0, 1.0
    if not p.any() or not g.any():
        return 0.0, 0.0, 0.0
    precision = float((_dist_to(g)[p] <= tolerance_px).mean())
    recall = float((_dist_to(p)[g] <= tolerance_px).mean())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def line_distance(pred, gt, thresh=0.5, cap=DIST_CAP):
    p, g = skeletonize(_np(pred) > thresh), skeletonize(_np(gt) > thresh)
    if not p.any():
        return cap
    return float((np.minimum(_dist_to(g)[p], cap).mean() + np.minimum(_dist_to(p)[g], cap).mean()) / 2)


def nesting(coarse, finer, tolerance_px=0, thresh=0.5):
    c, f = _np(coarse) > thresh, _np(finer) > thresh
    if not c.any():
        return 1.0
    return float((_dist_to(f)[c] <= tolerance_px).mean())


def sample_metrics(pred, gt, tolerance_px=3, thresh=0.5):
    """Metrics of one sample; pred, gt: dicts level -> H x W map. Quality scores of a level are None (excluded from
    the averages) when that reference level has no ink."""
    out = {}
    for lv in LEVELS:
        empty = not (_np(gt[lv]) > thresh).any()
        p, r, f = (None, None, None) if empty else line_f1(pred[lv], gt[lv], tolerance_px, thresh)
        out.update({f"{lv}_precision": p, f"{lv}_recall": r, f"{lv}_f1": f,
                    f"{lv}_distance": None if empty else line_distance(pred[lv], gt[lv], thresh),
                    f"{lv}_density_pred": ink_density(pred[lv], thresh), f"{lv}_ref_empty": float(empty)})
    for a, b in PAIRS:
        out[f"nest_{a}_{b}"] = nesting(pred[a], pred[b], 0, thresh)
    out["lost_pixels"] = float(min(out[f"nest_{a}_{b}"] for a, b in PAIRS) < 1.0)  # any coarser pixel lost
    return out


class MetricMeter:
    """Running means of metric dicts; None values are skipped."""

    def __init__(self):
        self.sums, self.counts = {}, {}

    def add(self, d):
        for k, v in d.items():
            if v is not None:
                self.sums[k] = self.sums.get(k, 0.0) + float(v)
                self.counts[k] = self.counts.get(k, 0) + 1

    def means(self):
        res = {k: self.sums[k] / self.counts[k] for k in self.sums}
        res["mean_f1"] = float(np.mean([res.get(f"{lv}_f1", 0.0) for lv in LEVELS]))
        if all(f"nest_{a}_{b}" in res for a, b in PAIRS):  # report: worst level pair of the per-image means
            res["nesting"] = min(res[f"nest_{a}_{b}"] for a, b in PAIRS)
        return res


class CachedRef:
    """Reference skeleton and its 3-px neighbourhood, cached; prf(pred) == line_f1(pred, ref) (faster for many k)."""

    def __init__(self, ref, tolerance_px=3, thresh=0.5):
        g = skeletonize(_np(ref) > thresh)
        self.tol, self.thresh, self.empty, self.skel = tolerance_px, thresh, not g.any(), g
        self.near = _dist_to(g) <= tolerance_px if g.any() else None

    def prf(self, pred):
        p = skeletonize(_np(pred) > self.thresh)
        if not p.any() and self.empty:
            return 1.0, 1.0, 1.0
        if not p.any() or self.empty:
            return 0.0, 0.0, 0.0
        precision = float(self.near[p].mean())
        recall = float((_dist_to(p)[self.skel] <= self.tol).mean())
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return precision, recall, f1
