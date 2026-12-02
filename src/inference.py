"""Rank-based level selection (Eq. 3 of the report).

A level keeps the fraction q of the detailed drawing's ink pixels (D > 0.5) with the highest importance S. For one
prediction, levels with q1 < q2 are nested by construction (same ranking), and every level is a subset of D.

The default fractions are the mean reference ink ratios of the TRAINING splits (scripts/ink_ratios.py ->
data/meta/ink_ratios_train.json): ControlSketch coarse q = |G_8| / |G_32| = 0.3419, intermediate q = |G_16| / |G_32|
= 0.5868, and q_k = |G_k| / |G_32| for a k-stroke reference.
"""
import json
import os

import numpy as np

_RATIOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "meta",
                       "ink_ratios_train.json")
INK_RATIOS = json.load(open(_RATIOS))
CS_INK_RATIO = INK_RATIOS["controlsketch"]                                       # {coarse, intermediate, fine}
CS_INK_RATIO_K = {int(k): v for k, v in INK_RATIOS["controlsketch_k"].items()}   # k = 1..32
PS_INK_RATIO = INK_RATIOS["photosketch"]


def rank_select(D, S, q, thresh=0.5):
    """Binary map of the round(q * |I|) pixels of I = {D > thresh} with the highest S (D, S: H x W numpy)."""
    ink = D > thresh
    idx = np.flatnonzero(ink)
    n = min(int(round(q * idx.size)), idx.size)
    out = np.zeros(D.shape, np.float32)
    if n > 0:
        keep = idx[np.argpartition(-S.ravel()[idx], n - 1)[:n]]
        out.ravel()[keep] = 1.0
    return out


def rank_levels(D, S, q=CS_INK_RATIO):
    """coarse / intermediate / fine maps from one prediction of D and S."""
    return {"coarse": rank_select(D, S, q["coarse"]), "intermediate": rank_select(D, S, q["intermediate"]),
            "fine": (D > 0.5).astype(np.float32)}
