"""Unit tests: nesting guarantees, loss, metrics (no data or downloads needed).  python -m pytest -q tests"""
import numpy as np
import pytest
import torch

from src.inference import rank_select
from src.losses import MultiLevelLoss, density_loss, weighted_l1
from src.metrics import CachedRef, line_distance, line_f1, nesting, sample_metrics
from src.models import MultiReSketchNet, ThreeHeadBaseline


def random_maps(seed=0, size=64):
    rng = np.random.default_rng(seed)
    return rng.random((size, size)).astype(np.float32), rng.normal(size=(size, size)).astype(np.float32)


def test_rank_select_is_nested_and_inside_d():
    D, S = random_maps()
    ink = D > 0.5
    prev = np.zeros_like(D, bool)
    for q in (0.05, 0.2, 0.3419, 0.5868, 0.9, 1.0):
        Y = rank_select(D, S, q) > 0.5
        assert not (Y & ~ink).any()                     # subset of D's ink
        assert not (prev & ~Y).any()                    # coarser level contained in finer level
        assert Y.sum() == round(q * ink.sum())          # exact ink budget
        prev = Y
    assert (prev == ink).all()                          # q = 1 keeps all of D


@pytest.mark.parametrize("learnable", [True, False])
def test_gated_levels_are_nested(learnable):
    torch.manual_seed(0)
    net = MultiReSketchNet("resnet18", pretrained=False, learnable_thresholds=learnable).eval()
    with torch.no_grad():
        out = net(torch.randn(2, 3, 64, 64))
    assert (out["coarse"] <= out["intermediate"] + 1e-7).all() and (out["intermediate"] <= out["fine"] + 1e-7).all()
    t_c, t_i, T = net.thresholds()
    assert t_c > t_i and T > 0
    assert set(ThreeHeadBaseline("resnet18", pretrained=False)(torch.randn(1, 3, 64, 64))) == \
        {"coarse", "intermediate", "fine"}


def test_losses():
    target = torch.zeros(1, 1, 4, 4)
    target[..., 0, 0] = 1.0
    pred = torch.zeros(1, 1, 4, 4)
    # one missed ink pixel with weight 5 among 15 background pixels: 5 / (5 + 15)
    assert weighted_l1(pred, target, 5.0).item() == pytest.approx(5 / 20)
    assert density_loss(pred, target).item() == pytest.approx(1 / 16)
    batch = {lv: target for lv in ("coarse", "intermediate", "fine")}
    total, _ = MultiLevelLoss(5.0, 1.0)(batch, batch)
    assert total.item() == pytest.approx(0.0)


def test_metrics():
    a = np.zeros((32, 32), np.float32)
    a[16, 4:28] = 1
    b = np.roll(a, 2, axis=0)  # shifted by 2 px (inside the 3-px tolerance)
    assert line_f1(a, a)[2] == 1.0 and line_f1(a, b)[2] == 1.0 and line_f1(a, np.roll(a, 6, axis=0))[2] == 0.0
    assert line_distance(a, a) == 0.0 and line_distance(a, b) == pytest.approx(2.0)
    assert line_distance(np.zeros_like(a), a) == 32.0
    assert nesting(a, a) == 1.0 and nesting(a, b) == 0.0
    assert CachedRef(b).prf(a) == line_f1(a, b)
    m = sample_metrics({"coarse": a, "intermediate": a, "fine": a}, {"coarse": a, "intermediate": b, "fine": b})
    assert m["lost_pixels"] == 0.0 and m["fine_f1"] == 1.0
