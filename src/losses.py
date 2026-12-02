"""Training loss (Eq. 2 of the report). Tensors use ink = 1, background = 0, shape (B, 1, H, W)."""
import torch.nn as nn

LEVELS = ["coarse", "intermediate", "fine"]


def weighted_l1(pred, target, w_ink=5.0):
    """L1 with weight w_ink on reference ink pixels (target > 0.5) and 1 elsewhere, normalised by the total weight."""
    weight = 1.0 + (w_ink - 1.0) * (target > 0.5).float()
    return (weight * (pred - target).abs()).sum() / weight.sum()


def density_loss(pred, target):
    """|mean(pred) - mean(target)| per image, averaged over the batch."""
    return (pred.flatten(1).mean(1) - target.flatten(1).mean(1)).abs().mean()


class MultiLevelLoss(nn.Module):
    """L = sum_k [ WeightedL1(Y_k, G_k) + lambda * |mean(Y_k) - mean(G_k)| ],  k in {coarse, intermediate, fine}."""

    def __init__(self, w_ink=5.0, lambda_density=1.0):
        super().__init__()
        self.w_ink, self.lam = w_ink, lambda_density

    def forward(self, outputs, batch):
        total, parts = 0.0, {}
        for lv in LEVELS:
            l1 = weighted_l1(outputs[lv], batch[lv], self.w_ink)
            dens = density_loss(outputs[lv], batch[lv])
            parts[f"{lv}_l1"], parts[f"{lv}_density"] = l1.detach(), dens.detach()
            total = total + l1 + self.lam * dens
        parts["total"] = total.detach()
        return total, parts
