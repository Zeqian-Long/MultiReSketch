"""Models (all maps use ink = 1, background = 0).

MultiReSketchNet: one U-Net predicts a detailed drawing D (sigmoid) and an importance map S (logits).
During training, coarser levels are soft-gated versions of D (Eq. 1 of the report):
    Y_c = D * sigmoid((S - t_c) / T),   Y_i = D * sigmoid((S - t_i) / T),   Y_f = D
with learnable t_c = t_i + softplus(delta) > t_i and T = softplus(tau) + 0.05 > 0, so Y_c <= Y_i <= Y_f at every pixel.

ThreeHeadBaseline: the same U-Net with three independent sigmoid outputs (one per level).
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_unet(encoder, out_channels, pretrained=True):
    # timm encoders ("tu-...") take encoder_weights=True, native smp encoders take "imagenet"
    weights = (True if encoder.startswith("tu-") else "imagenet") if pretrained else None
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=out_channels)


def _inv_softplus(y):
    y = torch.tensor(float(y))
    return y + torch.log(-torch.expm1(-y))  # log(exp(y) - 1)


class _EncoderFreezeMixin:
    def freeze_encoder(self):
        for p in self.unet.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.unet.encoder.parameters():
            p.requires_grad = True


class MultiReSketchNet(nn.Module, _EncoderFreezeMixin):
    def __init__(self, encoder="tu-convnext_tiny", pretrained=True, t_coarse=1.0, t_intermediate=-1.0,
                 temperature=0.5, learnable_thresholds=True, min_temperature=0.05):
        super().__init__()
        assert t_coarse > t_intermediate and temperature > min_temperature
        self.unet = build_unet(encoder, 2, pretrained)
        self.learnable, self.min_temperature = learnable_thresholds, min_temperature
        if learnable_thresholds:
            self.t_intermediate = nn.Parameter(torch.tensor(float(t_intermediate)))
            self.delta = nn.Parameter(_inv_softplus(t_coarse - t_intermediate))
            self.tau = nn.Parameter(_inv_softplus(temperature - min_temperature))
        else:
            self.register_buffer("t_intermediate", torch.tensor(float(t_intermediate)))
            self.register_buffer("t_coarse_fixed", torch.tensor(float(t_coarse)))
            self.register_buffer("T_fixed", torch.tensor(float(temperature)))

    def thresholds(self):
        """(t_coarse, t_intermediate, T) as tensors."""
        if self.learnable:
            return (self.t_intermediate + F.softplus(self.delta), self.t_intermediate,
                    F.softplus(self.tau) + self.min_temperature)
        return self.t_coarse_fixed, self.t_intermediate, self.T_fixed

    def forward(self, x):
        out = self.unet(x)
        D, S = torch.sigmoid(out[:, 0:1]), out[:, 1:2]
        t_c, t_i, T = self.thresholds()
        return {"D": D, "S": S,
                "coarse": D * torch.sigmoid((S - t_c) / T),
                "intermediate": D * torch.sigmoid((S - t_i) / T),
                "fine": D}


class ThreeHeadBaseline(nn.Module, _EncoderFreezeMixin):
    def __init__(self, encoder="tu-convnext_tiny", pretrained=True):
        super().__init__()
        self.unet = build_unet(encoder, 3, pretrained)

    def forward(self, x):
        y = torch.sigmoid(self.unet(x))
        return {"coarse": y[:, 0:1], "intermediate": y[:, 1:2], "fine": y[:, 2:3]}


MODELS = ("multiresketch", "baseline")


def build_model(name, cfg):
    """name: 'multiresketch' | 'baseline'; cfg: the `model` section of the training config."""
    if name == "multiresketch":
        return MultiReSketchNet(cfg["encoder"], cfg.get("pretrained", True), cfg["t_coarse"], cfg["t_intermediate"],
                                cfg["temperature"], cfg.get("learnable_thresholds", True))
    if name == "baseline":
        return ThreeHeadBaseline(cfg["encoder"], cfg.get("pretrained", True))
    raise ValueError(f"unknown model {name}")
