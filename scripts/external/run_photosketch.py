"""Photo-Sketching (Li et al., WACV 2019) pretrained contour generator -> black-on-white PNGs.

Re-implements the repo's `test_pretrained.py` (scripts/test_pretrained.cmd flags) without
editing the read-only clone: the generator class is imported from
third_party/PhotoSketch/models/networks.py and the pretrained weights are loaded from
third_party/PhotoSketch_weights/latest_net_G.pth.

Pipeline (identical to the official test path unless --keep_aspect):
  RGB -> resize to 256x256 (bicubic, aspect NOT preserved; = opt.fineSize) -> [-1,1]
  -> ResnetGenerator(resnet_9blocks, ngf=64, norm=batch, no dropout) -> tanh output
  -> (x+1)/2*255 -> uint8 -> resize back to the input W x H (bicubic) -> grayscale PNG.
BatchNorm: the official code never calls .eval(), so BN uses the statistics of the single
test image (train-mode BN, batch size 1). We reproduce that by default (--bn_mode train);
--bn_mode eval uses the stored running statistics instead (not what the authors ran).

Usage (from the repo root):
  .venv/Scripts/python.exe scripts/external/run_photosketch.py \
      --inputs scripts/external/lists/photosketch_test.txt --out outputs/external/photosketch/ps_test
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import THIRD_PARTY, Timer, add_common_args, list_inputs, now, pick_device, stem  # noqa: E402

REPO = os.path.join(THIRD_PARTY, "PhotoSketch")
DEFAULT_WEIGHTS = os.path.join(THIRD_PARTY, "PhotoSketch_weights", "latest_net_G.pth")


def load_networks_module():
    spec = importlib.util.spec_from_file_location("photosketch_networks", os.path.join(REPO, "models", "networks.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_generator(weights, device, bn_mode):
    networks = load_networks_module()
    netG = networks.define_G(3, 1, 64, "resnet_9blocks", norm="batch", use_dropout=False, init_type="normal")
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    netG.load_state_dict(sd)
    netG.to(device)
    netG.train() if bn_mode == "train" else netG.eval()
    return netG


def preprocess(img, size, keep_aspect):
    w, h = img.size
    if keep_aspect:  # shorter side -> size, both sides rounded to a multiple of 4 (2 stride-2 downsamplings)
        s = size / min(w, h)
        nw, nh = max(4, int(round(w * s / 4)) * 4), max(4, int(round(h * s / 4)) * 4)
    else:
        nw, nh = size, size
    img = img.resize((nw, nh), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((x - 0.5) / 0.5).unsqueeze(0)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--size", type=int, default=256, help="network input size (official fineSize=256)")
    ap.add_argument("--keep_aspect", action="store_true",
                    help="resize shorter side to --size instead of squashing to size x size (non-official)")
    ap.add_argument("--bn_mode", default="train", choices=["train", "eval"])
    args = ap.parse_args()

    device = pick_device(args.device)
    files = list_inputs(args)
    os.makedirs(args.out, exist_ok=True)
    netG = build_generator(args.weights, device, args.bn_mode)
    timer = Timer(device)
    print(f"Photo-Sketching: {len(files)} images -> {args.out} on {device}")
    for i, f in enumerate(files):
        out_path = os.path.join(args.out, stem(f) + ".png")
        if args.skip_existing and os.path.exists(out_path):
            continue
        t0 = now()
        img = Image.open(f).convert("RGB")
        w, h = img.size
        x = preprocess(img, args.size, args.keep_aspect).to(device)
        with torch.no_grad():
            y = netG(x)[0, 0].float().cpu().numpy()
        y = ((y + 1) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)  # official: astype(uint8) after (x+1)/2*255
        Image.fromarray(y, mode="L").resize((w, h), Image.BICUBIC).save(out_path)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timer.add(now() - t0)
        if (i + 1) % 25 == 0 or i == len(files) - 1:
            print(f"  {i + 1}/{len(files)}")
    print(timer.summary())


if __name__ == "__main__":
    main()
