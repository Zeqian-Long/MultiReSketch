"""Informative Drawings (Chan, Durand, Isola, CVPR 2022) pretrained generator -> black-on-white PNGs.

Re-implements the repo's `test.py` without editing the clone: `Generator` is imported from
third_party/informative-drawings/model.py, weights from
third_party/informative-drawings_weights/model/<style>/netG_A_latest.pth.

Pipeline (identical to the official test.py defaults: --size 256, n_blocks 3, input_nc 3, output_nc 1):
  RGB -> transforms.Resize(256, BICUBIC) (SHORTER side -> 256, aspect preserved) -> ToTensor [0,1]
  (no mean/std normalisation) -> Generator(3, 1, 3 res-blocks, InstanceNorm, sigmoid) in eval mode
  -> output in [0,1] (white = 1) -> 8-bit -> resized back to the input W x H (bicubic only if the
  network output size differs, e.g. odd widths) -> grayscale PNG.
Our test images already have a 256-px shorter side, so the network runs at native resolution.
Official test.py writes with torchvision.save_image (round(x*255)); we do the same quantisation.

Styles: contour_style (default, closest to our contour references), anime_style, opensketch_style.

Usage (from the repo root):
  .venv/Scripts/python.exe scripts/external/run_informative_drawings.py \
      --inputs scripts/external/lists/controlsketch_test.txt --out outputs/external/infodraw_contour/cs_test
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

REPO = os.path.join(THIRD_PARTY, "informative-drawings")
WEIGHTS_DIR = os.path.join(THIRD_PARTY, "informative-drawings_weights", "model")
STYLES = ["contour_style", "anime_style", "opensketch_style"]


def load_generator_class():
    spec = importlib.util.spec_from_file_location("infodraw_model", os.path.join(REPO, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Generator


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--style", default="contour_style", choices=STYLES)
    ap.add_argument("--weights", default="", help="override checkpoint path (default: <weights_dir>/<style>/netG_A_latest.pth)")
    ap.add_argument("--size", type=int, default=256, help="shorter side fed to the network (official --size 256)")
    ap.add_argument("--n_blocks", type=int, default=3)
    args = ap.parse_args()

    device = pick_device(args.device)
    files = list_inputs(args)
    os.makedirs(args.out, exist_ok=True)

    Generator = load_generator_class()
    net = Generator(3, 1, args.n_blocks)
    w_path = args.weights or os.path.join(WEIGHTS_DIR, args.style, "netG_A_latest.pth")
    net.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    net.to(device).eval()

    timer = Timer(device)
    print(f"Informative Drawings ({args.style}): {len(files)} images -> {args.out} on {device}")
    for i, f in enumerate(files):
        out_path = os.path.join(args.out, stem(f) + ".png")
        if args.skip_existing and os.path.exists(out_path):
            continue
        t0 = now()
        img = Image.open(f).convert("RGB")
        w, h = img.size
        # torchvision Resize(int) semantics: shorter side = size, longer side = int(size * long / short)
        nw, nh = (args.size, int(args.size * h / w)) if w <= h else (int(args.size * w / h), args.size)
        if (nw, nh) != (w, h):
            img = img.resize((nw, nh), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            y = net(x)[0, 0].float().cpu().numpy()
        y = np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8)  # = torchvision.utils.save_image quantisation
        out = Image.fromarray(y, mode="L")
        if out.size != (w, h):
            out = out.resize((w, h), Image.BICUBIC)
        out.save(out_path)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timer.add(now() - t0)
        if (i + 1) % 25 == 0 or i == len(files) - 1:
            print(f"  {i + 1}/{len(files)}")
    print(timer.summary())


if __name__ == "__main__":
    main()
