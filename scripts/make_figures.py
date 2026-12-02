"""Report figures from real TEST predictions -> outputs/figures/*.{png,pdf}. Examples are chosen by a fixed rule.

    python scripts/make_figures.py --ours outputs/runs/mrs_cnx_s42/best.pt --base outputs/runs/base_cnx_s42/best.pt \
        --ours_ft outputs/runs/ft_mrs_cnx_s42/best.pt --base_ft outputs/runs/ft_base_cnx_s42/best.pt

overview       (Fig. 2) one ControlSketch test image: input -> U-Net -> D and S -> top-q selection -> nested levels
method_sweep   (Fig. 4 / 6) input, D, S on the lines, levels keeping q = 0.10 / 0.20 / coarse / intermediate / 1
cs_comparison  (Fig. 3 / 7) ours c / i / f, baseline c / i / f (coarser pixels missing from the next finer level in
               red, enlarged), references
ps_comparison  (Fig. 8) ours zero-shot, ours / baseline fine-tuned, released Photo-Sketching and Informative Drawings,
               references (needs --ours_ft, --base_ft and the scripts/run_external.sh outputs)
f1_vs_k        (Fig. 5) ControlSketch test F1 per stroke count, mean over seeds (needs the evaluate_k.py outputs)
Example rule: ControlSketch = per class the image whose OURS mean test F1 is closest to the class median (classes in
alphabetical order); Photo-Sketching = annotator-1 items at the median of OURS fine-tuned mean test F1 and its two
neighbours. Needs the evaluate.py outputs (per_sample.csv) of the same runs.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from evaluate import MANIFESTS, load_model, predict  # noqa: E402
from src.dataset import TEST_KS, PhotoSketchDataset, SketchDataset, denormalize  # noqa: E402
from src.inference import CS_INK_RATIO, rank_select  # noqa: E402

OUT = "outputs/figures"
S_CMAP = LinearSegmentedColormap.from_list("imp", plt.get_cmap("magma_r")(np.linspace(0.12, 0.92, 256)))
P = 0.78  # panel size (inches)
LV = ("coarse", "intermediate", "fine")


def style():
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})


def panel(ax, im, title=None, gray=True):
    ax.imshow(1 - im if gray else im, cmap="gray" if gray else None, vmin=0, vmax=1, interpolation="lanczos")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c8c8c8"), s.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=7.5, pad=2)


def violations_rgb(levels):
    """Black lines of each level; pixels of the coarser level that the next finer level lacks are red, drawn enlarged
    (3 px disc) so that the usually tiny violations are visible."""
    from scipy.ndimage import binary_dilation
    out = []
    for j, Y in enumerate(levels):
        rgb = np.repeat((1 - (Y > 0.5))[..., None].astype(float), 3, -1)
        if j < len(levels) - 1:
            bad = (Y > 0.5) & ~(levels[j + 1] > 0.5)
            rgb[binary_dilation(bad, iterations=3)] = (0.85, 0.1, 0.1)
        out.append(rgb)
    return out


def square(im):
    """Centre square crop (Photo-Sketching photos are not square; panels stay legible)."""
    h, w = im.shape[:2]
    c = min(h, w)
    t, l = (h - c) // 2, (w - c) // 2
    return im[t:t + c, l:l + c]


@torch.no_grad()
def ours_levels(model, mt, x, q):
    o = predict(model, x)
    D, S = o["D"][0, 0].cpu().numpy(), o["S"][0, 0].cpu().numpy()
    return D, S, [rank_select(D, S, q["coarse"]), rank_select(D, S, q["intermediate"]), (D > 0.5).astype(float)]


@torch.no_grad()
def base_levels(model, x):
    o = predict(model, x)
    return [o[lv][0, 0].cpu().numpy() for lv in LV]


def s_on_lines(D, S, rng):
    rgb = S_CMAP(Normalize(*rng, clip=True)(S))[..., :3]
    return 1 - (D > 0.5)[..., None] * (1 - rgb)


def pick_cs(per_sample_csv, n):
    d = pd.read_csv(per_sample_csv)
    d["m"] = d[[f"{lv}_f1" for lv in LV]].mean(axis=1)
    out = []
    for c, g in sorted(d.groupby("class")):
        out.append(g.iloc[(g["m"] - g["m"].median()).abs().argsort().iloc[0]]["sample_id"])
    return out[:n]


def overview(model, ck, b, dev):
    """Fig. 2: method diagram from one real prediction."""
    D, S, levels = ours_levels(model, ck["model_type"], b["image"][None].to(dev), CS_INK_RATIO)
    rng = tuple(np.percentile(S[D > 0.5], [2, 98]))
    qc, qi = CS_INK_RATIO["coarse"], CS_INK_RATIO["intermediate"]
    FH, ph = 1.45, 0.74
    pw = ph * FH / 6.75
    fig = plt.figure(figsize=(6.75, FH))

    def ax_at(x, title, im, gray=True):
        panel(fig.add_axes([x, 0.13, pw, ph]), im, title, gray)

    ax_at(0.0, "input image", denormalize(b["image"]).permute(1, 2, 0).numpy(), gray=False)
    bx = fig.add_axes([0.18, 0.13, 0.09, ph])
    bx.axis("off")
    bx.add_patch(FancyBboxPatch((0.05, 0.08), 0.9, 0.84, boxstyle="round,pad=0.02", fc="#eef2fa", ec="#2556a3", lw=0.8))
    bx.text(0.5, 0.62, "U-Net", ha="center", va="center", fontsize=9, weight="bold", color="#2556a3")
    bx.text(0.5, 0.38, "ConvNeXt-T\nencoder", ha="center", va="center", fontsize=6.5, color="#2556a3")
    ax_at(0.30, r"detailed drawing $D$", D)
    ax_at(0.47, r"importance $S$ (on $D$)", s_on_lines(D, S, rng), gray=False)
    tx = fig.add_axes([0.645, 0.13, 0.06, ph])
    tx.axis("off")
    tx.text(0.5, 0.5, "keep the\ntop-$q$ of\n$D$'s ink,\nranked\nby $S$", ha="center", va="center", fontsize=6.5)
    small = ph * 0.48
    spw = small * 1.75 / 6.75
    for j, (Y, nm) in enumerate(zip(levels, [f"coarse ($q$={qc:.2f})", f"interm. ($q$={qi:.2f})", "fine ($q$=1)"])):
        ax = fig.add_axes([0.725 + j * (spw + 0.006), 0.36, spw, small])
        panel(ax, Y, None)
        ax.set_title(nm, fontsize=5.5, pad=1.5)
    fig.text(0.725 + 1.5 * (spw + 0.006) - 0.003, 0.17, r"nested: coarse $\subseteq$ interm. $\subseteq$ fine",
             ha="center", fontsize=6)
    for x0, x1 in ((pw, 0.183), (0.268, 0.30), (0.47 + pw, 0.645), (0.705, 0.723)):
        fig.add_artist(FancyArrowPatch((x0 + 0.004, 0.13 + ph / 2), (x1 - 0.004, 0.13 + ph / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="k"))
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/overview.{ext}", dpi=400)
    plt.close(fig)


def f1_vs_k(ours_family, base_family):
    """Fig. 5: mean over the seeds found in outputs/eval_k/ (run name = family + '_s<seed>')."""
    fig, ax = plt.subplots(figsize=(4.5, 2.5))
    found = False
    for fam, label, color, marker in ((ours_family, "Ours: adjustable ink fraction", "#1f4e9c", "o"),
                                      (base_family, "Baseline: best fixed head", "#bf5b36", "s")):
        rs = [json.load(open(p)) for p in sorted(glob.glob(f"outputs/eval_k/{fam}_s*_test/summary.json"))]
        if not rs:
            continue
        found = True
        v = np.mean([[r[f"k{k}_f1"] for k in TEST_KS] for r in rs], 0)
        ax.plot(TEST_KS, v, label=f"{label} (mean {v.mean():.3f})", color=color, marker=marker, ms=3, lw=1.2)
    if found:
        ax.set(xlabel="Reference stroke count $k$", ylabel="Line F1 (3-pixel tolerance)",
               xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32])
        ax.grid(alpha=0.22, lw=0.5)
        ax.legend(frameon=False, loc="lower right", fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(pad=0.6)
        for ext in ("png", "pdf"):
            fig.savefig(f"{OUT}/f1_vs_k.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ours_ft", default=None)
    ap.add_argument("--base_ft", default=None)
    ap.add_argument("--ext", nargs=2, default=["outputs/external/photosketch/photosketch_test",
                                             "outputs/external/informative_drawings/photosketch_test"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    globals()["OUT"] = a.out
    style()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ours, ck = load_model(a.ours, dev)
    base, _ = load_model(a.base, dev)
    run = os.path.basename(os.path.dirname(a.ours))
    cs = SketchDataset(MANIFESTS["controlsketch"], "test")
    idx = {sid: i for i, sid in enumerate(cs.df["sample_id"])}
    picks = pick_cs(f"outputs/eval/{run}_controlsketch_test_rank/per_sample.csv", 4)

    overview(ours, ck, cs[idx[picks[0]]], dev)
    f1_vs_k(run.rsplit("_s", 1)[0], os.path.basename(os.path.dirname(a.base)).rsplit("_s", 1)[0])

    # 1. method sweep
    qs = [0.10, 0.20, CS_INK_RATIO["coarse"], CS_INK_RATIO["intermediate"], 1.0]
    names = ["$q$ = 0.10", "$q$ = 0.20", f"coarse ($q$ = {qs[2]:.2f})", f"interm. ($q$ = {qs[3]:.2f})", "fine ($q$ = 1)"]
    fig, axs = plt.subplots(2, 8, figsize=(8 * P, 2 * P + 0.45), gridspec_kw=dict(wspace=0.04, hspace=0.22))
    for r, sid in enumerate(picks[:2]):
        b = cs[idx[sid]]
        x = b["image"][None].to(dev)
        D, S, _ = ours_levels(ours, ck["model_type"], x, CS_INK_RATIO)
        ink = S[D > 0.5]
        rng = tuple(np.percentile(ink, [2, 98])) if ink.size else (-4, 4)
        panel(axs[r, 0], denormalize(b["image"]).permute(1, 2, 0).numpy(), "input" if r == 0 else None, gray=False)
        panel(axs[r, 1], D, r"detailed $D$" if r == 0 else None)
        panel(axs[r, 2], s_on_lines(D, S, rng), r"importance $S$" if r == 0 else None, gray=False)
        for c, (q, nm) in enumerate(zip(qs, names)):
            panel(axs[r, 3 + c], rank_select(D, S, q), nm if r == 0 else None)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/method_sweep.{ext}", dpi=400)
    plt.close(fig)

    # 2. ControlSketch comparison
    fig, axs = plt.subplots(4, 10, figsize=(10 * P, 4 * P + 0.4), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    heads = ["input", "ours coarse", "ours interm.", "ours fine", "baseline coarse", "baseline interm.", "baseline fine",
             "ref. coarse", "ref. interm.", "ref. fine"]
    for r, sid in enumerate(picks[:4]):
        b = cs[idx[sid]]
        x = b["image"][None].to(dev)
        _, _, yo = ours_levels(ours, ck["model_type"], x, CS_INK_RATIO)
        yb = violations_rgb([(y > 0.5).astype(float) for y in base_levels(base, x)])
        panel(axs[r, 0], denormalize(b["image"]).permute(1, 2, 0).numpy(), heads[0] if r == 0 else None, gray=False)
        for c in range(3):
            panel(axs[r, 1 + c], yo[c], heads[1 + c] if r == 0 else None)
            panel(axs[r, 4 + c], yb[c], heads[4 + c] if r == 0 else None, gray=False)
            panel(axs[r, 7 + c], b[LV[c]][0].numpy(), heads[7 + c] if r == 0 else None)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/cs_comparison.{ext}", dpi=400)
    plt.close(fig)

    # 3. Photo-Sketching comparison (needs the fine-tuned models)
    if a.ours_ft and a.base_ft:
        oft, ckf = load_model(a.ours_ft, dev)
        bft, _ = load_model(a.base_ft, dev)
        ps = PhotoSketchDataset(MANIFESTS["photosketch"], "test", crop_size=None)
        runf = os.path.basename(os.path.dirname(a.ours_ft))
        d = pd.read_csv(f"outputs/eval/{runf}_photosketch_test/per_sample.csv")
        d = d[d["sample_id"].str.endswith("_a1")].copy()  # first annotator of every photo
        d["m"] = d[[f"{lv}_f1" for lv in LV]].mean(axis=1)
        d = d.sort_values("m").reset_index(drop=True)
        mid = len(d) // 2
        sids = list(d["sample_id"].iloc[[mid - 1, mid, mid + 1]])
        items = {f"{p}_a{int(ps.by_photo[p].iloc[k]['annotator'])}": i for i, (p, k) in enumerate(ps.items)}
        heads = ["input", "ours 0-shot coarse", "ours 0-shot fine", "ours FT coarse", "ours FT interm.", "ours FT fine",
                 "base. FT coarse", "base. FT interm.", "base. FT fine", "Photo-Sketching", "Inform. Drawings",
                 "ref. coarse", "ref. interm.", "ref. fine"]
        fig, axs = plt.subplots(3, 14, figsize=(14 * P, 3 * P + 0.4), gridspec_kw=dict(wspace=0.04, hspace=0.06))
        for r, sid in enumerate(sids):
            b = ps[items[sid]]
            x = b["image"][None].to(dev)
            _, _, z = ours_levels(ours, ck["model_type"], x, CS_INK_RATIO)
            f = [(y > 0.5).astype(float) for y in base_levels(oft, x)]  # fine-tuned: learned thresholds (in-domain)
            yb = violations_rgb([(y > 0.5).astype(float) for y in base_levels(bft, x)])
            stem = sid.rsplit("_a", 1)[0]
            ext_ims = []
            for e in a.ext:
                p = os.path.join(e, f"{stem}_image.png")
                ext_ims.append(1 - np.asarray(Image.open(p).convert("L"), np.float32) / 255 if os.path.exists(p)
                               else np.zeros(x.shape[-2:]))
            ims = [denormalize(b["image"]).permute(1, 2, 0).numpy(), z[0], z[2], *f] + yb + ext_ims + \
                  [b[lv][0].numpy() for lv in LV]
            for c, im in enumerate(ims):
                panel(axs[r, c], square(im), heads[c] if r == 0 else None, gray=not (c == 0 or 6 <= c <= 8))
        fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01)
        for ext in ("png", "pdf"):
            fig.savefig(f"{OUT}/ps_comparison.{ext}", dpi=400)
        plt.close(fig)
    print("examples CS:", picks, "->", OUT)


if __name__ == "__main__":
    main()
