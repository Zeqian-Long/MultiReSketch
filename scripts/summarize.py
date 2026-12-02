"""Collect the saved evaluation summaries into the report tables (mean ± std over seeds) -> outputs/results.md.

    python scripts/summarize.py [--seeds 42 1 2]

Expects the run names used by scripts/run_all.sh:
  {mrs,base}_{cnx,r34}_s{seed}   Stage 1 (ControlSketch) runs, ConvNeXt-T / ResNet-34 encoder
  ft_{mrs,base}_cnx_s{seed}      Stage 2 (Photo-Sketching fine-tuning) runs
and outputs/external/*_test.json from scripts/run_external.sh (optional).
Selection rules (fixed on validation): ours = rank selection with ControlSketch ratios on ControlSketch and zero-shot
Photo-Sketching, learned thresholds after fine-tuning; baseline = its own heads everywhere.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
SETTINGS = [  # (label, method, run pattern, dataset, eval suffix)
    ("ControlSketch", "Baseline", "base_{enc}_s{s}", "controlsketch", ""),
    ("ControlSketch", "Ours", "mrs_{enc}_s{s}", "controlsketch", "_rank"),
    ("Photo-Sketching (before fine-tuning)", "Baseline", "base_{enc}_s{s}", "photosketch", ""),
    ("Photo-Sketching (before fine-tuning)", "Ours", "mrs_{enc}_s{s}", "photosketch", "_rank"),
    ("Photo-Sketching (after fine-tuning)", "Baseline", "ft_base_{enc}_s{s}", "photosketch", ""),
    ("Photo-Sketching (after fine-tuning)", "Ours", "ft_mrs_{enc}_s{s}", "photosketch", ""),
]


def load(pattern, dataset, suffix, seeds, enc="cnx", root="outputs/eval", split="test"):
    out = []
    for s in seeds:
        run = pattern.format(enc=enc, s=s)
        p = f"{root}/{run}_{dataset}_{split}{suffix}/summary.json" if dataset else f"{root}/{run}_{split}/summary.json"
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def ms(rs, key, d=3, std=True):
    v = np.array([r[key] for r in rs if key in r])
    if not len(v):
        return "–"
    return f"{v.mean():.{d}f} ± {v.std():.{d}f}" if std else f"{v.mean():.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    a = ap.parse_args()
    L = []

    L += ["## Table 1: fine-level test F1", "", "| Method | ControlSketch | Photo-Sketching |", "|---|---|---|"]
    for name in ("photosketch", "informative_drawings"):
        v = []
        for ds in ("controlsketch", "photosketch"):
            p = f"outputs/external/{name}_{ds}_test.json"
            v.append(f"{next(iter(json.load(open(p))['results_by_thresh'].values()))['fine_f1']:.3f}"
                     if os.path.exists(p) else "–")
        L.append(f"| {name} (released weights) | {v[0]} | {v[1]} |")
    for m, cs_pat, cs_suf, ps_pat in (("Three-head baseline", "base_cnx_s{s}", "", "ft_base_cnx_s{s}"),
                                      ("MultiReSketch (ours)", "mrs_cnx_s{s}", "_rank", "ft_mrs_cnx_s{s}")):
        cs, ps = load(cs_pat, "controlsketch", cs_suf, a.seeds), load(ps_pat, "photosketch", "", a.seeds)
        L.append(f"| {m} | {ms(cs, 'fine_f1', std=False)} | {ms(ps, 'fine_f1', std=False)} |")

    L += ["", "## Table 2: encoder comparison (test F1, mean over levels and seeds)", "",
          "| Encoder | CS baseline | CS ours | PS zero-shot baseline | PS zero-shot ours |", "|---|---|---|---|---|"]
    for enc, nm in (("r34", "ResNet-34"), ("cnx", "ConvNeXt-T")):
        cells = [ms(load(p, d, suf, a.seeds, enc), "mean_f1", std=False) for _, _, p, d, suf in SETTINGS[:4]]
        L.append(f"| {nm} | " + " | ".join(cells) + " |")

    L += ["", "## Table 3: multi-level test results (ConvNeXt-T, mean over levels; ± = std over seeds)", "",
          "| Test setting | Method | Line F1 ↑ | Line distance (px) ↓ | LPIPS ↓ | Nesting ↑ | Images with lost pixels (%) ↓ |",
          "|---|---|---|---|---|---|---|"]
    for label, method, pat, ds, suf in SETTINGS:
        rs = load(pat, ds, suf, a.seeds)
        lost = ms([{"x": 100 * r["lost_pixels"]} for r in rs], "x", 1, std=False) if rs else "–"
        L.append(f"| {label} | {method} | {ms(rs, 'mean_f1')} | {ms(rs, 'mean_distance', 2, False)} | "
                 f"{ms(rs, 'mean_lpips', 3, False)} | {ms(rs, 'nesting', 3, False)} | {lost} |")

    L += ["", "## Detail control (Fig. 5): ControlSketch test F1 averaged over 11 stroke counts", ""]
    for m, pat in (("Ours: adjustable ink fraction", "mrs_cnx_s{s}"), ("Baseline: best fixed head", "base_cnx_s{s}")):
        L.append(f"- {m}: {ms(load(pat, None, '', a.seeds, root='outputs/eval_k'), 'mean_f1')}")

    text = "\n".join(L) + "\n"
    os.makedirs("outputs", exist_ok=True)
    open("outputs/results.md", "w", encoding="utf-8").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
