"""Photo-Sketching (ContourDrawing) drawings: parsing, rendering, and annotator consensus.

Verified raw format: sketch/{id}_{01..05}.svg, canvas width/height matching the
photo's aspect ratio (e.g. 500x333 or 280x420). Each stroke is one <path> (absolute M/C/L
commands only) or <polyline>, in drawing order:
  * ink strokes:    stroke="#000" stroke-width="3"
  * eraser strokes: stroke="#fff" stroke-width="20"  (present in ~47% of drawings)
The official sketch-rendered PNGs equal a plain render of the SVG with erasers painted white,
so we render the same way: all strokes in document order, erasers in white.

Convention: render functions return ink maps (float32 HxW, ink = 1, background = 0).
"""
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage.morphology import skeletonize

from src.svg_utils import render_svg_ink

LEVEL_NAMES = ["coarse", "intermediate", "fine"]
_TOKEN = re.compile(r"[MLC]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------------------------------
# Parsing and rendering
# ------------------------------------------------------------------------------------------

def parse_drawing(svg_text):
    """Return (canvas_w, canvas_h, strokes). Each stroke: {kind: 'ink'|'erase', tag, geom, width, attrs}
    where geom is the path `d` string or the polyline `points` string. Document order is kept."""
    root = ET.fromstring(svg_text)
    cw, ch = float(root.get("width")), float(root.get("height"))
    strokes = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("path", "polyline"):
            continue
        color = (el.get("stroke") or "#000").lower()
        strokes.append({
            "kind": "erase" if color in ("#fff", "#ffffff", "white") else "ink",
            "tag": tag,
            "geom": el.get("d") if tag == "path" else el.get("points"),
            "width": float(el.get("stroke-width", 3)),
            "linecap": el.get("stroke-linecap", "butt"),
        })
    return cw, ch, strokes


def output_size(w, h, short_side=256):
    """Size (W, H) after resizing so that the shorter side equals short_side."""
    s = short_side / min(w, h)
    return int(round(w * s)), int(round(h * s))


def render_drawing(cw, ch, strokes, out_w, out_h, stroke_width_px, keep=None):
    """Render a drawing to an ink map of size (out_h, out_w).

    keep: optional set of stroke indices of *ink* strokes to draw. Eraser strokes are always
    drawn (in their original order), so a subset of ink strokes never shows ink that the
    annotator erased, and ink(subset) <= ink(all) holds pixel-wise.
    Ink strokes get a uniform width of `stroke_width_px` output pixels (round caps, like the
    ControlSketch references); erasers keep their original width/caps in canvas units.
    """
    sx = out_w / cw
    ink_w = stroke_width_px / sx  # in canvas units
    els = []
    for i, s in enumerate(strokes):
        if s["kind"] == "ink":
            if keep is not None and i not in keep:
                continue
            style = f'stroke="black" stroke-width="{ink_w:.4f}" stroke-linecap="round" stroke-linejoin="round"'
        else:
            style = f'stroke="white" stroke-width="{s["width"]:g}" stroke-linecap="{s["linecap"]}"'
        attr = "d" if s["tag"] == "path" else "points"
        els.append(f'<{s["tag"]} {attr}="{s["geom"]}" fill="none" {style}/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" '
           f'viewBox="0 0 {cw:g} {ch:g}" preserveAspectRatio="none">\n' + "\n".join(els) + "\n</svg>")
    return render_svg_ink(svg, out_w, out_h)


def stroke_points(stroke, step=0.5):
    """Densely sample points along a stroke (canvas coords), roughly every `step` canvas units."""
    if stroke["tag"] == "polyline":
        nums = [float(v) for v in re.findall(_TOKEN, stroke["geom"])]
        return _polyline(np.array(nums, dtype=float).reshape(-1, 2), step)
    toks = _TOKEN.findall(stroke["geom"])
    pts, cur, cmd, i = [], None, None, 0
    while i < len(toks):
        t = toks[i]
        if t in ("M", "L", "C"):
            cmd = t
            i += 1
            continue
        if cmd == "M":
            cur = np.array([float(toks[i]), float(toks[i + 1])])
            pts.append(cur[None])
            i += 2
            cmd = "L"  # implicit lineto after moveto
        elif cmd == "L":
            p = np.array([float(toks[i]), float(toks[i + 1])])
            pts.append(_polyline(np.stack([cur, p]), step))
            cur, i = p, i + 2
        elif cmd == "C":
            c1, c2, p = (np.array([float(toks[i + 2 * k]), float(toks[i + 2 * k + 1])]) for k in range(3))
            n = max(2, int(np.ceil((np.linalg.norm(c1 - cur) + np.linalg.norm(c2 - c1) +
                                    np.linalg.norm(p - c2)) / step)))
            t_ = np.linspace(0, 1, n)[:, None]
            pts.append((1 - t_) ** 3 * cur + 3 * (1 - t_) ** 2 * t_ * c1 + 3 * (1 - t_) * t_ ** 2 * c2 + t_ ** 3 * p)
            cur, i = p, i + 6
        else:
            raise ValueError(f"unsupported path data near token {t!r}")
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def _polyline(p, step):
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + np.linspace(0, 1, n)[1:, None] * (b - a))
    return np.concatenate(out)


def stroke_pixel_sets(cw, ch, strokes, out_w, out_h, visible):
    """For every ink stroke, the unique output pixels (flat indices) it passes through that are
    still visible (ink > 0.5) in the final drawing, i.e. not erased. Erasers / fully erased
    strokes get an empty array."""
    sx, sy = out_w / cw, out_h / ch
    vis = visible > 0.5
    sets = []
    for s in strokes:
        if s["kind"] != "ink":
            sets.append(np.zeros(0, dtype=np.int64))
            continue
        p = stroke_points(s, step=0.5 / sx)  # ~0.5 output px
        x = np.clip(np.floor(p[:, 0] * sx).astype(int), 0, out_w - 1)
        y = np.clip(np.floor(p[:, 1] * sy).astype(int), 0, out_h - 1)
        idx = np.unique(y * out_w + x)
        sets.append(idx[vis.flat[idx]])
    return sets


def load_photo(raw_dir, image_id, short_side=256, stroke_width_px=1.75, n_annotators=5):
    """Load one photo and its drawings in the common output frame (shorter side = short_side).

    Returns (photo PIL RGB resized, list of annotator dicts with keys
    cw, ch, strokes, out_w, out_h, ink (full drawing), pixel_sets, dist (to its skeleton)).
    """
    from PIL import Image
    photo = Image.open(f"{raw_dir}/image/{image_id}.jpg").convert("RGB")
    out_w, out_h = output_size(*photo.size, short_side)
    photo = photo.resize((out_w, out_h), Image.BICUBIC)
    anns = []
    for k in range(1, n_annotators + 1):
        with open(f"{raw_dir}/sketch/{image_id}_{k:02d}.svg", encoding="utf-8") as f:
            anns.append(prepare_annotator(f.read(), out_w, out_h, stroke_width_px))
    return photo, anns


def prepare_annotator(svg_text, out_w, out_h, stroke_width_px=1.75):
    """Parse + render one drawing in the output frame and precompute what consensus needs."""
    cw, ch, strokes = parse_drawing(svg_text)
    ink = render_drawing(cw, ch, strokes, out_w, out_h, stroke_width_px)
    return {"cw": cw, "ch": ch, "strokes": strokes, "out_w": out_w, "out_h": out_h, "ink": ink,
            "pixel_sets": stroke_pixel_sets(cw, ch, strokes, out_w, out_h, ink),
            "dist": skeleton_distance(ink)}


# ------------------------------------------------------------------------------------------
# Consensus
# ------------------------------------------------------------------------------------------

def skeleton_distance(ink, thresh=0.5):
    """Distance (px) from every pixel to the 1-px skeleton of a drawing (inf if empty)."""
    sk = skeletonize(ink > thresh)
    if not sk.any():
        return np.full(ink.shape, np.inf, dtype=np.float32)
    return distance_transform_edt(~sk).astype(np.float32)


def agreement_count(other_dists, r):
    """Per pixel: how many of the other annotators have ink (skeleton) within r px."""
    return sum((d <= r).astype(np.int32) for d in other_dists)


def stroke_consensus(pixel_sets, count, k, p=0.5):
    """Indices of strokes for which at least a fraction p of their (visible) points have
    agreement count >= k. Strokes without visible points are never kept."""
    flat = count.ravel()
    return {i for i, px in enumerate(pixel_sets) if len(px) and (flat[px] >= k).mean() >= p}


def pixel_consensus(base_ink, count, k, min_component_px=10, thresh=0.5):
    """Pixel-level fallback: keep base ink pixels with agreement >= k, then drop connected
    components smaller than min_component_px. Returns a binary mask."""
    keep = (base_ink > thresh) & (count >= k)
    lab, n = label(keep, structure=np.ones((3, 3)))
    if n:
        sizes = np.bincount(lab.ravel())
        keep &= sizes[lab] >= min_component_px
    return keep


def build_levels_stroke(base, others_dists, r, k_int, k_coarse, p, stroke_width_px):
    """base: dict(cw, ch, strokes, out_w, out_h, ink, pixel_sets) for the base annotator.
    Returns {coarse, intermediate, fine} ink maps (nested by construction)."""
    count = agreement_count(others_dists, r)
    keep_i = stroke_consensus(base["pixel_sets"], count, k_int, p)
    keep_c = stroke_consensus(base["pixel_sets"], count, k_coarse, p) & keep_i  # nested sets
    args = (base["cw"], base["ch"], base["strokes"], base["out_w"], base["out_h"], stroke_width_px)
    return {"coarse": render_drawing(*args, keep=keep_c),
            "intermediate": render_drawing(*args, keep=keep_i),
            "fine": base["ink"]}


def build_levels_pixel(base_ink, others_dists, r, k_int, k_coarse, min_component_px):
    """Pixel-level version; returns {coarse, intermediate, fine} ink maps (soft fine, binary others)."""
    count = agreement_count(others_dists, r)
    inter = pixel_consensus(base_ink, count, k_int, min_component_px)
    coarse = pixel_consensus(base_ink, count, k_coarse, min_component_px) & inter  # re-enforce nesting
    return {"coarse": base_ink * coarse, "intermediate": base_ink * inter, "fine": base_ink}
