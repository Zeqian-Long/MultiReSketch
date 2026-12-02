"""SVG parsing, truncation, rendering and (optional) stroke sorting for ControlSketch sketches.

Verified SVG format: 512x512 canvas, 32 <path> elements, each a single cubic
Bezier "M x y C x1 y1 x2 y2 x3 y3", stroke-width 5.0, black, round caps/joins, no fill.

Convention: every render function here returns an *ink map* (float32 HxW, ink = 1,
background = 0). Only `ink_to_pil` converts back to black-on-white for saving PNGs.
"""
import io
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

# Windows has no system cairo. If a cairo DLL folder is given via CAIRO_DLL_DIR, or the
# README's local conda-forge install exists (third_party/cairo_env), put it on PATH so
# cairocffi can find it. No effect on Linux/macOS.
if sys.platform == "win32":
    _dll_dir = os.environ.get("CAIRO_DLL_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "cairo_env", "Library", "bin")
    if os.path.isdir(_dll_dir):
        os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")

import cairosvg  # noqa: E402


def parse_svg(svg_str):
    """Return (canvas_size, paths). paths is a list of dicts {d, stroke_width}, in file order."""
    root = ET.fromstring(svg_str)
    canvas = float(str(root.get("width", "512")).replace("px", ""))
    paths = []
    for el in root.iter():
        if el.tag.split("}")[-1] == "path":
            paths.append({"d": el.get("d"), "stroke_width": float(el.get("stroke-width", 1.0))})
    return canvas, paths


def build_svg(paths, canvas, out_size, stroke_width_px):
    """Build an SVG string of `paths`, scaled from `canvas` to `out_size` pixels.

    The stroke width is given in *output* pixels so it is identical for every level.
    """
    sw = stroke_width_px * canvas / out_size  # width in canvas (viewBox) units
    body = "\n".join(
        f'<path d="{p["d"]}" stroke-width="{sw:.4f}" fill="none" stroke="black" '
        f'stroke-linecap="round" stroke-linejoin="round"/>' for p in paths)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{out_size}" height="{out_size}" '
            f'viewBox="0 0 {canvas:g} {canvas:g}">\n{body}\n</svg>')


def render_ink(paths, canvas, out_size, stroke_width_px):
    """Render paths with cairo (anti-aliased) and return an ink map (ink=1, bg=0)."""
    return render_svg_ink(build_svg(paths, canvas, out_size, stroke_width_px), out_size, out_size)


def render_svg_ink(svg, out_w, out_h):
    """Render an SVG string on white with cairo (anti-aliased); return ink map (ink=1, bg=0)."""
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=out_w,
                           output_height=out_h, background_color="white")
    gray = np.asarray(Image.open(io.BytesIO(png)).convert("L"), dtype=np.float32) / 255.0
    return 1.0 - gray


def render_levels(paths, canvas, levels, out_size, stroke_width_px):
    """Render the first n strokes for each level, e.g. levels={'coarse': 8, ...}.
    All levels share the same stroke width / colour / anti-aliasing."""
    return {name: render_ink(paths[:n], canvas, out_size, stroke_width_px)
            for name, n in levels.items()}


def ink_to_pil(ink):
    """Ink map (ink=1) -> black-on-white 8-bit grayscale PIL image for saving."""
    return Image.fromarray(np.round((1.0 - np.clip(ink, 0, 1)) * 255).astype(np.uint8), mode="L")


def pil_to_ink(img):
    """Black-on-white PNG -> ink map (ink=1)."""
    return 1.0 - np.asarray(img.convert("L"), dtype=np.float32) / 255.0


# ----------------------------------------------------------------------------------------
# Stroke sorting (re-implementation of SwiftSketch's sort_by_contour_and_attn without diffvg)
# ----------------------------------------------------------------------------------------

def thick_contour(mask, size):
    """Thick band around the subject boundary (same erosion/dilation as SwiftSketch)."""
    m = np.asarray(Image.fromarray(mask.astype(np.float32)).resize((size, size), Image.BILINEAR)) >= 0.5
    eroded = binary_erosion(m, structure=np.ones((10, 10)))
    dilated = binary_dilation(m, structure=np.ones((5, 5)))
    return dilated & ~eroded


def stroke_scores(paths, canvas, mask, attn_map=None):
    """Per-stroke scores, each stroke rendered alone at canvas resolution with its own
    original stroke width. Returns (contour_overlap_pixels, mean_attention, n_pixels)."""
    size = int(canvas)
    contour = thick_contour(mask, size)
    attn = None
    if attn_map is not None:
        attn = np.asarray(Image.fromarray(attn_map.astype(np.float32)).resize((size, size), Image.BILINEAR))
    overlaps, attns, npix = [], [], []
    for p in paths:
        ink = render_ink([p], canvas, size, p["stroke_width"] * size / canvas)
        solid = ink > 0.9  # pixels (almost) fully covered by the stroke
        overlaps.append(int(np.logical_and(solid, contour).sum()))
        n = int(solid.sum())
        npix.append(n)
        attns.append(float((attn * solid).sum() / n) if (attn is not None and n > 0) else 0.0)
    return np.array(overlaps), np.array(attns), np.array(npix)


def sort_by_contour_and_attn(paths, canvas, mask, attn_map):
    """Order: strokes touching the contour band (most overlap first), then the remaining
    strokes by mean attention (highest first). Returns a list of indices."""
    overlaps, attns, _ = stroke_scores(paths, canvas, mask, attn_map)
    touching = sorted([i for i in range(len(paths)) if overlaps[i] > 0], key=lambda i: -overlaps[i])
    rest = sorted([i for i in range(len(paths)) if overlaps[i] == 0], key=lambda i: -attns[i])
    return touching + rest
