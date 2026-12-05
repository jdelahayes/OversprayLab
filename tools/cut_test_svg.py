"""Cut calibration sheet: a grid of organic openings to find the narrowest opening and material
strip a material can be cut and sprayed with.

Rows = opening width, columns = material strip width. Each cell holds a bundle of curved strokes
(like hair or eyelashes) of constant width, separated by strips of constant width: the strokes are
offset curves of one Bézier curve, so the spacing is exact along their whole length. Stroke lengths,
directions and curvatures vary from cell to cell (blade direction matters).

Writes two SVG files in mm:
- the cut file: one single compound <path> (sheet outline + openings + index holes), as the
  Silhouette export does (Silhouette skips shapes of layers made of many separate paths);
- a legend: same drawing, openings filled, with the values written around the grid.
The cut file carries no text: the row / column of a cell is given by index holes (1 to 6 holes),
columns along the top edge, rows along the left edge.

Usage: python tools/cut_test_svg.py [--out DIR] [--size 100] [--openings 0.3,0.4,...]
       [--strips 0.3,0.4,...] [--seed 7] [--lang fr|en] [--png] [--name NAME]
"""
import argparse
import math
import random
from pathlib import Path

import numpy as np

TXT = {
    "fr": {"open": "Ouverture (mm)", "strip": "Bande de matière (mm)",
           "title": "Test de découpe {s} × {s} mm : lignes = ouverture, colonnes = bande de matière"},
    "en": {"open": "Opening (mm)", "strip": "Material strip (mm)",
           "title": "Cut test {s} × {s} mm: rows = opening, columns = material strip"},
}


def bezier(p, t):
    t = t[:, None]
    u = 1 - t
    return u ** 3 * p[0] + 3 * u * u * t * p[1] + 3 * u * t * t * p[2] + t ** 3 * p[3]


def bezier_d(p, t):
    t = t[:, None]
    u = 1 - t
    return 3 * u * u * (p[1] - p[0]) + 6 * u * t * (p[2] - p[1]) + 3 * t * t * (p[3] - p[2])


def bezier_dd(p, t):
    t = t[:, None]
    return 6 * (1 - t) * (p[2] - 2 * p[1] + p[0]) + 6 * t * (p[3] - 2 * p[2] + p[1])


def min_radius(p) -> float:
    t = np.linspace(0, 1, 400)
    d, dd = bezier_d(p, t), bezier_dd(p, t)
    cross = np.abs(d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0])
    speed = np.linalg.norm(d, axis=1)
    return float(np.min(speed ** 3 / np.maximum(cross, 1e-12)))


def stroke(p, ta, tb, off, w, step=0.25):
    """Closed outline of the stroke of width `w` centred on the curve offset by `off`, between the
    parameters ta and tb, with round ends."""
    t = np.linspace(ta, tb, 2000)
    c = bezier(p, t)
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.interp(np.linspace(0, s[-1], max(8, int(math.ceil(s[-1] / step)) + 1)), s, t)
    c, d = bezier(p, t), bezier_d(p, t)
    tan = d / np.linalg.norm(d, axis=1)[:, None]
    nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
    mid = c + nrm * off
    left, right = mid + nrm * (w / 2), mid - nrm * (w / 2)
    r = w / 2
    ncap = max(6, int(math.ceil(math.pi * r / step)) + 2)

    def cap(center, n0, sign):
        # half circle from +normal to -normal, bulging along sign * tangent
        a0 = math.atan2(n0[1], n0[0])
        a = a0 - sign * np.linspace(0, math.pi, ncap)[1:-1]
        return center + r * np.stack([np.cos(a), np.sin(a)], axis=1)

    end = cap(mid[-1], nrm[-1], 1)          # from left[-1] round the end to right[-1]
    start = cap(mid[0], -nrm[0], 1)         # from right[0] round the start to left[0]
    return np.concatenate([left, end, right[::-1], start])


def cell_strokes(rng, o, s, box):
    """Strokes of one cell, centred on (0, 0), fitting in a `box` x `box` square."""
    n = int((8.0 + s) // (o + s))
    n = max(3, min(12, n))
    pitch = o + s
    offs = (np.arange(n) - (n - 1) / 2) * pitch
    half = offs[-1] + o / 2
    for _ in range(2000):
        ang = rng.uniform(0, math.pi)
        L = rng.uniform(9.0, 12.0)
        b1, b2 = rng.uniform(-3, 3), rng.uniform(-3, 3)
        if rng.random() < 0.5:
            b2 = b1 * rng.uniform(0.3, 1.0)     # arc rather than S-curve
        u = np.array([math.cos(ang), math.sin(ang)])
        v = np.array([-u[1], u[0]])
        p = np.array([-u * L / 2, -u * L / 6 + v * b1, u * L / 6 + v * b2, u * L / 2])
        if min_radius(p) < half + 2.5:
            continue
        polys = []
        for k, off in enumerate(offs):
            # lash-like: lengths vary, one end staggered more than the other
            ta = rng.uniform(0.0, 0.22)
            tb = 1 - rng.uniform(0.0, 0.12)
            polys.append(stroke(p, ta, tb, off, o))
        pts = np.concatenate(polys)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if np.all(hi - lo <= box):
            c = (lo + hi) / 2
            return [q - c for q in polys]
    raise RuntimeError(f"no fitting curve for opening {o} / strip {s}")


def circle(cx, cy, r, n=24):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def rounded_rect(x0, y0, x1, y1, r, n=8):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for a in np.linspace(a0, a0 + 90, n):
            pts.append((cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))))
    return np.array(pts)


def path_d(polys) -> str:
    out = []
    for q in polys:
        out.append("M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in q) + " Z")
    return " ".join(out)


def build(size, openings, strips, seed):
    rng = random.Random(seed)
    margin = 7.0                                # index holes live in the top / left margin
    cell = (size - margin - 3.0) / max(len(openings), len(strips))
    box = cell - 2.5                            # >= 2.5 mm of material between cells
    dot_r, dot_pitch = 0.6, 2.2                 # holes of 1.2 mm, 1 mm strip between them
    openings_polys, cells = [], []
    for i, o in enumerate(openings):
        for j, s in enumerate(strips):
            cx = margin + (j + 0.5) * cell
            cy = margin + (i + 0.5) * cell
            for q in cell_strokes(rng, o, s, box):
                openings_polys.append(q + (cx, cy))
            cells.append((i, j, cx, cy))
    holes = []
    for j in range(len(strips)):                # columns: j + 1 holes along the top edge
        cx = margin + (j + 0.5) * cell
        for k in range(j + 1):
            holes.append(circle(cx + (k - j / 2) * dot_pitch, margin / 2, dot_r))
    for i in range(len(openings)):              # rows: i + 1 holes along the left edge
        cy = margin + (i + 0.5) * cell
        for k in range(i + 1):
            holes.append(circle(margin / 2, cy + (k - i / 2) * dot_pitch, dot_r))
    outline = rounded_rect(0.05, 0.05, size - 0.05, size - 0.05, 2.0)
    return outline, openings_polys, holes, cell, margin


def write(out: Path, size, openings, strips, seed, lang, png, name=None):
    outline, ops, holes, cell, margin = build(size, openings, strips, seed)
    tx = TXT[lang]
    vals = lambda v: ", ".join(f"{x:g}" for x in v)          # noqa: E731
    name = name or f"test_decoupe_calibration_{size:g}mm"
    head = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<!-- Cut calibration, {size:g} x {size:g} mm (tools/cut_test_svg.py, seed {seed}).\n'
            f'     Rows (index holes on the left, 1 = top): opening {vals(openings)} mm.\n'
            f'     Columns (index holes on the top, 1 = left): material strip {vals(strips)} mm.\n'
            f'     One single compound path, 0.1 mm cut lines. -->\n')
    d = path_d([outline] + ops + holes)
    cut = (head + f'<svg xmlns="http://www.w3.org/2000/svg" width="{size:g}mm" height="{size:g}mm" '
           f'viewBox="0 0 {size:g} {size:g}">\n'
           f'  <path id="cut" fill="none" stroke="#000" stroke-width="0.1" fill-rule="evenodd" d="{d}"/>\n'
           f'</svg>\n')
    (out / f"{name}.svg").write_text(cut, encoding="utf-8")

    # legend: wider page, values around the grid
    L, T = 16.0, 16.0
    W, H = size + L + 4, size + T + 4
    txt = []
    font = 'font-family="Arial, sans-serif" fill="#333"'
    for j, s in enumerate(strips):
        x = L + margin + (j + 0.5) * cell
        txt.append(f'<text x="{x:.2f}" y="{T - 2:.2f}" font-size="3" text-anchor="middle" {font}>{s:g}</text>')
    for i, o in enumerate(openings):
        y = T + margin + (i + 0.5) * cell + 1
        txt.append(f'<text x="{L - 2:.2f}" y="{y:.2f}" font-size="3" text-anchor="end" {font}>{o:g}</text>')
    txt.append(f'<text x="{L + size / 2:.2f}" y="{T - 8:.2f}" font-size="3.4" font-weight="bold" '
               f'text-anchor="middle" {font}>{tx["strip"]}</text>')
    txt.append(f'<text transform="translate({L - 11:.2f},{T + size / 2:.2f}) rotate(-90)" font-size="3.4" '
               f'font-weight="bold" text-anchor="middle" {font}>{tx["open"]}</text>')
    txt.append(f'<text x="2" y="4" font-size="2.6" {font}>{tx["title"].format(s=f"{size:g}")}</text>')
    lines = []
    for k in range(1, max(len(openings), len(strips))):
        p = margin + k * cell
        lines.append(f'<line x1="{p:.2f}" y1="{margin:.2f}" x2="{p:.2f}" y2="{size - 3:.2f}"/>')
        lines.append(f'<line x1="{margin:.2f}" y1="{p:.2f}" x2="{size - 3:.2f}" y2="{p:.2f}"/>')
    legend = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
              f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" viewBox="0 0 {W:g} {H:g}">\n'
              f'  <rect width="{W:g}" height="{H:g}" fill="#fff"/>\n'
              f'  <g transform="translate({L:g},{T:g})">\n'
              f'    <path fill="#cfe0e6" fill-rule="evenodd" stroke="#555" stroke-width="0.1" d="{d}"/>\n'
              f'    <g stroke="#9ab" stroke-width="0.1" stroke-dasharray="0.6,0.6">{"".join(lines)}</g>\n'
              f'  </g>\n  ' + "\n  ".join(txt) + "\n</svg>\n")
    (out / f"{name}_legende.svg").write_text(legend, encoding="utf-8")

    if png:
        import cv2
        ppm = 20
        img = np.full((int(size * ppm), int(size * ppm), 3), (230, 224, 207), np.uint8)
        for q in ops + holes:
            cv2.fillPoly(img, [np.round(q * ppm * 16).astype(np.int32)], (255, 255, 255), cv2.LINE_AA, 4)
        cv2.polylines(img, [np.round(outline * ppm).astype(np.int32)], True, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{name}_preview.png"), img)
    return out / f"{name}.svg"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="samples")
    ap.add_argument("--size", type=float, default=100.0)
    ap.add_argument("--openings", default="0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--strips", default="0.5,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lang", choices=sorted(TXT), default="fr")
    ap.add_argument("--png", action="store_true", help="also write a raster preview (needs OpenCV)")
    ap.add_argument("--name", help="file name without extension (default test_decoupe_calibration_<size>mm)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    num = lambda t: [float(x) for x in t.split(",") if x.strip()]     # noqa: E731
    print(write(out, a.size, num(a.openings), num(a.strips), a.seed, a.lang, a.png, a.name))


if __name__ == "__main__":
    main()
