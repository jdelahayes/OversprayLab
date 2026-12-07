"""Colour layer cut into several stencils sprayed one after the other with the same paint ("parts",
numbered 3.1, 3.2... after their layer): the openings of the layer are shared between them so that
each stencil holds its material by the areas the others paint, instead of by bridges.

Seams are placed like bridges (hold_material on a copy of the opening, `seam_mm` wide, at least two
per island, and structural ones at the parts held from one side only): each one cuts the opening
across, at a narrow place. The opening cut by the seams falls into pieces; each piece goes to one
stencil (a weighted colouring of the pieces):
  - two pieces separated by material thinner than PART_THIN_MM go to different stencils if possible
    (each stencil then sees that material with only one of its sides opened: it is held by the whole
    area the other stencil paints);
  - two pieces on either side of a seam go to different stencils if possible.
A seam between pieces of different stencils is shared between them (each paints up to its middle).
A seam with the same stencil on both sides (an island ring cut once, or a colouring conflict) stays
material in that stencil, a tab `seam_mm` wide, and another stencil paints it through a small window.
No seam is a visible bridge: what a stencil leaves unpainted at a seam, another one paints.
Every stencil goes `overlap_mm` past its edges into the openings of the others (painted twice
there), so that a small registration error leaves no gap; the seam bands are widened by twice the
overlap so that the tabs stay `seam_mm` wide.

Relaxed (option of each layer, "finer details", 4th value of Params.layer_parts): the layer was cleaned keeping the material strips down to
RELAX_STRIP_MM and the small holes (pipeline.clean_mask), which a single stencil could not hold.
Seams are added at the free tips of those strips (_tip_seams: otherwise both sides of a strip are
the same piece of opening, joined around its tip), and a contact across such a strip weighs
STRIP_WEIGHT times more in the colouring. A strip with its sides in different stencils is held by
what the other stencil paints and stays; one with the same stencil on both sides is closed in that
stencil (the details a single stencil loses). Without a share (a single piece), the layer is cleaned
again strictly (pipeline.strict_again).

The shares are then cleaned with the material limits (the openings thinner than the minimum go to the
neighbouring stencil, the material strips too narrow are closed; inside the layer's opening only
unless relaxed).
Each stencil then gets its own manual bridges, bridges (preferably where another stencil of the layer
paints: invisible) and paths in pipeline.layer_job.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import replace

import cv2
import numpy as np

from . import pipeline as pl

PART_MAX = 3               # stencils per layer
PART_SEAM_MM = 3.0         # default width of the seams (material tab held across another stencil)
PART_OVERLAP_MM = 0.5      # default overlap of the stencils of a layer (painted twice)
PART_SPACING_MM = 80.0     # seams of the parts held from one side only, when the structural bridges are off
PART_THIN_MM = 3.0         # material thinner than this between two pieces: best in different stencils
SEAM_WEIGHT_MM = 10.0      # weight of a seam between two pieces (as that length of thin material)
STRIP_WEIGHT = 20.0        # relaxed: material narrower than the minimum strip weighs this much more
_RESTARTS = 8              # colouring: local searches from different starts (the best one kept)
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 8


def parse_layer_parts(txt: str) -> dict[int, tuple[int, float, float, bool]]:
    """`Params.layer_parts`: "3=2:3:0.5:1;4=3" -> {layer: (stencils, seam mm, overlap mm, relaxed)};
    a value left out takes its default (relaxed: off). Layers with a single stencil (or invalid
    entries) are left out."""
    out = {}
    for item in str(txt or "").split(";"):
        k, _, v = item.partition("=")
        vals = v.split(":")
        try:
            layer, n = int(k), int(vals[0])
            seam = float(vals[1]) if len(vals) > 1 and vals[1].strip() else PART_SEAM_MM
            ov = float(vals[2]) if len(vals) > 2 and vals[2].strip() else PART_OVERLAP_MM
        except ValueError:
            continue
        relaxed = len(vals) > 3 and vals[3].strip() == "1"
        if 1 <= layer <= 99 and 2 <= n <= PART_MAX and np.isfinite(seam) and np.isfinite(ov):
            out[layer] = (n, float(np.clip(seam, 0.5, 20.0)), float(np.clip(ov, 0.0, 5.0)), relaxed)
    return out


def _key(opening: np.ndarray, p, n: int, seam_mm: float, overlap_mm: float, relaxed: bool = False) -> bytes:
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((opening.shape, n, seam_mm, overlap_mm, relaxed, p.px_per_mm, p.min_opening_mm, p.min_strip_mm,
                   p.min_area_mm2, p.double_bridge_area_mm2, p.min_bridges, p.bridge_spacing_mm)).encode())
    h.update(np.ascontiguousarray(opening).tobytes())
    return h.digest()


def split_layer(opening: np.ndarray, p, n: int, seam_mm: float = PART_SEAM_MM,
                overlap_mm: float = PART_OVERLAP_MM, relaxed: bool = False) -> tuple[list, dict] | None:
    """Openings (uint8 0 / 255, shape of `opening`) of the `n` stencils sharing `opening` (the layer's
    opening after the merges, before any bridge), and a report {seams, pieces, conflicts (mm of thin
    material left with both sides in the same stencil), windows (seams painted by another stencil)}.
    None when the opening cannot be shared (a single piece). Their union is the opening; they overlap
    by `overlap_mm`. Kept in a small cache: the same opening is not shared again (manual bridges)."""
    if n < 2 or not (opening > 0).any():
        return None
    key = _key(opening, p, n, seam_mm, overlap_mm, relaxed)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        hit = _CACHE[key]
        return None if hit is None else ([m.copy() for m in hit[0]], dict(hit[1]))
    out = _split(opening, p, n, seam_mm, overlap_mm, relaxed)
    _CACHE[key] = out
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return None if out is None else ([m.copy() for m in out[0]], dict(out[1]))


def _seams(opening: np.ndarray, p, width_mm: float) -> tuple[np.ndarray, list]:
    """(opening without the seam bands, seams [(x1, y1, x2, y2)] in pixels): placed like the bridges,
    `width_mm` wide, at least two per island, structural ones where the material is held from one side."""
    q = replace(p, bridges=True, island_bridges=True, bridge_width_mm=width_mm, min_bridges=max(2, int(p.min_bridges)),
                bridge_max_mm=pl.SPAN_BRIDGE_MAX_MM, struct_bridges=True, struct_rigid_mm=pl.SPAN_RIGID_MM,
                bridge_spacing_mm=p.bridge_spacing_mm if p.bridge_spacing_mm > 0 else PART_SPACING_MM)
    work = opening.copy()
    seams, *_ = pl.hold_material(work, q)
    return work, [tuple(int(round(v)) for v in b[:4]) for b in seams]


def _tip_seams(opening: np.ndarray, p, width_mm: float, max_mm: float = 25.0) -> list:
    """Relaxed: seams from the free tips of the material strips narrower than the minimum strip (a
    tip not touching wider material), across the opening ahead of it to the next material: without
    them both sides of a strip are often the same piece of opening (joined around its tip) and the
    strip cannot have its sides in different stencils. Rays within 60 degrees of the strip's axis,
    the shortest crossing kept. Returns [(x1, y1, x2, y2)] pixels."""
    ppm = p.px_per_mm
    r_close = p.min_strip_mm * ppm / 2
    if r_close < 0.5:
        return []
    mat = (opening == 0).astype(np.uint8)
    thick = cv2.morphologyEx(mat, cv2.MORPH_OPEN, pl.disk(r_close)) > 0
    thin = (mat > 0) & ~thick
    n, lab, st, _c = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    near_thick = cv2.dilate(thick.astype(np.uint8), pl.disk(2)) > 0
    H, W = mat.shape
    steps = np.arange(1, int(max_mm * ppm))
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < 3 or max(w, h) < 2 * r_close:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == k)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float64)
        c = pts.mean(0)
        u, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
        axis = vt[0]
        proj = (pts - c) @ axis
        for sign, i in ((-1.0, int(np.argmin(proj))), (1.0, int(np.argmax(proj)))):
            tx, ty = pts[i]
            if near_thick[int(ty), int(tx)]:
                continue                 # attached to wider material at this end
            out_dir = axis * sign
            best = None
            for ang in np.radians(np.arange(-60, 61, 10)):
                ca, sa = np.cos(ang), np.sin(ang)
                d = np.array([out_dir[0] * ca - out_dir[1] * sa, out_dir[0] * sa + out_dir[1] * ca])
                px = np.rint(tx + d[0] * steps).astype(int)
                py = np.rint(ty + d[1] * steps).astype(int)
                ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                if not ok.all():
                    px, py = px[ok], py[ok]
                if len(px) == 0:
                    continue
                m = mat[py, px] > 0
                lab_here = lab[py, px]
                # leave the strip, cross the opening, stop at the first material that is not the strip
                op_at = np.flatnonzero(~m)
                if len(op_at) == 0:
                    continue
                j0 = op_at[0]
                hit = np.flatnonzero(m[j0:] & (lab_here[j0:] != k))
                if len(hit) == 0:
                    continue
                j = j0 + hit[0]
                if best is None or j < best[0]:
                    best = (j, px[j], py[j])
            if best is not None:
                out.append((int(round(tx)), int(round(ty)), int(best[1]), int(best[2])))
    return out


def _graph(op: np.ndarray, plab: np.ndarray, n_p: int, seam_lab: np.ndarray, n_s: int, ppm: float,
           strip_px: float = 0.0):
    """(edges {(a, b): weight}, the thin-material ones alone, nearest piece of every pixel, pieces
    touching each seam): pieces separated by thin material (weight = length of the contact, px) or
    by a seam (SEAM_WEIGHT_MM). `strip_px` > 0 (relaxed): a contact across material narrower than
    twice it weighs STRIP_WEIGHT times more (kept only with its sides in different stencils)."""
    src = np.where(plab > 0, 0, 255).astype(np.uint8)
    dist, idx = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(src == 0)
    lut = np.zeros(int(idx.max()) + 1, np.int32)
    lut[1:len(zy) + 1] = plab[zy, zx]
    near = lut[idx]
    edges: dict = {}
    half = PART_THIN_MM * ppm / 2
    mat = ~op & (dist < half)
    for s1, s2 in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                   ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        a, b = near[s1], near[s2]
        m = (a != b) & (a > 0) & (b > 0) & mat[s1] & mat[s2]
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]).astype(np.int64), np.maximum(a[m], b[m]).astype(np.int64)
        w = np.where(dist[s1][m] < strip_px, STRIP_WEIGHT, 1.0) if strip_px > 0 else None
        codes, inv = np.unique(lo * (n_p + 1) + hi, return_inverse=True)
        cnt = np.bincount(inv.ravel(), weights=w)
        for c, k in zip(codes.tolist(), cnt.tolist()):
            e = (c // (n_p + 1), c % (n_p + 1))
            edges[e] = edges.get(e, 0.0) + float(k)
    thin = dict(edges)
    touch = []
    if n_s:
        grown = cv2.dilate(seam_lab.astype(np.float32), pl._K8, iterations=2).astype(np.int32)
        sel = (grown > 0) & (plab > 0)
        pairs = np.unique(grown[sel].astype(np.int64) * (n_p + 1) + plab[sel])
        touch = [set() for _ in range(n_s + 1)]
        for c in pairs.tolist():
            touch[c // (n_p + 1)].add(c % (n_p + 1))
        w = SEAM_WEIGHT_MM * ppm
        for s in range(1, n_s + 1):
            ps = sorted(touch[s])
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    e = (ps[i], ps[j])
                    edges[e] = edges.get(e, 0.0) + w
    return edges, thin, near, touch


def colour_pieces(n_p: int, edges: dict, areas: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Stencil (0..k-1) of each piece 1..n_p (index 0 unused): fewest weight of edges with the same
    stencil on both ends (local search from several starts), ties broken towards the stencil with
    the least area so far (the stencils share the cutting)."""
    adj = [[] for _ in range(n_p + 1)]
    for (a, b), w in edges.items():
        adj[a].append((b, w))
        adj[b].append((a, w))
    strength = np.array([sum(w for _, w in adj[v]) for v in range(n_p + 1)])
    rng = np.random.default_rng(seed)
    best, best_cost = None, None
    for r in range(_RESTARTS):
        col = np.full(n_p + 1, -1, np.int64)
        load = np.zeros(k)
        order = list(np.argsort(-strength[1:]) + 1) if r == 0 else list(rng.permutation(np.arange(1, n_p + 1)))
        for v in order:              # greedy start: best stencil given the pieces already placed
            cost = np.zeros(k)
            for u, w in adj[v]:
                if col[u] >= 0:
                    cost[col[u]] += w
            c = int(np.lexsort((load, cost))[0])
            col[v] = c
            load[c] += areas[v]
        for _ in range(100):         # moves while one lowers the conflicts (or the imbalance at equal conflicts)
            moved = False
            for v in order:
                cost = np.zeros(k)
                for u, w in adj[v]:
                    cost[col[u]] += w
                cur = col[v]
                load[cur] -= areas[v]
                c = int(np.lexsort((load, cost))[0])
                if cost[c] < cost[cur] or (cost[c] == cost[cur] and load[c] + areas[v] < load[cur]):
                    col[v] = c
                    moved = True
                else:
                    c = cur
                load[c] += areas[v]
            if not moved:
                break
        conf = sum(w for (a, b), w in edges.items() if col[a] == col[b])
        cost_r = (conf, float(load.max() - load.min()))
        if best_cost is None or cost_r < best_cost:
            best, best_cost = col.copy(), cost_r
    best[0] = 0
    return best


def _split(opening: np.ndarray, p, n: int, seam_mm: float, overlap_mm: float,
           relaxed: bool = False) -> tuple[list, dict] | None:
    pl.check_cancel()
    ppm = p.px_per_mm
    op = opening > 0
    work, seams = _seams(opening, p, seam_mm + 2 * overlap_mm)
    if relaxed:                          # the strips kept narrower than the minimum: seams at their tips
        bwt = max(1, int(round((seam_mm + 2 * overlap_mm) * ppm)))
        for t in _tip_seams(work, p, seam_mm + 2 * overlap_mm):
            cv2.line(work, t[:2], t[2:], 0, thickness=bwt)
            seams.append(t)
    pl.check_cancel()
    n_p, plab = cv2.connectedComponents((work > 0).astype(np.uint8), connectivity=8)
    n_p -= 1
    if n_p < 2:
        return None
    # each seam band on its own (a band drawn later overwrites an earlier one where they cross)
    bw = max(1, int(round((seam_mm + 2 * overlap_mm) * ppm)))
    seam_lab = np.zeros(op.shape, np.int32)
    for i, (x1, y1, x2, y2) in enumerate(seams):
        cv2.line(seam_lab, (x1, y1), (x2, y2), i + 1, thickness=bw)
    band = op & (work == 0)
    seam_lab[~band] = 0
    r_close = p.min_strip_mm * ppm / 2
    edges, thin, near, touch = _graph(op, plab, n_p, seam_lab, len(seams), ppm, r_close if relaxed else 0.0)
    pl.check_cancel()
    areas = np.bincount(plab.ravel(), minlength=n_p + 1).astype(np.float64)
    col = colour_pieces(n_p, edges, areas, n)
    # stencil of every opening pixel: its piece's; a seam band: the nearest piece's when the seam
    # separates two stencils, else (same stencil all around) another stencil paints it (window)
    owner = np.full(op.shape, -1, np.int16)
    owner[plab > 0] = col[plab[plab > 0]]
    rest = band
    owner[rest] = col[near[rest]]
    load = np.bincount(col[1:], weights=areas[1:], minlength=n)
    windows = 0
    for s in range(1, len(seams) + 1):
        cs = {int(col[v]) for v in touch[s]} if touch else set()
        if len(cs) == 1:
            c = next(iter(cs))
            other = min((x for x in range(n) if x != c), key=lambda x: load[x])
            owner[seam_lab == s] = other
            windows += 1
    owner[op & (owner < 0)] = 0
    pl.check_cancel()
    # overlap, then the material limits of each stencil (inside the layer's opening only)
    r_ov = overlap_mm * ppm
    r_open = p.min_opening_mm * ppm / 2
    parts = []
    for c in range(n):
        m = np.where(owner == c, np.uint8(255), np.uint8(0))
        if r_ov >= 0.5:
            m = cv2.dilate(m, pl.disk(r_ov)) & opening
        if r_open >= 0.5:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, pl.disk(r_open))
        if r_close >= 0.5:
            # relaxed: the layer's opening kept the strips narrower than the minimum; a stencil
            # with openings on both sides of one closes it (painted, as a single stencil would)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, pl.disk(r_close))
            if not relaxed:
                m &= opening
        parts.append(m)
    # what no stencil paints any more (pieces thinner than the minimum opening): to its own stencil
    left = op & ~np.logical_or.reduce([m > 0 for m in parts])
    for c in range(n):
        parts[c][left & (owner == c)] = 255
    conf_px = sum(w for (a, b), w in thin.items() if col[a] == col[b])
    parts = [m for m in parts if m.any()]
    if len(parts) < 2:
        return None
    report = dict(seams=len(seams), pieces=int(n_p), windows=windows,
                  conflicts_mm=round(float(conf_px) / ppm, 1), left_mm2=round(float(left.sum()) / ppm ** 2, 1))
    return parts, report
