"""Stencil cut into overlapping pieces (split_mode "assembled"): seams that follow the material of
each layer, material that would fall, registration holes and the cut of each piece.

The grid of pieces is the same for every layer (pipeline.piece_plan: rows x cols pieces of at most
`max_mm`, overlapping by `split_overlap_mm`); each layer gets its own seams, searched on its openings.
A seam is the middle line of the strip two neighbouring pieces share: the edges of the two pieces
run half the overlap on each side of it. Rows first (horizontal seams across the whole width), then
the seams between the pieces of each row (from the top edge of the row to its bottom edge).

The edges of the pieces are the lines actually cut: a seam is searched (minimal cost path on a grid
of CELL_MM, at most 45 degrees from its direction) so that both edges stay in the material, away from
the openings (min_strip_mm) and from the registration marks; where an opening must be crossed, it
is crossed where it is narrowest. Each seam stays in a corridor around its place in the plan, so
that no piece exceeds the largest piece. Material that no piece holds any more once cut (held only
across a seam) is searched, the seams are searched again away from it, and what still falls is
reported (to be held with a manual bridge).

Piece by piece (split_mode "pieces"): the pieces are laid and sprayed one after the other. Every
opening belongs to one piece, the one on its side of the seam; past its seams a piece goes on in
solid material for split_margin_mm (it masks the neighbouring part), so the strip two pieces share
is twice that margin. The seam itself is what divides the openings: it is searched away from them
(an opening it crosses is painted in two passes). With split_whole_sheet (and a material sheet
format), the solid margin is not cut: each piece is its whole material sheet (stock_place), in which
only its own openings and marks are cut (whole_sheets). Each piece has its own registration crosses,
at the same places for every layer (piece_crosses), measured from the support. A piece of a layer
that paints nothing (no opening on its side of the seams) is neither cut nor laid.

Seams moved by hand (Params.split_guides): points a seam of a layer must go through, drawn on the
layer view and stored, like the manual bridges, in fractions of the source image with what the layer
paints (they follow the crop and the layout, and their layer when layers are added or removed). The
search is forced through each point, kept inside the corridor of the seam (a piece never exceeds
the largest piece): a point beyond it is moved to its edge ("clipped").

The seams of a layer are kept on the layer (Layer.split) with the plan, the opening and the guides
they were made for: changing only the cutting settings, the manual bridges or the guides of another
layer, does not search them again.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

from . import pipeline as pl
from .cancel import check_cancel

SPLIT_FORMAT = 3        # LayerSplit made by an older version (different fields): made again
CELL_MM = 0.5           # grid of the seam search
CORRIDOR_MAX_MM = 60.0  # a seam moves at most this far from its place in the plan
DIAG_COST = 0.02        # a seam step sideways (keeps straight seams where nothing is in the way)
DRIFT_COST = 1e-4       # per cell away from the place in the plan, per step (only breaks ties)
MARK_COST = 20.0        # an edge across a registration mark (kept whole in one piece)
BRICK_MM = 10.0         # seams of two rows kept this far apart (plus the overlap) where they meet
BRICK_COST = 0.3
LOST_COST = 3.0         # around material that fell: the seams are searched again away from it
LOST_MIN_MM2 = 2.0      # smaller bits are ignored (slivers along an edge)
LOST_TRIES = 2
HOLE_D_MM = 3.0         # registration holes, cut in both pieces where they overlap
HOLE_END_MM = 8.0       # kept this far from the ends of a seam (and from the crossing seams)
OPEN_COST = 6.0         # "pieces": the seam across an opening (painted in two passes)
CROSS_GRID_MM = 1.0     # grid of the search for the crosses of each piece
GUIDE_COST = 1e5        # a seam step away from a point it must go through
_GUIDE_ID = re.compile(r"^g\d{1,6}$")
_SEAM_ID = re.compile(r"^(h\d{1,2}|v\d{1,2}\.\d{1,2})$")


@dataclass
class Seam:
    axis: str            # "h": between two rows, across the whole width; "v": between two pieces of a row
    row: int             # "h": row above it (0 = between rows A and B); "v": its row
    col: int             # "v": column on its left (0 = between columns 1 and 2); "h": -1
    t0: float            # first sample along the seam (mm): x for "h", y for "v"
    step: float          # sampling step (mm)
    pos: np.ndarray      # position across the seam at each sample (mm, float32): y for "h", x for "v"

    def at(self, t) -> np.ndarray:
        """Position across the seam at `t` (mm along it), constant beyond its ends."""
        u = (np.asarray(t, np.float64) - self.t0) / self.step
        return np.interp(u, np.arange(len(self.pos)), self.pos.astype(np.float64))

    def points(self, off: float = 0.0) -> np.ndarray:
        """(N, 2) sheet mm of the seam shifted by `off` across it (an edge of a piece)."""
        t = self.t0 + self.step * np.arange(len(self.pos))
        q = self.pos.astype(np.float64) + off
        return np.stack([t, q], 1) if self.axis == "h" else np.stack([q, t], 1)


@dataclass
class LayerSplit:
    key: tuple           # plan and settings it was made for (see _key)
    src: object          # the opening it was made from (same object while the layer is unchanged)
    rows: int
    cols: int
    half: float          # half the overlap (mm): the edges run this far on each side of a seam
    sheet: tuple         # (width, height) mm of the sheet raster
    seams: list          # Seam
    pieces: list         # (label, x0, y0, x1, y1): bounding box of each piece, sheet mm
    holes: list          # registration holes (x, y, r), sheet mm
    lost: list           # material no piece holds any more: (x, y, r), sheet mm
    lost_shapes: list = None   # outlines of that material ((N, 2) sheet mm), for the layer view
    lost_mm2: float = 0.0      # its area
    mode: str = "assembled"    # "assembled" | "pieces" (Params.split_mode)
    empty: list = None         # "pieces": labels of the pieces that paint nothing in this layer
    crossings: int = 0         # "pieces": openings the seams cut through
    guides: list = None        # points moved by hand: (id, state, x, y) sheet mm as used; state "ok",
                               # "clipped" (moved to the edge of the corridor) or "seam" (no such seam)
    format: int = SPLIT_FORMAT


def plan_of(res) -> "pl.PiecePlan | None":
    """Plan of the pieces of a result, None when the stencil is cut in one piece (it fits, the
    "one piece" mode is chosen, or the pieces would be too small for the overlap)."""
    p = res.params
    if getattr(p, "split_mode", "none") not in ("assembled", "pieces"):
        return None
    plan = pl.piece_plan(p, *res.sheet_mm)
    return plan if plan is not None and plan.count > 1 else None


def parse_guides(txt: str) -> list[dict]:
    """Valid entries of a `split_guides` JSON text, in canonical form: {"id": "g1", "layer": 2,
    "kind": "color", "ref": "#a0b0c0", "seam": "h0" | "v<row>.<col>", "pt": [u, v]} (point in
    fractions of the source image; layer, kind and ref as for the manual bridges)."""
    try:
        data = json.loads(txt) if txt else []
    except ValueError:
        return []
    out, seen = [], set()
    for g in data if isinstance(data, list) else []:
        if not isinstance(g, dict):
            continue
        gid, kind, ref, seam = str(g.get("id", "")), g.get("kind"), str(g.get("ref") or ""), str(g.get("seam", ""))
        if not _GUIDE_ID.match(gid) or gid in seen or kind not in pl.MANUAL_KINDS or not _SEAM_ID.match(seam):
            continue
        try:
            layer = 0 if kind == "primer" else int(g.get("layer"))
            pt = [float(v) for v in g.get("pt")]
        except (TypeError, ValueError):
            continue
        if len(pt) != 2 or not all(math.isfinite(v) for v in pt):
            continue
        if kind == "outline":
            ok = bool(re.match(r"^[A-Z]$", ref))
        elif kind == "primer":
            ok, ref = True, pl.PRIMER_REF
        else:
            ref = pl._hex(ref, "")
            ok = bool(ref)
        if not ok:
            continue
        seen.add(gid)
        out.append({"id": gid, "layer": layer, "kind": kind, "ref": ref, "seam": seam,
                    "pt": [round(float(np.clip(v, -2.0, 3.0)), 6) for v in pt]})
    return out


def _layer_ref(res, L) -> tuple | None:
    """(kind, ref) of what a layer paints, as stored with a guide (see static/index.html layerRef)."""
    if L.kind == "primer":
        return "primer", pl.PRIMER_REF
    if L.kind != "outline":
        return ("color", res.prepared.palette[L.tone]) if L.tone is not None else None
    return ("line", L.color) if L.sources else ("outline", L.group or "A")


def layer_guides(res, L) -> list[tuple]:
    """Guides of a layer: [(id, seam, x, y)] sheet mm. None without a source map (result saved
    before it existed)."""
    guides = parse_guides(getattr(res.params, "split_guides", ""))
    if not guides or not getattr(res, "src_map", ()):
        return []
    refs = [(M.index, *r) for M in res.layers if (r := _layer_ref(res, M)) is not None]
    mine = pl.assign_manual(guides, refs).get(L.index, [])
    (sx0, sy0, sx1, sy1), (sw, sh) = res.src_map
    X0, Y0 = res.img_off_px
    H, W = res.prepared.labels.shape
    fx, fy = W / max(1e-9, sx1 - sx0), H / max(1e-9, sy1 - sy0)
    ppm = res.params.px_per_mm
    return [(g["id"], g["seam"], (X0 + (g["pt"][0] * sw - sx0) * fx) / ppm, (Y0 + (g["pt"][1] * sh - sy0) * fy) / ppm)
            for g in mine]


def _shapes(res, L) -> list:
    return pl.registration_shapes(res, L.index, getattr(L, "part", 0))[0]


def _key(res, plan, shapes, guides=()) -> tuple:
    p = res.params
    marks = tuple((s["type"], tuple((round(x, 2), round(y, 2)) for x, y in s["pts"])) if s["type"] == "poly"
                  else (s["type"], round(s["cx"], 2), round(s["cy"], 2), round(s["r"], 2)) for s in shapes)
    return (SPLIT_FORMAT, p.split_mode, plan.rows, plan.cols, round(plan.overlap, 3), tuple(round(v, 3) for v in plan.piece_mm),
            tuple(round(v, 3) if math.isfinite(v) else -1 for v in plan.max_mm), p.px_per_mm,
            round(p.min_strip_mm, 3), marks, tuple((g, s, round(x, 2), round(y, 2)) for g, s, x, y in guides))


def layer_split(res, L, plan=None) -> LayerSplit | None:
    """Seams of a layer for the plan of `res` (made once, then kept on the layer). None: one piece."""
    plan = plan if plan is not None else plan_of(res)
    if plan is None:
        return None
    shapes = _shapes(res, L)
    guides = layer_guides(res, L)
    key = _key(res, plan, shapes, guides)
    s = getattr(L, "split", None)
    if (isinstance(s, LayerSplit) and getattr(s, "format", 0) == SPLIT_FORMAT and s.key == key
            and s.src is L.opening):
        return s
    L.split = _make(res, L, plan, key, shapes, guides)
    return L.split


# ---------------------------------------------------------------- seam search

def _coarse(op: np.ndarray, f: int) -> np.ndarray:
    """Share of opening in each cell of f x f pixels (float32)."""
    Hp, Wp = op.shape
    hc, wc = -(-Hp // f), -(-Wp // f)
    pad = np.zeros((hc * f, wc * f), np.uint8)
    pad[:Hp, :Wp] = op > 0
    return pad.reshape(hc, f, wc, f).mean(axis=(1, 3), dtype=np.float32)


def _marks_grid(shapes: list, shape: tuple, cell: float, grow_mm: float) -> np.ndarray:
    """Registration marks drawn on the grid of the search (cells), grown by `grow_mm`."""
    m = np.zeros(shape, np.uint8)
    for s in shapes:
        if s["type"] == "poly":
            pts = np.round(np.asarray(s["pts"], np.float64) / cell - 0.5).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        else:
            cv2.circle(m, (int(round(s["cx"] / cell - 0.5)), int(round(s["cy"] / cell - 0.5))),
                       int(math.ceil(s["r"] / cell)), 1, -1)
    if m.any() and grow_mm > 0:
        m = cv2.dilate(m, pl.disk(grow_mm / cell))
    return m > 0


def _edge_cost(frac: np.ndarray, marks: np.ndarray, cell: float, clear_mm: float) -> np.ndarray:
    """Cost of a piece edge in each cell: across an opening (more where the cell is wholly open),
    in the material closer than `clear_mm` to an opening (a thin strip along the edge), across a
    registration mark."""
    occ = frac > 0
    dist = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 3) * cell
    e = np.where(occ, 1.0 + frac, 0.5 * np.clip((clear_mm - dist) / clear_mm, 0, 1)).astype(np.float32)
    e[marks] = MARK_COST
    return e


def _pair_cost(e: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Cost of a seam centre in each cell: its two edges, k cells on each side across the seam
    (`axis` 1: columns, a vertical seam; 0: rows, a horizontal seam). Edges off the sheet: forbidden."""
    if k == 0:
        return 2 * e
    big = np.float32(1e6)
    if axis == 1:
        E = np.pad(e, ((0, 0), (k, k)), constant_values=big)
        return E[:, :e.shape[1]] + E[:, 2 * k:]
    E = np.pad(e, ((k, k), (0, 0)), constant_values=big)
    return E[:e.shape[0]] + E[2 * k:]


def _dp(cost: np.ndarray, nominal: float) -> np.ndarray:
    """Minimal path through `cost` (n steps along the seam x m cells across), one cell sideways at
    most per step. Returns the cell across at each step."""
    n, m = cost.shape
    idx = np.arange(m, dtype=np.float32)
    drift = DRIFT_COST * np.abs(idx - nominal)
    acc = cost[0] + drift
    back = np.zeros((n, m), np.int8)
    inf = np.array([np.inf], np.float32)
    for i in range(1, n):
        left = np.concatenate((inf, acc[:-1])) + DIAG_COST      # from the cell on the left
        right = np.concatenate((acc[1:], inf)) + DIAG_COST      # from the cell on the right
        best = np.minimum(np.minimum(left, acc), right)
        back[i] = np.where(best == acc, 0, np.where(best == left, -1, 1))
        acc = best + cost[i] + drift
    j = int(np.argmin(acc))
    path = np.empty(n, np.int32)
    for i in range(n - 1, -1, -1):
        path[i] = j
        j += int(back[i, j])
    return path


def _smooth(pos: np.ndarray, cells: int) -> np.ndarray:
    """Staircase of the grid smoothed (moving average over about 2 mm)."""
    r = min(cells, (len(pos) - 1) // 2)
    if r < 1:
        return pos
    k = np.ones(2 * r + 1, np.float32) / (2 * r + 1)
    return np.convolve(np.pad(pos, r, mode="edge"), k, mode="valid").astype(np.float32)


def _corridor(piece: float, limit: float, ov: float, cell: float) -> float:
    """How far a seam may move from its place in the plan (mm) without making a piece larger than
    the limit (the seams on both sides of a piece move), nor its two neighbours meet."""
    c = (limit - piece) / 2 - cell if math.isfinite(limit) else math.inf
    c = min(c, (piece - 2 * ov - pl.PIECE_MIN_MM) / 2, CORRIDOR_MAX_MM)
    return max(0.0, c)


def _force(sub: np.ndarray, guides: list, i0: int, j0: int, cell: float, along_x: bool, states: list) -> np.ndarray:
    """`sub` (steps along the seam x cells across, first cell (i0, j0)) with the seam forced
    through each guide [(id, x, y)] (kept inside the corridor: "clipped" otherwise)."""
    if not guides:
        return sub
    sub = sub.copy()
    n, m = sub.shape
    for gid, x, y in guides:
        t, q = (x, y) if along_x else (y, x)
        i, j = int(round(t / cell - 0.5)) - i0, int(round(q / cell - 0.5)) - j0
        if not 0 <= i < n:
            states.append((gid, "seam", x, y))
            continue
        jc = min(max(j, 0), m - 1)
        sub[i] += GUIDE_COST
        sub[i, jc] -= GUIDE_COST
        u, v = (i + i0 + 0.5) * cell, (jc + j0 + 0.5) * cell
        states.append((gid, "ok" if jc == j else "clipped", *((u, v) if along_x else (v, u))))
    return sub


def _search(e: np.ndarray, plan, W: float, H: float, cell: float, centre: bool = False,
            guides: dict | None = None, states: list | None = None) -> list:
    """Seams of one layer on the edge cost `e` (cells): horizontal ones, then those of each row.
    `centre`: `e` is the cost of the seam itself (pieces mode), not of the two edges. `guides`:
    {seam id: [(id, x, y)]} points the seams go through; their states are added to `states`."""
    guides = guides or {}
    states = states if states is not None else []
    rows, cols, ov = plan.rows, plan.cols, plan.overlap
    h = ov / 2
    k = int(round(h / cell))
    pair = (lambda e, axis: e) if centre else (lambda e, axis: _pair_cost(e, k, axis))
    pw, ph = plan.piece_mm
    mw, mh = plan.max_mm
    hc, wc = e.shape
    seams = []
    sm = max(1, int(round(1.0 / cell)))
    # horizontal seams, across the whole width
    if rows > 1:
        C = pair(e, 0).T                             # steps along x, cells across = y
        c = _corridor(ph, mh, ov, cell)
        for r in range(rows - 1):
            check_cancel()
            y = (r + 1) * (ph - ov) + h
            j0 = max(k, int(math.floor((y - c) / cell)))
            j1 = max(j0, min(hc - 1 - k, int(math.ceil((y + c) / cell))))
            sub = _force(C[:, j0:j1 + 1], guides.get(f"h{r}", []), 0, j0, cell, True, states)
            path = _dp(sub, y / cell - 0.5 - j0)
            pos = _smooth(((path + j0 + 0.5) * cell).astype(np.float32), sm)
            seams.append(Seam("h", r, -1, 0.5 * cell, cell, pos))
    hs = seams[:]
    # seams between the pieces of each row: from the top edge of the row to its bottom edge
    if cols > 1:
        C = pair(e, 1)
        c = _corridor(pw, mw, ov, cell)
        prev = []                                    # x where the seams of the row above end
        for r in range(rows):
            top = 0.0 if r == 0 else max(0.0, float(hs[r - 1].pos.min()) - h)
            bot = H if r == rows - 1 else min(H, float(hs[r].pos.max()) + h)
            i0, i1 = max(0, int(math.floor(top / cell))), min(hc, int(math.ceil(bot / cell)))
            here = []
            for j in range(cols - 1):
                check_cancel()
                x = (j + 1) * (pw - ov) + h
                j0 = max(k, int(math.floor((x - c) / cell)))
                j1 = max(j0, min(wc - 1 - k, int(math.ceil((x + c) / cell))))
                sub = C[i0:i1, j0:j1 + 1].copy()
                if prev and r > 0:
                    # brick bond: away from where the seams of the row above end (no four pieces at one corner)
                    band = min(len(sub), int(math.ceil((2 * h + BRICK_MM) / cell)))
                    xs = (np.arange(j0, j1 + 1) + 0.5) * cell
                    near = np.zeros(len(xs), bool)
                    for xp in prev:
                        near |= np.abs(xs - xp) < h + BRICK_MM
                    sub[:band, near] += BRICK_COST
                sub = _force(sub, guides.get(f"v{r}.{j}", []), i0, j0, cell, False, states)
                path = _dp(sub, x / cell - 0.5 - j0)
                pos = _smooth(((path + j0 + 0.5) * cell).astype(np.float32), sm)
                s = Seam("v", r, j, (i0 + 0.5) * cell, cell, pos)
                seams.append(s)
                here.append(float(pos[-1]))
            prev = here
    return seams


# ---------------------------------------------------------------- pieces

def _bounds(sp: LayerSplit) -> tuple[list, dict]:
    """Seams by place: horizontal ones by row, vertical ones by (row, col)."""
    hs = sorted((s for s in sp.seams if s.axis == "h"), key=lambda s: s.row)
    vs = {(s.row, s.col): s for s in sp.seams if s.axis == "v"}
    return hs, vs


def piece_boxes(sp: LayerSplit) -> list:
    """(label, x0, y0, x1, y1) of each piece, sheet mm (row letter + column number)."""
    hs, vs = _bounds(sp)
    W, H = sp.sheet
    h = sp.half
    out = []
    for r in range(sp.rows):
        y0 = 0.0 if r == 0 else max(0.0, float(hs[r - 1].pos.min()) - h)
        y1 = H if r == sp.rows - 1 else min(H, float(hs[r].pos.max()) + h)
        for c in range(sp.cols):
            x0 = 0.0 if c == 0 else max(0.0, float(vs[(r, c - 1)].pos.min()) - h)
            x1 = W if c == sp.cols - 1 else min(W, float(vs[(r, c)].pos.max()) + h)
            out.append((f"{chr(65 + r)}{c + 1}", x0, y0, x1, y1))
    return out


def _between(sp: LayerSplit, hs: list, vs: dict, r: int, c: int, xs: np.ndarray, ys: np.ndarray,
            h: float) -> np.ndarray:
    """Points (ys x xs grid, sheet mm) between the seams around piece (r, c), widened by `h`."""
    m = np.ones((len(ys), len(xs)), bool)
    if r > 0:
        m &= ys[:, None] >= (hs[r - 1].at(xs) - h)[None, :]
    if r < sp.rows - 1:
        m &= ys[:, None] < (hs[r].at(xs) + h)[None, :]
    if c > 0:
        m &= xs[None, :] >= (vs[(r, c - 1)].at(ys) - h)[:, None]
    if c < sp.cols - 1:
        m &= xs[None, :] < (vs[(r, c)].at(ys) + h)[:, None]
    return m


def piece_masks(sp: LayerSplit, ppm: float, shape: tuple, own: bool = False):
    """For each piece: (label, (x0, y0, x1, y1) pixel box, bool mask of the box[, own part]). A
    pixel belongs to a piece when its centre lies between the edges of the piece; `own`: also the
    part of the piece between its seams (the openings it paints in the pieces mode)."""
    hs, vs = _bounds(sp)
    Hp, Wp = shape
    for label, bx0, by0, bx1, by1 in piece_boxes(sp):
        r, c = ord(label[0]) - 65, int(label[1:]) - 1
        x0, y0 = max(0, int(math.floor(bx0 * ppm))), max(0, int(math.floor(by0 * ppm)))
        x1, y1 = min(Wp, int(math.ceil(bx1 * ppm))), min(Hp, int(math.ceil(by1 * ppm)))
        if x1 <= x0 or y1 <= y0:
            continue
        xs = (np.arange(x0, x1) + 0.5) / ppm
        ys = (np.arange(y0, y1) + 0.5) / ppm
        m = _between(sp, hs, vs, r, c, xs, ys, sp.half)
        if own:
            yield label, (x0, y0, x1, y1), m, _between(sp, hs, vs, r, c, xs, ys, 0.0)
        else:
            yield label, (x0, y0, x1, y1), m


def _lost(material: np.ndarray, held0: np.ndarray, sp: LayerSplit, ppm: float) -> np.ndarray:
    """Material held in the whole stencil that no piece holds once cut (each piece keeps its
    largest part of material), bits larger than LOST_MIN_MM2 (bool mask, sheet pixels): stored
    on `sp` ((x, y, r) of each bit, its outline, the area)."""
    if sp.mode == "pieces":
        # each piece is laid alone: what falls from a piece is lost on its own part, whatever the
        # others hold; past its seams the piece is solid (that keeps the material crossing them)
        lost = np.zeros(material.shape, np.uint8)
        for _label, (x0, y0, x1, y1), m, own in piece_masks(sp, ppm, material.shape, own=True):
            check_cancel()
            mat = (m & (material[y0:y1, x0:x1] | ~own)).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mat, connectivity=8)
            kept = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else np.zeros(m.shape, bool)
            lost[y0:y1, x0:x1] |= (held0[y0:y1, x0:x1] & own & ~kept).astype(np.uint8)
    else:
        held = np.zeros(material.shape, bool)
        for _label, (x0, y0, x1, y1), m in piece_masks(sp, ppm, material.shape):
            check_cancel()
            mat = (material[y0:y1, x0:x1] & m).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mat, connectivity=8)
            if n > 1:
                big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                held[y0:y1, x0:x1] |= lab == big
        lost = (held0 & ~held).astype(np.uint8)
    sp.lost, sp.lost_shapes, sp.lost_mm2 = [], [], 0.0
    if not lost.any():
        return lost > 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(lost, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= LOST_MIN_MM2 * ppm * ppm:
            keep[i] = True
            w, hh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            sp.lost.append((float(cen[i][0] + 0.5) / ppm, float(cen[i][1] + 0.5) / ppm,
                            float(math.hypot(w, hh) / 2 / ppm)))
            sp.lost_mm2 += float(st[i, cv2.CC_STAT_AREA]) / ppm ** 2
    mask = keep[lab]
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a = cv2.approxPolyDP(c, max(1.0, 0.4 * ppm), True)[:, 0, :]
        if len(a) >= 3:
            sp.lost_shapes.append(((a + 0.5) / ppm).astype(np.float32))
    return mask


def _holes(sp: LayerSplit, e: np.ndarray, cell: float, dist: np.ndarray, clear_mm: float) -> list:
    """Registration holes: 2 or 3 per seam on its middle line, in the material (both pieces have
    them, one over the other once assembled), away from the ends of the seam and from the seams
    crossing it. None when the overlap is too narrow to hold a hole inside both pieces."""
    r = HOLE_D_MM / 2
    if sp.half < r + 1.5:
        return []
    need = r + clear_mm
    hc, wc = e.shape
    out = []
    for s in sp.seams:
        pts = s.points()
        t = pts[:, 0] if s.axis == "h" else pts[:, 1]
        far = HOLE_END_MM + r
        ok = (t >= t[0] + far) & (t <= t[-1] - far)
        # away from the strips of the seams crossing it (the hole must be in two pieces only)
        for o in sp.seams:
            if o.axis == s.axis:
                continue
            u = pts[:, 1] if o.axis == "h" else pts[:, 0]           # position across `o`
            v = pts[:, 0] if o.axis == "h" else pts[:, 1]           # position along `o`
            end = o.t0 + o.step * (len(o.pos) - 1)
            along = (v >= o.t0 - far) & (v <= end + far)
            ok &= ~(along & (np.abs(u - o.at(v)) <= sp.half + far))
        lo, hi = (float(t[ok].min()), float(t[ok].max())) if ok.any() else (0.0, 0.0)
        ci = np.clip((pts[:, 1] / cell).astype(int), 0, hc - 1)
        cj = np.clip((pts[:, 0] / cell).astype(int), 0, wc - 1)
        ok &= (dist[ci, cj] >= need) & (e[ci, cj] < 1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        n = 2 if hi - lo < 250 else 3
        span = hi - lo
        chosen = []
        for q in range(n):
            target = lo + span * (q + 0.5) / n
            cand = idx[np.abs(t[idx] - target) <= span / (2 * n)]
            cand = [i for i in cand if all(abs(t[i] - t[j]) > 4 * r for j in chosen)]
            if cand:
                chosen.append(min(cand, key=lambda i: abs(t[i] - target)))
        out += [(float(pts[i, 0]), float(pts[i, 1]), r) for i in sorted(chosen)]
    return out


def _crossings(sp: LayerSplit, occ: np.ndarray, cell: float) -> int:
    """Openings (connected parts of the grid of the search) that the seams run through."""
    hc, wc = occ.shape
    _n, lab = cv2.connectedComponents(occ.astype(np.uint8), connectivity=8)
    hit = set()
    for s in sp.seams:
        pts = s.points()
        v = lab[np.clip((pts[:, 1] / cell).astype(int), 0, hc - 1), np.clip((pts[:, 0] / cell).astype(int), 0, wc - 1)]
        hit.update(int(x) for x in np.unique(v) if x)
    return len(hit)


def cross_shape(x: float, y: float, a: float) -> dict:
    """Registration cross window centred on (x, y), arms `a` mm long (as registration_shapes)."""
    t = max(1.0, min(a / 5, 2.5))
    half, w = a / 2, t / 2
    rel = [(-w, -half), (w, -half), (w, -w), (half, -w), (half, w), (w, w),
           (w, half), (-w, half), (-w, w), (-half, w), (-half, -w), (-w, -w)]
    return {"type": "poly", "pts": [(x + u, y + v) for u, v in rel]}


_CROSSES: dict = {}


def piece_crosses(res, plan=None) -> dict:
    """Pieces mode: registration crosses of each piece, {label: [(x, y, painted), ...]} in sheet
    mm, at the same places for every layer: two crosses near opposite corners of the piece, where
    the piece is solid in every layer (material, or past its seams), on the support, away from the
    marks of the sheet. Preferably where no layer paints, so that the pencil cross stays visible
    from the first layer to the last; otherwise `painted`: the cross is drawn again with the ruler
    (its dimensions from the support corner) once painted over. Empty dict in the other modes."""
    plan = plan if plan is not None else plan_of(res)
    if plan is None or res.params.split_mode != "pieces":
        return {}
    every = pl.stencils(res)                    # each stencil is laid (those of a layer cut into several too)
    splits = [layer_split(res, L, plan) for L in every]
    p = res.params
    a = p.reg_size_mm
    key = (tuple(id(s) for s in splits), a, tuple(round(v, 3) for v in res.sheet_rect_mm), res.support_mm)
    hit = _CROSSES.get("last")
    if hit is not None and hit[0] == key:
        return hit[2]
    g = CROSS_GRID_MM
    W, H = res.sheet_mm
    xs = np.arange(g / 2, W, g)
    ys = np.arange(g / 2, H, g)
    ppm = p.px_per_mm
    f = max(1, int(round(ppm * g)))
    # what may hold a cross: on the support (pencilled there) and on the stencil sheet (cut in the
    # piece; the sheet may be smaller than the support), away from the marks of the sheet
    ox, oy = res.sup_off_mm
    sw, sh = res.support_mm
    room = a / 2 + 2.0
    x0, x1 = max(ox, 0.0) + room, min(ox + sw, W) - room
    y0, y1 = max(oy, 0.0) + room, min(oy + sh, H) - room
    ok = ((xs[None, :] >= x0) & (xs[None, :] <= x1)) & ((ys[:, None] >= y0) & (ys[:, None] <= y1))
    marks = np.zeros(ok.shape, bool)
    for L in every:
        marks |= _marks_grid(_shapes(res, L), ok.shape, g, a / 2 + 3.0)
    ok &= ~marks
    opened = []
    for L in every:
        fr = _coarse(L.opening, f)[:len(ys), :len(xs)]
        opened.append(np.pad(fr, ((0, len(ys) - fr.shape[0]), (0, len(xs) - fr.shape[1]))) > 0)
    bare = ~np.logical_or.reduce(opened)        # no layer paints there: the pencil stays visible
    out = {}
    for lab, *_box in splits[0].pieces:
        r, c = ord(lab[0]) - 65, int(lab[1:]) - 1
        solid = ok.copy()
        for sp, occ in zip(splits, opened):
            hs, vs = _bounds(sp)
            whole = _between(sp, hs, vs, r, c, xs, ys, sp.half)
            own = _between(sp, hs, vs, r, c, xs, ys, 0.0)
            solid &= whole & (~occ | ~own)
        need = a / 2 + 1.5
        dist = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 3) * g
        dbare = cv2.distanceTransform((solid & bare).astype(np.uint8), cv2.DIST_L2, 3) * g
        bx0, by0 = min(s.pieces[r * s.cols + c][1] for s in splits), min(s.pieces[r * s.cols + c][2] for s in splits)
        bx1, by1 = max(s.pieces[r * s.cols + c][3] for s in splits), max(s.pieces[r * s.cols + c][4] for s in splits)
        diag = math.hypot(bx1 - bx0, by1 - by0)
        pts = []
        for cx, cy in ((bx0, by0), (bx1, by1)):
            found = []
            for d, painted in ((dbare, False), (dist, True)):
                cand = np.argwhere(d >= need)
                if not len(cand):
                    found.append(None)
                    continue
                py, px = ys[cand[:, 0]], xs[cand[:, 1]]
                score = np.hypot(px - cx, py - cy)
                if pts:                             # the second one away from the first
                    score = score - 0.5 * np.hypot(px - pts[0][0], py - pts[0][1])
                i = int(np.argmin(score))
                found.append((float(score[i]), (float(px[i]), float(py[i]), painted)))
            vis, any_ = found
            # a place no layer paints, unless it is much farther from the corner than a painted one
            pick = vis if vis is not None and (any_ is None or vis[0] <= any_[0] + 0.25 * diag) else any_
            if pick is not None and (not pts or math.hypot(pick[1][0] - pts[0][0], pick[1][1] - pts[0][1]) > 2 * a):
                pts.append(pick[1])
        out[lab] = pts
    _CROSSES["last"] = (key, splits, out)
    return out


def _make(res, L, plan, key, shapes, guides=()) -> LayerSplit:
    p = res.params
    ppm = p.px_per_mm
    op = L.opening
    Hp, Wp = op.shape
    W, H = Wp / ppm, Hp / ppm
    f = max(1, int(round(ppm * CELL_MM)))
    cell = f / ppm
    frac = _coarse(op, f)
    marks = _marks_grid(shapes, frac.shape, cell, 2.0)
    clear = max(p.min_strip_mm, 1.0) + cell
    pieces = p.split_mode == "pieces"
    e0 = _edge_cost(frac, marks, cell, clear)
    if pieces:          # the seam divides the openings: across one only where it cannot be avoided
        e0 = np.where(frac > 0, OPEN_COST + frac, e0).astype(np.float32)
    dist = cv2.distanceTransform((frac == 0).astype(np.uint8), cv2.DIST_L2, 3) * cell
    material = op == 0
    # material held in the whole stencil: its largest part (bits already loose are not the seams')
    n, lab = cv2.connectedComponents(material.astype(np.uint8), connectivity=8)
    if n > 1:
        areas = np.bincount(lab.ravel(), minlength=n)
        areas[0] = 0
        held0 = lab == int(np.argmax(areas))
    else:
        held0 = np.zeros(material.shape, bool)
    del lab
    base = dict(key=key, src=op, rows=plan.rows, cols=plan.cols, half=plan.overlap / 2, sheet=(W, H),
                mode=p.split_mode)
    e = e0
    best = None
    for _ in range(LOST_TRIES + 1):
        by_seam = {}
        for gid, seam, x, y in guides:
            by_seam.setdefault(seam, []).append((gid, x, y))
        states = []
        sp = LayerSplit(**base, seams=_search(e, plan, W, H, cell, pieces, by_seam, states), pieces=[], holes=[], lost=[])
        known = {g for g, *_ in states}
        sp.guides = states + [(gid, "seam", x, y) for gid, _s, x, y in guides if gid not in known]
        lost = _lost(material, held0, sp, ppm)
        if best is None or sp.lost_mm2 < best[0]:
            best = (sp.lost_mm2, sp)
        if not sp.lost:
            break
        # searched again with the edges away from where they cut what fell loose: that material
        # near the seams
        band = np.zeros(e.shape, np.uint8)
        th = max(1, int(round(2 * (sp.half + 3.0) / cell)))
        for s in sp.seams:
            cv2.polylines(band, [np.round(s.points() / cell - 0.5).astype(np.int32)], False, 1, th)
        pen = (_coarse(lost, f) > 0) & (band > 0)
        e = e + LOST_COST * cv2.dilate(pen.astype(np.uint8), pl.disk(2.0 / cell)).astype(np.float32)
        del lost
    sp = best[1]
    sp.pieces = piece_boxes(sp)
    if pieces:
        sp.empty = [lab for lab, (x0, y0, x1, y1), _m, own in piece_masks(sp, ppm, op.shape, own=True)
                    if not (own & (op[y0:y1, x0:x1] > 0)).any()]
        sp.crossings = _crossings(sp, frac > 0, cell)
        return sp           # no registration holes: each piece has its crosses
    # no registration hole in material that falls
    loose = np.zeros(e0.shape, np.uint8)
    for a in sp.lost_shapes:
        cv2.fillPoly(loose, [np.round(a / cell - 0.5).astype(np.int32)], 1)
    if loose.any():
        loose = cv2.dilate(loose, pl.disk(2.0 / cell))
    sp.holes = _holes(sp, np.where(loose > 0, np.float32(MARK_COST), e0), cell, dist, clear)
    return sp


# ---------------------------------------------------------------- browser and export

def whole_sheets(res, sp: LayerSplit | None) -> dict:
    """Pieces left a whole material sheet (pipeline.whole_sheet): {label: (x0, y0, x1, y1) of the
    sheet, stencil sheet mm}, placed as stock_place puts it around the piece (it may go past the
    stencil sheet). Empty otherwise; leaves out the pieces that are not cut (paint nothing) and a
    piece that fits no sheet (it keeps its cut margin)."""
    p = res.params
    if sp is None or sp.mode != "pieces" or not pl.whole_sheet(p):
        return {}
    out = {}
    for lab, x0, y0, x1, y1 in sp.pieces:
        if lab in (sp.empty or []):
            continue
        r, c = ord(lab[0]) - 65, int(lab[1:]) - 1
        st = stock_place(p, (x1 - x0, y1 - y0), r, c, sp.rows, sp.cols)
        if st is not None:
            sw, sh, dx, dy = st
            out[lab] = (x0 - dx, y0 - dy, x0 - dx + sw, y0 - dy + sh)
    return out


def piece_edges(sp: LayerSplit, sheets: dict | None = None) -> list[tuple[str, np.ndarray]]:
    """Edges of the pieces along the seams, each with the piece it bounds: (label, (N, 2) sheet mm).
    Past a seam, the edge half the overlap away belongs to the piece on the other side (it ends
    there); along a horizontal seam, each piece of the row gets the stretch between its own side
    seams (stretches of neighbours overlap where they do). Edge to edge: the seam bounds both.
    `sheets` (whole_sheets): those pieces are bounded by their whole sheet, a closed rectangle, and
    the pieces that are not cut have no edge."""
    sheets = sheets or {}
    hs, vs = _bounds(sp)
    h = sp.half
    lab = lambda r, c: f"{chr(65 + r)}{c + 1}"
    out = []
    for s in sp.seams:
        sides = ((h, 0), (-h, 1)) if h > 0 else ((0.0, 0), (0.0, 1))
        for off, k in sides:            # k = 0: the piece before the seam (left / above), 1: after
            pts = s.points(off)
            if s.axis == "v":
                out.append((lab(s.row, s.col + k), pts))
                continue
            r = s.row + k
            for c in range(sp.cols):
                x0 = -math.inf if c == 0 else vs[(r, c - 1)].pos[0 if k else -1] - h
                x1 = math.inf if c == sp.cols - 1 else vs[(r, c)].pos[0 if k else -1] + h
                part = pts[(pts[:, 0] >= x0) & (pts[:, 0] <= x1)]
                if len(part) > 1:
                    out.append((lab(r, c), part))
    drop = set(sheets) | set(sp.empty or []) if sheets else set()
    out = [(l, pts) for l, pts in out if l not in drop]
    for l, (x0, y0, x1, y1) in sheets.items():
        out.append((l, np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], float)))
    return out


def split_json(sp: LayerSplit | None, crosses: dict | None = None, sheets: dict | None = None) -> dict | None:
    """Edges of the pieces (polylines, sheet mm, with their piece; `sheets`: whole_sheets), labels,
    registration holes and lost material."""
    if sp is None:
        return None
    f = lambda v: round(float(v), 2)
    edges = []
    for label, pts in piece_edges(sp, sheets):
        if label not in (sheets or {}):
            step = max(1, int(round(2.0 / CELL_MM)))                  # about 2 mm between points
            pts = np.concatenate([pts[::step], pts[-1:]])
        edges.append({"piece": label, "pts": [[f(x), f(y)] for x, y in pts]})
    centres = []                        # middle lines (pieces mode: they divide the openings)
    for s in sp.seams:
        pts = s.points()
        step = max(1, int(round(2.0 / s.step)))
        pts = np.concatenate([pts[::step], pts[-1:]])
        centres.append({"id": f"h{s.row}" if s.axis == "h" else f"v{s.row}.{s.col}",
                        "pts": [[f(x), f(y)] for x, y in pts]})
    return {"edges": edges, "mode": sp.mode, "seams": centres, "empty": list(sp.empty or []),
            "guides": [[g, st, f(x), f(y)] for g, st, x, y in (sp.guides or [])],
            "crosses": {k: [[f(x), f(y), bool(t)] for x, y, t in v] for k, v in (crosses or {}).items()},
            "pieces": [[lab, f(x0), f(y0), f(x1), f(y1)] for lab, x0, y0, x1, y1 in sp.pieces],
            "holes": [[f(x), f(y), f(r)] for x, y, r in sp.holes],
            "lost": [[[f(x), f(y)] for x, y in a] for a in (sp.lost_shapes or [])],
            "rows": sp.rows, "cols": sp.cols, "whole": sorted(sheets or {})}


@dataclass
class PieceCut:
    label: str
    box: tuple           # (x0, y0, x1, y1) sheet mm: the piece is placed at the origin of its files
    paths: list          # closed outlines, piece mm: its edge (with the openings it cuts into) and the openings
    holes: list          # registration holes (x, y, r), piece mm
    shapes: list         # registration marks wholly inside the piece, piece mm (as registration_shapes)
    # material sheet it is cut from (stock_place): (width, height, x, y of the piece in it) mm;
    # None without a sheet format (the piece is then placed at the origin of its files)
    stock: tuple | None = None
    # the piece is its whole material sheet (whole_sheets): `box` is the sheet, whose edge is not
    # cut (`paths` holds only the openings)
    whole: bool = False

    @property
    def size(self) -> tuple:
        return (self.box[2] - self.box[0], self.box[3] - self.box[1])

    @property
    def page(self) -> tuple:
        """(width, height, x, y) of the cut file: the material sheet with the piece in its place,
        or the box of the piece."""
        return self.stock if self.stock is not None else (*self.size, 0.0, 0.0)


def stock_place(p, size: tuple, r: int, c: int, rows: int, cols: int, keep: bool = False) -> tuple | None:
    """Material sheet a piece of `size` (w, h mm) at row r / column c is cut from: turned so that the
    piece fits (long side along the long side when it fits both ways, as laid when `keep`), the piece
    placed in it as Params.split_align_x / _y say: by default against the corner of the sheet on the
    outside of the stencil (what is left is one L-shaped offcut). (sheet width, height, x, y of the
    piece in the sheet) or None (no sheet format, or the piece fits neither way). Same rule as
    stockPlace in static/index.html."""
    if not (p.stock_w_mm > 0 and p.stock_h_mm > 0):
        return None
    w, h = size
    laid, turned = (p.stock_w_mm, p.stock_h_mm), (p.stock_h_mm, p.stock_w_mm)
    ok = [s for s in (laid, turned) if w <= s[0] + pl.FIT_TOL_MM and h <= s[1] + pl.FIT_TOL_MM]
    if not ok:
        return None
    sw, sh = (laid if keep or (w >= h) == (laid[0] >= laid[1]) else turned) if len(ok) == 2 else ok[0]
    return (sw, sh, _align(getattr(p, "split_align_x", "outer"), max(0.0, sw - w), cols > 1 and c == cols - 1),
            _align(getattr(p, "split_align_y", "outer"), max(0.0, sh - h), rows > 1 and r == rows - 1))


def _align(mode: str, room: float, far: bool) -> float:
    """Offset of a piece in its sheet along one axis, `room` mm left over: "outer" puts the piece
    against the far edge for the last row / column (`far`), else against the near one."""
    if mode == "center":
        return room / 2
    if mode in ("right", "bottom"):
        return room
    if mode in ("left", "top"):
        return 0.0
    return room if far else 0.0


def _inside(m: np.ndarray, box: tuple, ppm: float, pts) -> bool:
    x0, y0 = box[0], box[1]
    for x, y in pts:
        i, j = int(y * ppm) - y0, int(x * ppm) - x0
        if not (0 <= i < m.shape[0] and 0 <= j < m.shape[1] and m[i, j]):
            return False
    return True


def piece_cuts(res, L) -> list[PieceCut]:
    """What to cut for each piece of a layer (empty list: the layer is cut in one piece). In the
    pieces mode, a piece holds only the openings of its own part (solid past its seams), its
    registration crosses, and the pieces that paint nothing are left out."""
    sp = layer_split(res, L)
    if sp is None:
        return []
    p = res.params
    ppm = p.px_per_mm
    shapes = _shapes(res, L)
    alone = sp.mode == "pieces"
    crosses = piece_crosses(res) if alone else {}
    sheets = whole_sheets(res, sp)
    out = []
    for label, (x0, y0, x1, y1), m, own in piece_masks(sp, ppm, L.opening.shape, own=True):
        check_cancel()
        if alone and label in (sp.empty or []):
            continue
        if label in sheets:
            out.append(_whole_cut(res, L, sp, label, sheets[label], shapes, crosses.get(label, [])))
            continue
        ys, xs = np.nonzero(m)
        if not len(ys):
            continue
        # the box of the piece: its own pixels (the edges are not straight)
        crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        x0, y0, x1, y1 = x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1
        m, own = m[crop], own[crop]
        box = (x0 / ppm, y0 / ppm, x1 / ppm, y1 / ppm)
        pad = 2
        mat = np.zeros((m.shape[0] + 2 * pad, m.shape[1] + 2 * pad), np.uint8)
        solid = L.opening[y0:y1, x0:x1] == 0
        if alone:
            solid |= ~own
        mat[pad:-pad, pad:-pad] = np.where(m & solid, 255, 0)
        paths = [pts - pad / ppm for pts in pl.vectorize(mat, p)]
        holes = [(x - box[0], y - box[1], r) for x, y, r in sp.holes
                 if _inside(m, (x0, y0), ppm, [(x - r, y), (x + r, y), (x, y - r), (x, y + r)])]
        mine = []
        for s in shapes + [cross_shape(x, y, p.reg_size_mm) for x, y, _painted in crosses.get(label, [])]:
            pts = (s["pts"] if s["type"] == "poly"
                   else [(s["cx"] - s["r"], s["cy"]), (s["cx"] + s["r"], s["cy"]),
                         (s["cx"], s["cy"] - s["r"]), (s["cx"], s["cy"] + s["r"])])
            if _inside(m, (x0, y0), ppm, pts):
                mine.append({"type": "poly", "pts": [(x - box[0], y - box[1]) for x, y in s["pts"]]}
                            if s["type"] == "poly" else
                            {"type": "circle", "cx": s["cx"] - box[0], "cy": s["cy"] - box[1], "r": s["r"]})
        r, c = ord(label[0]) - 65, int(label[1:]) - 1
        out.append(PieceCut(label, box, paths, holes, mine,
                            stock_place(p, (box[2] - box[0], box[3] - box[1]), r, c, sp.rows, sp.cols)))
    return out


def _whole_cut(res, L, sp: LayerSplit, label: str, sheet: tuple, shapes: list, crosses: list) -> PieceCut:
    """A piece left a whole material sheet: its own openings (between its seams), the marks and
    crosses within the sheet; the edge of the sheet is not cut."""
    p = res.params
    ppm = p.px_per_mm
    sx0, sy0, sx1, sy1 = sheet
    Hp, Wp = L.opening.shape
    x0, y0 = int(math.floor(sx0 * ppm)), int(math.floor(sy0 * ppm))
    x1, y1 = int(math.ceil(sx1 * ppm)), int(math.ceil(sy1 * ppm))
    pad = 2
    mat = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), np.uint8)
    ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(Wp, x1), min(Hp, y1)
    if ix1 > ix0 and iy1 > iy0:
        hs, vs = _bounds(sp)
        r, c = ord(label[0]) - 65, int(label[1:]) - 1
        xs = (np.arange(ix0, ix1) + 0.5) / ppm
        ys = (np.arange(iy0, iy1) + 0.5) / ppm
        own = _between(sp, hs, vs, r, c, xs, ys, 0.0)
        mat[iy0 - y0 + pad:iy1 - y0 + pad, ix0 - x0 + pad:ix1 - x0 + pad] = np.where(
            own & (L.opening[iy0:iy1, ix0:ix1] > 0), 255, 0)
    # the openings as they are cut (their outlines, islands included), sheet origin at (0, 0)
    off = np.array([x0 / ppm - sx0 - pad / ppm, y0 / ppm - sy0 - pad / ppm])
    paths = [pts + off for pts in pl.vectorize(mat, p)] if mat.any() else []
    inside = lambda pts: all(sx0 <= x <= sx1 and sy0 <= y <= sy1 for x, y in pts)
    mine = []
    for s in shapes + [cross_shape(x, y, p.reg_size_mm) for x, y, _painted in crosses]:
        if s["type"] == "poly":
            if inside(s["pts"]):
                mine.append({"type": "poly", "pts": [(x - sx0, y - sy0) for x, y in s["pts"]]})
        elif inside([(s["cx"] - s["r"], s["cy"] - s["r"]), (s["cx"] + s["r"], s["cy"] + s["r"])]):
            mine.append({"type": "circle", "cx": s["cx"] - sx0, "cy": s["cy"] - sy0, "r": s["r"]})
    return PieceCut(label, sheet, paths, [], mine, (sx1 - sx0, sy1 - sy0, 0.0, 0.0), whole=True)


def sheets_needed(res, cuts_by_layer: list) -> tuple[int, int] | None:
    """(material sheets, pieces per sheet) for all the pieces of all the layers, each sheet holding
    as many pieces as fit in a grid of the largest piece (turned or not). None without a material
    sheet format."""
    p = res.params
    if not (p.stock_w_mm > 0 and p.stock_h_mm > 0):
        return None
    sizes = [c.size for cuts in cuts_by_layer for c in cuts]
    if not sizes:
        return None
    pw, ph = max(s[0] for s in sizes), max(s[1] for s in sizes)
    sw, sh = p.stock_w_mm + pl.FIT_TOL_MM, p.stock_h_mm + pl.FIT_TOL_MM
    per = max(int(sw // pw) * int(sh // ph), int(sw // ph) * int(sh // pw), 1)
    return math.ceil(len(sizes) / per), per
