"""Mechanical analysis of a stencil sheet: how much each part of the material moves relative to the
material next to it (structural bridges, support map).

Model: the sheet in its own plane (plane stress), on a grid of square bilinear elements at about
MECH_PPM per mm, its outer edge held (the frame), loaded by its own weight along y and along x (two
load cases, one factorisation). A piece sprayed out of place is a piece that moves relative to what
is next to it across the opening: the *jump* of a point is its displacement minus the least
displacement of the material within MECH_JUMP_MM (per load case, the larger kept). It is divided by
the jump of a reference piece (`reference`: a square of `mech_piece_mm` held by one bridge on its
side): the *mobility*, 1 = as loose as that piece. Linear theory, unit stiffness and load: absolute
displacements mean nothing, only that ratio. A piece's jump grows fast with its size (about as its
size to the power 3.5): small pieces of a fine motif stay far below 1 by themselves.

Grid: the density of each element is the share of material in it (stiffness proportional to it,
which keeps a thin bridge about as stiff whatever its position on the grid); a narrow opening would
be blurred into a soft element that glues its two sides, so the core of every opening (the opening
eroded down to about a pixel at the narrowest allowed width) is forced void, its cells joined by
their sides (two elements touching at a corner only are hinged). The void is not meshed at all.
Solve: LDL^T factorisation of the (symmetric positive definite) stiffness by qdldl, AMD ordering;
it releases the GIL and holds little memory, so the layers solve in parallel threads.
Found with the prototype (not used): the bending of the sheet out of its plane is dominated by the
sag of the whole sheet and does not single out the loose pieces; an iterative solver (smoothed
aggregation + CG) takes about 250 iterations here (thin strips), 7x slower than a direct solve.
"""
from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict

import cv2
import numpy as np
import qdldl
import scipy.sparse as sp

MECH_PPM = 2.0          # resolution of the analysis (elements per mm, rounded to an integer pooling)
MECH_NU = 0.38          # Poisson's ratio (PET / Mylar)
MECH_RHO_MIN = 0.1      # elements with less material are void
MECH_JUMP_MM = 3.0      # the jump of a point: against the material within this distance
MECH_REF_GAP_MM = 1.5   # reference piece: width of the opening around it (its bridge's length)
MECH_REF_MARGIN_MM = 15.0  # reference piece: material around the opening
# factorisations at the same time (about 0.2 GB each for an A3 layer)
MECH_PARALLEL = max(2, min(8, (os.cpu_count() or 4) // 2))
# mobility maps kept, by memory (support map, weak spots: the same stencil again). A build makes
# about 4 analyses a layer, in parallel: a few entries only would lose the last ones of most layers
# (about 5 MB an entry for an A3 sheet)
MECH_CACHE_MB = 256
MECH_COARSE = 4         # deep in full material: blocks of this many elements a side solved as one
MECH_DEEP_MM = 2.5      # ... all of them at least this far from any void

_SEM = threading.BoundedSemaphore(MECH_PARALLEL)
_LOCK = threading.Lock()
_CACHE: OrderedDict = OrderedDict()
_REF: dict = {}


def _ke(nu: float) -> np.ndarray:
    """Stiffness of a unit square bilinear element, plane stress, E t = 1 (nodes counter-clockwise
    from (x, y + 1), y down; dofs x, y per node)."""
    k = np.array([1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
                  -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8])
    i = [[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1],
         [3, 6, 5, 0, 7, 2, 1, 4], [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6],
         [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]]
    return k[np.array(i)] / (1 - nu ** 2)


_KE = _ke(MECH_NU)


def pool(ppm: float) -> int:
    """Full-resolution pixels per element side."""
    return max(1, int(round(ppm / MECH_PPM)))


def sim_grid(work: np.ndarray, ppm: float, min_opening_mm: float, bridges=(),
             bridge_px: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(density per element, elements kept) for the material `work` (non-zero), see the module
    notes. `bridges`: the bridges cut in it [(x1, y1, x2, y2[, width px])] (full resolution;
    `bridge_px`: width of those without one): drawn again on the grid as lines of elements joined
    by their sides (a bridge narrower than two elements may fall in the void forced along the core
    of the opening it crosses). Only the material joined to the edge of the sheet is kept (the rest
    has nothing to hold it: islands left loose on purpose)."""
    f = pool(ppm)
    H, W = work.shape
    h, w = -(-H // f), -(-W // f)
    mat = np.zeros((h * f, w * f), np.uint8)
    mat[:H, :W] = work > 0
    if h * f > H:
        mat[H:, :W] = mat[H - 1:H, :W]
    if w * f > W:
        mat[:, W:] = mat[:, W - 1:W]
    rho = mat.reshape(h, f, w, f).mean(axis=(1, 3), dtype=np.float32)
    # core of the openings: eroded down to about 2 px where the opening is as narrow as allowed
    e = max(0, int(min_opening_mm * ppm - 2) // 2)
    op = 1 - mat
    core = cv2.erode(op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2)) if e else op
    void = core.reshape(h, f, w, f).max(axis=(1, 3)) > 0
    # void cells touching at a corner only: one more, so the material on each side is not hinged
    a = void[:-1, :-1] & void[1:, 1:] & ~void[:-1, 1:] & ~void[1:, :-1]
    void[1:, :-1] |= a
    b = void[:-1, 1:] & void[1:, :-1] & ~void[:-1, :-1] & ~void[1:, 1:]
    void[1:, 1:] |= b
    rho[void] = 0
    rho[rho < MECH_RHO_MIN] = 0
    for b in bridges:
        line = np.zeros((h, w), np.uint8)
        cv2.line(line, (int(b[0] // f), int(b[1] // f)), (int(b[2] // f), int(b[3] // f)), 1, 1, cv2.LINE_4)
        on = line > 0
        rho[on] = np.maximum(rho[on], min(1.0, (float(b[4]) if len(b) > 4 else bridge_px) / f))
    cells = rho > 0
    n, lab = cv2.connectedComponents(cells.astype(np.uint8), connectivity=8)
    if n > 2:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        cells &= np.isin(lab, edge[edge > 0])
    rho[~cells] = 0
    return rho, cells


def _reduction(rho: np.ndarray, cells: np.ndarray, used: np.ndarray) -> tuple:
    """Unknowns of the solve: (mid, number of unknown nodes, coarse blocks, owner, interp). `mid`:
    index of each node among the unknowns (-1: none); coarse blocks: bool, per block of
    MECH_COARSE x MECH_COARSE elements; `owner`: the coarse block of each node (-1: none);
    `interp`: the used nodes that follow the corners of their block (bool).
    Blocks of MECH_COARSE x MECH_COARSE elements all of full material at least MECH_DEEP_MM from
    any void are one bilinear element: their other nodes, and those on their sides, follow their
    corners (deep in the material the displacement is smooth; most of a sheet is such material,
    this divides the unknowns by 2 to 4). The nodes on the edge of the grid are held (no unknown)."""
    h, w = cells.shape
    B = MECH_COARSE
    hb, wb = h // B, w // B
    blk = np.zeros((hb, wb), bool)
    owner = np.full((h + 1, w + 1), -1, np.int64)
    if hb and wb:
        full = (cells & (rho >= 0.999)).astype(np.uint8)
        deep = cv2.distanceTransform(full, cv2.DIST_L2, 3) >= MECH_DEEP_MM * MECH_PPM
        blk = deep[:hb * B, :wb * B].reshape(hb, B, wb, B).all(axis=(1, 3))
    if blk.any():
        # block of a node (I, J): the first coarse one of (I // B, J // B), (I // B, (J - 1) // B),
        # ((I - 1) // B, J // B), ((I - 1) // B, (J - 1) // B); P[1 + i, 1 + j] = block of element (i, j)
        ids = np.where(blk, np.arange(hb * wb, dtype=np.int64).reshape(hb, wb), -1)
        P = np.full((h + 2, w + 2), -1, np.int64)
        P[1:hb * B + 1, 1:wb * B + 1] = np.repeat(np.repeat(ids, B, 0), B, 1)
        for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
            np.copyto(owner, P[1 - di:h + 2 - di, 1 - dj:w + 2 - dj], where=owner < 0)
    corner = np.zeros((h + 1, w + 1), bool)
    corner[::B, ::B] = True
    interp = used & (owner >= 0) & ~corner
    master = used & ~interp
    master[0, :] = master[-1, :] = master[:, 0] = master[:, -1] = False      # held by the frame
    mid = np.full((h + 1, w + 1), -1, np.int64)
    my, mx = np.nonzero(master)
    mid[my, mx] = np.arange(len(my))
    return mid, len(my), blk, owner, interp


def _corners(owner: np.ndarray, mid: np.ndarray, wb: int, yy: np.ndarray, xx: np.ndarray) -> tuple:
    """The corners a node following its coarse block (`_reduction`) is interpolated from: (unknown
    index (n, 4), -1: none or held; bilinear weight (n, 4), 0 there), those with a weight first."""
    B = MECH_COARSE
    o = owner[yy, xx]
    y0, x0 = (o // wb) * B, (o % wb) * B
    a, b = (xx - x0) / B, (yy - y0) / B
    cm = np.stack([mid[y0, x0], mid[y0, x0 + B], mid[y0 + B, x0], mid[y0 + B, x0 + B]], 1)
    cw = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], 1)
    cm[cw <= 0] = -1
    cw[cm < 0] = 0.0
    order = np.argsort(cm < 0, axis=1, kind="stable")
    return np.take_along_axis(cm, order, 1), np.take_along_axis(cw, order, 1)


def _assemble(ms: np.ndarray, ws: np.ndarray, dens: np.ndarray, load: np.ndarray, out: list,
              F: np.ndarray, binary: bool = False) -> None:
    """Adds elements to the reduced system: the upper triangle of their stiffness to `out`
    ([(rows, columns, values)]) and their own weight to `F` (unknowns x 2 load cases: along y,
    along x). Node k of element e follows the unknown nodes ms[e, k, s] (-1: none) with the
    weights ws[e, k, s] (`binary`: all 1 where ms >= 0, and the nodes of an element follow
    different unknowns); `dens`: the element's density (its stiffness), `load`: the weight it
    puts on each of its nodes. The element matrix in the unknowns is W^T (dens _KE) W, symmetric:
    each pair of its local unknowns p <= q is kept once, at (min, max) of their global indices,
    twice its value when p != q fall on the same unknown (both halves of the pair land there)."""
    n, _k, S = ms.shape
    if not n:
        return
    ms = ms.astype(np.int32)
    g = np.where(ms[..., None] >= 0, 2 * ms[..., None] + np.arange(2, dtype=np.int32), -1).reshape(n, -1)
    d = np.repeat(2 * np.arange(4), 2 * S) + np.tile(np.arange(2), 4 * S)        # row of _KE, (k, s, i)
    p, q = np.triu_indices(len(d))
    gp, gq = g[:, p], g[:, q]
    lo, hi = np.minimum(gp, gq), np.maximum(gp, gq)
    v = dens[:, None] * _KE[d[p], d[q]][None, :]
    if not binary:
        # a node on a block's side may follow an unknown of the element (one of its own corners)
        wt = np.repeat(ws, 2, axis=2).reshape(n, -1)
        v *= wt[:, p] * wt[:, q]
        v[(gp == gq) & (p != q)[None, :]] *= 2
    keep = lo >= 0
    if keep.all():
        out.append((lo.ravel(), hi.ravel(), v.ravel()))
    else:
        out.append((lo[keep], hi[keep], v[keep]))
    mf = ms.reshape(n, -1)
    ok = mf >= 0
    share = np.bincount(mf[ok], weights=(load[:, None] * ws.reshape(n, -1))[ok], minlength=len(F) // 2)
    F[1::2, 0] += share
    F[0::2, 1] += share


def _upsample(C: np.ndarray, axis: int) -> np.ndarray:
    """Linear interpolation of C (values at every MECH_COARSE-th node) to every node, along `axis`."""
    B = MECH_COARSE
    n = C.shape[axis] - 1
    i = np.arange(n * B + 1)
    c = np.minimum(i // B, n - 1)
    shape = [1] * C.ndim
    shape[axis] = -1
    t = ((i - c * B) / B).reshape(shape)
    return (1 - t) * np.take(C, c, axis) + t * np.take(C, c + 1, axis)


def solve(rho: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Displacements of the nodes (2 load cases, h + 1, w + 1, 2): own weight along y, then along x;
    the nodes on the edge of the grid are held. The system is assembled directly in the unknowns
    (`_reduction`), upper triangle only. (A local update, solving again only around new bridges
    with the rest of the sheet kept as it was, was tried: wrong, a bridge often steadies a whole
    large piece, its effect reaches far.)"""
    h, w = rho.shape
    node = np.zeros((2, h + 1, w + 1, 2), np.float64)
    if not cells.any():
        return node
    used = np.zeros((h + 1, w + 1), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            used[dy:h + dy, dx:w + dx] |= cells
    mid, n_m, blk, owner, interp = _reduction(rho, cells, used)
    if not n_m:
        return node
    N = 2 * n_m
    F = np.zeros((N, 2))
    out = []
    B = MECH_COARSE
    hb, wb = blk.shape
    inblk = np.zeros((h, w), bool)
    if blk.any():
        inblk[:hb * B, :wb * B] = np.repeat(np.repeat(blk, B, 0), B, 1)
    # elements one by one (those of a coarse block are assembled as one, below); a node on the side
    # of a coarse block follows its corners: those elements take S unknowns a node
    ey, ex = np.nonzero(cells & ~inblk)
    cy = np.stack([ey + 1, ey + 1, ey, ey], 1)
    cx = np.stack([ex, ex + 1, ex + 1, ex], 1)
    nm = mid[cy, cx]
    side = interp[cy, cx]
    st = rho[ey, ex].astype(np.float64)
    mixed = side.any(axis=1)
    plain = ~mixed
    ms = nm[plain][..., None]
    _assemble(ms, (ms >= 0).astype(np.float64), st[plain], st[plain] / 4, out, F, binary=True)
    if mixed.any():
        nmm, sm = nm[mixed], side[mixed]
        cm, cw = _corners(owner, mid, wb, cy[mixed][sm], cx[mixed][sm])
        S = max(1, int((cm >= 0).sum(axis=1).max()))
        ms = np.full(nmm.shape + (S,), -1, np.int64)
        ws = np.zeros(nmm.shape + (S,), np.float64)
        ms[..., 0] = nmm
        ws[..., 0] = nmm >= 0
        ms[sm] = cm[:, :S]
        ws[sm] = cw[:, :S]
        _assemble(ms, ws, st[mixed], st[mixed] / 4, out, F)
    by, bx = np.nonzero(blk)
    if len(by):
        # a coarse block: one bilinear element on its corners (in the plane, the stiffness of a
        # square element does not depend on its size; its weight goes a quarter to each corner).
        # The same as its elements interpolated from the corners, without assembling them.
        y0, x0 = by * B, bx * B
        rb = rho[:hb * B, :wb * B].reshape(hb, B, wb, B).mean(axis=(1, 3))[by, bx].astype(np.float64)
        ms = np.stack([mid[y0 + B, x0], mid[y0 + B, x0 + B], mid[y0, x0 + B], mid[y0, x0]], 1)[..., None]
        _assemble(ms, (ms >= 0).astype(np.float64), rb, rb * (B * B / 4), out, F, binary=True)
    K = sp.csc_matrix((np.concatenate([o[2] for o in out]),
                       (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]))), shape=(N, N))
    K.sum_duplicates()
    # a piece hinged at one node only is a mechanism: a tiny spring everywhere keeps K regular (it
    # then moves a lot: very mobile, as it is). Upper triangle, rows sorted: the diagonal ends a column.
    dg = K.indptr[1:] - 1
    if (np.diff(K.indptr) > 0).all() and (K.indices[dg] == np.arange(N)).all():
        K.data[dg] += 1e-9 * float(K.data[dg].max())
    else:
        K = (K + sp.identity(N, format="csc") * (1e-9 * float(K.diagonal().max()))).tocsc()
    with _SEM:
        f = qdldl.Solver(K, upper=True)
        # one right-hand side at a time (the two load cases)
        U = np.stack([f.solve(np.ascontiguousarray(F[:, k], np.float64)) for k in range(2)], 1)
        del f
    my, mx = np.nonzero(mid >= 0)
    k = mid[my, mx]
    for comp in range(2):
        node[:, my, mx, comp] = U[2 * k + comp].T
    if interp.any():
        # a node following its coarse block: bilinear between the block's corners (unknowns or held)
        V = _upsample(_upsample(node[:, :hb * B + 1:B, :wb * B + 1:B], 1), 2)
        iy, ix = np.nonzero(interp)
        node[:, iy, ix] = V[:, iy, ix]
    return node


def _jump(M: np.ndarray, cells: np.ndarray, f: int, ppm: float) -> np.ndarray:
    """Displacement `M` (per element) minus the least one of the material within MECH_JUMP_MM."""
    r = max(1, int(round(MECH_JUMP_MM * ppm / f)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    lo = cv2.erode(np.where(cells, M, np.float32(np.inf)).astype(np.float32), k,
                   borderType=cv2.BORDER_CONSTANT, borderValue=float(np.inf))
    return np.where(cells, M - lo, 0).astype(np.float32)


def _fields(node: np.ndarray, cells: np.ndarray, ppm: float) -> tuple:
    """(displacement per element and load case, jump per load case)."""
    cell = 0.25 * (node[:, :-1, :-1] + node[:, 1:, :-1] + node[:, :-1, 1:] + node[:, 1:, 1:])
    M = np.where(cells[None], np.hypot(cell[..., 0], cell[..., 1]), 0).astype(np.float32)
    f = pool(ppm)
    return M, np.stack([_jump(M[c], cells, f, ppm) for c in range(2)])


def reference(p) -> float:
    """Jump of the reference piece: a square of `p.mech_piece_mm` in an opening MECH_REF_GAP_MM
    wide, held by one bridge `p.bridge_width_mm` wide on its side (the most it moves, load across
    the bridge), on the same grid as the stencils."""
    key = (round(p.mech_piece_mm, 3), round(p.bridge_width_mm, 3), p.px_per_mm, round(p.min_opening_mm, 3))
    with _LOCK:
        if key in _REF:
            return _REF[key]
    ppm = p.px_per_mm
    a = max(1, int(round(p.mech_piece_mm * ppm / 2)))
    g = max(1, int(round(MECH_REF_GAP_MM * ppm)))
    m = int(round(MECH_REF_MARGIN_MM * ppm))
    n = 2 * (a + g + m)
    c = n // 2
    work = np.ones((n, n), np.uint8)
    work[c - a - g:c + a + g, c - a - g:c + a + g] = 0
    work[c - a:c + a, c - a:c + a] = 1
    hb = max(1, int(round(p.bridge_width_mm * ppm / 2)))
    work[c - hb:c + hb, c - a - g:c - a] = 1                         # the bridge, on the left side
    br = [(c - a - g - 2, c, c - a + 2, c)]
    rho, cells = sim_grid(work, ppm, p.min_opening_mm, br, 2 * hb)
    _M, J = _fields(solve(rho, cells), cells, ppm)
    f = pool(ppm)
    piece = np.zeros(cells.shape, bool)
    piece[(c - a) // f:(c + a) // f, (c - a) // f:(c + a) // f] = True
    v = float(J.max(axis=0)[piece & cells].max()) if (piece & cells).any() else 0.0
    v = v if v > 0 else 1e-30
    with _LOCK:
        _REF[key] = v
    return v


class Mobility:
    """Mobility of the material of a stencil (see the module notes), on the analysis grid.
    `idx`: mobility per element (largest load case), `case`: that load case, `M`: displacement per
    load case divided by the reference jump, `cells`: elements of material, `f`: full-resolution
    pixels per element."""

    def __init__(self, M, J, cells, ref, ppm):
        """`M`, `J`: `_fields` of the solve (not divided by the reference jump `ref`)."""
        self.cells, self.ref, self.f = cells, ref, pool(ppm)
        self.M = (M / ref).astype(np.float32)
        Jn = J / ref
        self.case = np.argmax(Jn, axis=0).astype(np.uint8)
        self.idx = Jn.max(axis=0).astype(np.float32)

    def cell(self, x, y):
        """Element (row, column) arrays of full-resolution points."""
        h, w = self.cells.shape
        return (np.clip((np.asarray(y) // self.f).astype(int), 0, h - 1),
                np.clip((np.asarray(x) // self.f).astype(int), 0, w - 1))

    def region(self, x: float, y: float, level: float) -> np.ndarray:
        """Elements of the area at least `level` mobile around the full-resolution point (x, y)
        (joined to it by such elements), bool."""
        cy, cx = self.cell(x, y)
        m = ((self.idx >= level) & self.cells).astype(np.uint8)
        out = np.zeros(self.cells.shape, bool)
        if not m[cy, cx]:
            out[cy, cx] = True
            return out
        ff = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
        cv2.floodFill(m, ff, (int(cx), int(cy)), 2, flags=8)
        return m == 2

    def peaks(self, level: float, radius_px: float) -> list:
        """Local maxima of the mobility at least `level`, at least `radius_px` (full resolution)
        apart, the most mobile first: [(x, y, mobility, load case)] in full-resolution pixels."""
        v = np.where(self.cells, self.idx, -1).astype(np.float32)
        r = max(1, int(round(radius_px / self.f)))
        dil = cv2.dilate(v, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        ys, xs = np.nonzero(self.cells & (v >= dil) & (v >= level))
        order = np.argsort(-v[ys, xs], kind="stable")
        out = []
        for i in order:
            y, x = int(ys[i]), int(xs[i])
            if any((x - o[4]) ** 2 + (y - o[5]) ** 2 < r * r for o in out):
                continue                                  # a plateau: one peak
            out.append(((x + 0.5) * self.f, (y + 0.5) * self.f, float(v[y, x]), int(self.case[y, x]), x, y))
        return [o[:4] for o in out]


def _key(work: np.ndarray, p, bridges) -> bytes:
    h = hashlib.blake2b(digest_size=20)
    # not the reference piece: it only scales the result (a new size reuses the analyses)
    h.update(repr((work.shape, p.px_per_mm, p.min_opening_mm, p.bridge_width_mm,
                   sorted(tuple(round(float(v), 1) for v in b) for b in bridges))).encode())
    h.update(np.ascontiguousarray(work > 0).tobytes())
    return h.digest()


def _grid(work: np.ndarray, p, bridges) -> tuple:
    return sim_grid(work, p.px_per_mm, p.min_opening_mm, bridges, p.bridge_width_mm * p.px_per_mm)


def _keep(key: bytes, raw: tuple) -> None:
    with _LOCK:
        _CACHE[key] = raw
        _CACHE.move_to_end(key)
        while len(_CACHE) > 1 and sum(sum(a.nbytes for a in r) for r in _CACHE.values()) > MECH_CACHE_MB * 2**20:
            _CACHE.popitem(last=False)


def mobility(work: np.ndarray, p, bridges=()) -> Mobility:
    """Mobility of the material `work` (non-zero) for the settings `p`, `bridges` the bridges cut
    in it (see sim_grid). Cached: the support map and the weak spots measure the stencil the
    structural bridges left."""
    key = _key(work, p, bridges)
    with _LOCK:
        raw = _CACHE.get(key)
        if raw is not None:
            _CACHE.move_to_end(key)
    if raw is None:
        rho, cells = _grid(work, p, bridges)
        M, J = _fields(solve(rho, cells), cells, p.px_per_mm)
        raw = (M.astype(np.float32), J.astype(np.float32), cells)
        _keep(key, raw)
    return Mobility(*raw, reference(p), p.px_per_mm)
