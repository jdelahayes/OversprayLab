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
    """Unknowns of the solve: (T, uid, number of unknown nodes, coarse blocks, mid) with T (2 x used
    nodes, 2 x unknown nodes) giving the displacement of every used node from the unknowns, uid /
    mid the index of each node among the used nodes / the unknowns (-1: none), coarse blocks (bool,
    per block of MECH_COARSE x MECH_COARSE elements). Blocks of MECH_COARSE x
    MECH_COARSE elements all of full material at least MECH_DEEP_MM from any void are one bilinear
    element: their other nodes, and those on their sides, follow their corners (deep in the
    material the displacement is smooth; most of a sheet is such material, this divides the
    unknowns by 2 to 4). The nodes on the edge of the grid are held (no unknown)."""
    h, w = cells.shape
    B = MECH_COARSE
    I, J = np.mgrid[0:h + 1, 0:w + 1]
    owner = np.full((h + 1, w + 1), -1, np.int64)
    hb, wb = h // B, w // B
    blk = np.zeros((hb, wb), bool)
    if hb and wb:
        full = (cells & (rho >= 0.999)).astype(np.uint8)
        deep = cv2.distanceTransform(full, cv2.DIST_L2, 3) >= MECH_DEEP_MM * MECH_PPM
        blk = deep[:hb * B, :wb * B].reshape(hb, B, wb, B).all(axis=(1, 3))
        for bi in (I // B, (I - 1) // B):
            for bj in (J // B, (J - 1) // B):
                ok = (bi >= 0) & (bi < hb) & (bj >= 0) & (bj < wb) & (owner < 0)
                ok[ok] = blk[bi[ok], bj[ok]]
                owner[ok] = bi[ok] * wb + bj[ok]
    corner = (I % B == 0) & (J % B == 0)
    interp = used & (owner >= 0) & ~corner
    master = used & ~interp
    master[0, :] = master[-1, :] = master[:, 0] = master[:, -1] = False      # held by the frame
    mid = np.full((h + 1, w + 1), -1, np.int64)
    my, mx = np.nonzero(master)
    mid[my, mx] = np.arange(len(my))
    uid = np.full((h + 1, w + 1), -1, np.int64)
    uy, ux = np.nonzero(used)
    uid[uy, ux] = np.arange(len(uy))
    rows, cols, vals = [uid[my, mx]], [mid[my, mx]], [np.ones(len(my))]
    iy, ix = np.nonzero(interp)
    if len(iy):
        o = owner[iy, ix]
        y0, x0 = (o // wb) * B, (o % wb) * B
        a, b = (ix - x0) / B, (iy - y0) / B
        for cy, cx, wt in ((y0, x0, (1 - a) * (1 - b)), (y0, x0 + B, a * (1 - b)),
                           (y0 + B, x0, (1 - a) * b), (y0 + B, x0 + B, a * b)):
            m = mid[cy, cx]
            k = (m >= 0) & (wt > 0)
            rows.append(uid[iy[k], ix[k]]), cols.append(m[k]), vals.append(wt[k])
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    n_u, n_m = len(uy), len(my)
    T = sp.csr_matrix((np.concatenate([v, v]), (np.concatenate([2 * r, 2 * r + 1]), np.concatenate([2 * c, 2 * c + 1]))),
                      shape=(2 * n_u, 2 * n_m))
    return T, uid, n_m, blk, mid


def solve(rho: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Displacements of the nodes (2 load cases, h + 1, w + 1, 2): own weight along y, then along x;
    the nodes on the edge of the grid are held. (A local update, solving again only around new
    bridges with the rest of the sheet kept as it was, was tried: wrong, a bridge often steadies a
    whole large piece, its effect reaches far.)"""
    h, w = rho.shape
    node = np.zeros((2, h + 1, w + 1, 2), np.float64)
    ey, ex = np.nonzero(cells)
    if not len(ey):
        return node
    corners = ((ey + 1, ex), (ey + 1, ex + 1), (ey, ex + 1), (ey, ex))
    used = np.zeros((h + 1, w + 1), bool)
    for cy, cx in corners:
        used[cy, cx] = True
    T, uid, n_m, blk, mid = _reduction(rho, cells, used)
    if not n_m:
        return node
    # the elements of a coarse block are assembled as one bilinear element (below): only the others
    # one by one, on the used nodes, then brought to the unknowns by T
    B = MECH_COARSE
    hb, wb = blk.shape
    if blk.any():
        inblk = np.zeros((h, w), bool)
        inblk[:hb * B, :wb * B] = np.repeat(np.repeat(blk, B, 0), B, 1)
        ey, ex = np.nonzero(cells & ~inblk)
        corners = ((ey + 1, ex), (ey + 1, ex + 1), (ey, ex + 1), (ey, ex))
    edof = np.stack([d for cy, cx in corners for d in (2 * uid[cy, cx], 2 * uid[cy, cx] + 1)], 1)
    st = rho[ey, ex].astype(np.float64)
    Nu, Nr = T.shape
    K = sp.csr_matrix(((_KE.ravel()[None, :] * st[:, None]).ravel(),
                       (np.repeat(edof, 8, axis=1).ravel(), np.tile(edof, (1, 8)).ravel())), shape=(Nu, Nu))
    F = np.zeros((Nu, 2))
    load = st / 4
    for c in range(4):
        for case, comp in ((0, 1), (1, 0)):
            np.add.at(F[:, case], edof[:, 2 * c + comp], load)
    Tt = T.T.tocsr()
    Kr = Tt @ K @ T
    Fr = Tt @ F
    by, bx = np.nonzero(blk)
    if len(by):
        # a coarse block: one bilinear element on its corners (in the plane, the stiffness of a
        # square element does not depend on its size; its weight goes a quarter to each corner).
        # The same as its elements interpolated from the corners, without assembling them.
        y0, x0 = by * B, bx * B
        rb = rho[:hb * B, :wb * B].reshape(hb, B, wb, B).mean(axis=(1, 3))[by, bx].astype(np.float64)
        cm = [mid[y0 + B, x0], mid[y0 + B, x0 + B], mid[y0, x0 + B], mid[y0, x0]]
        cdof = np.stack([d for m in cm for d in (np.where(m >= 0, 2 * m, -1), np.where(m >= 0, 2 * m + 1, -1))], 1)
        i_, j_ = np.repeat(cdof, 8, axis=1).ravel(), np.tile(cdof, (1, 8)).ravel()
        v_ = (_KE.ravel()[None, :] * rb[:, None]).ravel()
        k = (i_ >= 0) & (j_ >= 0)
        Kr = Kr + sp.csr_matrix((v_[k], (i_[k], j_[k])), shape=(Nr, Nr))
        cl = rb * (B * B / 4)
        for c in range(4):
            for case, comp in ((0, 1), (1, 0)):
                dd = cdof[:, 2 * c + comp]
                np.add.at(Fr[:, case], dd[dd >= 0], cl[dd >= 0])
    # a piece hinged at one node only is a mechanism: a tiny spring everywhere keeps K regular (it
    # then moves a lot: very mobile, as it is)
    Kr = Kr + sp.identity(Kr.shape[0], format="csr") * (1e-9 * float(Kr.diagonal().max()))
    with _SEM:
        f = qdldl.Solver(sp.triu(Kr, format="csc"), upper=True)
        # one right-hand side at a time (the two load cases)
        Ur = np.stack([f.solve(np.ascontiguousarray(Fr[:, c], np.float64)) for c in range(Fr.shape[1])], 1)
        del f
    U = T @ Ur
    uy, ux = np.nonzero(uid >= 0)
    k = uid[uy, ux]
    for case in range(2):
        node[case, uy, ux, 0] = U[2 * k, case]
        node[case, uy, ux, 1] = U[2 * k + 1, case]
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
