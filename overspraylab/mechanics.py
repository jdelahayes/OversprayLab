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
Precision settings, off by default (to compare): `mech_directions` 4 or 8 combines the two load
cases into the diagonals too (`directions`: no more solves); `mech_refine_mm` solves the material
narrower than it and the bridges on elements half the size (`refine_zone`, `solve_fine`: a bilinear
element of 2 elements across a strip is too stiff in bending, about 12 % on a 1 mm strip);
`mech_across` measures the jump of a point on a wide opening against the material across it too
(`_reach`, as far as the longest structural bridge): within MECH_JUMP_MM, a large piece in a wide
opening (a face in the hair) finds only its own material, which moves with it.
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
# local refinement (setting `mech_refine_mm`): the material narrower than it and the bridges, and
# this much around them, are solved on elements half the size
MECH_REFINE_MARGIN_MM = 1.0   # (2 mm: the same bridges, 30 % slower)
MECH_REFINE_GROW = 16   # ... the zone grown where the two grids meet at a corner only (rounds at most)
# jump across the openings (setting `mech_across`): rays cast from each element on an opening
MECH_ACROSS_RAYS = 32

_SEM = threading.BoundedSemaphore(MECH_PARALLEL)
_LOCK = threading.Lock()
_CACHE: OrderedDict = OrderedDict()
_REF: dict = {}


def _ke(nu: float) -> np.ndarray:
    """Stiffness of a unit square bilinear element, plane stress, E t = 1 (nodes counter-clockwise
    from (x, y + 1), y down; dofs x, y per node). Written for y up: it is S K S of that element,
    S flipping the sign of the y dofs, so the y displacements come out with their sign flipped
    (only their norms are used). Another element matrix must follow the same convention."""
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


def directions(n: int) -> np.ndarray:
    """Directions of the own weight analysed (setting `mech_directions`): (share of the load case
    along y, share of the one along x) of each, `n` of them over a half turn from the y axis (2: the
    two load cases themselves). The sheet loaded in any direction is that combination of the two
    cases (linear theory). With the two axes only, a piece whose worst direction is a diagonal
    (a bridge at 45 degrees) is found up to 30 % steadier than it is."""
    t = np.pi / 2 - np.arange(n) * np.pi / n
    return np.round(np.stack([np.sin(t), np.cos(t)], 1), 12)


def _n_dirs(p) -> int:
    n = int(getattr(p, "mech_directions", 2) or 2)
    return n if n in (2, 4, 8) else 2


def _down(a: np.ndarray, f: int, s: int, mean: bool) -> np.ndarray:
    """`a` (a multiple of `f` pixels a side) on elements of f / s pixels: the share of it (`mean`)
    or whether any of it is there (bool)."""
    hs, ws = a.shape[0] // f * s, a.shape[1] // f * s
    if f % s == 0:
        b = a.reshape(hs, f // s, ws, f // s)
        return b.mean(axis=(1, 3), dtype=np.float32) if mean else b.max(axis=(1, 3)) > 0
    if f == 1:                                     # elements smaller than a pixel: its value
        r = np.repeat(np.repeat(a.astype(np.float32), s, 0), s, 1)
        return r if mean else r > 0
    # elements across pixels (5 px a side at 10 px/mm, halved): area-weighted
    r = cv2.resize(a.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    return r if mean else r > 0


def _sim_grid(work: np.ndarray, ppm: float, min_opening_mm: float, bridges=(), bridge_px: float = 1.0,
              split: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sim_grid, and the share of material of each element before the void is forced."""
    f = pool(ppm)
    H, W = work.shape
    h, w = -(-H // f), -(-W // f)
    mat = np.zeros((h * f, w * f), np.uint8)
    mat[:H, :W] = work > 0
    if h * f > H:
        mat[H:, :W] = mat[H - 1:H, :W]
    if w * f > W:
        mat[:, W:] = mat[:, W - 1:W]
    s = split
    fe = f if s == 1 else f / s                    # full-resolution pixels per element
    rho = _down(mat, f, s, True)
    share = rho.copy()
    # core of the openings: eroded down to about 2 px where the opening is as narrow as allowed
    e = max(0, int(min_opening_mm * ppm - 2) // 2)
    op = 1 - mat
    core = cv2.erode(op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2)) if e else op
    void = _down(core, f, s, False)
    # void cells touching at a corner only: one more, so the material on each side is not hinged
    a = void[:-1, :-1] & void[1:, 1:] & ~void[:-1, 1:] & ~void[1:, :-1]
    void[1:, :-1] |= a
    b = void[:-1, 1:] & void[1:, :-1] & ~void[:-1, :-1] & ~void[1:, 1:]
    void[1:, 1:] |= b
    rho[void] = 0
    rho[rho < MECH_RHO_MIN] = 0
    for b in bridges:
        line = np.zeros((h * s, w * s), np.uint8)
        cv2.line(line, (int(b[0] // fe), int(b[1] // fe)), (int(b[2] // fe), int(b[3] // fe)), 1, 1, cv2.LINE_4)
        on = line > 0
        rho[on] = np.maximum(rho[on], min(1.0, (float(b[4]) if len(b) > 4 else bridge_px) / fe))
    cells = rho > 0
    n, lab = cv2.connectedComponents(cells.astype(np.uint8), connectivity=8)
    if n > 2:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        cells &= np.isin(lab, edge[edge > 0])
    rho[~cells] = 0
    return rho, cells, share


def sim_grid(work: np.ndarray, ppm: float, min_opening_mm: float, bridges=(),
             bridge_px: float = 1.0, split: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(density per element, elements kept) for the material `work` (non-zero), see the module
    notes. `bridges`: the bridges cut in it [(x1, y1, x2, y2[, width px])] (full resolution;
    `bridge_px`: width of those without one): drawn again on the grid as lines of elements joined
    by their sides (a bridge narrower than two elements may fall in the void forced along the core
    of the opening it crosses). Only the material joined to the edge of the sheet is kept (the rest
    has nothing to hold it: islands left loose on purpose). `split` 2: the fine grid of the local
    refinement, each element of the analysis grid as 2 x 2 (the same core of the openings: an
    element it voids is in an element it voids on the analysis grid)."""
    rho, cells, _share = _sim_grid(work, ppm, min_opening_mm, bridges, bridge_px, split)
    return rho, cells


def fine_grid(work: np.ndarray, ppm: float, min_opening_mm: float, bridges=(), bridge_px: float = 1.0) -> tuple:
    """The fine grid of the local refinement (sim_grid split 2), and the share of material of each of
    its elements before the void is forced (`refine_zone`)."""
    return _sim_grid(work, ppm, min_opening_mm, bridges, bridge_px, 2)


def refine_zone(share: np.ndarray, cells: np.ndarray, C: np.ndarray, bridges, p,
                thin_mm: float) -> np.ndarray:
    """Elements of the analysis grid solved as 2 x 2 fine elements (bool): those of the material
    narrower than `thin_mm` and of the bridges, and MECH_REFINE_MARGIN_MM around them (`share`:
    material on the fine grid before the forced void, `C`: its fine elements kept). The fine grid
    keeps more material along an opening than the analysis grid (its elements touching the core
    are smaller) and joins pieces that the analysis grid lets go (a leaf held by its tip, a lens by
    the gaps of the line around it: loose islands for the analysis grid, not analysed). The zone
    grows where the mixed grid would lose that: over the fine material joining a piece of it to the
    frame, and where a fine element would meet a current one at a corner only (a hinge the sheet
    does not have: a strip turning there, mobility ~40 in the prototype)."""
    h, w = cells.shape
    fpm = 2 * MECH_PPM                         # fine elements per mm
    fe = pool(p.px_per_mm) / 2                 # full-resolution pixels per fine element
    mat = (share >= 0.5).astype(np.uint8)
    d = max(1, int(round(thin_mm * fpm)))
    wide = cv2.morphologyEx(mat, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    m = 2 * int(round(MECH_REFINE_MARGIN_MM * fpm)) + 1
    z = cv2.dilate(mat & (1 - wide), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (m, m)))
    for b in bridges:
        bw = float(b[4]) / p.px_per_mm if len(b) > 4 else p.bridge_width_mm
        t = max(1, int(round((bw + 2 * MECH_REFINE_MARGIN_MM) * fpm)))
        cv2.line(z, (int(b[0] // fe), int(b[1] // fe)), (int(b[2] // fe), int(b[3] // fe)), 1, t)
    Z = z.reshape(h, 2, w, 2).max(axis=(1, 3)) > 0
    Z &= cells | C.reshape(h, 2, w, 2).max(axis=(1, 3))
    up = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)
    for _ in range(MECH_REFINE_GROW):
        cur = up(cells & ~Z)
        X = (C & up(Z)) | cur                  # the material of the mixed grid, on the fine grid
        add = np.zeros_like(Z)
        # a piece of the mixed grid cut off from the frame: the fine grid joins it through material
        # that is not in the mixed grid (outside the zone, that the analysis grid voids or let go: a
        # strip whose root the analysis grid cuts off with the piece it holds). That material too.
        n, lab = cv2.connectedComponents(X.astype(np.uint8), connectivity=8)
        if n > 1:
            edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            loose = X & ~np.isin(lab, edge[edge > 0])
            if loose.any():
                lost = (C & ~X).astype(np.uint8)
                _m, ll = cv2.connectedComponents(lost, connectivity=8)
                near = cv2.dilate(loose.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                ids = np.unique(ll[near & (lost > 0)])
                if len(ids):
                    add |= np.isin(ll, ids[ids > 0]).reshape(h, 2, w, 2).any(axis=(1, 3))
        # a fine element meeting a current one at a corner only
        a, b, c, d_ = X[:-1, :-1], X[:-1, 1:], X[1:, :-1], X[1:, 1:]
        bad = ((a & d_ & ~b & ~c) | (b & c & ~a & ~d_)) & (cur[:-1, :-1] | cur[:-1, 1:] | cur[1:, :-1] | cur[1:, 1:])
        wy, wx = np.nonzero(bad)
        for dy in (0, 1):
            for dx in (0, 1):
                add[(wy + dy) // 2, (wx + dx) // 2] = True
        add &= ~Z
        if not add.any():
            break
        Z |= add
    return Z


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
    F = np.zeros((2 * n_m, 2))
    out = []
    _grid_elements(rho, cells, mid, blk, owner, interp, out, F)
    _grid_nodes(node, _factor_solve(out, F), mid, blk, interp)
    return node


def _grid_elements(rho: np.ndarray, cells: np.ndarray, mid: np.ndarray, blk: np.ndarray,
                   owner: np.ndarray, interp: np.ndarray, out: list, F: np.ndarray) -> None:
    """Adds the elements `cells` of the analysis grid and its coarse blocks to the system
    (`_reduction`, `_assemble`)."""
    h, w = rho.shape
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


def _factor_solve(out: list, F: np.ndarray) -> np.ndarray:
    """Solution (unknowns x 2 load cases) of the system assembled in `out`, `F`."""
    N = len(F)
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
    return U


def _grid_nodes(node: np.ndarray, U: np.ndarray, mid: np.ndarray, blk: np.ndarray, interp: np.ndarray) -> None:
    """Displacements of the nodes of the analysis grid into `node` (2 load cases, h + 1, w + 1, 2)
    from the solution `U`: the unknowns, then the nodes following a coarse block."""
    B = MECH_COARSE
    hb, wb = blk.shape
    my, mx = np.nonzero(mid >= 0)
    k = mid[my, mx]
    for comp in range(2):
        node[:, my, mx, comp] = U[2 * k + comp].T
    if interp.any():
        # a node following its coarse block: bilinear between the block's corners (unknowns or held)
        V = _upsample(_upsample(node[:, :hb * B + 1:B, :wb * B + 1:B], 1), 2)
        iy, ix = np.nonzero(interp)
        node[:, iy, ix] = V[:, iy, ix]


def solve_fine(rho: np.ndarray, cells: np.ndarray, R: np.ndarray, C: np.ndarray, Z: np.ndarray) -> tuple:
    """`solve` on a mixed grid: the elements of the zone `Z` (bool, analysis grid) as 2 x 2 fine
    elements (density `R`, kept `C`: sim_grid split 2; a quarter of the weight each), the others as
    in `solve` (the coarse blocks keep MECH_DEEP_MM away from the zone: no fine node on their side).
    A fine node on the side of a current element follows the two ends of that side. Returns (nodes
    of the analysis grid as `solve`, displacement of the centre of each fine element (2 load cases,
    n, 2), their rows and columns on the fine grid); the nodes of the analysis grid inside the zone
    mean nothing."""
    h, w = rho.shape
    cn = cells & ~Z
    cf = C & np.repeat(np.repeat(Z, 2, 0), 2, 1)
    fy, fx = np.nonzero(cf)
    node = np.zeros((2, h + 1, w + 1, 2), np.float64)
    uF = np.zeros((2, len(fy), 2), np.float64)
    usedF = np.zeros((2 * h + 1, 2 * w + 1), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            usedF[dy:2 * h + dy, dx:2 * w + dx] |= cf
    usedN = usedF[::2, ::2].copy()
    for dy in (0, 1):
        for dx in (0, 1):
            usedN[dy:h + dy, dx:w + dx] |= cn
    _mid, _n, blk, owner, interp = _reduction(rho, cn, usedN)
    # fine nodes on a side of a current element (a horizontal side: even row, odd column)
    cp = np.pad(cn, 1)
    hang = np.zeros_like(usedF)
    hang[::2, 1::2] = (cp[:-1, 1:-1] | cp[1:, 1:-1]) & usedF[::2, 1::2]
    hang[1::2, ::2] = (cp[1:-1, :-1] | cp[1:-1, 1:]) & usedF[1::2, ::2]
    master = usedF & ~hang
    master[::2, ::2] = usedN & ~interp
    master[0, :] = master[-1, :] = master[:, 0] = master[:, -1] = False      # held by the frame
    midF = np.full(usedF.shape, -1, np.int64)
    my, mx = np.nonzero(master)
    midF[my, mx] = np.arange(len(my))
    if not len(my):
        return node, uF, fy, fx
    mid = midF[::2, ::2]
    F = np.zeros((2 * len(my), 2))
    out = []
    # fine elements: a node on a current element's side takes the unknowns of its two ends, half each
    cy = np.stack([fy + 1, fy + 1, fy, fy], 1)
    cx = np.stack([fx, fx + 1, fx + 1, fx], 1)
    ms = np.full(cy.shape + (2,), -1, np.int64)
    ms[..., 0] = midF[cy, cx]
    ws = np.zeros(cy.shape + (2,), np.float64)
    ws[..., 0] = ms[..., 0] >= 0
    hg = hang[cy, cx]
    if hg.any():
        Y, X = cy[hg], cx[hg]
        hz = (Y % 2 == 0).astype(np.int64)         # on a horizontal side: its ends left and right
        ends = np.stack([midF[Y - 1 + hz, X - hz], midF[Y + 1 - hz, X + hz]], 1)
        ms[hg] = ends
        ws[hg] = np.where(ends >= 0, 0.5, 0.0)
    st = R[fy, fx].astype(np.float64)
    mixed = hg.any(axis=1)
    plain = ~mixed
    mp = ms[plain][..., :1]
    _assemble(mp, (mp >= 0).astype(np.float64), st[plain], st[plain] / 16, out, F, binary=True)
    if mixed.any():
        _assemble(ms[mixed], ws[mixed], st[mixed], st[mixed] / 16, out, F)
    _grid_elements(rho, cn, mid, blk, owner, interp, out, F)
    U = _factor_solve(out, F)
    _grid_nodes(node, U, mid, blk, interp)
    k = np.where(ms >= 0, ms, 0)
    for c in range(4):
        for s in range(2):
            for comp in range(2):
                uF[:, :, comp] += 0.25 * ws[:, c, s] * U[2 * k[:, c, s] + comp].T
    return node, uF, fy, fx


def _bridge_cells(shape: tuple, f: int, bridges, bridge_px: float) -> np.ndarray:
    """Elements of the analysis grid (`shape`, `f` pixels each) on the `bridges` (as `sim_grid`)
    and one element around them, bool."""
    out = np.zeros(shape, np.uint8)
    for b in bridges:
        wd = float(b[4]) if len(b) > 4 else bridge_px
        cv2.line(out, (int(b[0] // f), int(b[1] // f)), (int(b[2] // f), int(b[3] // f)), 1,
                 int(round(wd / f)) + 2, cv2.LINE_4)
    return out > 0


def _reach(cells: np.ndarray, ppm: float, reach_mm: float, skip: np.ndarray | None = None) -> tuple:
    """Material across the wide openings (setting `mech_across`, `_jump_across`): pairs (element on
    an opening, element of material across it) of flat indices. MECH_ACROSS_RAYS rays leave each
    element of material on an opening (not those going straight into material) to the first
    material they meet within `reach_mm`; kept, the rays that cross an opening wider than
    MECH_JUMP_MM somewhere (the jump reaches across the narrower ones already: nothing changes along
    them, nor for the reference piece; a ray along a narrow opening, or onto a bump of the edge
    next to it, is not kept). The rays step by the distance to the nearest material (a few steps
    across a wide opening). `skip`: elements taken as void (the bridges: a long bridge across a
    wide opening is a thin strip that moves relative to the material along it, and no bridge lands
    on a bridge)."""
    h, w = cells.shape
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64))
    cpm = ppm / pool(ppm)                                  # elements per mm
    wide, far = 0.5 * MECH_JUMP_MM * cpm, reach_mm * cpm
    if far <= 2 * wide:
        return none
    if skip is not None:
        cells = cells & ~skip
    void = (~cells).astype(np.uint8)
    edge = cells & (cv2.dilate(void, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0)
    ey, ex = np.nonzero(edge)
    n, K = len(ey), MECH_ACROSS_RAYS
    if not n:
        return none
    dist = cv2.distanceTransform(void, cv2.DIST_L2, 5).ravel()
    occ = cells.ravel()
    a = np.arange(K) * (2 * np.pi / K)
    src = np.repeat(ey * w + ex, K)
    X0, Y0 = np.repeat(ex, K).astype(np.float32), np.repeat(ey, K).astype(np.float32)
    dx, dy = np.tile(np.cos(a), n).astype(np.float32), np.tile(np.sin(a), n).astype(np.float32)
    t = np.ones(n * K, np.float32)
    crossed = np.zeros(n * K, bool)                       # met void wider than MECH_JUMP_MM
    got = []
    alive = np.arange(n * K)
    first = True
    while len(alive):
        px = np.rint(X0[alive] + dx[alive] * t[alive]).astype(np.int64)
        py = np.rint(Y0[alive] + dy[alive] * t[alive]).astype(np.int64)
        ins = (px >= 0) & (px < w) & (py >= 0) & (py < h)       # out of the sheet: nothing met
        alive, idx = alive[ins], py[ins] * w + px[ins]
        mat = occ[idx]
        if first:                                              # straight into material: not across
            first = False
        elif mat.any():
            hit = alive[mat & crossed[alive]]
            got.append((src[hit], idx[mat & crossed[alive]]))
        alive, idx = alive[~mat], idx[~mat]
        dd = dist[idx]
        crossed[alive] |= dd > wide
        t[alive] += np.maximum(np.float32(0.5), dd - np.float32(1.5))
        alive = alive[t[alive] <= far]
    if not got:
        return none
    s, i = (np.concatenate(v) for v in zip(*got))
    return s, i


def _jump(M: np.ndarray, cells: np.ndarray, f: int, ppm: float, lo: np.ndarray | None = None) -> np.ndarray:
    """Displacement `M` (per element) minus the least one of the material within MECH_JUMP_MM
    (`lo`: the least displacement of each element, when it is not `M`)."""
    r = max(1, int(round(MECH_JUMP_MM * ppm / f)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    low = cv2.erode(np.where(cells, M if lo is None else lo, np.float32(np.inf)).astype(np.float32), k,
                    borderType=cv2.BORDER_CONSTANT, borderValue=float(np.inf))
    return np.where(cells, M - low, 0).astype(np.float32)


def _motion(nd: np.ndarray) -> tuple:
    """(x, y displacement, rotation) of each element from the displacements `nd` of its nodes
    (h + 1, w + 1, 2), in the grid's axes (y down; the y dofs come out flipped, see _ke)."""
    ux, uy = nd[..., 0], -nd[..., 1]
    cx = 0.25 * (ux[:-1, :-1] + ux[1:, :-1] + ux[:-1, 1:] + ux[1:, 1:])
    cy = 0.25 * (uy[:-1, :-1] + uy[1:, :-1] + uy[:-1, 1:] + uy[1:, 1:])
    dyx = 0.5 * (uy[:-1, 1:] - uy[:-1, :-1] + uy[1:, 1:] - uy[1:, :-1])     # d uy / dx
    dxy = 0.5 * (ux[1:, :-1] - ux[:-1, :-1] + ux[1:, 1:] - ux[:-1, 1:])     # d ux / dy
    return cx, cy, 0.5 * (dyx - dxy)


def _diff(g: np.ndarray, m: np.ndarray, axis: int, step: float) -> np.ndarray:
    """Derivative of `g` along `axis` on the elements `m` of a lattice of spacing `step`: central
    where both neighbours are elements, one-sided where one is, 0 where none is."""
    n = g.shape[axis]
    gp, gm = np.zeros_like(g), np.zeros_like(g)
    mp, mm = np.zeros_like(m), np.zeros_like(m)
    lo, hi = [slice(None)] * 2, [slice(None)] * 2
    lo[axis], hi[axis] = slice(0, n - 1), slice(1, n)
    lo, hi = tuple(lo), tuple(hi)
    gp[lo], mp[lo] = g[hi], m[hi]
    gm[hi], mm[hi] = g[lo], m[lo]
    return np.where(mp & mm, (gp - gm) / (2 * step),
                    np.where(mp, (gp - g) / step, np.where(mm, (g - gm) / step, 0.0)))


def _jump_across(J: np.ndarray, M: np.ndarray, motion: tuple, reach: tuple) -> np.ndarray:
    """The jump `J` raised, on the elements of `reach` (`_reach`), to the motion of the material
    across the opening relative to the element (`motion`: `_motion`, `M` the displacement of the
    elements), only from material that moves less, and less the rigid motion of the element (its
    translation and rotation) carried to the other end when that explains more of it: two points
    of a piece swinging as a whole (an eye in a face) do not move relative to each other."""
    src, hit = reach
    if not len(src):
        return J
    w = J.shape[1]
    cx, cy, rot = (np.ravel(a) for a in motion)
    Mf = M.ravel()
    ex, ey = (hit % w - src % w).astype(np.float64), (hit // w - src // w).astype(np.float64)
    r = rot[src]
    ux, uy = cx[hit] - cx[src], cy[hit] - cy[src]
    # (the rotation carried far: a strip bending a little would pull hard on a long bridge; the
    # plain relative motion bounds it)
    rel = np.minimum(np.hypot(ux, uy), np.hypot(ux + r * ey, uy - r * ex))
    rel = np.where(Mf[hit] < Mf[src], rel, 0.0).astype(np.float32)
    out = J.ravel().copy()
    np.maximum.at(out, src, rel)
    return out.reshape(J.shape)


def _fields(node: np.ndarray, cells: np.ndarray, ppm: float, dirs: np.ndarray, fine=None,
            across_mm: float = 0.0, skip: np.ndarray | None = None) -> tuple:
    """(displacement per direction and element, its largest jump, the direction of it, elements of
    material, displacement vector per load case and element (2, h, w, 2: x, y down), `dirs`). `dirs`: `directions`. `fine`: (zone, displacement of the fine elements, their rows,
    columns: `solve_fine`); an element of the zone has the mean displacement of its fine elements
    of material, and its jump goes from the most mobile of them to the least mobile around.
    `across_mm`: the jump also measured across the openings, this far (`_reach`, `skip` taken as
    void; 0: not)."""
    cell = 0.25 * (node[:, :-1, :-1] + node[:, 1:, :-1] + node[:, :-1, 1:] + node[:, 1:, 1:])
    f = pool(ppm)
    h, w = cells.shape
    if fine is not None:
        Z, uF, fy, fx = fine
        py, px = fy // 2, fx // 2
        has = np.zeros((h, w), bool)
        has[py, px] = True
        cells = (cells & ~Z) | has
        cnt = np.maximum(np.bincount(py * w + px, minlength=h * w).reshape(h, w), 1)
        g = np.empty((2 * h, 2 * w), np.float32)
    reach = _reach(cells, ppm, across_mm, skip) if across_mm > 0 else None
    # motion of the elements per load case, in the grid's axes (x, y down: the y dofs come out
    # flipped, see _ke) and the rotation (across the openings only); linear: a direction combines
    # them as the displacements
    motions = []
    for c in range(2):
        cx, cy, rot = _motion(node[c])
        if fine is not None:
            # the zone's elements: the mean motion of their fine elements (not all the corners of
            # an element of the zone are solved)
            mf = np.zeros((2 * h, 2 * w), bool)
            mf[fy, fx] = True
            gx, gy = np.zeros((2 * h, 2 * w)), np.zeros((2 * h, 2 * w))
            gx[fy, fx], gy[fy, fx] = uF[c][:, 0], -uF[c][:, 1]
            rf = (np.where(mf, 0.5 * (_diff(gy, mf, 1, 0.5) - _diff(gx, mf, 0, 0.5)), 0.0) if reach is not None
                  else np.zeros((2 * h, 2 * w)))
            cx, cy, rot = (np.where(has, z.reshape(h, 2, w, 2).sum(axis=(1, 3)) / cnt, m)
                           for z, m in zip((gx, gy, rf), (cx, cy, rot)))
        motions.append((cx, cy, rot))
    U = np.stack([np.stack(m[:2], -1) for m in motions]).astype(np.float32)
    Ms = []
    J = case = None
    for k, (a, b) in enumerate(dirs):
        u = a * cell[0] + b * cell[1]
        M = np.where(cells, np.hypot(u[..., 0], u[..., 1]), 0).astype(np.float32)
        if fine is None:
            Jk = _jump(M, cells, f, ppm)
        else:
            v = a * uF[0] + b * uF[1]
            mf = np.hypot(v[:, 0], v[:, 1]).astype(np.float32)
            g[:] = 0
            g[fy, fx] = mf
            mean = g.reshape(h, 2, w, 2).sum(axis=(1, 3)) / cnt
            g[:] = -np.inf
            g[fy, fx] = mf
            hi = np.where(has, g.reshape(h, 2, w, 2).max(axis=(1, 3)), M)
            g[:] = np.inf
            g[fy, fx] = mf
            lo = np.where(has, g.reshape(h, 2, w, 2).min(axis=(1, 3)), M)
            Jk = _jump(hi, cells, f, ppm, lo)
            M = np.where(has, mean, M).astype(np.float32)
        if reach is not None:
            Jk = _jump_across(Jk, M, tuple(a * m0 + b * m1 for m0, m1 in zip(*motions)), reach)
        Ms.append(M)
        if J is None:
            J, case = Jk, np.zeros((h, w), np.uint8)
        else:
            more = Jk > J
            J = np.where(more, Jk, J)
            case[more] = k
    return np.stack(Ms), J, case, cells, U, np.asarray(dirs, np.float64)


def _refine_mm(p) -> float:
    return float(getattr(p, "mech_refine_mm", 0.0) or 0.0)


def _across_mm(p) -> float:
    """How far the jump is measured across the openings: the longest structural bridge with the
    setting `mech_across`, else 0."""
    return float(p.bridge_max_mm) if getattr(p, "mech_across", False) else 0.0


def _analyse(work: np.ndarray, p, bridges, bridge_px: float | None = None) -> tuple:
    """`_fields` of the material `work` (non-zero) with the `bridges` cut in it (see sim_grid), for
    the settings `p` (resolution, narrowest opening, bridge width, directions, local refinement,
    jump across the openings)."""
    ppm = p.px_per_mm
    bpx = p.bridge_width_mm * ppm if bridge_px is None else bridge_px
    rho, cells = sim_grid(work, ppm, p.min_opening_mm, bridges, bpx)
    dirs = directions(_n_dirs(p))
    across = _across_mm(p)
    skip = _bridge_cells(cells.shape, pool(ppm), bridges, bpx) if across > 0 else None
    thin = _refine_mm(p)
    if thin > 0:
        R, C, share = fine_grid(work, ppm, p.min_opening_mm, bridges, bpx)
        Z = refine_zone(share, cells, C, bridges, p, thin)
        if Z.any():
            node, uF, fy, fx = solve_fine(rho, cells, R, C, Z)
            return _fields(node, cells, ppm, dirs, (Z, uF, fy, fx), across, skip)
    return _fields(solve(rho, cells), cells, ppm, dirs, None, across, skip)


def reference(p) -> float:
    """Jump of the reference piece: a square of `p.mech_piece_mm` in an opening MECH_REF_GAP_MM
    wide, held by one bridge `p.bridge_width_mm` wide on its side (the most it moves), analysed as
    the stencils (grid, directions, local refinement)."""
    key = (round(p.mech_piece_mm, 3), round(p.bridge_width_mm, 3), p.px_per_mm, round(p.min_opening_mm, 3),
           _n_dirs(p), round(_refine_mm(p), 3), round(_across_mm(p), 3))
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
    _M, J, _case, cells, _U, _dirs = _analyse(work, p, br, 2 * hb)
    f = pool(ppm)
    piece = np.zeros(cells.shape, bool)
    piece[(c - a) // f:(c + a) // f, (c - a) // f:(c + a) // f] = True
    v = float(J[piece & cells].max()) if (piece & cells).any() else 0.0
    v = v if v > 0 else 1e-30
    with _LOCK:
        _REF[key] = v
    return v


class Mobility:
    """Mobility of the material of a stencil (see the module notes), on the analysis grid.
    `idx`: mobility per element (largest over the load directions), `case`: that direction (index
    in `directions`), `M`: displacement per direction divided by the reference jump, `cells`:
    elements of material, `f`: full-resolution pixels per element, `U`: displacement vector per
    load case (see `vec`)."""

    def __init__(self, M, J, case, cells, U, dirs, ref, ppm):
        """`M`, `J`, `case`, `cells`, `U`, `dirs`: `_fields` of the analysis (not divided by the
        reference jump `ref`)."""
        self.cells, self.ref, self.f = cells, ref, pool(ppm)
        self.M = (M / ref).astype(np.float32)
        self.case = case
        self.idx = (J / ref).astype(np.float32)
        self.U, self.dirs = (U / ref).astype(np.float32), dirs
        self._near = None

    def vec(self, case: int, x, y) -> tuple:
        """Displacement vector (x, y down; divided by the reference jump) under the load direction
        `case` at full-resolution points, from the nearest element of material (a point just off
        the material: a bridge's landing)."""
        h, w = self.cells.shape
        if self._near is None:
            near = np.arange(h * w).reshape(h, w)
            if self.cells.any() and not self.cells.all():
                _d, lab = cv2.distanceTransformWithLabels((~self.cells).astype(np.uint8), cv2.DIST_L2, 5,
                                                          labelType=cv2.DIST_LABEL_PIXEL)
                zy, zx = np.nonzero(self.cells)
                of = np.zeros(int(lab.max()) + 1, np.int64)
                of[lab[zy, zx]] = zy * w + zx
                near = of[lab]
            self._near = near
        cy, cx = self.cell(x, y)
        k = self._near[cy, cx]
        a, b = self.dirs[case]
        U = self.U.reshape(2, h * w, 2)
        v = a * U[0, k] + b * U[1, k]
        return v[..., 0], v[..., 1]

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
    h.update(repr((work.shape, p.px_per_mm, p.min_opening_mm, p.bridge_width_mm, _n_dirs(p), _refine_mm(p), _across_mm(p),
                   sorted(tuple(round(float(v), 1) for v in b) for b in bridges))).encode())
    h.update(np.ascontiguousarray(work > 0).tobytes())
    return h.digest()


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
        raw = _analyse(work, p, bridges)
        _keep(key, raw)
    return Mobility(*raw, reference(p), p.px_per_mm)
