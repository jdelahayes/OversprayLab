"""SVG export (units in mm), compatible with Silhouette Studio and Inkscape.

Text written into the exported files (titles, layer names, comments, swatches, file names) follows
the interface language: English by default, French with lang="fr".
"""
from __future__ import annotations

import contextvars
import io
import json
import math
import zipfile

import cv2
import numpy as np

from . import split as splitmod
from .pdf_sheet import Pdf, text_width, wrap
from .pipeline import (Result, bgr_hex, layer_stats, layer_view, pieces_alone, positioning, registration_shapes,
                       simulate, simulate_sheet, stencil_name, stencils, support_overlap, whole_sheet)

CUT = 'fill="none" stroke="#ff0000" stroke-width="0.1"'

# ---------------------------------------------------------------- export language
_LANG = contextvars.ContextVar("overspraylab_export_lang", default="en")
_FR = {
    "OversprayLab - Silhouette Studio file: one compound path per stencil (openings, sheet outline and marks)":
        "OversprayLab - fichier Silhouette Studio : un tracé composé par pochoir (ouvertures, contour de la feuille et repères)",
    "Stencils for Silhouette Studio": "Pochoirs pour Silhouette Studio",
    "Layer": "Couche", "outline": "contours", "primer": "sous-couche", "Primer": "Sous-couche", "colour": "couleur", "material": "matériau", "custom": "personnalisé",
    "Stencil layer": "Pochoir couche", "Overview of all layers": "Aperçu de toutes les couches",
    "OversprayLab - overview (do not cut)": "OversprayLab - aperçu (ne pas découper)",
    "Registration dimensions (do not cut)": "Cotes de calage (ne pas découper)",
    "OversprayLab stencils": "Pochoirs OversprayLab",
    "OversprayLab - Inkscape project: one layer per stencil, image and previews as background layers":
        "OversprayLab - projet Inkscape : un calque par pochoir, image et aperçus en calques de fond",
    "Support": "Support", "Original image (layout)": "Image d'origine (mise en page)",
    "Preview (flat colours)": "Aperçu (aplats)", "Preview (simulated render)": "Aperçu (rendu simulé)",
    "Layer colours (do not cut)": "Couleurs des couches (ne pas découper)",
    "Colours (spraying order)": "Couleurs (ordre de pulvérisation)",
    "Registration: from the support's top-left corner (mm), crosses": "Calage : depuis le coin haut-gauche du support (mm), croix",
    "Sheet edges: left": "Bords de la feuille : gauche", "top": "haut",
    "top-left": "haut-gauche", "top-right": "haut-droite", "bottom-left": "bas-gauche", "bottom-right": "bas-droite",
    # file names
    "layer": "couche", "of": "sur", "overview": "apercu", "simulated_render": "rendu_simule",
    "outline_mask": "masque_contours", "subject_mask": "masque_sujet", "silhouette_mask": "masque_silhouette",
    "flat_mask": "masque_aplats",
    "colour_point_mask": "masque_point_couleur",
    "excluded_area": "zone_exclue",
    "effect_mask": "masque_effet",
    "_outline": "_contours", "_primer": "_sous-couche",
    "spray_sheet": "fiche_pulverisation",
    # PDF spraying sheet
    "Spraying sheet": "Fiche de pulvérisation", "Stencil sheet": "Feuille du pochoir", "Image": "Image",
    "Layer colours (spraying order)": "Couleurs des couches (ordre de pulvérisation)",
    "RGB": "RVB", "cut": "découpe", "bridges": "ponts",
    "{n} stencils sprayed one after the other: {names}": "{n} pochoirs pulvérisés l'un après l'autre : {names}",
    "Support (no paint)": "Support (pas de peinture)",
    "Tone left to the bare support": "Teinte laissée au support nu",
    "Ruler registration, from the support's top-left corner": "Calage à la règle, depuis le coin haut-gauche du support",
    "Pencil a cross at each dimension, then lay each layer with its cross windows on the marks.":
        "Tracez au crayon une croix à chaque cote, puis posez chaque couche en alignant ses fenêtres en croix sur les traits.",
    "Cross": "Croix", "from the left": "depuis la gauche", "from the top": "depuis le haut",
    "from the right": "depuis la droite", "from the bottom": "depuis le bas", "off the support": "hors du support",
    "Sheet edges": "Bords de la feuille", "from the left edge": "du bord gauche", "from the top edge": "du haut",
    "from the right edge": "de la droite", "from the bottom edge": "du bas",
    "Registration": "Calage",
    "The sheet goes around the support: lay each layer with the support's corners in its registration marks.":
        "La feuille entoure le support : posez chaque couche en plaçant les angles du support dans ses repères de calage.",
    "Spray the layers in order, from the first to the last; let each coat dry before laying the next stencil.":
        "Pulvérisez les couches dans l'ordre, de la première à la dernière ; laissez sécher chaque passe avant de poser le pochoir suivant.",
    "Simulated render": "Rendu simulé",
    # PDF of the layers (hand cutting)
    "actual_size": "taille_reelle", "page": "page", "row": "rangée", "column": "colonne",
    "Print at 100 % (actual size) and check the 50 mm bar with a ruler.":
        "Imprimez à 100 % (taille réelle) et vérifiez la barre de 50 mm à la règle.",
    "Grey: cut out. Dotted line: sheet edge (not cut).": "Gris : à évider. Pointillé : bord de la feuille (non découpé).",
    "Grey: cut out.": "Gris : à évider.",
    # stencil cut into pieces
    "piece": "morceau", "Piece": "Morceau", "pieces": "morceaux",
    "OversprayLab - one piece of a stencil, placed at the origin: one compound path (edge, openings, registration holes and marks)":
        "OversprayLab - un morceau de pochoir, placé à l'origine : un tracé composé (bord, ouvertures, trous de calage et repères)",
    "OversprayLab - one piece of a stencil, in its place on its material sheet (the page): one compound path (edge, openings, registration holes and marks)":
        "OversprayLab - un morceau de pochoir, à sa place sur sa feuille de matière (la page) : un tracé composé (bord, ouvertures, trous de calage et repères)",
    "OversprayLab - Silhouette Studio file: one compound path per piece of stencil (edge, openings, registration holes and marks), each piece at the origin":
        "OversprayLab - fichier Silhouette Studio : un tracé composé par morceau de pochoir (bord, ouvertures, trous de calage et repères), chaque morceau à l'origine",
    "OversprayLab - one piece of a stencil, left a whole material sheet (the page, whose edge is not cut): one compound path (openings, registration marks)":
        "OversprayLab - un morceau de pochoir, laissé en feuille de matière entière (la page, dont le bord n'est pas découpé) : un tracé composé (ouvertures, repères de calage)",
    "Each stencil is painted in {n} pieces ({rows} x {cols}), laid one after the other; each piece is a whole material sheet, solid at least {m} mm past its seams, which masks its neighbours.":
        "Chaque pochoir est peint en {n} morceaux ({rows} x {cols}), posés l'un après l'autre ; chaque morceau est une feuille de matière entière, pleine sur au moins {m} mm au-delà de ses jointures, ce qui masque ses voisins.",
    "Assembly of the pieces": "Assemblage des morceaux",
    "Each stencil is cut into {n} pieces ({rows} x {cols}) that overlap by {ov} mm.":
        "Chaque pochoir est découpé en {n} morceaux ({rows} x {cols}) qui se recouvrent de {ov} mm.",
    "Each stencil is cut into {n} pieces ({rows} x {cols}), laid edge to edge.":
        "Chaque pochoir est découpé en {n} morceaux ({rows} x {cols}), posés bord à bord.",
    "Lay each piece over its neighbour so that the shared strips match (same openings) and the registration holes are one over the other, then tape the seams on both sides: the tape also covers the holes.":
        "Posez chaque morceau sur son voisin de façon que les bandes communes coïncident (mêmes ouvertures) et que les trous de calage soient l'un sur l'autre, puis scotchez les jointures des deux côtés : le scotch bouche aussi les trous.",
    "Butt the pieces edge to edge and tape the seams on the back.":
        "Posez les morceaux bord à bord et scotchez les jointures au dos.",
    "Piece names: row letter (A at the top), then column number (1 on the left). Each stencil has its own seams.":
        "Nom des morceaux : lettre de la rangée (A en haut), puis numéro de la colonne (1 à gauche). Chaque pochoir a ses propres jointures.",
    "Material sheets needed: {n} of {w} x {h} mm ({k} pieces per sheet).":
        "Feuilles de matière nécessaires : {n} de {w} x {h} mm ({k} morceaux par feuille).",
    "Material sheets needed: {n} of {w} x {h} mm (one piece per sheet).":
        "Feuilles de matière nécessaires : {n} de {w} x {h} mm (un morceau par feuille).",
    "Pieces to cut: {n}.": "Morceaux à découper : {n}.",
    "material that falls: add a manual bridge": "de la matière tombe : ajoutez un pont manuel",
    "Grey: cut out. Dotted line: box of the piece (not cut).": "Gris : à évider. Pointillé : cadre du morceau (non découpé).",
    # piece by piece
    "Pieces, one after the other": "Pose morceau par morceau",
    "Each stencil is painted in {n} pieces ({rows} x {cols}), laid one after the other; past its seams each piece is solid for {m} mm, which masks its neighbours.":
        "Chaque pochoir est peint en {n} morceaux ({rows} x {cols}), posés l'un après l'autre ; au-delà de ses jointures, chaque morceau est plein sur {m} mm, ce qui masque ses voisins.",
    "Pencil the crosses of each piece on the support with the ruler (table below, from the support's top-left corner). For each layer, lay each piece with its cross windows on its crosses, spray, remove it, then go on with the next piece; cover the cross windows with tape before spraying.":
        "Tracez au crayon les croix de chaque morceau sur le support, à la règle (tableau ci-dessous, depuis le coin haut-gauche du support). Pour chaque couche, posez chaque morceau en alignant ses fenêtres en croix sur ses croix, pulvérisez, retirez-le, puis passez au morceau suivant ; couvrez les fenêtres en croix de scotch avant de pulvériser.",
    "Crosses marked * fall where a layer paints: draw them again with the ruler once painted over.":
        "Les croix marquées * tombent là où une couche peint : retracez-les à la règle une fois recouvertes.",
    "Piece names: row letter (A at the top), then column number (1 on the left). Each stencil has its own seams; a piece that paints nothing in a stencil is not cut.":
        "Nom des morceaux : lettre de la rangée (A en haut), puis numéro de la colonne (1 à gauche). Chaque pochoir a ses propres jointures ; un morceau qui ne peint rien dans un pochoir n'est pas découpé.",
    "Registration crosses of the pieces, from the support's top-left corner": "Croix de calage des morceaux, depuis le coin haut-gauche du support",
    "Cross 1": "Croix 1", "Cross 2": "Croix 2", "no room": "pas de place",
    "not cut (paint nothing): {labels}": "non découpés (ne peignent rien) : {labels}",
    "openings cut by a seam: {n}": "ouvertures coupées par une jointure : {n}",
}
_CORNERS_EN = {"haut-gauche": "top-left", "haut-droite": "top-right", "bas-gauche": "bottom-left", "bas-droite": "bottom-right"}


def T(en: str) -> str:
    """Text in the export language (English source string)."""
    return _FR.get(en, en) if _LANG.get() == "fr" else en


def _kind(L, sep: str = " - ") -> str:
    """Kind of a stencil appended to its number: outline stencil or primer (empty for a colour layer)."""
    return f"{sep}{T(L.kind)}" if L.kind in ("outline", "primer") else ""


def _name(L) -> str:
    """Short name of a stencil: "Layer 2", "Layer 3.1" (a layer cut into several stencils),
    "Layer 4 (outline)", "Primer"."""
    if L.kind == "primer":
        return T("Primer")
    return f"{T('Layer')} {stencil_name(L)}" + (f" ({T('outline')})" if L.kind == "outline" else "")


def _num2(L) -> str:
    """Number of a stencil in file and layer names: "03", "03.1" (layer cut into several stencils)."""
    return f"{L.index:02d}" + (f".{L.part}" if getattr(L, "part", 0) else "")


def _lid(L) -> str:
    """id of a stencil's layer or path: "03", "03_1"."""
    return _num2(L).replace(".", "_")


def _count(res) -> int:
    """Number of stencils counted in "layer n/N": the primer (layer 0) is not counted."""
    return sum(L.kind != "primer" for L in res.layers)


def _corner(fr_name: str) -> str:
    return T(_CORNERS_EN.get(fr_name, fr_name))


def _f(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


CORNER_DEG = 55  # beyond this change of direction, the vertex stays a sharp corner


def path_d(pts: np.ndarray, smooth: bool, tol_mm: float = 0.12) -> str:
    """Closed outline -> SVG path (see `path_segs`)."""
    fmt = {"M": lambda x, y: f"M{_f(x)},{_f(y)}", "L": lambda x, y: f"L{_f(x)},{_f(y)}",
           "C": lambda x1, y1, x2, y2, x, y: f"C{_f(x1)},{_f(y1)} {_f(x2)},{_f(y2)} {_f(x)},{_f(y)}"}
    return " ".join(fmt[s[0]](*s[1:]) for s in path_segs(pts, smooth, tol_mm)) + " Z"


def path_segs(pts: np.ndarray, smooth: bool, tol_mm: float = 0.12) -> list[tuple]:
    """Closed outline -> segments ("M", x, y), ("L", x, y), ("C", x1, y1, x2, y2, x, y) (closed
    after the last one), shared by the SVG and the PDF exports.

    Smoothing: the tangent at each vertex follows (next - previous); handles are limited to a third
    of the current segment AND so that the curve never strays more than ~1.5 x the tolerance from
    the chord (no "belly" on long straight segments); sharp corners (> CORNER_DEG) are kept.
    """
    max_bulge = max(0.15, 1.5 * tol_mm)
    pts = np.asarray(pts, np.float64)
    n = len(pts)
    if not smooth or n < 4:
        return [("M" if i == 0 else "L", x, y) for i, (x, y) in enumerate(pts)]
    prev = pts - np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0) - pts
    lp = np.linalg.norm(prev, axis=1) + 1e-9
    ln = np.linalg.norm(nxt, axis=1) + 1e-9
    cos_turn = (prev * nxt).sum(axis=1) / (lp * ln)
    corner = cos_turn < math.cos(math.radians(CORNER_DEG))
    tang = prev / lp[:, None] + nxt / ln[:, None]
    tang /= (np.linalg.norm(tang, axis=1) + 1e-9)[:, None]
    tang[corner] = 0
    parts = [("M", pts[0][0], pts[0][1])]
    for i in range(n):
        j = (i + 1) % n
        seg = ln[i]
        u = nxt[i] / seg
        h = []
        for t in (tang[i], tang[j]):
            s = abs(t[0] * u[1] - t[1] * u[0])  # sin(angle between tangent and chord)
            h.append(min(seg / 3, max_bulge / (0.75 * s)) if s > 1e-6 else seg / 3)
        c1 = pts[i] + tang[i] * h[0]
        c2 = pts[j] - tang[j] * h[1]
        if corner[i] and corner[j]:
            parts.append(("L", pts[j][0], pts[j][1]))
        else:
            parts.append(("C", c1[0], c1[1], c2[0], c2[1], pts[j][0], pts[j][1]))
    return parts


def _marks(res: Result, layer_index: int, part: int = 0) -> list[str]:
    """Sheet outline, registration marks and layer-number notches (`part`: see registration_shapes)."""
    p = res.params
    W, H = res.sheet_mm
    out = []
    if p.sheet_outline:
        out.append(f'<rect x="0" y="0" width="{_f(W)}" height="{_f(H)}" {CUT}/>')
    shapes, _ = registration_shapes(res, layer_index, part)
    for s in shapes:
        if s["type"] == "poly":
            d = "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in s["pts"]) + " Z"
            out.append(f'<path {CUT} d="{d}"/>')
        else:
            out.append(f'<circle cx="{_f(s["cx"])}" cy="{_f(s["cy"])}" r="{_f(s["r"])}" {CUT}/>')
    return out


def _header(W, H, title, comment=""):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<!-- {comment} -->\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{_f(W)}mm" height="{_f(H)}mm" '
            f'viewBox="0 0 {_f(W)} {_f(H)}">\n<title>{title}</title>\n')


def _num(v: float) -> str:
    s = f"{v:.1f}".rstrip("0").rstrip(".")
    return s.replace(".", ",") if _LANG.get() == "fr" else s


def positioning_text(res: Result) -> str | None:
    """Ruler dimensions on one line (sheet laid inside the support), None otherwise (and piece by
    piece: the crosses of the pieces are on the spraying sheet)."""
    if res.params.sheet_mode == "around" or not res.params.reg_dims or pieces_alone(res):
        return None
    pos = positioning(res)
    marks = " ; ".join(f"{_corner(m['coin'])} x={_num(m['x'])} y={_num(m['y'])}" for m in pos["reperes"])
    f = pos["feuille"]
    head = T("Registration: from the support's top-left corner (mm), crosses")
    return (f"{head} {marks}. "
            f"{T('Sheet edges: left')} {_num(f['gauche'])}, {T('top')} {_num(f['haut'])}.")


DIM = 'fill="none" stroke="#1565c0" stroke-width="0.25"'


def _dims_body(res: Result) -> list[str]:
    """Dimensions layer (sheet coordinates): support edge, dimension lines to each cross, values."""
    pos = positioning(res)
    ox, oy = res.sup_off_mm
    sw, sh = res.support_mm
    fs = 3.2
    body = [f'<rect x="{_f(ox)}" y="{_f(oy)}" width="{_f(sw)}" height="{_f(sh)}" {DIM} stroke-dasharray="2,1"/>']
    for m in pos["reperes"]:
        x, y = ox + m["x"], oy + m["y"]              # cross in sheet coordinates
        body.append(f'<path {DIM} stroke-dasharray="1,1" d="M{_f(ox)},{_f(y)} L{_f(x)},{_f(y)} '
                    f'M{_f(x)},{_f(oy)} L{_f(x)},{_f(y)}"/>')
        left = m["coin"].endswith("gauche")
        tx = x + (2 if left else -2)
        ty = y + (6 if m["coin"].startswith("haut") else -4)
        body.append(f'<text x="{_f(tx)}" y="{_f(ty)}" font-family="sans-serif" font-size="{fs}" fill="#1565c0" '
                    f'text-anchor="{"start" if left else "end"}">x {_num(m["x"])} · y {_num(m["y"])}</text>')
    return body


def layer_svg(res: Result, L, material: dict | None = None) -> str:
    """Cut file of one layer: openings, bridges included, plus registration marks."""
    p = res.params
    W, H = res.sheet_mm
    outline = f" ({T(L.kind)})" if L.kind in ("outline", "primer") else ""
    comment = (f"OversprayLab - {T('Layer').lower()} {stencil_name(L)}/{_count(res)}{outline} - {T('colour')} {bgr_hex(L.color)} - "
               f"{T('material')}: {(material or {}).get('label', T('custom'))}")
    cal = positioning_text(res)
    if cal:
        comment += " - " + cal
    title = f"{T('Stencil layer')} {stencil_name(L)}{_kind(L)} ({bgr_hex(L.color)})"
    s = [_header(W, H, title, comment)]
    s.append('<g id="cut">')
    if L.paths:
        d = " ".join(path_d(pts, p.smooth_curves, p.tolerance_mm) for pts in L.paths)
        s.append(f'<path fill-rule="evenodd" {CUT} d="{d}"/>')
    s.extend(_marks(res, L.index, L.part))
    s.append("</g>\n</svg>\n")
    return "\n".join(s)


def overview_svg(res: Result) -> str:
    """Overview of all layers as flat colours on the support (not for cutting)."""
    p = res.params
    W, H = res.sheet_mm
    s = [_header(W, H, T("Overview of all layers"), T("OversprayLab - overview (do not cut)"))]
    bg = bgr_hex(res.support_color)
    s.append(f'<rect x="0" y="0" width="{_f(W)}" height="{_f(H)}" fill="#ffffff"/>')
    mx, my = res.sup_off_mm
    sw, sh = res.support_mm
    s.append(f'<rect x="{_f(mx)}" y="{_f(my)}" width="{_f(sw)}" height="{_f(sh)}" fill="{bg}" '
             f'stroke="#999" stroke-width="0.2"/>')
    for L in stencils(res):  # openings always lie on the support: no clip-path needed
        # (one path per stencil: those of a layer cut into several overlap)
        d = " ".join(path_d(pts, p.smooth_curves, p.tolerance_mm) for pts in L.paths)
        s.append(f'<path fill-rule="evenodd" fill="{bgr_hex(L.color)}" '
                 f'd="{d}"><title>{_name(L)}</title></path>')
    if positioning_text(res):
        s.append(f'<g id="dimensions"><title>{T("Registration dimensions (do not cut)")}</title>')
        s.extend(_dims_body(res))
        s.append("</g>")
    s.append("</svg>\n")
    return "\n".join(s)


def _img_href(img: np.ndarray, quality: int = 92, max_side: int = 4000) -> str:
    """BGR image -> JPEG data URI (embedded in the SVG).

    Silhouette Studio compatibility (verified): an embedded image is drawn as a black rectangle when
    it carries a clip-path or when it is a PNG inside a hidden layer. Hence JPEG only, and the image
    itself is cropped to the pixel instead of being clipped. Silhouette sometimes draws part of a
    large image in black depending on the zoom (tile rendering): that is a Silhouette display bug,
    the file is correct, so full resolution is kept.
    """
    import base64
    h, w = img.shape[:2]
    k = max_side / max(h, w)
    if k < 1:
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _layer(label: str, body: list[str], lid: str, visible: bool = True, locked: bool = False,
           opacity: float | None = None) -> str:
    style = [] if visible else ["display:none"]
    if opacity is not None:
        style.append(f"opacity:{opacity}")
    # hidden layer: style (Inkscape) + display attribute (read by other software, including
    # Silhouette Studio); when Inkscape shows the layer again, its style wins over the attribute.
    attrs = (f'id="{lid}" inkscape:groupmode="layer" inkscape:label="{label}"'
             + (f' style="{";".join(style)}"' if style else "")
             + ("" if visible else ' display="none"')
             + (' sodipodi:insensitive="true"' if locked else ""))
    return f"<g {attrs}>\n" + "\n".join(body) + "\n</g>"


def inkscape_svg(res: Result, material: dict | None = None) -> str:
    """Inkscape document: one layer per element, from back to front.

    Support (background, locked) · original image scaled and placed (locked) · flat-colour
    preview (hidden) · simulated render (hidden) · registration dimensions · one layer per
    stencil (cut lines + marks) in spraying order · colour swatches. Units: mm.
    """
    p = res.params
    ppm = p.px_per_mm
    W, H = res.sheet_mm
    mx, my = res.sup_off_mm
    sw, sh = res.support_mm
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- {T('OversprayLab - Inkscape project: one layer per stencil, image and previews as background layers')} -->",
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" '
        f'width="{_f(W)}mm" height="{_f(H)}mm" viewBox="0 0 {_f(W)} {_f(H)}">',
        f"<title>{T('OversprayLab stencils')}</title>",
        f'<sodipodi:namedview id="namedview" inkscape:document-units="mm" pagecolor="#ffffff" '
        f'inkscape:current-layer="layer{_lid(stencils(res)[-1]) if res.layers else "00"}"/>',
    ]
    # 1. Support
    out.append(_layer(T("Support"), [
        f'<rect id="support" x="{_f(mx)}" y="{_f(my)}" width="{_f(sw)}" height="{_f(sh)}" '
        f'fill="{bgr_hex(res.support_color)}" stroke="#999999" stroke-width="0.2"/>'
    ], "layer_support", locked=True))
    # 2. Original image, cropped / scaled / placed (part visible on the support)
    ih, iw = res.prepared.labels.shape
    x0, y0 = res.img_off_px[0] / ppm, res.img_off_px[1] / ppm
    out.append(_layer(T("Original image (layout)"), [
        f'<image id="original_image" x="{_f(x0)}" y="{_f(y0)}" width="{_f(iw / ppm)}" height="{_f(ih / ppm)}" '
        f'preserveAspectRatio="none" xlink:href="{_img_href(res.prepared.raw if res.prepared.raw is not None else res.prepared.resized)}"/>'
    ], "layer_image", locked=True))
    # 3. Flat preview: stencil openings as filled vector shapes, in spraying order
    body = []
    for L in stencils(res):         # one path per stencil (those of a layer overlap)
        d = " ".join(path_d(pts, p.smooth_curves, p.tolerance_mm) for pts in L.paths)
        if d:
            body.append(f'<path fill-rule="evenodd" fill="{bgr_hex(L.color)}" '
                        f'd="{d}"><title>{_name(L)}</title></path>')
    out.append(_layer(T("Preview (flat colours)"), body, "layer_preview", visible=False, locked=True))
    # 4. Simulated render (airbrush blur): common area of sheet and support, cropped to the pixel
    #    (no clip-path, badly handled by some software)
    (sx0, sy0, sx1, sy1), (sox, soy) = support_overlap(res)
    body = []
    if sx1 > sx0 and sy1 > sy0:
        part = simulate_sheet(res)[sy0 + soy:sy1 + soy, sx0 + sox:sx1 + sox]
        body.append(f'<image id="simulated_render" x="{_f((sx0 + sox) / ppm)}" y="{_f((sy0 + soy) / ppm)}" '
                    f'width="{_f((sx1 - sx0) / ppm)}" height="{_f((sy1 - sy0) / ppm)}" '
                    f'preserveAspectRatio="none" xlink:href="{_img_href(part)}"/>')
    out.append(_layer(T("Preview (simulated render)"), body, "layer_render", visible=False, locked=True))
    # 5. Registration dimensions (sheet laid inside the support): not to be cut
    if positioning_text(res):
        out.append(_layer(T("Registration dimensions (do not cut)"), _dims_body(res), "layer_dimensions", locked=True))
    # 6. One layer per stencil (cut lines + registration marks), last one on top
    n = _count(res)
    for L in stencils(res):
        kind = _kind(L)
        body = []
        if L.paths:
            d = " ".join(path_d(pts, p.smooth_curves, p.tolerance_mm) for pts in L.paths)
            body.append(f'<path fill-rule="evenodd" {CUT} d="{d}"/>')
        body.extend(_marks(res, L.index, L.part))
        out.append(_layer(f"{T('Layer')} {_num2(L)}/{n:02d}{kind} ({bgr_hex(L.color)})", body,
                          f"layer{_lid(L)}"))
    # 7. Swatches: one square per layer (≈ 50 × 50 px) in a column left of the sheet, with its code
    out.append(_layer(T("Layer colours (do not cut)"), _swatch_body(res), "layer_colours", locked=True))
    out.append("</svg>\n")
    return "\n".join(out)


def _marks_d(res: Result, layer_index: int, part: int = 0) -> list[str]:
    """Sheet outline and registration marks as path data, one closed subpath each (circles as
    4 cubic Béziers), to merge them with the openings into a single compound path."""
    W, H = res.sheet_mm
    out = []
    if res.params.sheet_outline:
        out.append(f"M0,0 L{_f(W)},0 L{_f(W)},{_f(H)} L0,{_f(H)} Z")
    shapes, _ = registration_shapes(res, layer_index, part)
    k = 0.5522847498                              # Bézier approximation of a quarter circle
    for sh in shapes:
        if sh["type"] == "poly":
            out.append("M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in sh["pts"]) + " Z")
        else:
            cx, cy, r = sh["cx"], sh["cy"], sh["r"]
            c = k * r
            out.append(f"M{_f(cx + r)},{_f(cy)} "
                       f"C{_f(cx + r)},{_f(cy + c)} {_f(cx + c)},{_f(cy + r)} {_f(cx)},{_f(cy + r)} "
                       f"C{_f(cx - c)},{_f(cy + r)} {_f(cx - r)},{_f(cy + c)} {_f(cx - r)},{_f(cy)} "
                       f"C{_f(cx - r)},{_f(cy - c)} {_f(cx - c)},{_f(cy - r)} {_f(cx)},{_f(cy - r)} "
                       f"C{_f(cx + c)},{_f(cy - r)} {_f(cx + r)},{_f(cy - c)} {_f(cx + r)},{_f(cy)} Z")
    return out


def _circle_d(cx: float, cy: float, r: float) -> str:
    """Circle as a closed subpath of 4 cubic Béziers."""
    c = 0.5522847498 * r
    return (f"M{_f(cx + r)},{_f(cy)} "
            f"C{_f(cx + r)},{_f(cy + c)} {_f(cx + c)},{_f(cy + r)} {_f(cx)},{_f(cy + r)} "
            f"C{_f(cx - c)},{_f(cy + r)} {_f(cx - r)},{_f(cy + c)} {_f(cx - r)},{_f(cy)} "
            f"C{_f(cx - r)},{_f(cy - c)} {_f(cx - c)},{_f(cy - r)} {_f(cx)},{_f(cy - r)} "
            f"C{_f(cx + c)},{_f(cy - r)} {_f(cx + r)},{_f(cy - c)} {_f(cx + r)},{_f(cy)} Z")


def _piece_d(res: Result, cut) -> str:
    """Everything cut in one piece of a stencil as the data of one compound path: its edge with the
    openings, registration holes, registration marks; placed where it goes on its material sheet
    (PieceCut.page), else at the origin."""
    p = res.params
    _w, _h, dx, dy = cut.page
    parts = [path_d(np.asarray(pts) + (dx, dy), p.smooth_curves, p.tolerance_mm) for pts in cut.paths]
    parts += [_circle_d(x + dx, y + dy, r) for x, y, r in cut.holes]
    for sh in cut.shapes:
        parts.append("M" + " L".join(f"{_f(x + dx)},{_f(y + dy)}" for x, y in sh["pts"]) + " Z" if sh["type"] == "poly"
                     else _circle_d(sh["cx"] + dx, sh["cy"] + dy, sh["r"]))
    return " ".join(parts)


def piece_cuts(res: Result) -> dict:
    """{stencil name (stencil_name): its pieces (split.PieceCut), empty when the stencil is cut in
    one piece}."""
    return {stencil_name(L): splitmod.piece_cuts(res, L) for L in stencils(res)}


def _piece_name(res: Result, L, cut) -> str:
    """Layer label of a piece: "Layer 02/04 - A1 (#hex)"."""
    return f"{T('Layer')} {_num2(L)}/{_count(res):02d}{_kind(L)} - {cut.label} ({bgr_hex(L.color)})"


def piece_svg(res: Result, L, cut, material: dict | None = None) -> str:
    """Cut file of one piece of a stencil: as large as its material sheet, the piece in its place on
    it (or the box of the piece without a sheet format); a single compound path (Silhouette Studio
    cuts all of it)."""
    W, H = cut.page[:2]
    head = ("OversprayLab - one piece of a stencil, left a whole material sheet (the page, whose edge is not cut): "
            "one compound path (openings, registration marks)" if cut.whole else
            "OversprayLab - one piece of a stencil, in its place on its material sheet (the page): one compound path "
            "(edge, openings, registration holes and marks)" if cut.stock is not None else
            "OversprayLab - one piece of a stencil, placed at the origin: one compound path (edge, openings, registration holes and marks)")
    comment = (f"{T(head)}"
               f" - {T('layer')} {stencil_name(L)}/{_count(res)}{_kind(L)} - {T('piece')} {cut.label} - {T('colour')} {bgr_hex(L.color)}"
               f" - {T('material')}: {(material or {}).get('label', T('custom'))}")
    title = f"{T('Stencil layer')} {stencil_name(L)}{_kind(L)} - {T('Piece')} {cut.label} ({bgr_hex(L.color)})"
    return "\n".join([_header(W, H, title, comment), '<g id="cut">',
                      f'<path fill-rule="evenodd" {CUT} d="{_piece_d(res, cut)}"/>', "</g>\n</svg>\n"])


def silhouette_svg(res: Result, material: dict | None = None, cuts: dict | None = None) -> str:
    """Cut file for Silhouette Studio: only the stencils, one layer each, and in each layer a
    SINGLE path holding all its cut lines (openings + sheet outline + registration marks).

    Silhouette Studio ignores part of the shapes of a layer made of many separate polygons;
    a single compound path per layer is cut entirely (verified by the author). No image, no
    preview, no hidden layer: nothing that is not cut. Units: mm.
    """
    p = res.params
    W, H = res.sheet_mm
    cuts = cuts if cuts is not None else piece_cuts(res)
    if any(cuts.values()):          # stencil cut into pieces: one layer per piece, at the origin
        W = max(c.page[0] for cs in cuts.values() for c in cs)
        H = max(c.page[1] for cs in cuts.values() for c in cs)
    head = ("OversprayLab - Silhouette Studio file: one compound path per piece of stencil (edge, openings, "
            "registration holes and marks), each piece at the origin" if any(cuts.values()) else
            "OversprayLab - Silhouette Studio file: one compound path per stencil (openings, sheet outline and marks)")
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- {T(head)} -->",
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{_f(W)}mm" height="{_f(H)}mm" viewBox="0 0 {_f(W)} {_f(H)}">',
        f"<title>{T('Stencils for Silhouette Studio')}</title>",
    ]
    n = _count(res)
    for L in stencils(res):
        if cuts[stencil_name(L)]:
            for c in cuts[stencil_name(L)]:
                out.append(_layer(_piece_name(res, L, c),
                                  [f'<path id="cut{_lid(L)}{c.label}" {CUT} d="{_piece_d(res, c)}"/>'],
                                  f"layer{_lid(L)}{c.label}"))
            continue
        kind = _kind(L)
        parts = [path_d(pts, p.smooth_curves, p.tolerance_mm) for pts in L.paths]
        parts += _marks_d(res, L.index, L.part)
        label = f"{T('Layer')} {_num2(L)}/{n:02d}{kind} ({bgr_hex(L.color)})"
        out.append(_layer(label, [f'<path id="cut{_lid(L)}" {CUT} d="{" ".join(parts)}"/>'],
                          f"layer{_lid(L)}"))
    out.append("</svg>\n")
    return "\n".join(out)


SWATCH_MM = 50 * 25.4 / 96        # 50 px at 96 dpi ≈ 13.23 mm


def _swatch_body(res: Result) -> list[str]:
    """Colour squares aligned left, one below the other in spraying order, placed outside the page
    (left of the sheet) so they interfere neither with cutting nor with the preview."""
    sq, gap, fs = SWATCH_MM, 3.0, 3.2
    text_w = 30.0                                  # room for the text right of each square
    x0 = -(sq + 2 + text_w + 6)                    # column left of the sheet
    body = [f'<text x="{_f(x0)}" y="-3" font-family="sans-serif" font-size="{fs}" font-weight="bold" '
            f'fill="#333333">{T("Colours (spraying order)")}</text>']
    bg = bgr_hex(res.support_color)
    for k, L in enumerate(res.layers):
        y = k * (sq + gap)
        hx = bgr_hex(L.color)
        name = _name(L)
        body.append(f'<rect x="{_f(x0)}" y="{_f(y)}" width="{_f(sq)}" height="{_f(sq)}" rx="0.8" fill="{hx}" '
                    f'stroke="#666666" stroke-width="0.2"><title>{name}: {hx}</title></rect>')
        body.append(f'<text x="{_f(x0 + sq + 2)}" y="{_f(y + sq / 2 - 1)}" font-family="sans-serif" '
                    f'font-size="{fs}" fill="#333333">{name}</text>')
        body.append(f'<text x="{_f(x0 + sq + 2)}" y="{_f(y + sq / 2 + fs + 0.5)}" font-family="monospace" '
                    f'font-size="{fs}" font-weight="bold" fill="#111111">{hx}</text>')
    y = len(res.layers) * (sq + gap)               # reminder: support colour
    body.append(f'<rect x="{_f(x0)}" y="{_f(y)}" width="{_f(sq)}" height="{_f(sq)}" rx="0.8" fill="{bg}" '
                f'stroke="#666666" stroke-width="0.2" stroke-dasharray="1,0.6"><title>{T("Support")}: {bg}</title></rect>')
    body.append(f'<text x="{_f(x0 + sq + 2)}" y="{_f(y + sq / 2 - 1)}" font-family="sans-serif" font-size="{fs}" '
                f'fill="#333333">{T("Support")}</text>')
    body.append(f'<text x="{_f(x0 + sq + 2)}" y="{_f(y + sq / 2 + fs + 0.5)}" font-family="monospace" '
                f'font-size="{fs}" font-weight="bold" fill="#111111">{bg}</text>')
    return body


def _mm(v: float) -> str:
    return f"{_num(v)} mm"


def sheet_pdf(res: Result, name: str, cuts: dict | None = None) -> bytes:
    """Spraying sheet (A4 PDF): formats, layer colours in spraying order, ruler registration
    dimensions and the simulated render."""
    pdf = Pdf()
    L0, R0 = 15.0, 195.0                       # text margins (mm)
    colon = " : " if _LANG.get() == "fr" else ": "

    # simulated render, top right
    sim = simulate(res)
    h, w = sim.shape[:2]
    k = min(1.0, 1400 / max(h, w))
    if k < 1:
        sim = cv2.resize(sim, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", sim, [cv2.IMWRITE_JPEG_QUALITY, 88])
    sc = min(62.0 / sim.shape[1], 78.0 / sim.shape[0])
    iw, ih = sim.shape[1] * sc, sim.shape[0] * sc
    ix, iy = R0 - iw, 14.0
    pdf.image(jpg.tobytes(), sim.shape[1], sim.shape[0], ix, iy, iw, ih)
    pdf.rect(ix, iy, iw, ih, stroke="#999999", line_w=0.2)
    pdf.text(ix, iy + ih + 4, T("Simulated render"), 8, color="#777777")

    # title, left of the render: smaller font for a long project name, then a second line
    title, room = f"OversprayLab - {name}", ix - 5 - L0
    size = 16.0
    while size > 12 and text_width(title, size, bold=True) * 1.05 > room:
        size -= 0.5
    lines = [title]
    if text_width(title, size, bold=True) * 1.05 > room:
        lines = ["OversprayLab -", name]
        while text_width(lines[1], size, bold=True) * 1.05 > room and len(lines[1]) > 1:
            lines[1] = lines[1][:-2] + "…"
    ty = 20.0 if len(lines) == 1 else 17.0
    for i, ln in enumerate(lines):
        pdf.text(L0, ty + i * size * 0.42, ln, size, bold=True)
    pdf.text(L0, 27 if len(lines) == 1 else 31, T("Spraying sheet"), 11, color="#555555")

    sw, sh = res.support_mm
    y = 38.0
    for label, value in ((T("Support"), f"{_num(sw)} x {_num(sh)} mm, {bgr_hex(res.support_color)}"),
                         (T("Stencil sheet"), f"{_num(res.sheet_mm[0])} x {_num(res.sheet_mm[1])} mm"),
                         (T("Image"), f"{_num(res.image_mm[0])} x {_num(res.image_mm[1])} mm")):
        pdf.text(L0, y, label, 9, color="#555555")
        pdf.text(L0 + 34, y, value, 9)
        y += 5.5

    # Layer colours (left column, beside the render while there is room)
    y = 66.0
    pdf.text(L0, y, T("Layer colours (spraying order)"), 12, bold=True)
    y += 4
    sq = 11.0

    def swatch_row(y, hx, title, sub, dash=False):
        pdf.rect(L0, y, sq, sq, fill=hx, stroke="#666666", line_w=0.25, dash=dash)
        r, g, b = (int(hx[i:i + 2], 16) for i in (1, 3, 5))
        pdf.text(L0 + sq + 4, y + 4.5, title, 10, bold=True)
        pdf.text(L0 + sq + 4, y + 9.5, hx, 10, mono=True)
        pdf.text(L0 + sq + 26, y + 9.5, f"{T('RGB')} {r}, {g}, {b}", 9, color="#444444")
        if sub:
            pdf.text(L0 + sq + 4, y + 14.0, sub, 8, color="#777777")

    row = sq + 7
    for L in res.layers:
        if y + row > 285:
            pdf.add_page()
            y = 20.0
        title = _name(L)
        st = layer_stats(L)
        sub = f"{T('cut')} {_num(st['cut_length_m'])} m, {st['bridges']} {T('bridges')}"
        if L.parts:                 # sprayed once with each of its stencils, in their order
            sub = (T("{n} stencils sprayed one after the other: {names}").format(
                n=len(L.parts), names=", ".join(stencil_name(P) for P in L.parts)) + " - " + sub)
        swatch_row(y, bgr_hex(L.color), title, sub)
        y += row
    swatch_row(y, bgr_hex(res.support_color), T("Support (no paint)"), "", dash=True)
    y += sq + 4
    if res.support_label is not None:
        y += 4
        pdf.text(L0, y, f"{T('Tone left to the bare support')}{colon}"
                        f"{bgr_hex(res.prepared.palette[res.support_label])}", 9, color="#555555")
    y = max(y, iy + ih + 6)
    for line in wrap(T("Spray the layers in order, from the first to the last; let each coat dry before "
                       "laying the next stencil."), R0 - L0, 9):
        y += 5
        pdf.text(L0, y, line, 9, color="#333333")

    # Ruler registration (piece by piece: the crosses of each piece, on the assembly page)
    if pieces_alone(res):
        _assembly_pages(pdf, res, cuts)
        return pdf.output()
    y += 12
    if y > 235:
        pdf.add_page()
        y = 20.0
    pos = positioning(res)
    around = res.params.sheet_mode == "around" or not pos["reperes"]
    pdf.text(L0, y, T("Registration") if around else T("Ruler registration, from the support's top-left corner"),
             12, bold=True)
    y += 1
    if around:
        for line in wrap(T("The sheet goes around the support: lay each layer with the support's corners in "
                           "its registration marks."), R0 - L0, 9):
            y += 5
            pdf.text(L0, y, line, 9)
        _assembly_pages(pdf, res, cuts)
        return pdf.output()
    for line in wrap(T("Pencil a cross at each dimension, then lay each layer with its cross windows on "
                       "the marks."), R0 - L0, 9):
        y += 5
        pdf.text(L0, y, line, 9, color="#333333")
    y += 8
    cols = [L0, L0 + 46, L0 + 80, L0 + 114, L0 + 148]
    for x, head in zip(cols, (T("Cross"), T("from the left"), T("from the top"), T("from the right"),
                              T("from the bottom"))):
        pdf.text(x, y, head, 9, color="#555555")
    y += 1.8
    pdf.line(L0, y, R0, y)
    for m in pos["reperes"]:
        y += 6
        off = not m["sur_support"]
        col = "#c0501e" if off else "#000000"
        pdf.text(cols[0], y, _corner(m["coin"]) + (f" ({T('off the support')})" if off else ""), 9.5, color=col)
        pdf.text(cols[1], y, _mm(m["x"]), 10, bold=True, color=col)
        pdf.text(cols[2], y, _mm(m["y"]), 10, bold=True, color=col)
        pdf.text(cols[3], y, _mm(m["depuis_droite"]), 9.5, color=col)
        pdf.text(cols[4], y, _mm(m["depuis_bas"]), 9.5, color=col)
    f = pos["feuille"]
    y += 3
    pdf.line(L0, y, R0, y)
    txt = (f"{T('Sheet edges')} ({_mm(f['largeur'])} x {_mm(f['hauteur'])}){colon}{_mm(f['gauche'])} "
           f"{T('from the left edge')}, {_mm(f['haut'])} {T('from the top edge')}, {_mm(f['droite'])} "
           f"{T('from the right edge')}, {_mm(f['bas'])} {T('from the bottom edge')}.")
    for line in wrap(txt, R0 - L0, 9):
        y += 5.5
        pdf.text(L0, y, line, 9)
    _assembly_pages(pdf, res, cuts)
    return pdf.output()


# colours of the pieces, as in the interface (pieceCol in static/index.html): neighbours in a row or
# a column never share one
PIECE_RGB = [(147, 51, 234), (37, 99, 235), (234, 88, 12), (22, 163, 74), (219, 39, 119), (13, 148, 136),
             (202, 138, 4), (79, 70, 229), (220, 38, 38), (8, 145, 178), (101, 163, 13), (161, 98, 7)]


def _piece_bgr(label: str, cols: int) -> tuple:
    r, g, b = PIECE_RGB[((ord(label[0]) - 65) * cols + int(label[1:]) - 1) % len(PIECE_RGB)]
    return (b, g, r)


def _dashed(img: np.ndarray, pts: np.ndarray, color: tuple, th: int, dash: float = 9.0, gap: float = 6.0):
    """Dashed polyline (pixels): dashes of `dash` px every `dash + gap` px along the line."""
    p = np.asarray(pts, np.float64)
    if len(p) < 2:
        return
    seg = np.hypot(*np.diff(p, axis=0).T)
    at = np.concatenate([[0.0], np.cumsum(seg)])
    for s0 in np.arange(0.0, at[-1], dash + gap):
        s = np.linspace(s0, min(s0 + dash, at[-1]), 6)
        q = np.stack([np.interp(s, at, p[:, 0]), np.interp(s, at, p[:, 1])], 1)
        cv2.polylines(img, [np.round(q).astype(np.int32)], False, color, th, cv2.LINE_AA)


def _assembly_view(res: Result, L, sp, max_px: int = 900, crosses: dict | None = None) -> tuple[bytes, int, int]:
    """JPEG of a stencil with the edges of its pieces, their names (grey: not cut), the
    registration holes or crosses and the material that falls. Pieces left whole material sheets:
    the view is widened to show them entirely (a sheet may go past the stencil sheet)."""
    ppm = res.params.px_per_mm
    img = layer_view(res, L, sheet_bgr=(236, 236, 236), bridges=False, lost=False, marks=True)
    sheets = splitmod.whole_sheets(res, sp)
    W, H = img.shape[1] / ppm, img.shape[0] / ppm
    X0 = min([0.0] + [b[0] for b in sheets.values()])
    Y0 = min([0.0] + [b[1] for b in sheets.values()])
    X1 = max([W] + [b[2] for b in sheets.values()])
    Y1 = max([H] + [b[3] for b in sheets.values()])
    k = min(1.0, max_px / (max(X1 - X0, Y1 - Y0) * ppm))
    if k < 1:
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
    s = ppm * k
    # room around the stencil sheet for the sheets past it (and for their edges on its border)
    pad = [max(2, round(-X0 * s) + 2), max(2, round(-Y0 * s) + 2),
           max(2, round((X1 - W) * s) + 2), max(2, round((Y1 - H) * s) + 2)] if sheets else [0, 0, 0, 0]
    if sheets:
        img = cv2.copyMakeBorder(img, pad[1], pad[3], pad[0], pad[2], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    o = np.array([pad[0], pad[1]], np.float64)
    P = lambda a: np.round(np.asarray(a, np.float64) * s + o).astype(np.int32)
    for a in (sp.lost_shapes or []):
        cv2.fillPoly(img, [P(a)], (60, 60, 225))
    alone = sp.mode == "pieces"
    for seam in sp.seams:
        if alone:                   # the seam divides the openings
            cv2.polylines(img, [P(seam.points())], False, (160, 30, 150), 3, cv2.LINE_AA)
    # edges of the pieces, each in the colour of its piece (and of its material sheet on screen); a
    # piece left a whole material sheet: the sheet
    for lab, pts in splitmod.piece_edges(sp, sheets):
        q = P(pts)
        if alone:                   # piece by piece: the seams solid, the edges of the pieces / sheets dashed
            _dashed(img, q, _piece_bgr(lab, sp.cols), 2 if lab in sheets else 1)
        else:
            cv2.polylines(img, [q], False, _piece_bgr(lab, sp.cols), 2, cv2.LINE_AA)
    for x, y, r in sp.holes:
        cv2.circle(img, tuple(int(v) for v in P((x, y))), max(2, round(r * s)), (40, 140, 30), 2, cv2.LINE_AA)
    for lab, pts in (crosses or {}).items():
        for x, y, _painted in pts:
            c = P(splitmod.cross_shape(x, y, res.params.reg_size_mm)["pts"])
            cv2.polylines(img, [c], True, (40, 140, 30), 2, cv2.LINE_AA)
    empty = set(sp.empty or [])
    for lab, x0, y0, x1, y1 in sp.pieces:
        cx, cy = (x0 + x1) / 2 * s + o[0], (y0 + y1) / 2 * s + o[1]
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        org = (round(cx - tw / 2), round(cy + th / 2))
        cv2.putText(img, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.putText(img, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (170, 170, 170) if lab in empty else _piece_bgr(lab, sp.cols),
                    2, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpg.tobytes(), img.shape[1], img.shape[0]


def _assembly_pages(pdf: Pdf, res: Result, cuts: dict | None = None) -> None:
    """Stencil cut into pieces: how to assemble them, material sheets needed, and the pieces of
    each stencil (its seams are its own)."""
    plan = splitmod.plan_of(res)
    if plan is None:
        return
    splits = [(L, splitmod.layer_split(res, L, plan)) for L in stencils(res)]
    cuts = cuts if cuts is not None else piece_cuts(res)
    cuts = [cuts[stencil_name(L)] for L, _ in splits]
    L0, R0 = 15.0, 195.0
    p = res.params
    alone = p.split_mode == "pieces"
    crosses = splitmod.piece_crosses(res, plan)
    pdf.add_page()
    y = 20.0
    pdf.text(L0, y, T("Pieces, one after the other") if alone else T("Assembly of the pieces"), 14, bold=True)
    ov = _num(plan.overlap)
    if alone:
        lines = [T("Each stencil is painted in {n} pieces ({rows} x {cols}), laid one after the other; each piece is "
                   "a whole material sheet, solid at least {m} mm past its seams, which masks its neighbours.")
                 if whole_sheet(p) else
                 T("Each stencil is painted in {n} pieces ({rows} x {cols}), laid one after the other; past its "
                   "seams each piece is solid for {m} mm, which masks its neighbours."),
                 T("Pencil the crosses of each piece on the support with the ruler (table below, from the support's "
                   "top-left corner). For each layer, lay each piece with its cross windows on its crosses, spray, "
                   "remove it, then go on with the next piece; cover the cross windows with tape before spraying."),
                 T("Piece names: row letter (A at the top), then column number (1 on the left). Each stencil has its "
                   "own seams; a piece that paints nothing in a stencil is not cut.")]
        if any(t for pts in crosses.values() for *_xy, t in pts):
            lines.insert(2, T("Crosses marked * fall where a layer paints: draw them again with the ruler once "
                              "painted over."))
    else:
        lines = [T("Each stencil is cut into {n} pieces ({rows} x {cols}) that overlap by {ov} mm.") if plan.overlap > 0
                 else T("Each stencil is cut into {n} pieces ({rows} x {cols}), laid edge to edge."),
                 T("Lay each piece over its neighbour so that the shared strips match (same openings) and the "
                   "registration holes are one over the other, then tape the seams on both sides: the tape also "
                   "covers the holes.") if plan.overlap > 0 else T("Butt the pieces edge to edge and tape the seams on the back."),
                 T("Piece names: row letter (A at the top), then column number (1 on the left). Each stencil has its own seams.")]
    need = splitmod.sheets_needed(res, cuts)
    if need:
        n, k = need
        lines.append((T("Material sheets needed: {n} of {w} x {h} mm (one piece per sheet).") if k == 1 else
                      T("Material sheets needed: {n} of {w} x {h} mm ({k} pieces per sheet).")).format(
            n=n, k=k, w=_num(p.stock_w_mm), h=_num(p.stock_h_mm)))
    else:
        lines.append(T("Pieces to cut: {n}.").format(n=sum(len(c) for c in cuts)))
    for i, text in enumerate(lines):
        text = text.format(n=plan.count, rows=plan.rows, cols=plan.cols, ov=ov, m=_num(p.split_margin_mm)) if i == 0 else text
        for line in wrap(text, R0 - L0, 9.5):
            y += 5
            pdf.text(L0, y, line, 9.5, bold=(i == len(lines) - 1))
        y += 1.5
    if alone:                       # the crosses of the pieces, measured from the support corner
        ox, oy = res.sup_off_mm
        y += 6
        pdf.text(L0, y, T("Registration crosses of the pieces, from the support's top-left corner"), 11, bold=True)
        y += 6
        cols = [L0, L0 + 25, L0 + 95]
        for x, head in zip(cols, (T("Piece"), T("Cross 1"), T("Cross 2"))):
            pdf.text(x, y, head, 9, color="#555555")
        y += 1.8
        pdf.line(L0, y, R0, y)
        for lab, pts in crosses.items():
            if y > 280:
                pdf.add_page()
                y = 20.0
            y += 5.5
            pdf.text(cols[0], y, lab, 10, bold=True)
            for k in range(2):
                if k < len(pts):
                    x, yy, painted = pts[k]
                    txt = f"x {_mm(x - ox)}   y {_mm(yy - oy)}" + (" *" if painted else "")
                    pdf.text(cols[1 + k], y, txt, 10, bold=True)
                else:
                    pdf.text(cols[1 + k], y, T("no room"), 9.5, color="#c0501e")
        y += 3
        pdf.line(L0, y, R0, y)
    # one view per stencil, two per row
    y += 6
    col_w, gap = 86.0, 8.0
    W, H = res.sheet_mm
    row_h = 2.5 + 6 + 10                         # title above, warning below, gap
    vh = min(105.0, col_w * H / W, (285 - y) / 2 - row_h)   # two rows on this page when possible
    vh = max(vh, 40.0)
    vw = vh * W / H
    for i, (L, sp) in enumerate(splits):
        col = i % 2
        if col == 0 and i > 0:
            y += vh + row_h
        if y + vh + 8 > 287:
            pdf.add_page()
            y = 20.0
        x = L0 + col * (col_w + gap)
        title = f"{_name(L)} ({bgr_hex(L.color)})"
        pdf.rect(x, y - 3.2, 3.5, 3.5, fill=bgr_hex(L.color), stroke="#666666", line_w=0.2)
        pdf.text(x + 5, y, title, 9.5, bold=True)
        jpg, pw, ph = _assembly_view(res, L, sp, crosses=crosses)
        pdf.image(jpg, pw, ph, x, y + 2.5, vw, vh)
        pdf.rect(x, y + 2.5, vw, vh, stroke="#999999", line_w=0.2)
        notes = [(T("material that falls: add a manual bridge"), "#c0392b")] if sp.lost else []
        if sp.empty:
            notes.append((T("not cut (paint nothing): {labels}").format(labels=", ".join(sp.empty)), "#666666"))
        if sp.crossings:
            notes.append((T("openings cut by a seam: {n}").format(n=sp.crossings), "#c0501e"))
        if notes:
            pdf.text(x, y + 2.5 + vh + 4.5, " · ".join(t for t, _c in notes), 7.5, color=notes[0][1])


# ---------------------------------------------------------------- PDF of the layers (hand cutting)
# Each stencil printed at actual size, to be cut with a craft knife: openings and registration
# windows in grey (what is cut out) with a black outline, sheet edge, a 50 mm bar to check the
# print scale. "a4": tiled on A4 pages (shared strip, assembly lines); "full": one page as large
# as the sheet (large-format printer, or the "poster" printing of a PDF reader).
PDF_MODES = {"a4": ("a4",), "full": ("full",), "both": ("a4", "full")}
A4_MARGINS = (10.0, 13.0, 10.0, 12.0)     # left, top, right, bottom mm (title, scale bar)
A4_OVERLAP = 10.0                         # strip printed on both neighbouring pages (glued)
OPENING_FILL = "#c8c8c8"


def _pdf_ops(segs: list[tuple]) -> bytes:
    """Segments of `path_segs` -> closed PDF subpath."""
    out = []
    for s in segs:
        out.append(f"{_f(s[1])} {_f(s[2])} {'m' if s[0] == 'M' else 'l'}" if s[0] in "ML"
                   else " ".join(_f(v) for v in s[1:]) + " c")
    return (" ".join(out) + " h").encode()


def _cut_shapes(res: Result, L) -> list[tuple[tuple, bytes]]:
    """What is cut out of a stencil (openings, registration windows): (bbox, PDF subpath), sheet mm."""
    p = res.params
    out = []
    for pts in L.paths:
        a = np.asarray(pts, np.float64)
        if len(a) >= 3:
            out.append(((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()),
                        _pdf_ops(path_segs(a, p.smooth_curves, p.tolerance_mm))))
    shapes, _ = registration_shapes(res, L.index, L.part)
    k = 0.5522847498                              # Bézier approximation of a quarter circle
    for sh in shapes:
        if sh["type"] == "poly":
            a = np.asarray(sh["pts"], np.float64)
            out.append(((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()),
                        _pdf_ops([("M" if i == 0 else "L", x, y) for i, (x, y) in enumerate(a)])))
        else:
            cx, cy, r = sh["cx"], sh["cy"], sh["r"]
            c = k * r
            out.append(((cx - r, cy - r, cx + r, cy + r), _pdf_ops([
                ("M", cx + r, cy), ("C", cx + r, cy + c, cx + c, cy + r, cx, cy + r),
                ("C", cx - c, cy + r, cx - r, cy + c, cx - r, cy), ("C", cx - r, cy - c, cx - c, cy - r, cx, cy - r),
                ("C", cx + c, cy - r, cx + r, cy - c, cx + r, cy)])))
    return out


def _draw_stencil(pdf: Pdf, res: Result, shapes: list, origin: tuple, clip: tuple, view: tuple):
    """The stencil, sheet (0, 0) at `origin` (page mm), clipped to `clip`; only the shapes that
    meet `view` (sheet mm) are written."""
    W, H = res.sheet_mm
    x0, y0, x1, y1 = view
    pdf.begin_mm(origin, clip)
    sel = [o for (a, b, c, d), o in shapes if c >= x0 - 1 and a <= x1 + 1 and d >= y0 - 1 and b <= y1 + 1]
    if sel:
        pdf.path(b"\n".join(sel), fill=OPENING_FILL, stroke="#000000", line_w=0.15)
    # sheet edge: solid when it is a cut line of the stencil, dotted otherwise
    pdf.path(f"0 0 {_f(W)} {_f(H)} re".encode(), stroke="#000000", line_w=0.15, dash=not res.params.sheet_outline)
    pdf.end()


def _piece_shapes(res: Result, cut) -> list[tuple[tuple, bytes]]:
    """What is cut in one piece (piece mm): its edge with the openings, holes, marks, as
    (bbox, PDF subpath)."""
    p = res.params
    k = 0.5522847498
    circ = lambda cx, cy, r: _pdf_ops([
        ("M", cx + r, cy), ("C", cx + r, cy + k * r, cx + k * r, cy + r, cx, cy + r),
        ("C", cx - k * r, cy + r, cx - r, cy + k * r, cx - r, cy), ("C", cx - r, cy - k * r, cx - k * r, cy - r, cx, cy - r),
        ("C", cx + k * r, cy - r, cx + r, cy - k * r, cx + r, cy)])
    out = []
    for pts in cut.paths:
        a = np.asarray(pts, np.float64)
        if len(a) >= 3:
            out.append(((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()),
                        _pdf_ops(path_segs(a, p.smooth_curves, p.tolerance_mm))))
    out += [((x - r, y - r, x + r, y + r), circ(x, y, r)) for x, y, r in cut.holes]
    for sh in cut.shapes:
        if sh["type"] == "poly":
            a = np.asarray(sh["pts"], np.float64)
            out.append(((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()),
                        _pdf_ops([("M" if i == 0 else "L", x, y) for i, (x, y) in enumerate(a)])))
        else:
            cx, cy, r = sh["cx"], sh["cy"], sh["r"]
            out.append(((cx - r, cy - r, cx + r, cy + r), circ(cx, cy, r)))
    return out


def _draw_piece(pdf: Pdf, size: tuple, shapes: list, origin: tuple, clip: tuple, view: tuple,
                whole: bool = False):
    """One piece, (0, 0) of its box at `origin` (page mm), clipped to `clip`: what is cut out in
    grey (around the piece and its openings: even-odd fill with the box; `whole`: the box is the
    material sheet, only the openings), its cut lines in black, the box dotted."""
    W, H = size
    x0, y0, x1, y1 = view
    pdf.begin_mm(origin, clip)
    sel = [o for (a, b, c, d), o in shapes if c >= x0 - 1 and a <= x1 + 1 and d >= y0 - 1 and b <= y1 + 1]
    box = f"0 0 {_f(W)} {_f(H)} re".encode()
    if sel or not whole:
        pdf.path(b"\n".join(([] if whole else [box]) + sel), fill=OPENING_FILL)
    if sel:
        pdf.path(b"\n".join(sel), stroke="#000000", line_w=0.15)
    pdf.path(box, stroke="#000000", line_w=0.15, dash=True)
    pdf.end()


def _scale_bar(pdf: Pdf, x: float, y: float, sheet_cut: bool, piece: bool = False):
    """50 mm bar (ticks every 10 mm) to check that the page was printed at actual size."""
    pdf.line(x, y, x + 50, y, color="#000000", line_w=0.3)
    for i in range(6):
        t = 1.8 if i in (0, 5) else 1.0
        pdf.line(x + 10 * i, y - t, x + 10 * i, y + t, color="#000000", line_w=0.3)
    pdf.text(x + 53, y + 1.2, "50 mm", 7.5, bold=True)
    note = (T("Grey: cut out. Dotted line: box of the piece (not cut).") if piece else
            T("Grey: cut out.") if sheet_cut else T("Grey: cut out. Dotted line: sheet edge (not cut)."))
    pdf.text(x + 66, y + 1.2, note, 7, color="#555555")


def _layer_title(res: Result, L) -> str:
    if L.kind == "primer":
        return T("Primer")
    return f"{T('Layer')} {stencil_name(L)}/{_count(res)}" + (f" ({T('outline')})" if L.kind == "outline" else "")


def _pdf_header(pdf: Pdf, page_w: float, ml: float, mr: float, res: Result, L, name: str, where: str,
                note: bool):
    """Title and colour of the stencil; `note`: printing instruction under the title (not on the A4
    pages, which keep only their title)."""
    hx = bgr_hex(L.color)
    pdf.rect(page_w - mr - 7, 3, 7, 7, fill=hx, stroke="#666666", line_w=0.2)
    pdf.text(page_w - mr - 9 - text_width(hx, 8), 8, hx, 8, mono=True)
    pdf.text(ml, 7, " - ".join(s for s in (name, _layer_title(res, L), where) if s), 9.5, bold=True)
    if note:
        pdf.text(ml, 11.5, T("Print at 100 % (actual size) and check the 50 mm bar with a ruler."), 7, color="#444444")


def layer_pdf(res: Result, L, name: str, mode: str, cut=None) -> bytes:
    """PDF of one stencil at actual size: tiled on A4 pages ("a4") or one page as large as the
    sheet ("full"); `cut` (split.PieceCut): only that piece of the stencil. Call within the export
    language (`_LANG`)."""
    if cut is None:
        W, H = res.sheet_mm
        shapes = _cut_shapes(res, L)
        draw = lambda pdf, origin, clip, view: _draw_stencil(pdf, res, shapes, origin, clip, view)
        sheet_cut, piece = res.params.sheet_outline, ""
    else:
        W, H = cut.size
        shapes = _piece_shapes(res, cut)
        draw = lambda pdf, origin, clip, view: _draw_piece(pdf, (W, H), shapes, origin, clip, view, cut.whole)
        sheet_cut, piece = True, f"{T('Piece')} {cut.label}"
    if mode == "full":
        ml, mt, mr, mb = 10.0, 16.0, 10.0, 10.0
        size = (W + ml + mr, H + mt + mb)
        pdf = Pdf(size)
        _pdf_header(pdf, size[0], ml, mr, res, L, name, piece, True)
        draw(pdf, (ml, mt), (ml - 0.3, mt - 0.3, W + 0.6, H + 0.6), (0, 0, W, H))
        _scale_bar(pdf, ml, size[1] - 5, sheet_cut, bool(piece))
        return pdf.output()
    ml, mt, mr, mb = A4_MARGINS
    ov = A4_OVERLAP
    best = None
    for size in ((210.0, 297.0), (297.0, 210.0)):  # orientation needing the fewest pages
        uw, uh = size[0] - ml - mr, size[1] - mt - mb
        count = lambda length, u: 1 if length <= u + 1e-6 else math.ceil((length - ov) / (u - ov) - 1e-9)
        cols, rows = count(W, uw), count(H, uh)
        if best is None or cols * rows < best[0]:
            best = (cols * rows, size, uw, uh, cols, rows)
    total, size, uw, uh, cols, rows = best
    pdf = Pdf(None)
    for r in range(rows):
        for c in range(cols):
            sx, sy = c * (uw - ov), r * (uh - ov)
            tw, th = min(uw, W - sx), min(uh, H - sy)
            num = r * cols + c + 1
            pdf.add_page(size)
            where = (f"{T('page')} {num}/{total} ({T('row')} {r + 1}, {T('column')} {c + 1})"
                     if total > 1 else "")
            where = " - ".join(s for s in (piece, where) if s)
            _pdf_header(pdf, size[0], ml, mr, res, L, name, where, False)
            draw(pdf, (ml - sx, mt - sy), (ml - 0.3, mt - 0.3, tw + 0.6, th + 0.6), (sx, sy, sx + tw, sy + th))
            blue = "#1565c0"            # assembly lines: blue, apart from the black sheet edge
            if c > 0:                   # cut along this edge, laid on the left page's dotted line
                pdf.line(ml, mt - 4, ml, mt + th + 4, color=blue, line_w=0.25)
            if r > 0:
                pdf.line(ml - 4, mt, ml + tw + 4, mt, color=blue, line_w=0.25)
            if c < cols - 1:            # where the right page's edge goes
                x = ml + uw - ov
                pdf.line(x, mt, x, mt + th, color=blue, line_w=0.25, dash=True)
                pdf.text(x + 1.5, mt + th / 2, f"{T('page')} {num + 1}", 7, color=blue)
            if r < rows - 1:
                y = mt + uh - ov
                pdf.line(ml, y, ml + tw, y, color=blue, line_w=0.25, dash=True)
                pdf.text(ml + tw / 2 - 6, y + 5.5, f"{T('page')} {num + cols}", 7, color=blue)
            _scale_bar(pdf, ml, size[1] - 6, sheet_cut, bool(piece))
    return pdf.output()


PROJECT_VERSION = 1


def project_files(res: Result, material: dict | None, name: str = "stencil",
                  original: tuple[bytes | None, str] | None = None, mask_png: bytes | None = None,
                  sil_png: bytes | None = None,
                  ui: dict | None = None, subject_png: bytes | None = None,
                  subject_exact: bool = False, zone_pngs: dict | None = None,
                  flat_png: bytes | None = None, flat_force_pngs: dict | None = None,
                  pick_pngs: dict | None = None, excl_pngs: dict | None = None,
                  fx_pngs: dict | None = None,
                  image_name: str | None = None, image_file: str = "original",
                  extra: dict | None = None) -> dict[str, bytes]:
    """Reloadable project part of an export (also a snapshot): image, painted masks and infos.json.
    `image_file`: base name of the image file; `extra`: more keys of the "projet" block.
    Call within the export language (`_LANG`)."""
    files: dict[str, bytes] = {}
    raw, ext = original or (None, ".png")
    img_file = f"{image_file}{ext}" if raw else None
    mask_file = f"{T('outline_mask')}.png" if mask_png else None
    subject_file = f"{T('subject_mask')}.png" if subject_png else None
    sil_file = f"{T('silhouette_mask')}.png" if sil_png else None
    flat_file = f"{T('flat_mask')}.png" if flat_png else None
    for f, data in ((img_file, raw), (mask_file, mask_png), (subject_file, subject_png), (sil_file, sil_png),
                    (flat_file, flat_png)):
        if f:
            files[f] = data
    # flat zones forced into a layer (tone index t<n>)
    flat_layer_files = {}
    for zid, png in sorted((flat_force_pngs or {}).items()):
        flat_layer_files[zid] = f"{T('flat_mask')}_{zid}.png"
        files[flat_layer_files[zid]] = png
    # where the points of the picked colours have an effect (id c<n>, in `color_picks`)
    pick_files = {}
    for zid, png in sorted((pick_pngs or {}).items()):
        pick_files[zid] = f"{T('colour_point_mask')}_{zid}.png"
        files[pick_files[zid]] = png
    # where the effects act (id e<n>, key "m" of the effect in `layer_effects`)
    fx_files = {}
    for zid, png in sorted((fx_pngs or {}).items()):
        fx_files[zid] = f"{T('effect_mask')}_{zid}.png"
        files[fx_files[zid]] = png
    # areas taken out of a mask: key-detail zone z<n>, point c<n>, effect e<n>, general flat mask "auto", "subject"
    excl_files = {}
    for zid, png in sorted((excl_pngs or {}).items()):
        excl_files[zid] = f"{T('excluded_area')}_{zid}.png"
        files[excl_files[zid]] = png
    # painted masks of the other key-detail zones (the first zone's is `masque`)
    zone_files = {}
    for zid, png in sorted((zone_pngs or {}).items()):
        zone_files[zid] = f"{T('outline_mask')}_{zid}.png"
        files[zone_files[zid]] = png
    info = {
        # Project: reopen this zip (or this file) in OversprayLab with "Open a project…"
        "projet": {
            "version": PROJECT_VERSION,
            "logiciel": "OversprayLab",
            "nom": name,
            "nom_image": image_name,
            "image": img_file,
            "masque": mask_file,
            "masque_sujet": subject_file,
            "masque_sujet_exact": bool(subject_png and subject_exact),
            "masque_silhouette": sil_file,
            "masque_aplats": flat_file,
            "masques_aplats_couches": flat_layer_files,
            "masques_zones": zone_files,
            "masques_points_couleur": pick_files,
            "masques_exclusion": excl_files,
            "masques_effets": fx_files,
            "interface": ui,
            **(extra or {}),
        },
        "format_feuille_mm": [round(v, 1) for v in res.sheet_mm],
        "format_support_mm": [round(v, 1) for v in res.support_mm],
        "feuille_dans_support_mm": [round(v, 1) for v in res.sheet_rect_mm],
        "calage_a_la_regle": (positioning(res) if res.params.sheet_mode != "around" and not pieces_alone(res)
                              else None),
        "format_image_mm": [round(v, 1) for v in res.image_mm],
        "couleur_support": bgr_hex(res.support_color),
        "teinte_laissee_au_support": (bgr_hex(res.prepared.palette[res.support_label])
                                     if res.support_label is not None else None),
        "calage": {"coins": res.params.reg_corners, "forme": res.params.reg_shape,
                   "taille_mm": res.params.reg_size_mm},
        "ordre_de_pulverisation": [
            {"couche": L.index, "couleur": bgr_hex(L.color), **layer_stats(L),
             # layer cut into several stencils, sprayed one after the other (see parts.py)
             **({"pochoirs": [{"pochoir": stencil_name(P), **layer_stats(P)} for P in L.parts]} if L.parts else {})}
            for L in res.layers
        ],
        "materiau": material,
        # stencil cut into pieces (None: one piece)
        "morceaux": ({"mode": res.params.split_mode, "rangees": plan.rows, "colonnes": plan.cols,
                      "recouvrement_mm": plan.overlap, "format_morceau_mm": [round(v, 1) for v in plan.piece_mm],
                      # piece by piece: each piece left a whole material sheet (margin not cut)
                      "feuille_entiere": whole_sheet(res.params),
                      # piece by piece: crosses of each piece from the support's top-left corner
                      "croix_mm": {lab: [[round(x - res.sup_off_mm[0], 1), round(y - res.sup_off_mm[1], 1)]
                                         for x, y, _t in pts]
                                   for lab, pts in splitmod.piece_crosses(res, plan).items()} or None}
                     if (plan := splitmod.plan_of(res)) is not None else None),
        "parametres": res.params.__dict__,
    }
    files["infos.json"] = json.dumps(info, ensure_ascii=False, indent=2).encode("utf-8")
    return files


def export_zip(res: Result, material: dict | None, name: str = "stencil", lang: str = "en",
               folder: dict | None = None, pdf: str = "", **project) -> bytes:
    """Zip of the stencils + reloadable project (original image, masks, interface settings; see
    `project_files` for the keyword arguments). `name`: project name (titles of the sheets; the zip
    is named after it, the files inside have no prefix). `folder`: {path: bytes} of the project
    folder (snapshots), stored under "projet/". `pdf`: PDF of each stencil at actual size in a
    "pdf/" folder, a key of `PDF_MODES` ("" = none).

    The JSON keys of infos.json are a file format and stay unchanged whatever the language
    (projects reopen in both languages); only human-readable text and file names are translated.
    """
    token = _LANG.set("fr" if lang == "fr" else "en")
    try:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f, data in project_files(res, material, name, **project).items():
                z.writestr(f, data)
            n = _count(res)
            cuts = piece_cuts(res)
            for L in stencils(res):
                kind = T("_" + L.kind) if L.kind in ("outline", "primer") else ""
                base = f"{T('layer')}{_num2(L)}_{T('of')}{n:02d}{kind}_{bgr_hex(L.color)[1:]}"
                if cuts[stencil_name(L)]:    # cut into pieces: one file per piece, placed at the origin
                    for c in cuts[stencil_name(L)]:
                        z.writestr(f"{base}_{c.label}.svg", piece_svg(res, L, c, material))
                        for mode in PDF_MODES.get(pdf, ()):
                            z.writestr(f"pdf/{base}_{c.label}_{'A4' if mode == 'a4' else T('actual_size')}.pdf",
                                       layer_pdf(res, L, name, mode, c))
                    continue
                z.writestr(f"{base}.svg", layer_svg(res, L, material))
                for mode in PDF_MODES.get(pdf, ()):
                    z.writestr(f"pdf/{base}_{'A4' if mode == 'a4' else T('actual_size')}.pdf",
                               layer_pdf(res, L, name, mode))
            z.writestr(f"{T('overview')}.svg", overview_svg(res))
            z.writestr("inkscape.svg", inkscape_svg(res, material))
            z.writestr("silhouette.svg", silhouette_svg(res, material, cuts))
            ok, png = cv2.imencode(".png", simulate(res))
            z.writestr(f"{T('simulated_render')}.png", png.tobytes())
            z.writestr(f"{T('spray_sheet')}.pdf", sheet_pdf(res, name, cuts))
            for f, data in sorted((folder or {}).items()):
                # already compressed files (images, session dump) stored as is
                packed = f.lower().endswith((".gz", ".jpg", ".jpeg", ".png", ".webp"))
                z.writestr("projet/" + f, data, compress_type=zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED)
        return buf.getvalue()
    finally:
        _LANG.reset(token)
