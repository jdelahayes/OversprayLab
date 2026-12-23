"""Processing pipeline: image -> cuttable stencil layers.

All physical quantities are in millimetres; the computation runs on a raster
grid of `px_per_mm` pixels per millimetre, then the outlines are vectorised
in mm.
"""
from __future__ import annotations

import contextvars
import functools
import heapq
import io
import json
import math
import re
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, wait as wait_futures
from hashlib import blake2b
from dataclasses import dataclass, field, fields, replace

import cv2
import numpy as np

from . import effects as fxmod
from . import mechanics as mech
from . import teed
from . import timings
from .cancel import Cancelled, cancellable, check_cancel  # noqa: F401  (used through this module by app.py)


COLOR_MODES = ("auto", "color", "gray", "hue", "picks")
OUTLINE_METHODS = ("canny", "xdog", "fdog", "ridge", "teed")
OUTLINE_TARGETS = ("stencil", "darkest", "nearest")   # + "L<n>": into the colour layer at position n
_LAYER_DEST = re.compile(r"^L[1-9]\d?$")


def cumulative(p) -> bool:
    """Nested layers (each one paints its tone and the darker ones): the cumulative stacking, and
    always in the halftone style (a layer stopping at the flat part of a darker one would leave
    islands, held by bridges of bare support across the screen). `p.layering` keeps the choice
    made for the other styles."""
    return p.layering == "cumulative" or p.stencil_style == "halftone"


def into_layers(d) -> bool:
    """Destination in the colour layers: darkest, nearest tone, or a given layer ("L<n>")."""
    return d in ("darkest", "nearest") or (isinstance(d, str) and bool(_LAYER_DEST.match(d)))
OUTLINE_REFS = ("layers", "effects", "image")
CLOSE_LINES = ("", "median", "outer", "inner")
OUTLINE_CHANNELS = ("light", "colour", "both")
STENCIL_STYLES = ("fill", "line", "halftone")
HALFTONE_SHAPES = ("round", "square", "lines")
HALFTONE_OVERLAPS = ("overlap", "covered", "offset", "darkest")
HALFTONE_COVER_TOL_MM = 1e-4   # lines "covered": a lighter line is left uncut where a darker one is as wide (float margin)
CURVE_MAX_POINTS = 16
TONE_RANGE_STRENGTH = 1.5          # shadows / highlights at 100; above ~1.9 the tones would fold back


@dataclass
class Params:
    # Support (painted surface)
    support_w_mm: float = 210.0
    support_h_mm: float = 297.0
    support_color: str = "#ffffff"
    inner_margin_mm: float = 10.0  # reference margin for "fit to support"
    # Crop of the source image (fractions 0..1)
    crop_x: float = 0.0
    crop_y: float = 0.0
    crop_w: float = 1.0
    crop_h: float = 1.0
    # Layout on the support
    image_scale: float = 100.0     # % of the "fit to support" size
    image_height_factor: float = 1.0  # vertical stretch (1 = original proportions)
    image_pos_x: float = 50.0      # image centre, as % of the support width
    image_pos_y: float = 50.0      # image centre, as % of the support height
    px_per_mm: float = 6.0
    # "Auto" button of the interface: px_per_mm follows the material limits (computed by the
    # client, autoPpm in index.html); kept here so that it is saved with the project. On by
    # default; settings saved before it existed are read as off (setVals in index.html)
    px_per_mm_auto: bool = True
    # Image preprocessing (before simplification)
    # negative: tones and colours inverted, as the image itself (before every other setting, and
    # also where the paints are measured: see source_image)
    pre_invert: bool = False
    pre_auto_levels: bool = False  # automatic levels stretch (luminance)
    pre_clahe: float = 0.0         # local contrast (CLAHE), 0..100
    pre_gamma: float = 1.0         # midtones: > 1 lightens, < 1 darkens
    pre_contrast: float = 0.0      # global contrast (S curve around the midtones), -100..100
    pre_shadows: float = 0.0       # dark tones: > 0 lightens, < 0 darkens, -100..100
    pre_highlights: float = 0.0    # light tones: > 0 lightens, < 0 darkens, -100..100
    pre_black: float = 0.0         # L* (0..100) that becomes black
    pre_white: float = 100.0       # L* (0..100) that becomes white
    pre_curve: str = ""            # tone curve, L* in -> out: "x,y;x,y;..." ("" = none)
    pre_saturation: float = 100.0  # colour saturation, % (100 = unchanged)
    pre_sharpen: float = 0.0       # sharpness (unsharp mask), 0..100
    pre_remove_bg: bool = False    # removed background ("subject" mask + GrabCut): left as bare support
    manual_thresholds: bool = False  # luminance thresholds chosen by hand between tones
    thresholds: str = ""           # L* thresholds (0..100) separated by commas
    # Simplification
    n_layers: int = 3              # number of stencils
    # auto | color | gray | hue (tones grouped by hue whatever their lightness, see hue_features) |
    # picks (colours pointed on the source image, see parse_color_picks; auto while there is none)
    color_mode: str = "auto"
    detail: float = 50.0           # 0 (very simplified) .. 100 (very detailed)
    # "auto": the four settings below follow `detail` (auto_detail); "expert": each one set by hand
    detail_mode: str = "auto"
    smooth_passes: int = 3         # edge-preserving smoothing passes before the tones are computed
    smooth_strength: float = 50.0  # its strength, 0..100 (bilateral filter: colour 15..70, distance 3..9 px)
    simplify_mm: float = 0.95      # radius of the majority filter that simplifies the tone zones, mm
    detail_area_mm2: float = 7.5   # supplement of the minimum area of a piece or hole, mm²
    # weight of the hue (a*, b*) against the luminance when computing the tones (colour mode), %:
    # 0 = luminance only, ~100 = perceptual balance (ΔE76), 40 = historical weighting (default)
    hue_weight: float = 40.0
    # "hue" mode: chroma (at mid lightness) under which a pixel has no hue of its own (grey, black,
    # white), and how much the lightness still separates these neutrals, % (0 = all in one tone)
    hue_neutral: float = 10.0
    hue_neutral_light: float = 100.0
    # "picks" mode: colours to cut (JSON, see parse_color_picks), one layer each; what none of them
    # captures is left to the support (picks_rest), or goes to the nearest one
    color_picks: str = ""
    picks_rest: bool = True
    # computed tone colours, %: 0 = mean of the pixels (dull: hues and shadows average out),
    # 100 = mean hue and lightness with the saturation of the vivid pixels (75th percentile)
    color_vividness: float = 0.0
    layering: str = "exclusive"    # exclusive | cumulative
    skip_support: bool = True      # the tone closest to the support gets no stencil
    # exclusive layers: what the material limits remove goes to the layers around it
    fill_gaps: bool = True
    # exclusive layers: each spot is painted by one layer only (see exclusive_layers); with this on, a
    # lighter layer may still paint under a darker one, which repaints it (its merges and the material
    # limits may then fill areas of the darker layer, hidden: fewer bridges)
    under_darker: bool = False
    protect_lines: bool = False    # thin strokes (eyes, eyebrows…) escape the majority filter
    # Flat areas (poster look: full flat layers, no interleaving): 0 = off .. 100 = strongest.
    # Islands of a tone whose border with the surrounding area has a low contrast are absorbed by it
    flat_auto: float = 0.0
    # Painted flat zones (Masks tab, "flat" mask): each painted blob takes its majority tone where
    # the image differs from it by less than this tolerance (0 = nothing .. 100 = the whole blob)
    flat_tolerance: float = 50.0
    # tolerance of each flat mask, JSON {"auto": v, "t<tone>": v} (the fields of the Simplification
    # section edit the mask shown); a mask without its own value takes "auto", which takes
    # `flat_tolerance` (settings saved before per-mask tolerances)
    flat_tolerances: str = ""
    # flat masks forced into a layer ("t<tone>", comma-separated) whose pieces only need the minimum
    # area of the material, without the supplement of the level of detail (small painted zones kept)
    flat_exempt: str = ""
    # Outline stencil (key details faded by the airbrush blur)
    outline: bool = False
    outline_method: str = "canny"       # canny (sharp edges) | xdog (drawn line) | ridge (thin lines, centre line)
    # where the lines go: stencil = separate outline stencil painted last;
    # darkest = into the darkest layer; nearest = into the layer of the nearest (darker) tone
    outline_target: str = "stencil"
    # exclusive layers: the key-detail lines cut into a colour layer are removed from the other
    # layers (only their layer paints them); off = they are painted over the lighter layers.
    # Default of the zones (zone key "excl": "" = this setting, "on" / "off"), of the silhouette
    # (key "sil_excl" of outline_zones) and of the outline stencils (group key "excl": the colour
    # layers are then not painted under the stencil's lines)
    outline_exclusive: bool = False
    outline_sensitivity: float = 50.0   # 0 = only the strongest details .. 100 = many details (progressive)
    outline_width_mm: float = 0.8       # line width (at least the material's minimum opening)
    outline_min_length_mm: float = 4.0  # minimum line length
    # key-detail lines interrupted every … mm along each line (0 = continuous), over … mm, distance
    # varying at random by … % (per zone in outline_zones: keys gap_every_mm, gap_mm, gap_jitter)
    outline_gap_every_mm: float = 0.0
    outline_gap_mm: float = 1.5
    outline_gap_jitter: float = 0.0
    # what the key details are compared with: layers = render of the colour layers before their
    # effects (the lines stay put when effects change); effects = render after the effects (the lines
    # make up for what the effects lose); image = the image alone, before the layers are computed
    # (all the lines of the image, chosen by the sensitivity only)
    outline_ref: str = "layers"
    # the sensitivity keeps whole lines (each candidate line kept or left out as a whole) instead of
    # the most important points (a line whose strength varies along it is then cut into pieces)
    outline_whole_lines: bool = False
    # whole lines: detection sensitivity (0..100), how faint a line may be and still count as detected
    outline_line_sens: float = 50.0
    # two lines closer than the minimum material strip: "" = left to the material limits (the strip
    # between them is opened: a black flat area); median = one line in the middle; outer / inner =
    # only the line farther from / closer to the centre of the zone
    outline_close_lines: str = ""
    # what the lines are looked for in: light = lightness (L*); colour = colourfulness (chroma),
    # where a shadow hardly shows while a black / grey line stays sharp; both = either
    outline_channel: str = "light"
    # drawn lines (DoG, FDoG) and TEED: how far, in mm, a kept line is followed along itself where it stays nearly
    # as marked (hysteresis); 0 = point by point. Longer = lines in one piece, but also faint ones
    # extended from a strong start (default = HYST_MM_DOG)
    outline_follow_mm: float = 12.0
    # local contrast (CLAHE, 0..100) of the image the zone's lines are looked for in, on top of the
    # preprocessing: brings out lines in shadows and flat areas without touching the layers
    outline_clahe: float = 0.0
    # detected lines forced into / out of the zone's selection by a click in the detection preview
    # (JSON, see parse_picks): [[u, v, mode]], u, v in fractions of the source image
    outline_picks: str = ""
    outline_subject: bool = False       # also draw the outline of a mask (silhouette of the subject)
    outline_subject_mask: str = "subject"   # mask whose outline is drawn: subject | outline | silhouette
    outline_subject_weak: bool = False      # silhouette only where the edge stands out poorly in the render
    outline_subject_de: float = 20.0        # ... i.e. colour difference across the edge (ΔE) below this
    outline_subject_gap_every_mm: float = 0.0   # silhouette interrupted every … mm (0 = continuous)
    outline_subject_gap_mm: float = 1.5     # length of an interruption (material left: a built-in bridge)
    outline_subject_gap_jitter: float = 0.0     # % of random variation of the distance between interruptions
    outline_subject_pos: str = "center"     # stroke against the outline: center | outside | inside
    outline_subject_width_mm: float = 0.8   # stroke width (0, earlier settings: the key-detail width)
    outline_subject_min_length_mm: float = 4.0  # shorter pieces of the silhouette are left out
    outline_auto_color: bool = True     # auto colour = tone with the most contrast against the support
    # Stencil style: fill = flat colour layers (+ optional lines); line = line stencils only, from the
    # key details (`outline`), the silhouette (`outline_subject`) and/or the limits between the
    # tone zones (`line_zones`, colouring-book style); one stencil per line colour; halftone = the
    # colour layers render the continuous tones of the image with a screen of dots (or lines)
    # whose size follows the image between two successive tones (see halftone_masks).
    stencil_style: str = "fill"
    halftone_shape: str = "round"       # round dots | square dots | lines
    halftone_pitch_mm: float = 4.0      # distance between two dot centres (or two lines)
    halftone_angle: float = 45.0        # orientation of the screen, degrees
    halftone_dmin_mm: float = 0.0       # smallest dot (or line width); 0 = the minimum opening
    halftone_gap_mm: float = 0.0        # least material between two dots or lines; 0 = the minimum strip
    halftone_join: bool = True          # past the largest dot, the dots stretch into lines (darker before the flat part)
    halftone_hue_guard: bool = True     # no screen of a tone whose hue is far from the zone's (left flat instead)
    # lines: cut only where the image is darker than this share of the way from the lightest tone
    # to the first paint (else from one edge of the image to the other)
    halftone_trim: bool = False
    # lines: bridges across the lines (material holding the strips between them): width, longest
    # stretch of open line left without a bridge (mm), shifted from one line to the next
    halftone_bridges: bool = False
    halftone_bridge_w_mm: float = 1.5
    halftone_bridge_max_mm: float = 40.0
    halftone_bridge_stagger: bool = True
    halftone_trim_pct: float = 15.0
    # dots: share of the way to the layer's tone beyond which it is cut flat (0 = automatic: half way
    # from the largest coverage of the screen to 1; 100 = never flat, the default)
    halftone_flat_pct: float = 100.0
    # dots, several stencils: a layer is flat under the darker tones (else it keeps its largest dots
    # there, the darker layers painting theirs in their middle)
    halftone_flat_under: bool = False
    # dots, several stencils: how the dots of the layers meet: overlap (darker ones in the middle of
    # the lighter ones) | offset (side by side, shifted grids) | darkest (only the darkest kept);
    # see halftone_masks
    halftone_overlap: str = "overlap"
    # dots: what follows the tones: size (the dots grow) | density (dots of the largest size, more or
    # less close together) | both (mid-size dots spread out in the light tones, then growing)
    halftone_mod: str = "size"
    # lines, "covered": a lighter line is not cut where the rim it would show on each side of the
    # darker one is not wider than this (mm; the spray blurs such a rim away)
    halftone_cover_margin_mm: float = 0.3
    # lines, "covered", screen bridges on: the lighter line is kept under the bridges (screen and
    # structural) of the darker lines, which then show its colour instead of the bare support (more
    # pieces to cut)
    halftone_under_bridges: bool = False
    line_zones: bool = False
    # colouring book: its own settings, independent of the key details and of the silhouette
    line_zones_color: str = ""          # "" = automatic (tone with the most contrast against the support) | "tones" = darker tone of the two zones | #hex
    line_zones_width_mm: float = 0.8    # width of the limits (at least the minimum opening)
    line_zones_min_length_mm: float = 4.0   # shorter limits are left out
    line_zones_gap_every_mm: float = 0.0    # limits interrupted every … mm (0 = continuous)
    line_zones_gap_mm: float = 1.5      # length of an interruption (material left: a built-in bridge)
    line_zones_gap_jitter: float = 0.0  # % of random variation of the distance between interruptions
    line_zones_width_max_mm: float = 0.0    # > width: the width grows with the contrast across the limit up to this (0 = constant)
    line_zones_min_de: float = 0.0      # limits between tones closer than this (ΔE) are not drawn
    line_zones_min_area_mm2: float = 0.0    # smaller zones are absorbed by their neighbours before tracing
    line_zones_smooth_mm: float = 0.0   # smoothing of the zones (Gaussian sigma) before tracing their limits
    line_zones_pos: str = "center"      # stroke against the limit: center | dark (in the darker zone) | light
    line_zones_mask: str = ""           # "" = whole image | subject | silhouette | outline: only inside that mask
    line_zones_frame: bool = False      # also draw the edge of the area coloured (image, mask, subject)
    line_sil_color: str = ""            # "" = colour of the key-detail lines | #hex
    outline_color: str = "#1e1e1e"
    # Paint colours chosen for the layers: "1=#rrggbb;3=#rrggbb" (layer number -> colour).
    # Layers not listed keep their computed tone.
    layer_colors: str = ""
    # Effects stacks of the colour layers (JSON, see overspraylab/effects.py); "" = none
    layer_effects: str = ""
    # Colour layers cut into several stencils (see overspraylab/parts.py): "3=2:3:0.5:1" (layer number
    # -> stencils : seam width mm : overlap mm : finer details, 1 = cleaned relaxed, see clean_mask);
    # layers not listed are cut as one stencil
    layer_parts: str = ""
    # Stencils without structural bridges (numbers of their cards, 0 the primer): "2;4" (see
    # layer_params); their islands still get their bridges, the manual bridges stay
    layer_struct_off: str = ""
    # Primer stencil (layer 0, sprayed first): what the layers paint, e.g. in white so that the
    # colours stay bright on a dark support (see primer_opening). Shrunk by `primer_inset_mm` (an edge
    # of the primer showing past a colour is far more visible than a colour edge on the support);
    # `primer_lines`: also under the outline stencils (usually dark: left out)
    primer: bool = False
    primer_color: str = "#ffffff"
    primer_inset_mm: float = 0.5
    primer_lines: bool = False
    # Key-detail zones (JSON, see outline_plan); "" = one zone from the outline_* settings above
    outline_zones: str = ""
    # Material constraints
    min_opening_mm: float = 0.8    # minimum width of an opening
    min_strip_mm: float = 1.0      # minimum width of a material strip
    bridge_width_mm: float = 1.5
    min_area_mm2: float = 2.5
    bridges: bool = True           # automatic bridges: island and structural bridges
    island_bridges: bool = True    # off: the islands are left loose on purpose (see hold_material)
    # Structural bridges (see add_struct_bridges): the material as mobile as a square piece of
    # `mech_piece_mm` held by a single bridge on its side gets bridges (mechanics.py)
    struct_bridges: bool = True
    mech_piece_mm: float = 10.0
    # Precision of that analysis (mechanics.py): directions of the own weight (2: along the sheet's
    # sides; 4 or 8: the diagonals too), local refinement (material narrower than this and the
    # bridges solved on elements half the size; 0: none), jump also measured against the material
    # across a wide opening, as far as `bridge_max_mm` (a face in the hair)
    mech_directions: int = 2
    mech_refine_mm: float = 0.0
    mech_across: bool = False
    # Longest structural bridge, in mm: a large piece whose free edges are far from any material
    # (a face surrounded by hair) can only be held by long bridges across the opening
    bridge_max_mm: float = 15.0
    # Bridges drawn by hand (JSON list, see parse_manual_bridges); applied before the merges and the
    # automatic bridges, even when the automatic bridges are off
    manual_bridges: str = ""
    # Merging zones instead of bridges (0 = off): see merge_zones
    merge_amount: float = 0.0      # 0..150, progressive scale of the largest visible change accepted
    merge_channel_mm: float = 2.5  # A: channels of opening narrower than this may be closed
    merge_channels: bool = True    # A: close narrow channels
    merge_islands: bool = True     # B: remove small islands
    merge_line_islands: bool = False  # B also for islands touching key-detail lines cut into the layer
    # Vectorisation
    tolerance_mm: float = 0.12
    smooth_curves: bool = True
    # Stencil sheet:
    #   around = support + margin all around (registered on the support corners)
    #   fit    = inside the support, fitted to the design + border (registered on crosses drawn on the support)
    #   (the former "fixed" mode - fixed size centred on the design - is read as "fit")
    sheet_mode: str = "fit"
    margin_mm: float = 15.0
    sheet_border_mm: float = 20.0
    reg_dims: bool = True          # ruler dimensions of the crosses (sheet inside the support)
    sheet_outline: bool = False
    machine_max_mm: float = 305.0  # usable cutting width of the machine (0 = cut by hand: no limit)
    mat_w_mm: float = 304.8        # cutting mat (0 = no mat: only the width matters)
    mat_h_mm: float = 304.8
    mat_orient: str = "portrait"   # portrait = feed direction into the machine; landscape = mat turned a quarter turn
    machine_max_len_mm: float = 4876.8  # longest cut without a mat (roll): 16 ft on the Cameo (0 = no limit)
    stock_w_mm: float = 0.0        # material sheet the stencil is cut from (0 = not given)
    stock_h_mm: float = 0.0
    # Stencil larger than what can be cut in one piece (material sheet, mat, cutting width/length):
    #   assembled = each layer cut into pieces overlapping by split_overlap_mm, taped together
    #   pieces    = each layer painted piece by piece: every opening belongs to one piece, which goes
    #               on in solid material split_margin_mm past its seams, with its own registration crosses
    #   none      = one piece, warning only
    split_mode: str = "assembled"
    split_overlap_mm: float = 12.0
    split_margin_mm: float = 25.0  # "pieces": solid material past each seam (masks the neighbouring part)
    split_more: bool = False       # one more row or column of pieces: more room to move the seams
    # "pieces" with a material sheet format: each piece is its whole material sheet, not cut along
    # its solid margin (which is then the least solid material past its seams)
    split_whole_sheet: bool = False
    # place of each piece in its material sheet: "outer" = against the edge of the sheet on the
    # outside of the stencil (one L-shaped offcut), or left / center / right, top / center / bottom
    split_align_x: str = "outer"
    split_align_y: str = "outer"
    # points the seams of a layer must go through, moved by hand (JSON list, see split.parse_guides)
    split_guides: str = ""
    # Registration
    reg_corners: int = 4           # 0, 3 (keyed) or 4
    reg_shape: str = "croix"       # equerre | croix | rond | triangle
    reg_size_mm: float = 8.0
    layer_notches: bool = True     # notches giving the layer number
    # Preview
    spray_mm: float = 0.4

    def flat_tol(self, zone: str) -> float:
        """Tolerance of a flat mask ("auto" or "t<tone>"): its own value, else the "auto" one."""
        try:
            tols = json.loads(self.flat_tolerances) if self.flat_tolerances else {}
        except ValueError:
            tols = {}
        v = tols.get(zone, tols.get("auto", self.flat_tolerance)) if isinstance(tols, dict) else self.flat_tolerance
        return float(v)

    def detail_settings(self) -> tuple[int, float, float, float]:
        """(smoothing passes, smoothing strength 0..1, majority radius in mm, minimum area supplement
        in mm²): derived from `detail` in auto mode, the expert settings otherwise."""
        if self.detail_mode == "expert":
            return self.smooth_passes, self.smooth_strength / 100.0, self.simplify_mm, self.detail_area_mm2
        return auto_detail(self.detail)

    def flat_exempt_tones(self) -> set:
        """Tones whose forced flat zones ignore the detail supplement of the minimum area."""
        return {int(z[1:]) for z in self.flat_exempt.split(",") if z}

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        p = cls()
        for f in fields(cls):
            if f.name in d and d[f.name] is not None:
                default = getattr(p, f.name)
                v = d[f.name]
                if isinstance(default, bool):
                    v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on", "yes")
                else:
                    v = type(default)(v)
                setattr(p, f.name, v)
        p.n_layers = int(np.clip(p.n_layers, 1, 10))
        p.detail = float(np.clip(p.detail, 0, 100))
        if p.detail_mode not in ("auto", "expert"):
            p.detail_mode = "auto"
        p.smooth_passes = int(np.clip(p.smooth_passes, 0, 6))
        p.smooth_strength = float(np.clip(p.smooth_strength, 0, 100))
        p.simplify_mm = float(np.clip(p.simplify_mm, 0, 5))
        p.detail_area_mm2 = float(np.clip(p.detail_area_mm2, 0, 50))
        p.hue_weight = float(np.clip(p.hue_weight, 0, 300))
        p.hue_neutral = float(np.clip(p.hue_neutral, 1, 60))
        p.hue_neutral_light = float(np.clip(p.hue_neutral_light, 0, 200))
        if p.color_mode not in COLOR_MODES:
            p.color_mode = "auto"
        picks = parse_color_picks(p.color_picks)           # canonical form (also the cache key)
        p.color_picks = json.dumps(picks, separators=(",", ":")) if picks else ""
        if by_picks(p):
            p.n_layers = len(picks)
        p.color_vividness = float(np.clip(p.color_vividness, 0, 100))
        p.flat_auto = float(np.clip(p.flat_auto, 0, 100))
        p.flat_tolerance = float(np.clip(p.flat_tolerance, 0, 100))
        # canonical form (also the cache key): "auto" always present, values clipped
        try:
            tols = json.loads(p.flat_tolerances) if p.flat_tolerances else {}
        except ValueError:
            tols = {}
        tols = {str(k): float(np.clip(float(v), 0, 100)) for k, v in (tols if isinstance(tols, dict) else {}).items()
                if (k == "auto" or re.fullmatch(r"t\d{1,2}", str(k))) and isinstance(v, (int, float))}
        tols.setdefault("auto", p.flat_tolerance)
        p.flat_tolerance = tols["auto"]
        p.flat_tolerances = json.dumps(dict(sorted(tols.items())))
        p.flat_exempt = ",".join(sorted({z.strip() for z in p.flat_exempt.split(",")
                                         if re.fullmatch(r"t\d{1,2}", z.strip())}, key=lambda z: int(z[1:])))
        if p.outline_subject_mask not in ("subject", "outline", "silhouette"):
            p.outline_subject_mask = "subject"
        if p.stencil_style not in STENCIL_STYLES:
            p.stencil_style = "fill"
        if p.halftone_shape not in HALFTONE_SHAPES:
            p.halftone_shape = "round"
        p.halftone_pitch_mm = float(np.clip(p.halftone_pitch_mm, 1.5, 30))
        p.halftone_angle = float(np.clip(p.halftone_angle, 0, 180))
        p.halftone_dmin_mm = float(np.clip(p.halftone_dmin_mm, 0, 10))
        p.halftone_gap_mm = float(np.clip(p.halftone_gap_mm, 0, 20))
        p.halftone_trim_pct = float(np.clip(p.halftone_trim_pct, 1, 90))
        p.halftone_bridge_w_mm = float(np.clip(p.halftone_bridge_w_mm, 0.3, 20))
        if "halftone_bridge_max_mm" not in d and d.get("halftone_bridge_every_mm") is not None:
            # former spacing of the same branch: the open stretch between two bridges
            p.halftone_bridge_max_mm = float(d["halftone_bridge_every_mm"]) - p.halftone_bridge_w_mm
        p.halftone_bridge_max_mm = float(np.clip(p.halftone_bridge_max_mm, 3, 1000))
        if "halftone_overlap" not in d and d.get("halftone_no_overlap") in (True, "true", "1", 1):
            p.halftone_overlap = "offset"   # former tick box of the same branch
        p.halftone_cover_margin_mm = float(np.clip(p.halftone_cover_margin_mm, 0, 3))
        if p.halftone_mod not in HALFTONE_MODS:
            p.halftone_mod = "size"
        if p.halftone_overlap not in HALFTONE_OVERLAPS:
            p.halftone_overlap = "overlap"
        p.halftone_flat_pct = float(np.clip(p.halftone_flat_pct, 0, 100))
        for k in ("line_zones_color", "line_sil_color"):
            v = str(getattr(p, k) or "").strip().lower()
            ok = v in ("", "tones") if k == "line_zones_color" else v == ""
            if not ok and not (len(v) == 7 and v.startswith("#") and all(c in "0123456789abcdef" for c in v[1:])):
                v = ""
            setattr(p, k, v)
        p.outline_subject_de = float(np.clip(p.outline_subject_de, 1, 100))
        p.outline_subject_gap_every_mm = float(np.clip(p.outline_subject_gap_every_mm, 0, 1000))
        if 0 < p.outline_subject_gap_every_mm < 5:
            p.outline_subject_gap_every_mm = 5.0
        p.outline_subject_gap_mm = float(np.clip(p.outline_subject_gap_mm, 0.3, 20))
        p.outline_subject_gap_jitter = float(np.clip(p.outline_subject_gap_jitter, 0, GAP_JITTER_MAX))
        p.line_zones_width_mm = float(np.clip(p.line_zones_width_mm, 0.2, 10))
        p.line_zones_min_length_mm = float(np.clip(p.line_zones_min_length_mm, 0, 200))
        p.line_zones_gap_every_mm = float(np.clip(p.line_zones_gap_every_mm, 0, 1000))
        if 0 < p.line_zones_gap_every_mm < 5:
            p.line_zones_gap_every_mm = 5.0
        p.line_zones_gap_mm = float(np.clip(p.line_zones_gap_mm, 0.3, 20))
        p.line_zones_gap_jitter = float(np.clip(p.line_zones_gap_jitter, 0, GAP_JITTER_MAX))
        p.line_zones_width_max_mm = float(np.clip(p.line_zones_width_max_mm, 0, 10))
        p.line_zones_min_de = float(np.clip(p.line_zones_min_de, 0, 100))
        p.line_zones_min_area_mm2 = float(np.clip(p.line_zones_min_area_mm2, 0, 10000))
        p.line_zones_smooth_mm = float(np.clip(p.line_zones_smooth_mm, 0, 10))
        if p.line_zones_pos not in ("center", "dark", "light"):
            p.line_zones_pos = "center"
        if p.line_zones_mask not in ("", "subject", "silhouette", "outline"):
            p.line_zones_mask = ""
        if p.outline_subject_pos not in ("center", "outside", "inside"):
            p.outline_subject_pos = "center"
        p.outline_subject_width_mm = float(np.clip(p.outline_subject_width_mm, 0, 20))
        p.outline_subject_min_length_mm = float(np.clip(p.outline_subject_min_length_mm, 0, 200))
        p.outline_gap_every_mm = float(np.clip(p.outline_gap_every_mm, 0, 1000))
        if 0 < p.outline_gap_every_mm < 5:
            p.outline_gap_every_mm = 5.0
        p.outline_gap_mm = float(np.clip(p.outline_gap_mm, 0.3, 20))
        p.outline_gap_jitter = float(np.clip(p.outline_gap_jitter, 0, GAP_JITTER_MAX))
        p.outline_follow_mm = float(np.clip(p.outline_follow_mm, 0, 50))
        p.outline_clahe = float(np.clip(p.outline_clahe, 0, 100))
        p.px_per_mm = float(np.clip(p.px_per_mm, 2, 16))
        p.support_w_mm = float(np.clip(p.support_w_mm, 20, 3000))
        p.support_h_mm = float(np.clip(p.support_h_mm, 20, 3000))
        p.inner_margin_mm = float(np.clip(p.inner_margin_mm, 0, min(p.support_w_mm, p.support_h_mm) / 2 - 5))
        p.crop_x = float(np.clip(p.crop_x, 0, 0.98))
        p.crop_y = float(np.clip(p.crop_y, 0, 0.98))
        p.crop_w = float(np.clip(p.crop_w, 0.02, 1 - p.crop_x))
        p.crop_h = float(np.clip(p.crop_h, 0.02, 1 - p.crop_y))
        p.image_scale = float(np.clip(p.image_scale, 5, 1000))
        p.image_height_factor = float(np.clip(p.image_height_factor, 0.1, 10))
        p.image_pos_x = float(np.clip(p.image_pos_x, -100, 200))
        p.image_pos_y = float(np.clip(p.image_pos_y, -100, 200))
        # (settings of earlier versions: a spacing of 0 turned the structural bridges off)
        if "struct_bridges" not in d and d.get("bridge_spacing_mm") is not None and float(d["bridge_spacing_mm"]) <= 0:
            p.struct_bridges = False
        p.mech_piece_mm = float(np.clip(p.mech_piece_mm, 2, 100))
        p.mech_directions = int(p.mech_directions) if int(p.mech_directions) in (2, 4, 8) else 2
        p.mech_refine_mm = float(np.clip(p.mech_refine_mm, 0, 5))
        p.layer_struct_off = ";".join(str(n) for n in sorted(struct_off(p)))   # canonical form
        p.bridge_max_mm = float(np.clip(p.bridge_max_mm, 1, 300))
        mb = parse_manual_bridges(p.manual_bridges)        # canonical form (also the cache key)
        p.manual_bridges = json.dumps(mb, separators=(",", ":")) if mb else ""
        p.reg_corners = p.reg_corners if p.reg_corners in (0, 3, 4) else 4
        p.sheet_mode = p.sheet_mode if p.sheet_mode in ("around", "fit") else "fit"
        p.mat_orient = p.mat_orient if p.mat_orient in ("portrait", "landscape") else "portrait"
        p.split_mode = p.split_mode if p.split_mode in ("assembled", "pieces", "none") else "assembled"
        p.split_align_x = p.split_align_x if p.split_align_x in ("outer", "left", "center", "right") else "outer"
        p.split_align_y = p.split_align_y if p.split_align_y in ("outer", "top", "center", "bottom") else "outer"
        p.split_overlap_mm = float(np.clip(p.split_overlap_mm, 0, 50))
        p.split_margin_mm = float(np.clip(p.split_margin_mm, 5, 100))
        p.machine_max_len_mm = max(0.0, p.machine_max_len_mm)
        p.stock_w_mm, p.stock_h_mm = max(0.0, p.stock_w_mm), max(0.0, p.stock_h_mm)
        p.margin_mm = float(np.clip(p.margin_mm, 0, 200))
        p.sheet_border_mm = float(np.clip(p.sheet_border_mm, 3, 200))
        if not p.support_color.startswith("#") or len(p.support_color) != 7:
            p.support_color = "#ffffff"
        if not p.outline_color.startswith("#") or len(p.outline_color) != 7:
            p.outline_color = "#1e1e1e"
        p.outline_sensitivity = float(np.clip(p.outline_sensitivity, 0, 100))
        p.outline_method = p.outline_method if p.outline_method in OUTLINE_METHODS else "canny"
        p.outline_target = p.outline_target if (p.outline_target in OUTLINE_TARGETS or into_layers(p.outline_target)) else "stencil"
        p.outline_ref = p.outline_ref if p.outline_ref in OUTLINE_REFS else "layers"
        p.outline_close_lines = p.outline_close_lines if p.outline_close_lines in CLOSE_LINES else ""
        p.outline_channel = p.outline_channel if p.outline_channel in OUTLINE_CHANNELS else "light"
        p.outline_line_sens = float(np.clip(p.outline_line_sens, 0, 100))
        p.pre_clahe = float(np.clip(p.pre_clahe, 0, 100))
        p.pre_gamma = float(np.clip(p.pre_gamma, 0.3, 3.0))
        p.pre_contrast = float(np.clip(p.pre_contrast, -100, 100))
        p.pre_shadows = float(np.clip(p.pre_shadows, -100, 100))
        p.pre_highlights = float(np.clip(p.pre_highlights, -100, 100))
        p.pre_black = float(np.clip(p.pre_black, 0, 95))
        p.pre_white = float(np.clip(p.pre_white, p.pre_black + 5, 100))
        p.pre_curve = format_curve(parse_curve(p.pre_curve))
        p.pre_saturation = float(np.clip(p.pre_saturation, 0, 300))
        p.pre_sharpen = float(np.clip(p.pre_sharpen, 0, 100))
        p.outline_width_mm = float(np.clip(p.outline_width_mm, 0.2, 10))
        p.merge_amount = float(np.clip(p.merge_amount, 0, 150))
        p.merge_channel_mm = float(np.clip(p.merge_channel_mm, 0.3, 30))
        p.outline_min_length_mm = float(np.clip(p.outline_min_length_mm, 0, 200))
        p.outline_picks = picks_text(parse_picks(p.outline_picks))
        p.primer_color = _hex(p.primer_color, "#ffffff")
        p.primer_inset_mm = float(np.clip(p.primer_inset_mm, 0, 5))
        return p


@dataclass
class Layout:
    src_rect: tuple    # (x0, y0, x1, y1) source image pixels actually used
    img_mm: tuple      # (width, height) of the whole image (after crop) on the support
    pos_mm: tuple      # (x, y) top-left corner of the whole image on the support
    vis_mm: tuple      # (x0, y0, x1, y1) visible part (inside the support)
    sheet_mm: tuple = (0.0, 0.0, 0.0, 0.0)  # (x0, y0, x1, y1) stencil sheet, support coordinates


def sheet_rect(p: Params, vis_mm: tuple) -> tuple[float, float, float, float]:
    """Stencil sheet in support coordinates (mm), according to the chosen mode."""
    SW, SH = p.support_w_mm, p.support_h_mm
    if p.sheet_mode == "around":
        m = p.margin_mm
        return (-m, -m, SW + m, SH + m)
    vx0, vy0, vx1, vy1 = vis_mm
    b = p.sheet_border_mm
    return (vx0 - b, vy0 - b, vx1 + b, vy1 + b)


# Settings used only to check / plan the cut (resolve_layout): never by `build`, so that changing
# them reuses the computed geometry (app.compute)
CUT_KEYS = ("machine_max_mm", "machine_max_len_mm", "mat_w_mm", "mat_h_mm", "mat_orient",
            "stock_w_mm", "stock_h_mm", "split_mode", "split_overlap_mm", "split_margin_mm", "split_more", "split_guides",
            "split_whole_sheet", "split_align_x", "split_align_y")
PIECE_MIN_MM = 20.0   # a piece must exceed the overlap by this much (else: no plan)
FIT_TOL_MM = 0.05     # rounding of the scale (0.01 %) and of the crop, nothing physical

# Settings that leave the stencils as they are: drawn on the views or written into the exports from
# the result (cut sheet outline, Bezier curves, registration marks and their ruler dimensions). A
# change of these alone keeps the previous result (app.compute) instead of building it again.
OUTPUT_KEYS = ("sheet_outline", "smooth_curves", "reg_dims", "reg_corners", "reg_shape", "reg_size_mm",
               "layer_notches")


def render_shapes(p: Params) -> bool:
    """The simulated render (spray_mm) is used to build the stencils: key details, and the silhouette
    limited to weak edges, are searched against it (see build, subject_silhouette). Otherwise the
    spray only changes the render (preview, ΔE) and a change of it alone keeps the result."""
    return bool(p.outline or (p.outline_subject and p.outline_subject_weak))


def split_overlap(p: Params) -> float:
    """Width of the strip two neighbouring pieces share (mm): the overlap of the assembled pieces, or
    in the "pieces" mode the solid margin of each piece past the seam, on both sides of it."""
    return 2 * p.split_margin_mm if p.split_mode == "pieces" else p.split_overlap_mm


def pieces_alone(res) -> bool:
    """The stencil is painted piece by piece (split_mode "pieces" and the sheet does not fit in one
    piece): each piece has its own registration crosses (split.piece_crosses), and the marks of the
    sheet (corners, layer notches, ruler dimensions) are not made."""
    p = res.params
    if p.split_mode != "pieces":
        return False
    plan = piece_plan(p, *res.sheet_mm)
    return plan is not None and plan.count > 1


def whole_sheet(p: Params) -> bool:
    """Piece by piece, each piece left a whole material sheet (needs a sheet format)."""
    return p.split_mode == "pieces" and p.split_whole_sheet and p.stock_w_mm > 0 and p.stock_h_mm > 0


def piece_limits(p: Params) -> tuple[float, float, str, str] | None:
    """Largest piece of stencil cut in one go: (short side, long side) in mm (the long side may be
    inf) and what sets each, among "stock" (material sheet), "mat", "width" and "length" (cutting
    width / longest cut of the machine without a mat). A piece may be turned on the material sheet
    and on the mat. None: no limit (cut by hand and no sheet format).
    Same rule as piecePlan in static/index.html."""
    lims = []
    if p.stock_w_mm > 0 and p.stock_h_mm > 0:
        lims.append((min(p.stock_w_mm, p.stock_h_mm), max(p.stock_w_mm, p.stock_h_mm), "stock", "stock"))
    if p.mat_w_mm > 0 and p.mat_h_mm > 0:
        lims.append((min(p.mat_w_mm, p.mat_h_mm), max(p.mat_w_mm, p.mat_h_mm), "mat", "mat"))
    elif p.machine_max_mm > 0:
        w, ln = p.machine_max_mm, (p.machine_max_len_mm if p.machine_max_len_mm > 0 else math.inf)
        lims.append((min(w, ln), max(w, ln), "width" if w <= ln else "length", "length" if w <= ln else "width"))
    if not lims:
        return None
    a = min(lim[0] for lim in lims)
    b = min(lim[1] for lim in lims)
    return a, b, next(lim[2] for lim in lims if lim[0] == a), next(lim[3] for lim in lims if lim[1] == b)


@dataclass
class PiecePlan:
    """Stencil sheet cut into rows × cols equal pieces that overlap by `overlap` mm (overlap
    included in `piece_mm`). rows = cols = 0: pieces too small for the overlap."""
    rows: int
    cols: int
    piece_mm: tuple       # (width, height) of a piece, sheet orientation
    overlap: float
    limit: tuple          # (short side, long side) of the largest piece
    by: list              # what makes the cut necessary (see piece_limits)
    max_mm: tuple = (math.inf, math.inf)   # largest piece (width, height), in the orientation of the pieces

    @property
    def count(self) -> int:
        return self.rows * self.cols

    def rects(self) -> list[tuple[str, float, float, float, float]]:
        """(label, x0, y0, x1, y1) of each piece, sheet mm; label = row letter + column number."""
        pw, ph = self.piece_mm
        return [(f"{chr(65 + r)}{c + 1}", c * (pw - self.overlap), r * (ph - self.overlap),
                 c * (pw - self.overlap) + pw, r * (ph - self.overlap) + ph)
                for r in range(self.rows) for c in range(self.cols)]


def piece_plan(p: Params, sheet_w: float, sheet_h: float) -> PiecePlan | None:
    """How the stencil sheet is cut into pieces when it exceeds the largest piece (piece_limits):
    the piece orientation needing the fewest pieces (then the shortest seams). None: the sheet is
    cut in one piece (it fits, possibly turned), or nothing limits it.
    Same rule as piecePlan in static/index.html."""
    lim = piece_limits(p)
    if lim is None:
        return None
    a, b, ka, kb = lim
    if min(sheet_w, sheet_h) <= a + FIT_TOL_MM and max(sheet_w, sheet_h) <= b + FIT_TOL_MM:
        return None
    ov = split_overlap(p)

    def n(length, u):
        if length <= u + FIT_TOL_MM:
            return 1
        if u - ov < PIECE_MIN_MM:
            return 0
        return math.ceil((length - ov) / (u - ov) - 1e-9)

    best = None
    for (pw, kw), (ph, kh) in (((a, ka), (b, kb)), ((b, kb), (a, ka))):
        cols, rows = n(sheet_w, pw), n(sheet_h, ph)
        if not cols or not rows:
            continue
        if p.split_more:
            # one more row or column, where the pieces leave the least room to move the seams
            room = lambda length, k, u: u - (length + (k - 1) * ov) / k if k > 1 else math.inf
            if cols > 1 and room(sheet_w, cols, pw) <= room(sheet_h, rows, ph):
                cols += 1
            elif rows > 1:
                rows += 1
        key = (cols * rows, (cols - 1) * sheet_h + (rows - 1) * sheet_w)
        if best is None or key < best[0]:
            best = (key, rows, cols, [k for k, m in ((kw, cols), (kh, rows)) if m > 1], (pw, ph))
    if best is None:
        return PiecePlan(0, 0, (0.0, 0.0), ov, (a, b), list(dict.fromkeys((ka, kb))))
    _, rows, cols, by, mx = best
    return PiecePlan(rows, cols, ((sheet_w + (cols - 1) * ov) / cols, (sheet_h + (rows - 1) * ov) / rows),
                     ov, (a, b), list(dict.fromkeys(by)), mx)


def _limit_text(p: Params, by: list) -> str:
    """What limits a piece, for the warnings (French; translated by static/i18n.js)."""
    g = lambda v: f"{v:g}".replace(".", ",")
    names = {"stock": f"la feuille de matière ({g(p.stock_w_mm)} × {g(p.stock_h_mm)} mm)",
             "mat": f"le tapis ({g(p.mat_w_mm)} × {g(p.mat_h_mm)} mm)",
             "width": f"la largeur de coupe ({p.machine_max_mm:.0f} mm)",
             "length": f"la longueur de coupe maximale ({p.machine_max_len_mm:.0f} mm)"}
    return " et ".join(names[k] for k in by)


def crop_rect(p: Params, img_shape) -> tuple[int, int, int, int]:
    h, w = img_shape[:2]
    x0 = int(round(p.crop_x * w))
    y0 = int(round(p.crop_y * h))
    x1 = max(x0 + 2, min(w, int(round((p.crop_x + p.crop_w) * w))))
    y1 = max(y0 + 2, min(h, int(round((p.crop_y + p.crop_h) * h))))
    return x0, y0, x1, y1


def resolve_layout(p: Params, img_shape) -> tuple[Layout, list[str]]:
    """Places the cropped image on the support.

    Reference size (100 %) = image fitted in the support minus the inner margin.
    Parts overflowing the support are cropped.
    """
    cx0, cy0, cx1, cy1 = crop_rect(p, img_shape)
    ar = (cy1 - cy0) / (cx1 - cx0)
    SW, SH = p.support_w_mm, p.support_h_mm
    avail_w = max(5.0, SW - 2 * p.inner_margin_mm)
    avail_h = max(5.0, SH - 2 * p.inner_margin_mm)
    warnings = []
    fit_w = min(avail_w, avail_h / ar)
    img_w = fit_w * p.image_scale / 100
    img_h = img_w * ar * p.image_height_factor
    x0 = p.image_pos_x / 100 * SW - img_w / 2
    y0 = p.image_pos_y / 100 * SH - img_h / 2
    vx0, vy0 = max(0.0, x0), max(0.0, y0)
    vx1, vy1 = min(SW, x0 + img_w), min(SH, y0 + img_h)
    if vx1 - vx0 < 2 or vy1 - vy0 < 2:
        warnings.append("L'image est entièrement hors du support : elle a été recentrée.")
        x0, y0 = (SW - img_w) / 2, (SH - img_h) / 2
        vx0, vy0 = max(0.0, x0), max(0.0, y0)
        vx1, vy1 = min(SW, x0 + img_w), min(SH, y0 + img_h)
    if (vx0 > x0 + 0.05) or (vy0 > y0 + 0.05) or (vx1 < x0 + img_w - 0.05) or (vy1 < y0 + img_h - 0.05):
        warnings.append("L'image dépasse du support : elle est rognée à ses bords (impression à fond perdu).")
    # Stencil sheet
    sh_rect = sheet_rect(p, (vx0, vy0, vx1, vy1))
    # part of the source matching the visible area
    sx = (cx1 - cx0) / img_w
    sy = (cy1 - cy0) / img_h
    src = (int(round(cx0 + (vx0 - x0) * sx)), int(round(cy0 + (vy0 - y0) * sy)),
           int(round(cx0 + (vx1 - x0) * sx)), int(round(cy0 + (vy1 - y0) * sy)))
    src = (src[0], src[1], max(src[0] + 2, src[2]), max(src[1] + 2, src[3]))
    lay = Layout(src_rect=src, img_mm=(img_w, img_h), pos_mm=(x0, y0), vis_mm=(vx0, vy0, vx1, vy1),
                 sheet_mm=sh_rect)
    sheet_w = sh_rect[2] - sh_rect[0]
    sheet_h = sh_rect[3] - sh_rect[1]
    if p.sheet_mode != "around":
        out = [n for n, d in (("gauche", -sh_rect[0]), ("haut", -sh_rect[1]),
                              ("droit", sh_rect[2] - SW), ("bas", sh_rect[3] - SH)) if d > 0.5]
        if out:
            warnings.append("La feuille déborde du support (bord " + ", ".join(out) + ") : elle sera posée "
                            "à cheval sur le bord ; les croix hors du support ne pourront pas y être tracées.")
    # too large to be cut in one piece: cut into overlapping pieces (the overflow warnings below
    # are then replaced by this one)
    plan = piece_plan(p, sheet_w, sheet_h) if p.split_mode != "none" else None
    if plan is not None:
        dims = f"Le pochoir ({sheet_w:.0f} × {sheet_h:.0f} mm) est plus grand que {_limit_text(p, plan.by)}"
        g = lambda v: f"{v:g}".replace(".", ",")
        size = f"{plan.count} morceaux ({plan.rows} × {plan.cols}) de {plan.piece_mm[0]:.0f} × {plan.piece_mm[1]:.0f} mm"
        if plan.count and p.split_mode == "pieces":
            warnings.append(f"{dims} : chaque couche sera peinte en {size}, posés l'un après l'autre, "
                            + (f"chacun une feuille de matière entière (au moins {g(p.split_margin_mm)} mm de "
                               f"matière pleine au-delà de chaque jointure)." if whole_sheet(p) else
                               f"avec {g(p.split_margin_mm)} mm de matière pleine au-delà de chaque jointure."))
        elif plan.count:
            warnings.append(f"{dims} : chaque couche sera découpée en {size}, qui se recouvrent de {g(plan.overlap)} mm.")
        elif p.split_mode == "pieces":
            warnings.append(f"{dims} : les morceaux seraient trop petits pour {g(p.split_margin_mm)} mm de matière "
                            f"pleine au-delà des jointures ; réduisez la marge ou choisissez une feuille plus grande.")
        else:
            warnings.append(f"{dims} : les morceaux seraient trop petits pour se recouvrir de {g(plan.overlap)} mm ; "
                            f"réduisez le recouvrement ou choisissez une feuille plus grande.")
    if p.mat_w_mm > 0 and p.mat_h_mm > 0:
        land = p.mat_orient == "landscape"
        # physical dimensions (width = machine direction), then oriented as on the support
        mw, mh = (p.mat_h_mm, p.mat_w_mm) if land else (p.mat_w_mm, p.mat_h_mm)
        mat = (f"tapis de {p.mat_w_mm:g} × {p.mat_h_mm:g} mm".replace(".", ",")
               + (" (en paysage)" if land else ""))
        if p.mat_w_mm > p.machine_max_mm + 1:
            warnings.append(f"Le {mat} est plus large que la largeur de coupe de la machine "
                            f"({p.machine_max_mm:.0f} mm) : il ne passera pas dans la machine.")
        tol = FIT_TOL_MM
        if (sheet_w <= mw + tol and sheet_h <= mh + tol) or plan is not None:
            pass
        elif sheet_h <= mw + tol and sheet_w <= mh + tol:
            warnings.append(f"La feuille ({sheet_w:.0f} × {sheet_h:.0f} mm) ne tient sur le {mat} qu'en la "
                            f"tournant d'un quart de tour : passez le tapis en "
                            f"{'portrait' if land else 'paysage'} (section Découpe).")
        else:
            fix = ("réduisez la marge autour du support, passez en « feuille dans le support »"
                   if p.sheet_mode == "around" else "réduisez la bordure ou la taille du motif")
            warnings.append(f"La feuille ({sheet_w:.0f} × {sheet_h:.0f} mm) dépasse le {mat} : {fix}, "
                            f"choisissez un tapis plus grand ou découpez-la en morceaux assemblés (section Découpe).")
    elif p.machine_max_mm <= 0 or plan is not None:    # cut by hand (no cutting width), or in pieces
        pass
    elif min(sheet_w, sheet_h) > p.machine_max_mm:
        warnings.append(f"La feuille ({sheet_w:.0f} × {sheet_h:.0f} mm) est plus large que la largeur de coupe "
                        f"de la machine ({p.machine_max_mm:.0f} mm), même tournée : découpez-la en morceaux assemblés "
                        f"(section Découpe).")
    elif 0 < p.machine_max_len_mm < max(sheet_w, sheet_h):
        warnings.append(f"La feuille ({sheet_w:.0f} × {sheet_h:.0f} mm) est plus longue que la longueur de coupe "
                        f"maximale de la machine ({p.machine_max_len_mm:.0f} mm) : découpez-la en morceaux assemblés "
                        f"(section Découpe).")
    elif sheet_w > p.machine_max_mm:
        warnings.append(f"La feuille fait {sheet_w:.0f} mm de large, plus que la largeur de coupe "
                        f"({p.machine_max_mm:.0f} mm) : faites-la passer tournée d'un quart de tour dans la machine.")
    return lay, warnings


def hex_to_bgr(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array((int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)), np.float32)


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------

def _decode_pillow(data: bytes) -> np.ndarray | None:
    """Fallback decoder (Pillow): AVIF and other formats missing from OpenCV's wheels.
    Returns BGR or BGRA (uint8), or None if the data cannot be read."""
    try:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        a = np.asarray(im.convert("RGBA" if alpha else "RGB"))
    except Exception:                  # Pillow missing, unknown or damaged file
        return None
    return cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR)


def decode_image(data: bytes) -> np.ndarray:
    """Decodes an image (transparency handled -> white background)."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        img = _decode_pillow(data)          # formats OpenCV does not read (AVIF…)
    if img is None:
        raise ValueError("Image illisible")
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, img.max()))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3].astype(np.float32) * a + 255 * (1 - a)).astype(np.uint8)
    # reasonable limit for memory
    h, w = img.shape[:2]
    s = 4000 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def is_grayscale(img: np.ndarray) -> bool:
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA).astype(np.int16)
    spread = small.max(axis=2) - small.min(axis=2)
    return float(np.percentile(spread, 95)) < 12


def disk(r: float) -> np.ndarray:
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def mask255(b: np.ndarray) -> np.ndarray:
    """0 / 255 mask of a boolean array (3x faster than np.where(b, 255, 0).astype(np.uint8), which
    goes through 64-bit integers)."""
    return np.where(b, np.uint8(255), np.uint8(0))


def remove_small(mask: np.ndarray, min_px: int, keep_border: bool = False,
                 exempt: np.ndarray | None = None, exempt_px: int = 0) -> np.ndarray:
    """Removes (white) components with an area < min_px. `exempt` (bool): the components that
    overlap it only need `exempt_px`."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    if exempt is not None and exempt_px < min_px:
        hit = np.zeros(n, bool)
        hit[np.unique(lab[exempt & (mask > 0)])] = True
        keep |= hit & (stats[:, cv2.CC_STAT_AREA] >= exempt_px)
    keep[0] = False
    if keep_border:
        h, w = mask.shape
        x, y, bw, bh = (stats[:, i] for i in range(4))
        touches = (x == 0) | (y == 0) | (x + bw >= w) | (y + bh >= h)
        keep |= touches
        keep[0] = False
    return mask255(keep)[lab]


def lab_to_bgr(lab_colors: np.ndarray) -> np.ndarray:
    arr = np.clip(lab_colors, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_LAB2BGR).reshape(-1, 3)


def original(prep: "Prepared") -> np.ndarray:
    """Original photo at the working size (without preprocessing): reference of the paint colours."""
    return prep.raw if prep.raw is not None else prep.resized


def vivid_tone(mean: np.ndarray, pixels: np.ndarray, amount: float) -> np.ndarray:
    """Tone colour with livelier saturation: same lightness and hue as `mean` (OpenCV 8-bit Lab),
    chroma raised towards the 75th percentile of the pixels' chroma (`amount` 0..1), kept in gamut."""
    a0, b0 = float(mean[1]) - 128, float(mean[2]) - 128
    c0 = float(np.hypot(a0, b0))
    if amount <= 0 or c0 < 1 or len(pixels) == 0:
        return mean
    sub = pixels[:: max(1, len(pixels) // 50000)]
    c_vivid = float(np.percentile(np.hypot(sub[:, 1] - 128, sub[:, 2] - 128), 75))
    target = c0 + amount * max(0.0, c_vivid - c0)
    for c in np.linspace(target, c0, 9)[:-1]:      # largest chroma that stays inside sRGB
        cand = np.array([mean[0], 128 + a0 * c / c0, 128 + b0 * c / c0], np.float32)
        back = cv2.cvtColor(lab_to_bgr(cand[None]).reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        if np.linalg.norm(back - cand) < 3:
            return cand
    return mean


def bgr_hex(c) -> str:
    b, g, r = (int(v) for v in c)
    return f"#{r:02x}{g:02x}{b:02x}"


# --------------------------------------------------------------------------
# 1-2. Preprocessing + quantisation
# --------------------------------------------------------------------------

@dataclass
class Prepared:
    resized: np.ndarray      # resized and preprocessed image (simplification reference)
    labels: np.ndarray       # label map, sorted from lightest (0) to darkest
    palette: np.ndarray      # BGR colours sorted light -> dark
    gray: bool
    off_px: tuple = (0, 0)   # position of the visible part on the support (px)
    raw: np.ndarray | None = None   # same area, original image without preprocessing
    hist: list = None        # L* luminance histogram (100 bins, 0..1) of the smoothed image
    auto_thresholds: list = None    # L* thresholds the automatic computation would have chosen
    thresholds_used: list = None    # thresholds actually applied (manual) or None
    fg: np.ndarray | None = None    # subject (True) / removed background (False), computed image size
    # area whose outline is drawn by the outline (option `outline_subject`): selected subject or
    # another mask, computed image size (set by the server for each computation; None = prep.fg)
    subject: np.ndarray | None = None
    # area the colouring-book limits are limited to (option `line_zones_mask`), computed image size
    # (set by the server for each computation; None = the whole image)
    zones_area: np.ndarray | None = None
    fx_areas: dict | None = None         # painted masks of the effects {id: boolean image area}
    # ((x0, y0, x1, y1) part of the source image computed, (width, height) of the source), set by
    # the server: brings the picked lines (`outline_picks`, source fractions) to the image area
    src_map: tuple | None = None
    # painted flat zones, computed image size (shown on the layer views): "auto" zones (main tone)
    # and the zones forced into the layer of a tone {tone: mask}
    flat_zones: np.ndarray | None = None
    flat_forced_zones: dict | None = None
    # picked colours: every tone gets a stencil but `rest`, what no colour captured (None: nothing)
    picked: bool = False
    rest: int | None = None
    digest: str = ""         # content of `resized` (see image_digest)


def parse_curve(txt: str) -> list[tuple[float, float]]:
    """Points of a tone curve "x,y;x,y;..." (L* 0..100), sorted; [] when invalid or identity."""
    pts = []
    for part in str(txt or "").split(";")[:CURVE_MAX_POINTS]:
        try:
            x, y = (float(v) for v in part.split(","))
        except ValueError:
            return []
        if not (math.isfinite(x) and math.isfinite(y)):
            return []
        pts.append((round(min(100.0, max(0.0, x)), 1), round(min(100.0, max(0.0, y)), 1)))
    pts.sort()
    out = []
    for pt in pts:                     # two points need distinct inputs
        if not out or pt[0] - out[-1][0] >= 0.5:
            out.append(pt)
    if len(out) < 2 or all(abs(x - y) < 0.05 for x, y in out) and out[0][0] == 0 and out[-1][0] == 100:
        return []
    return out


def format_curve(pts: list) -> str:
    return ";".join(f"{x:g},{y:g}" for x, y in pts)


def curve_values(pts: list, v: np.ndarray) -> np.ndarray:
    """Tone curve at `v` (0..1): monotone cubic through the points (no overshoot between them), flat
    outside them. Same interpolation as `curveFn` in the browser, which draws it."""
    x, y = np.array(pts, np.float64).T / 100.0
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.empty(len(x))
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    u = np.clip(v, x[0], x[-1])
    i = np.clip(np.searchsorted(x, u, side="right") - 1, 0, len(h) - 1)
    t = (u - x[i]) / h[i]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * y[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i]
            + (-2 * t ** 3 + 3 * t ** 2) * y[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1])


def tone_active(p: Params) -> bool:
    return bool(abs(p.pre_gamma - 1) > 1e-3 or p.pre_contrast or p.pre_shadows or p.pre_highlights
                or p.pre_black > 0 or p.pre_white < 100 or p.pre_curve)


def tone_lut(p: Params) -> np.ndarray:
    """Luminance table (uint8 -> uint8) of the tone settings, in this order: black and white points,
    shadows, highlights, global contrast, gamma, curve. Computed as a whole, so that several
    settings do not add up rounding steps."""
    v = np.arange(256, dtype=np.float64) / 255.0
    if p.pre_black > 0 or p.pre_white < 100:
        b, w = p.pre_black / 100.0, p.pre_white / 100.0
        v = np.clip((v - b) / (w - b), 0, 1)
    if p.pre_shadows:                  # at most about 16 L* around L* 25; black can only be reached
        v = np.clip(v + p.pre_shadows / 100.0 * TONE_RANGE_STRENGTH * v * (1 - v) ** 3, 0, 1)
    if p.pre_highlights:               # same around L* 75
        v = np.clip(v + p.pre_highlights / 100.0 * TONE_RANGE_STRENGTH * v ** 3 * (1 - v), 0, 1)
    if p.pre_contrast:                 # slope 1 +- c at the middle: stays monotone
        v = np.clip(v - p.pre_contrast / 100.0 * np.sin(2 * np.pi * v) / (2 * np.pi), 0, 1)
    if abs(p.pre_gamma - 1) > 1e-3:
        v = v ** (1.0 / p.pre_gamma)
    pts = parse_curve(p.pre_curve)
    if pts:
        v = curve_values(pts, v)
    return np.clip(v * 255 + 0.5, 0, 255).astype(np.uint8)


def source_image(img: np.ndarray, p: Params) -> np.ndarray:
    """The image the stencils are made from: the source, or its negative (`pre_invert`). Taken as
    the image itself, not as a preprocessing: the paints are measured on it, and the compare
    views and the exported image show it."""
    return 255 - img if p.pre_invert else img


def preprocess_active(p: Params) -> bool:
    return bool(p.pre_auto_levels or p.pre_clahe > 0 or tone_active(p)
                or abs(p.pre_saturation - 100) > 1e-3 or p.pre_sharpen > 0)


def tone_histogram(img: np.ndarray, p: Params, fg: np.ndarray | None = None) -> list:
    """L* histogram (100 bins, highest = 1) of the image as it enters the tone curve: what the curve
    editor shows behind the curve. Measured on a reduced copy (`fg`: subject only)."""
    h, w = img.shape[:2]
    s = min(1.0, 400 / max(h, w))
    if s < 1:
        size = (max(1, round(w * s)), max(1, round(h * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        if fg is not None:
            fg = cv2.resize(fg.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    im = preprocess_image(img, replace(p, pre_curve="", pre_sharpen=0.0))
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * (100.0 / 255.0)
    L = L[fg] if fg is not None and fg.any() else L.ravel()
    hist = np.bincount(np.clip(L, 0, 99.999).astype(np.int32), minlength=100).astype(np.float64)
    return (hist / max(1.0, hist.max())).round(4).tolist()


def preprocess_image(img: np.ndarray, p: Params, px_per_mm: float | None = None) -> np.ndarray:
    """Auto levels, local contrast (CLAHE), tone settings (`tone_lut`) and sharpening on the
    luminance (Lab); saturation on the a, b colour channels. `px_per_mm`: image scale (sharpening
    radius)."""
    if not preprocess_active(p):
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    if p.pre_auto_levels:
        lo, hi = np.percentile(L, (0.5, 99.5))
        if hi - lo > 5:
            L = np.clip((L.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    if p.pre_clahe > 0:
        clahe = cv2.createCLAHE(clipLimit=1.0 + p.pre_clahe / 100.0 * 4.0, tileGridSize=(8, 8))
        L = clahe.apply(L)
    if tone_active(p):
        L = tone_lut(p)[L]
    if p.pre_sharpen > 0:
        # unsharp mask: radius ~0.3 mm at stencil scale (1.5 px on the source image)
        sig = max(0.8, 0.3 * px_per_mm) if px_per_mm else 1.5
        Lf = L.astype(np.float32)
        L = np.clip(Lf + (Lf - cv2.GaussianBlur(Lf, (0, 0), sig)) * (p.pre_sharpen / 100.0 * 1.5),
                    0, 255).astype(np.uint8)
    lab[..., 0] = L
    if abs(p.pre_saturation - 100) > 1e-3:
        ab = lab[..., 1:].astype(np.float32) - 128.0
        lab[..., 1:] = np.clip(ab * (p.pre_saturation / 100.0) + 128.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def grow_mask(mask: np.ndarray, img: np.ndarray, rim_px: float = 0.0, dark_l: float = 35.0,
              margin_px: float = 0.0) -> np.ndarray:
    """Enlarges a mask (bool, same size as `img`, BGR).
    rim_px > 0: the dark outline around the shape (e.g. the black line around a drawn subject, left
    out by the object selection) is added: pixels with L* <= dark_l reached from the mask through
    dark pixels only, at most rim_px away. Then margin_px: plain enlargement all around."""
    m = mask.astype(bool)
    if rim_px >= 0.5 and m.any():
        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * (100.0 / 255.0)
        reach = cv2.dilate(m.astype(np.uint8), disk(rim_px)) > 0
        allowed = (reach & (L <= dark_l)) | m
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cur = m.astype(np.uint8)
        for _ in range(int(math.ceil(rim_px)) + 1):        # geodesic growth through the dark pixels
            nxt = cv2.dilate(cur, k) & allowed.astype(np.uint8)
            if np.array_equal(nxt, cur):
                break
            cur = nxt
        # pinholes left in the line (light pixels of anti-aliasing or texture) are filled
        added = cv2.morphologyEx(cur & ~m.astype(np.uint8) & 1, cv2.MORPH_CLOSE, k)
        m = m | (added > 0)
    if margin_px >= 0.5 and m.any():
        m = cv2.dilate(m.astype(np.uint8), disk(margin_px)) > 0
    return m


def grabcut_subject(img: np.ndarray, painted: np.ndarray, max_side: int = 700) -> np.ndarray:
    """Cuts out the subject: `painted` (0/255, image size) = area roughly painted around the subject.

    Outside the painted area = sure background; inside = probable subject, refined by GrabCut on a
    downscaled copy, then brought back to the image size. Returns a boolean mask (True = subject).
    """
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    pm = cv2.resize(painted, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    if not pm.any():
        return np.ones((h, w), bool)
    if pm.all():                      # no background designated: nothing to remove
        return np.ones((h, w), bool)
    mask = np.where(pm, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
    # the core of the painted area (more than ~5 % of the image size from its edge) is surely the
    # subject: GrabCut cannot remove it, it only adjusts the band near the stroke
    r = max(3, int(round(0.05 * min(sw, sh))))
    core = cv2.erode(pm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    mask[core] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = pm
    # cleanup: small crumbs removed, small holes filled
    k = np.ones((3, 3), np.uint8)
    fg8 = cv2.morphologyEx(fg.astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
    fg8 = cv2.morphologyEx(fg8, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg8, connectivity=8)
    if n > 2:                          # keep the non-negligible pieces (>= 1 % of the largest)
        big = stats[1:, cv2.CC_STAT_AREA].max()
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.01 * big
        fg8 = mask255(keep)[lab]
    full = cv2.resize(fg8, (w, h), interpolation=cv2.INTER_LINEAR)
    return full > 127


def parse_layer_colors(txt: str) -> dict[int, np.ndarray]:
    out = {}
    for part in str(txt or "").replace(",", ";").split(";"):
        k, _, v = part.partition("=")
        v = v.strip()
        try:
            if len(v) == 7 and v.startswith("#"):
                out[int(k)] = hex_to_bgr(v).astype(np.uint8)
        except ValueError:
            pass
    return out


def parse_tone_colors(txt: str) -> dict[int, np.ndarray]:
    """Paints chosen for the tones of the "line" style (tone<n> stencils): "t3=#rrggbb" entries of
    `layer_colors` (keyed by tone, so they follow the tone whatever the order of the stencils)."""
    out = {}
    for part in str(txt or "").replace(",", ";").split(";"):
        k, _, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if k[:1] == "t" and k[1:].isdigit() and len(v) == 7 and v.startswith("#"):
            try:
                out[int(k[1:])] = hex_to_bgr(v).astype(np.uint8)
            except ValueError:
                pass
    return out


def auto_detail(detail: float) -> tuple[int, float, float, float]:
    """Settings that follow the level of detail (0..100) in auto mode, see Params.detail_settings
    (the client copies them into the expert settings: same formulas in index.html, autoDetail)."""
    f = 1.0 - detail / 100.0
    return 1 + int(round(f * 3)), f, 0.15 + f * 1.6, f * 15.0


def parse_thresholds(txt: str) -> list[float]:
    out = []
    for t in str(txt or "").replace(";", ",").split(","):
        try:
            out.append(float(np.clip(float(t), 0.5, 99.5)))
        except ValueError:
            pass
    return sorted(out)


HUE_RADIUS = 100.0   # a frank hue, against black and white 100 apart at hue_neutral_light = 100
HUE_TARGET = 8.0    # mean distance to the tones judged good (recommend_layers)
HUE_DISTINCT = 35.0  # distance between two distinct tones (~20 degrees of hue)
HUE_DARK_L = 20.0    # L* under which the chroma is no longer scaled up (noise of the dark pixels)


def hue_features(lab8: np.ndarray, neutral: float, light: float) -> np.ndarray:
    """Coordinates (H, W, 3) in which the tones of the "hue" mode are grouped, from an OpenCV 8-bit
    Lab image (float32). A coloured pixel lies on a circle, at the angle of its hue, whatever its
    lightness and saturation; a neutral one lies on the axis of the circle, at its lightness
    (`light` %: weight of that axis), since nothing else tells black from white. In between, a
    smooth step around the chroma `neutral`.

    A surface in the shade keeps a*/(L*+16) and b*/(L*+16) (all three follow the cube root of the
    light received): the chroma compared to `neutral` is the one the pixel would have at L* = 50."""
    L = lab8[..., 0] * (100.0 / 255.0)
    a, b = lab8[..., 1] - 128.0, lab8[..., 2] - 128.0
    c = np.hypot(a, b)
    t = np.clip(c * 66.0 / (np.maximum(L, HUE_DARK_L) + 16.0) / neutral - 0.5, 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    k = HUE_RADIUS * w / np.maximum(c, 1e-3)
    return np.stack([(L - 50.0) * (1.0 - w) * (light / 100.0), a * k, b * k], axis=-1).astype(np.float32)


COLOR_PICKS_MAX = 8     # colours (N_LAYERS_MAX in index.html)
COLOR_PICK_POINTS = 20  # points of one colour
PICK_MASK_ID = re.compile(r"^c\d{1,4}$")
PICK_PATCH_MM = 0.4     # radius of the patch measured around a point


class PickError(ValueError):
    """The picked colours capture nothing: no stencil to make (message shown to the user)."""


def parse_color_picks(txt) -> list[dict]:
    """Colours pointed on the image, from JSON: [{"pts": [[u, v, tol, light, mask], ...]}, ...] with u, v in
    fractions of the source image and the settings of each point: `tol` the largest distance
    captured (ΔE-like, 1..100), `light` the weight of the lightness in it (0..100 %). `mask`
    (optional, "c<n>"): painted mask that limits where the point captures (see pick_areas). A point
    without them takes the "tol" and "light" of its colour (first format). Invalid entries are
    dropped."""
    try:
        v = json.loads(txt) if isinstance(txt, str) and txt.strip() else txt
    except ValueError:
        return []
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    out = []
    for c in v if isinstance(v, list) else []:
        if not isinstance(c, dict) or not isinstance(c.get("pts"), list):
            continue
        tol0 = c["tol"] if num(c.get("tol")) else 25.0
        light0 = c["light"] if num(c.get("light")) else 30.0
        pts = []
        for q in c["pts"]:
            if not isinstance(q, (list, tuple)) or len(q) < 2 or not (num(q[0]) and num(q[1])):
                continue
            tol = q[2] if len(q) > 2 and num(q[2]) else tol0
            light = q[3] if len(q) > 3 and num(q[3]) else light0
            pts.append([round(float(np.clip(q[0], 0, 1)), 5), round(float(np.clip(q[1], 0, 1)), 5),
                        round(float(np.clip(tol, 1, 100)), 1), round(float(np.clip(light, 0, 100)), 1)]
                       + ([q[4]] if len(q) > 4 and isinstance(q[4], str) and PICK_MASK_ID.match(q[4]) else []))
        if pts:
            out.append({"pts": pts[:COLOR_PICK_POINTS]})
    return out[:COLOR_PICKS_MAX]


def by_picks(p: Params) -> bool:
    return p.color_mode == "picks" and bool(p.color_picks)


def pick_refs(img: np.ndarray, p: Params, src_rect: tuple, lab: np.ndarray, raw: np.ndarray,
              ppm: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(colours looked for, paint, colour of each point) of each picked colour: 8-bit Lab (float32)
    of its points on the image the cut is computed on (`lab`, smoothed), then on the original
    (`raw`): their mean (the paint) and one by one. A point
    outside the area computed (crop) is measured on the whole source, reduced."""
    H, W = lab.shape[:2]
    h0, w0 = img.shape[:2]
    x0, y0, x1, y1 = src_rect
    whole = []          # (lab, raw) of the whole source, made only when a point needs it

    def patch(a, x, y, r):
        h, w = a.shape[:2]
        xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
        q = a[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]
        return np.median(q.reshape(-1, 3), axis=0).astype(np.float32)

    r = max(1, int(round(PICK_PATCH_MM * ppm)))
    out = []
    for c in parse_color_picks(p.color_picks):
        refs, paints = [], []
        for u, v, *_ in c["pts"]:
            x, y = (u * w0 - x0) / (x1 - x0) * W, (v * h0 - y0) / (y1 - y0) * H
            if 0 <= x < W and 0 <= y < H:
                a, b, rr = lab, raw, r
            else:
                if not whole:
                    s = min(1.0, 900 / max(h0, w0))
                    small = source_image(cv2.resize(img, (max(2, round(w0 * s)), max(2, round(h0 * s))),
                                                    interpolation=cv2.INTER_AREA), p)
                    pre = cv2.bilateralFilter(preprocess_image(small, p), 7, 40, 5)
                    whole[:] = [cv2.cvtColor(pre, cv2.COLOR_BGR2LAB).astype(np.float32), small]
                a, b = whole
                x, y, rr = u * a.shape[1], v * a.shape[0], 1
            refs.append(patch(a, x, y, rr))
            paints.append(patch(b, x, y, rr))
        paint = cv2.cvtColor(np.clip(paints, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
        out.append((np.array(refs), paint.mean(axis=0), paint))
    return out


def pick_areas(masks: dict | None, src_rect: tuple, shape: tuple) -> dict:
    """Masks of the points ({id: mask at the size of the source}), brought to the area computed."""
    x0, y0, x1, y1 = src_rect
    H, W = shape
    return {k: cv2.resize((m[y0:y1, x0:x1] > 0).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR) > 127
            for k, m in (masks or {}).items() if m is not None}


def pick_labels(lab8: np.ndarray, refs: list, p: Params, areas: dict | None = None) -> np.ndarray:
    """Picked colour of each pixel (its index; their number = captured by none, with `picks_rest`
    or where the masks leave no point):
    the smallest distance to one of the colour's points, relative to the tolerance of that point.
    `areas` (pick_areas): a point whose mask is in it captures only there; without a mask, everywhere.

    Distance: ΔL* weighted by `light`, and a*, b* brought to L* = 50 as in `hue_features` the more
    the lightness is ignored (a surface in the shade loses chroma along with its lightness)."""
    picks = parse_color_picks(p.color_picks)

    def coords(lab, light):
        L = lab[..., 0] * (100.0 / 255.0)
        k = (66.0 / (np.maximum(L, HUE_DARK_L) + 16.0)) ** (1.0 - light)
        return L * light, (lab[..., 1] - 128.0) * k, (lab[..., 2] - 128.0) * k

    labels = np.full(lab8.shape[:2], len(picks), np.int32)

    def band(rows):
        lab_b, lbl = lab8[rows], labels[rows]
        best = np.full(lbl.shape, 1.0 if p.picks_rest else np.inf, np.float32)
        seen = {}             # coordinates of the image by weight of the lightness
        for i, (c, ref) in enumerate(zip(picks, refs)):
            for (_, _, tol, light, *mask), lab_pt in zip(c["pts"], ref[0]):
                light /= 100.0
                if light not in seen:
                    check_cancel()
                    seen[light] = coords(lab_b, light)
                d = sum((a - v) ** 2 for a, v in zip(seen[light], coords(lab_pt, light))) / tol ** 2
                upd = d < best
                if mask and mask[0] in (areas or {}):
                    upd &= areas[mask[0]][rows]
                np.copyto(best, d, where=upd, casting="same_kind")
                lbl[upd] = i
    run_bands(band, len(labels))
    return labels


def prepare(img: np.ndarray, p: Params, lay: Layout, fg_src: np.ndarray | None = None,
            flat_src: np.ndarray | None = None, flat_forced: dict | None = None,
            pick_masks: dict | None = None, flat_excl: np.ndarray | None = None, on_image=None) -> Prepared:
    """`fg_src`: subject mask at the size of the source image (removed background), or None.
    `flat_src`: painted flat zones at the size of the source image (tone chosen automatically), or
    None. `flat_forced`: {tone index (0 = lightest): painted flat zones of that tone's layer}.
    `pick_masks`: masks of the points of the picked colours {id: mask, size of the source}.
    `flat_excl`: area kept out of the automatic flat areas (size of the source).
    `on_image(resized, raw, fg)`: called as soon as these are ready, before the tones (prefetch_early)."""
    ppm = p.px_per_mm
    sx0, sy0, sx1, sy1 = lay.src_rect
    src = img[sy0:sy1, sx0:sx1]
    vx0, vy0, vx1, vy1 = lay.vis_mm
    SW = int(round(p.support_w_mm * ppm))
    SH = int(round(p.support_h_mm * ppm))
    ox, oy = int(round(vx0 * ppm)), int(round(vy0 * ppm))
    W = max(4, min(SW - ox, int(round((vx1 - vx0) * ppm))))
    H = max(4, min(SH - oy, int(round((vy1 - vy0) * ppm))))
    h0, w0 = src.shape[:2]
    interp = cv2.INTER_AREA if W < w0 else cv2.INTER_CUBIC
    raw = source_image(cv2.resize(src, (W, H), interpolation=interp), p)
    check_cancel()
    resized = preprocess_image(raw, p, ppm)
    check_cancel()
    fg = None
    if p.pre_remove_bg and fg_src is not None:
        fg = cv2.resize(fg_src[sy0:sy1, sx0:sx1].astype(np.uint8) * 255, (W, H),
                        interpolation=cv2.INTER_LINEAR) > 127
        if not fg.any() or fg.all():
            fg = None
    if on_image is not None:
        on_image(resized, raw, fg)

    gray = is_grayscale(src) if p.color_mode in ("auto", "picks") else p.color_mode == "gray"
    passes, strength, simplify_mm, _ = p.detail_settings()

    # Edge-preserving smoothing (stronger and repeated when the level of detail is low)
    sm = resized.copy()
    for _ in range(passes):
        check_cancel()
        sm = cv2.bilateralFilter(sm, 7, 15 + strength * 55, 3 + strength * 6)
    check_cancel()

    k = p.n_layers + (1 if p.skip_support else 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    L100 = lab[..., 0] * (100.0 / 255.0)
    # thin strokes protected from the majority filter: searched while the tones are computed
    prot_job = (_thread_pool().submit(contextvars.copy_context().run, thin_features, L100, p.px_per_mm)
                if p.protect_lines and PARALLEL != "none" else None)
    by_hue = p.color_mode == "hue"
    picked = by_picks(p)
    if by_hue:
        feat = hue_features(lab, p.hue_neutral, p.hue_neutral_light)
    elif gray:
        feat = lab[..., :1]
    else:
        # OpenCV 8-bit Lab: L* is stretched to 0..255 while a*, b* keep their scale, so at the
        # default weight (40 %) the luminance counts ~2.5 times more than the hue; 100 % = balance
        f = p.hue_weight / 40.0
        feat = lab if f == 1.0 else np.concatenate([lab[..., :1], 128 + (lab[..., 1:] - 128) * f], axis=-1)
    X = feat.reshape(-1, feat.shape[-1])

    # tones learnt on the subject only when the background is removed (picked colours: nothing to learn)
    pool = np.flatnonzero(fg.ravel()) if fg is not None else np.arange(len(X))
    rng = np.random.default_rng(0)
    idx = pool[rng.choice(len(pool), size=min(len(pool), 60000), replace=False)]
    cv2.setRNGSeed(0)
    k_eff = int(min(k, len(np.unique(X[idx].round(), axis=0))))
    k_eff = max(1, k_eff)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.2)
    centers = np.zeros((1, X.shape[1]), np.float32)
    if not picked:
        _, _, centers = cv2.kmeans(X[idx], k_eff, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    check_cancel()

    # L* luminance (0..100) of the smoothed image: histogram and equivalent automatic thresholds
    Lh = L100[fg] if fg is not None else L100.ravel()
    hist = np.bincount(np.clip(Lh, 0, 99.999).astype(np.int32), minlength=100).astype(np.float64)
    hist = (hist / max(1.0, hist.max())).round(4).tolist()
    cl = np.sort(centers[:, 0] * (100.0 / 255.0))
    # (hue mode: the tones are not luminance ranges, no threshold between them)
    auto_thr = [] if by_hue or picked else [round(float((a + b) / 2), 1) for a, b in zip(cl[:-1], cl[1:])]

    thr = parse_thresholds(p.thresholds) if p.manual_thresholds and not (by_hue or picked) else []
    if picked:
        refs = pick_refs(img, p, lay.src_rect, lab, raw, ppm)
        labels = pick_labels(lab, refs, p, pick_areas(pick_masks, lay.src_rect, (H, W)))
        n_lab = len(refs) + 1
    elif thr and len(thr) == k - 1:
        # Manual thresholds: each tone = a luminance range (controlled posterisation)
        labels = np.digitize(L100, thr).astype(np.int32)
        n_lab = k
    else:
        thr = []
        # Assign every pixel to the nearest centre
        best = np.full(len(X), np.inf, np.float32)
        labels = np.zeros(len(X), np.int32)
        chans = [np.ascontiguousarray(X[:, j]) for j in range(X.shape[1])]
        dist, part = np.empty(len(X), np.float32), np.empty(len(X), np.float32)
        for i, c in enumerate(centers):
            check_cancel()
            # squared distance, channel by channel (same float32 sums, in the same order, as
            # ((X - c) ** 2).sum(axis=1), without its large temporary arrays)
            np.subtract(chans[0], c[0], out=dist)
            np.square(dist, out=dist)
            for j in range(1, len(chans)):
                np.subtract(chans[j], c[j], out=part)
                np.square(part, out=part)
                dist += part
            upd = dist < best
            best[upd] = dist[upd]
            labels[upd] = i
        labels = labels.reshape(H, W)
        n_lab = len(centers)

    # Majority filter (shape simplification)
    r = simplify_mm * p.px_per_mm
    before = labels
    labels = majority_filter(labels, n_lab, r)
    check_cancel()
    if p.protect_lines:
        # thin strokes (dark or light) keep their own tone instead of being swallowed by the area around
        # (still waiting behind other jobs, e.g. the lines searched in advance: made here)
        prot = (thin_features(L100, p.px_per_mm) if prot_job is None or prot_job.cancel() else prot_job.result())
        if fg is not None:
            prot &= fg
        labels = np.where(prot, before, labels)

    check_cancel()
    # Tones sorted light -> dark by their mean lightness on the smoothed, preprocessed image
    # (the image the cut is computed on)
    lab_full = lab.reshape(H, W, 3)
    inside = fg if fg is not None else np.ones((H, W), bool)
    def light_of(i):                  # mean lightness of a tone, None when it is absent
        v = lab_full[..., 0][(labels == i) & inside]
        return v.mean() if len(v) else None
    seg = run_inner([functools.partial(light_of, i) for i in range(n_lab)])
    if all(v is None for v in seg):
        inside = np.ones((H, W), bool)
        seg = [light_of(i) for i in range(n_lab)]
    used = [i for i, v in enumerate(seg) if v is not None]
    seg_L = np.array([seg[i] for i in used], np.float32)
    if picked:                        # sorted by their paint, the colour picked
        if used == [n_lab - 1]:
            raise PickError("Couleurs choisies : aucune zone captée. Augmentez les tolérances ou déplacez les points.")
        seg_L = np.array([refs[i][1][0] if i < len(refs) else s for i, s in zip(used, seg_L)], np.float32)
    order = np.argsort(-seg_L)
    remap = np.zeros(n_lab, np.int32)
    for i in range(n_lab):            # labels absent from the subject: attached to the nearest one
        if i not in used:
            if picked:
                remap[i] = 0
            elif by_hue:              # the centres hold no lightness: nearest hue
                remap[i] = int(np.argmin(((centers[used][order] - centers[i]) ** 2).sum(axis=1)))
            else:
                remap[i] = int(np.argmin(np.abs(seg_L[order] - (centers[i, 0] if i < len(centers) else 128))))
    for new, old_pos in enumerate(order):
        remap[used[old_pos]] = new
    labels = remap[labels]
    # Flat areas: automatic (low-contrast islands absorbed), then the painted zones
    n_used = len(used)
    labels0 = labels
    forced = {int(t): m for t, m in (flat_forced or {}).items() if m is not None and 0 <= int(t) < n_used}

    def zone_map(src):
        m = cv2.resize(src[sy0:sy1, sx0:sx1], (W, H), interpolation=cv2.INTER_NEAREST) > 0
        return m & fg if fg is not None else m

    check_cancel()
    if p.flat_auto > 0 or flat_src is not None or forced:
        flab = _flat_lab(lab_full, gray)
        if p.flat_auto > 0:
            labels = flatten_auto(labels, n_used, flab, p.flat_auto, inside if fg is not None else None, ppm)
            if flat_excl is not None:
                labels = np.where(zone_map(flat_excl), labels0, labels)
            check_cancel()
        if flat_src is not None:
            zones_m = zone_map(flat_src)
            if zones_m.any():
                labels = flatten_zones(labels, n_used, flab, zones_m, p.flat_tol("auto"))
    # the colours are measured before the zones forced into a layer: a light area forced into a
    # dark layer must not change the paint computed for that layer
    labels_c = labels
    flat_zones = zone_map(flat_src) if flat_src is not None else None
    flat_forced_zones = {}
    for t, src in sorted(forced.items()):
        check_cancel()
        zones_m = zone_map(src)
        if zones_m.any():
            flat_forced_zones[t] = zones_m
            labels = flatten_zones(labels, n_used, flab, zones_m, p.flat_tol(f"t{t}"), forced=t)
    # Paint colours measured on the original photo (resized, without preprocessing) over the same
    # zones: preprocessing helps the cut but must not dull or shift the colours
    check_cancel()
    lab_raw = cv2.cvtColor(raw, cv2.COLOR_BGR2LAB).astype(np.float32)

    def tone_pixels(i):
        z = (labels_c == i) & inside
        # a tone absorbed everywhere by the flat areas keeps the colour of its former zone
        pix = lab_raw[z if z.any() else (labels0 == i) & inside]
        return pix, pix.mean(axis=0)
    tones = run_inner([functools.partial(tone_pixels, i) for i in range(len(used))])
    means = np.array([m for _, m in tones], np.float32)
    rest = None
    if picked:                        # the paint is the colour picked, not the mean of its shades
        for new, old_pos in enumerate(order):
            if used[old_pos] < len(refs):
                means[new] = refs[used[old_pos]][1]
            else:
                rest = new
    if not gray and p.color_vividness > 0:
        means = np.array([vivid_tone(m, pix, p.color_vividness / 100) for m, (pix, _) in zip(means, tones)], np.float32)
    if gray:
        means[:, 1:] = 128
    palette = lab_to_bgr(means)
    return Prepared(resized=resized, labels=labels, palette=palette, gray=gray, off_px=(ox, oy),
                    raw=raw, hist=hist, auto_thresholds=auto_thr, thresholds_used=thr or None, fg=fg,
                    flat_zones=flat_zones if flat_zones is not None and flat_zones.any() else None,
                    flat_forced_zones=flat_forced_zones or None, picked=picked, rest=rest)


def recommend_layers(img: np.ndarray, gray: bool, skip_lightest: bool, max_colors: int = 9,
                     hue: tuple | None = None) -> dict:
    """Recommends a number of stencils for an image.

    The (downscaled) image is quantised with k = 1..max_colors tones and the mean difference
    (ΔE) to the image is measured. We stop at the smallest k that:
      - reaches a difference judged "good" (ΔE <= target), or
      - is hardly improved by one more tone (elbow of the curve), or
      - whose next tone would only cover a negligible area.
    `hue` (hue mode): (hue_neutral, hue_neutral_light); the choice is made on `hue_features`, the
    ΔE of the curve stays the one to the image.
    """
    h, w = img.shape[:2]
    s = 240 / max(h, w)
    small = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 5, 30, 4)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    X = lab[:, :1].copy() if gray else lab.copy()
    target = 4.0 if gray else 7.0
    if hue is not None:
        lab8 = lab * np.float32([2.55, 1, 1]) + np.float32([0, 128, 128])
        X, target = hue_features(lab8, *hue), HUE_TARGET
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    uniq = len(np.unique(X.round(1), axis=0))

    curve = []  # (k, ΔE, share of the smallest tone)
    for k in range(1, min(max_colors, uniq) + 1):
        cv2.setRNGSeed(0)
        _, lab_k, centers = cv2.kmeans(X, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        lab_k = lab_k.ravel()
        err = float(np.sqrt(((X - centers[lab_k]) ** 2).sum(axis=1)).mean())
        share = float(np.bincount(lab_k, minlength=k).min() / len(lab_k))
        shown = err
        if hue is not None:
            means = np.array([lab[lab_k == i].mean(axis=0) if (lab_k == i).any() else lab[0] for i in range(k)])
            shown = float(np.linalg.norm(lab - means[lab_k], axis=1).mean())
        curve.append((k, err, share, shown))

    # Truly distinct tones: centres of k max merged when close (ΔE < 12)
    k_max = curve[-1][0]
    cv2.setRNGSeed(0)
    _, lab_k, centers = cv2.kmeans(X, k_max, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(lab_k.ravel(), minlength=k_max) / len(lab_k)
    kept = [c for c, sh in sorted(zip(centers, shares), key=lambda t: -t[1]) if sh >= 0.01]
    distinct = []
    for c in kept:
        if all(np.linalg.norm(c - d) >= (HUE_DISTINCT if hue is not None else 8 if gray else 12) for d in distinct):
            distinct.append(c)

    e1 = curve[0][1] or 1.0
    chosen, reason = curve[-1][0], "la courbe ne se stabilise pas : image riche en nuances"
    for idx in range(1, len(curve)):
        k, err = curve[idx][:2]
        if err <= target:
            chosen, reason = k, "teintes bien séparées" if hue is not None else f"écart à l'original jugé bon (ΔE {err:.1f} ≤ {target:g})"
            break
        if idx + 1 < len(curve):
            gain = (err - curve[idx + 1][1]) / e1
            if curve[idx + 1][2] < 0.015:
                chosen, reason = k, "une teinte de plus ne couvrirait qu'une surface négligeable"
                break
            if gain < 0.04:
                chosen, reason = k, "une teinte de plus n'améliore presque plus le rendu"
                break

    offset = 1 if skip_lightest else 0
    rec = int(np.clip(chosen - offset, 1, 8))
    options = [{"layers": k - offset, "delta_e": round(err, 1)}
               for k, _, _, err in curve if 1 <= k - offset <= 8]
    return {"layers": rec, "colors": chosen, "distinct_colors": len(distinct),
            "reason": reason, "curve": options, "gray": gray}


def majority_filter(labels: np.ndarray, k: int, r: float) -> np.ndarray:
    if r < 1:
        return labels
    acc = np.full(labels.shape, -1.0, np.float32)
    out = labels.copy()

    def share(i):
        check_cancel()
        m = labels == i
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), r / 2) if m.any() else None

    def vote(shares, rows):
        a, o = acc[rows], out[rows]
        for i, b in shares:
            upd = b[rows] > a
            o[upd] = i
            np.copyto(a, b[rows], where=upd)
    for i0 in range(0, k, 4):            # a few tones at a time (memory)
        ids = range(i0, min(i0 + 4, k))
        blurred = run_inner([functools.partial(share, i) for i in ids])
        run_bands(functools.partial(vote, [(i, b) for i, b in zip(ids, blurred) if b is not None]), len(labels))
    return out


# --------------------------------------------------------------------------
# Flat areas (poster look): full flat layers instead of interleaved tones
# --------------------------------------------------------------------------

def _flat_lab(lab8: np.ndarray, gray: bool) -> np.ndarray:
    """CIE L*a*b* (L* 0..100) of an OpenCV 8-bit Lab image; hue ignored in black and white."""
    out = lab8.astype(np.float32).copy()
    out[..., 0] *= 100.0 / 255.0
    out[..., 1:] = 0.0 if gray else out[..., 1:] - 128.0
    return out


def _tone_gap(labels: np.ndarray, k: int, lab: np.ndarray, inside: np.ndarray | None = None) -> float:
    """Typical colour difference (ΔE76) between two neighbouring tones: median of the differences
    between the mean colours of tones that follow each other from light to dark."""
    flat = (labels.ravel() if inside is None else labels[inside]).astype(np.intp)   # (as bincount wants)
    pix = lab.reshape(-1, 3) if inside is None else lab[inside]
    cnt = np.bincount(flat, minlength=k)[:k]
    sums = np.stack([np.bincount(flat, weights=pix[:, c].astype(np.float64), minlength=k)[:k]
                     for c in range(3)], 1)
    present = cnt > 0
    means = sums[present] / cnt[present, None]
    if len(means) < 2:
        return 10.0
    return float(max(2.0, np.median(np.linalg.norm(np.diff(means, axis=0), axis=1))))


def _components(labels: np.ndarray, k: int) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Connected areas of every tone (4-connectivity): id map (1..n), n, tone of each id and its
    size in pixels (index 0 unused)."""
    comp = np.zeros(labels.shape, np.int32)
    tones, sizes = [0], [np.zeros(1)]
    n = 0

    def areas(t):
        m = (labels == t).view(np.uint8)
        return (m, *cv2.connectedComponentsWithStats(m, connectivity=4)[:3])
    for t, (m, c, cl, st) in enumerate(run_inner([functools.partial(areas, t) for t in range(k)])):
        if c < 2:                       # tone absent
            continue
        if n:
            cv2.add(cl, n, dst=cl, mask=m)  # ids after those of the tones before
        cv2.add(comp, cl, dst=comp)     # the tones do not overlap: a sum places each one
        tones += [t] * (c - 1)
        sizes.append(st[1:, cv2.CC_STAT_AREA].astype(np.float64))
        n += c - 1
    return comp, n, np.array(tones, np.int32), np.concatenate(sizes)


def _border_pairs(comp: np.ndarray, inside: np.ndarray | None, reach: int) -> list:
    """The pairs of neighbouring pixels of different areas, horizontal then vertical, as flat
    indices: (first, second, `reach` pixels before the first and after the second in the image padded
    by `reach`). Areas only merge from one pass of flatten_auto to the next: these pairs hold the
    borders of every pass (with `inside`, also those along the removed background, where an area
    may be cut in two)."""
    H, W = comp.shape
    WP = W + 2 * reach

    def along(axis):
        a, b = (np.s_[:, :-1], np.s_[:, 1:]) if axis == 1 else (np.s_[:-1, :], np.s_[1:, :])
        d = comp[a] != comp[b]
        if inside is not None:
            d |= inside[a] != inside[b]
        ys, xs = np.divmod(np.flatnonzero(d), d.shape[1])
        if axis == 1:
            return ys * W + xs, ys * W + xs + 1, (ys + reach) * WP + xs, (ys + reach) * WP + xs + 2 * reach + 1
        return ys * W + xs, (ys + 1) * W + xs, ys * WP + xs + reach, (ys + 2 * reach + 1) * WP + xs + reach
    return run_inner([functools.partial(along, axis) for axis in (1, 0)])


def _borders(comp: np.ndarray, n: int, lab: np.ndarray, padded: np.ndarray, pairs: list, area: np.ndarray,
             max_area: float):
    """Borders of the areas that a neighbour may absorb (`area`: size of each one; at most `max_area`
    and smaller than the neighbour), among `pairs` (_border_pairs; `padded`: the image `lab` padded
    for them): source area, neighbour area, border length in pixels, mean
    contrast across the border (ΔE76 between the image `reach` pixels on each side: low on a smooth
    gradient cut by a threshold, high on a real edge) and the mean colour of the neighbour along
    the border. The other borders, most of their pixels, are left out before anything is measured."""
    flat_c, flat_l, flat_p = comp.ravel(), lab.reshape(-1, 3), padded.reshape(-1, 3)
    small = area <= max_area

    def along(ia, ib, pa, pb):
        a, b = flat_c[ia], flat_c[ib]
        aa, ab = area[a], area[b]
        out = []
        # each border seen from its smaller side (none for a pair now in one area)
        for s, d, keep, idx in ((a, b, small[a] & (aa < ab), ib), (b, a, small[b] & (ab < aa), ia)):
            c = np.linalg.norm(flat_p.take(pa[keep], axis=0) - flat_p.take(pb[keep], axis=0), axis=1)
            out.append((s[keep], d[keep], c, flat_l.take(idx[keep], axis=0)))
        return out
    parts = [q for side in run_inner([functools.partial(along, *q) for q in pairs]) for q in side]
    src, dst, cont, nb = (np.concatenate(v) for v in zip(*parts))
    if not len(src):
        e = np.zeros(0, np.int64)
        return e, e, np.zeros(0), np.zeros(0), np.zeros((0, 3))
    src, dst = src.astype(np.int64), dst.astype(np.int64)
    uk, inv = np.unique(src * (n + 1) + dst, return_inverse=True)
    length = np.bincount(inv).astype(np.float64)
    contrast = np.bincount(inv, weights=cont) / length
    nb_mean = np.stack([np.bincount(inv, weights=nb[:, ch]) for ch in range(3)], 1) / length[:, None]
    return uk // (n + 1), uk % (n + 1), length, contrast, nb_mean


def flatten_auto(labels: np.ndarray, k: int, lab: np.ndarray, strength: float,
                 inside: np.ndarray | None = None, ppm: float = 6.0) -> np.ndarray:
    """Automatic flat areas: an area of one tone is absorbed by the neighbouring area it shares the
    longest low-contrast border with (smooth luminance variation cut by a threshold, not a real
    edge), when it is smaller than that neighbour and than a size limit. `strength` 0..100 raises
    both the contrast tolerated and the size limit. `lab`: CIE Lab of the smoothed image."""
    s = float(np.clip(strength, 0, 100)) / 100.0
    if s <= 0:
        return labels
    gap = _tone_gap(labels, k, lab, inside)
    max_contrast = gap * (0.3 + 0.55 * s)
    total = labels.size if inside is None else max(1, int(inside.sum()))
    max_area = total * 0.03 * s * s
    reach = max(1, int(round(0.6 * ppm)))
    blur = cv2.GaussianBlur(lab, (0, 0), max(0.6, reach / 2))
    padded = np.pad(blur, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    pix = np.ascontiguousarray(lab).reshape(-1, 3)
    out = labels.copy()
    pairs = None
    for _ in range(4):
        comp, n, tone, area = _components(out, k)
        if n < 2:
            break
        flat_c = comp.ravel()
        if pairs is None:
            pairs = _border_pairs(comp, inside, reach)
        src, dst, ln, ct, nb_mean = _borders(comp, n, blur, padded, pairs, area, max_area)
        if not len(src):
            break
        ok = ct < max_contrast
        # contrast of an area with a neighbour: across their border (a real edge) and between the
        # mean colour of the area and that of the neighbour along the border (a thin line is
        # thinner than the reach: only its mean colour shows it)
        # (measured on the areas still in question only: a small part of the image)
        asked = np.zeros(n + 1, bool)
        asked[src[ok]] = True
        at = np.flatnonzero(asked[flat_c])
        ids, vals = flat_c[at], pix.take(at, axis=0)
        mean = np.stack([np.bincount(ids, weights=vals[:, ch], minlength=n + 1)
                         for ch in range(3)], 1) / np.maximum(area, 1)[:, None]
        ok &= np.linalg.norm(mean[src] - nb_mean, axis=1) < max_contrast
        if inside is not None:      # removed background: left as it is
            ins = np.zeros(n + 1, bool)
            ins[comp[inside]] = True
            ok &= ins[src] & ins[dst]
        if not ok.any():
            break
        src, dst, ln = src[ok], dst[ok], ln[ok]
        # per source area, the neighbour with the longest qualifying border
        order = np.lexsort((-ln, src))
        src, dst = src[order], dst[order]
        first = np.r_[True, src[1:] != src[:-1]]
        src, dst = src[first], dst[first]
        # smallest areas first; an area that absorbs another is not absorbed in the same pass
        target = np.arange(n + 1)
        taken = np.zeros(n + 1, bool)
        changed = False
        for i in np.argsort(area[src], kind="stable"):
            sa, da = src[i], dst[i]
            if taken[sa] or target[da] != da:
                continue
            target[sa] = da
            taken[da] = True
            changed = True
        if not changed:
            break
        new_tone = tone[target]
        out = new_tone[comp]
        if inside is not None:
            out = np.where(inside, out, labels)
    return out.astype(labels.dtype)


def flatten_zones(labels: np.ndarray, k: int, lab: np.ndarray, zones: np.ndarray,
                  tolerance: float, forced: int | None = None) -> np.ndarray:
    """Painted flat zones: each connected painted blob takes its majority tone wherever the image
    is close enough to it. Every area of another tone inside the blob is compared (mean colour)
    with the majority tone of the blob: it joins it when the difference is below the tolerance
    (0 = nothing, 50 = the neighbouring tones, 100 = the whole blob). Strong details (eyes, dark
    lines) stay. `forced`: tone given to the flattened part instead of the majority tone (zone
    painted in a layer)."""
    tol = float(np.clip(tolerance, 0, 100))
    if tol <= 0 and forced is None:
        return labels
    gap = _tone_gap(labels, k, lab)
    limit = np.inf if tol >= 100 else gap * tol / 40.0
    nz, zmap, stats, _ = cv2.connectedComponentsWithStats(zones.astype(np.uint8), connectivity=8)
    out = labels.copy()
    comp, n, tone, _ = _components(labels, k)
    for z in range(1, nz):
        x, y, w, h = stats[z, :4]
        win = slice(y, y + h), slice(x, x + w)      # the blob's window: everything below stays in it
        zm = zmap[win] == z
        zl = labels[win][zm]
        cnt = np.bincount(zl, minlength=k)
        t = int(np.argmax(cnt))
        zp = lab[win][zm]
        ref = zp[zl == t].mean(axis=0)
        # mean colour of each area, over its part inside the blob
        ids = comp[win][zm]
        c = np.bincount(ids, minlength=n + 1).astype(np.float64)
        u = np.flatnonzero(c)
        mean = np.stack([np.bincount(ids, weights=zp[:, ch], minlength=n + 1)[u] for ch in range(3)], 1) / c[u, None]
        join = np.zeros(n + 1, bool)
        join[u] = (np.linalg.norm(mean - ref, axis=1) < limit) | (tone[u] == t)
        dest = t if forced is None else forced
        if join.any():
            out[win][zm & join[comp[win]]] = dest
    return out


# --------------------------------------------------------------------------
# 3-4. Layers + cutting constraints
# --------------------------------------------------------------------------

RELAX_STRIP_MM = 0.5       # relaxed cleaning: narrowest material strip kept (see clean_mask)


def clean_mask(mask: np.ndarray, p: Params, extra_area_mm2: float = 0.0,
               exempt: tuple | None = None, relaxed: bool = False) -> np.ndarray:
    """Material limits of a layer. `exempt`: (pieces, holes) bool masks or None (see `area_exempt`):
    the pieces, resp. holes, that overlap them only need `min_area_mm2`, without `extra_area_mm2`.
    `relaxed`: a layer cut into several stencils (parts.py) with "finer details" on keeps the material strips down to
    RELAX_STRIP_MM and the holes down to `min_area_mm2`: shared between its stencils, a strip with
    its sides in different stencils is held by what the other one paints; the others are closed
    per stencil (parts.split_layer), or the layer cleaned again (strict_again)."""
    check_cancel()
    ppm = p.px_per_mm
    m = mask
    r_open = p.min_opening_mm * ppm / 2
    if r_open >= 0.5:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(r_open))
    r_close = (min(RELAX_STRIP_MM, p.min_strip_mm) if relaxed else p.min_strip_mm) * ppm / 2
    if r_close >= 0.5:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(r_close))
    check_cancel()
    amin = int((p.min_area_mm2 + extra_area_mm2) * ppm * ppm)
    if amin > 1:
        a0 = int(p.min_area_mm2 * ppm * ppm)
        pieces, holes = exempt if exempt is not None else (None, None)
        m = remove_small(m, amin, exempt=pieces, exempt_px=a0)
        m = 255 - remove_small(255 - m, a0 if relaxed else amin, keep_border=True, exempt=holes, exempt_px=a0)
    return m


def strict_again(opening: np.ndarray, p: Params, extra_area_mm2: float = 0.0) -> np.ndarray:
    """A layer cleaned `relaxed` (clean_mask) that stays one stencil: the strips narrower than the
    minimum and the holes smaller than the minimum area closed (what clean_mask does otherwise)."""
    ppm = p.px_per_mm
    m = opening
    r_close = p.min_strip_mm * ppm / 2
    if r_close >= 0.5:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(r_close))
    amin = int((p.min_area_mm2 + extra_area_mm2) * ppm * ppm)
    if amin > 1:
        m = 255 - remove_small(255 - m, amin, keep_border=True)
    return m


def area_exempt(prep: "Prepared", p: Params, color_ids: list) -> list:
    """Per colour layer, the (pieces, holes) of `clean_mask` exempt from the detail supplement of the
    minimum area: the forced flat zones chosen in `p.flat_exempt`, as pieces of the layers that paint
    their tone and as holes of the others (a zone forced into a light layer inside a dark one, or
    into the bare support). None for a layer without any."""
    forced = prep.flat_forced_zones or {}
    zones = {t: forced[t] for t in p.flat_exempt_tones() if t in forced}
    out = []
    for li, ci in enumerate(color_ids):
        painted = set(color_ids[li:]) if cumulative(p) else {ci}
        mine = [z for t, z in zones.items() if t in painted]
        other = [z for t, z in zones.items() if t not in painted]
        out.append(None if not zones else (np.logical_or.reduce(mine) if mine else None,
                                            np.logical_or.reduce(other) if other else None))
    return out


TRIM_CELL = 64             # px: the pixels taken in neighbouring cells share a window (trim_taken)


def trim_taken(mask: np.ndarray, taken: np.ndarray, p: Params, extra_area_mm2: float = 0.0,
               exempt: tuple | None = None) -> np.ndarray:
    """`mask` without `taken` (bool), then the material limits that only remove opening: the parts
    left thinner than the minimum opening or smaller than the minimum area are removed, only around
    what was taken (unlike clean_mask, never adds opening: what a layer gives up must stay given up)."""
    m = np.where(taken, np.uint8(0), mask)
    if not (taken & (mask > 0)).any():
        return mask
    ppm = p.px_per_mm
    r_open = p.min_opening_mm * ppm / 2
    amin = int((p.min_area_mm2 + extra_area_mm2) * ppm * ppm)
    a0 = int(p.min_area_mm2 * ppm * ppm)
    pieces = exempt[0] if exempt is not None else None
    t8 = taken.astype(np.uint8)
    H, W = m.shape
    r_near = max(1, int(round(max(r_open, 1.0) * 2 + 1)))
    r_cut = 2 * max(1, int(round(r_open))) + 1 if r_open >= 0.5 else 0     # reach of the opening
    d_open, d_near = disk(r_open), disk(r_near)

    def parts(x0, y0, x1, y1):
        """What to remove around the pixels taken in this window: ((slices), mask), or None when the
        window is too small to tell: a part reaches its side, or is made of a piece cut by it."""
        xa, ya, xb, yb = max(0, x0 - r_cut), max(0, y0 - r_cut), min(W, x1 + r_cut), min(H, y1 + r_cut)
        at = slice(y0, y1), slice(x0, x1)
        inner = slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa)
        t = m[ya:yb, xa:xb]
        if r_open >= 0.5:
            t = cv2.morphologyEx(t, cv2.MORPH_OPEN, d_open)
        t = t[inner]
        sides = np.zeros((y1 - y0, x1 - x0), bool)      # sides of the window inside the image
        for side, inside in ((np.s_[0], y0 > 0), (np.s_[-1], y1 < H), (np.s_[:, 0], x0 > 0), (np.s_[:, -1], x1 < W)):
            if inside:
                sides[side] = True
        kept, unsure = t > 0, None
        if amin > 1:
            n, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
            keep = st[:, cv2.CC_STAT_AREA] >= amin
            cut = np.zeros(n, bool)
            cut[lab[sides]] = True
            cut &= ~keep                                # small in the window, but it goes on outside
            cut[0] = False
            if pieces is not None and a0 < amin:
                on = np.zeros(n, bool)
                on[lab[pieces[at] & (t > 0)]] = True
                keep |= on & (st[:, cv2.CC_STAT_AREA] >= a0)
            keep[0] = False
            kept = keep[lab]
            if cut.any():
                unsure = cut[lab]
                kept &= ~unsure
        gone = (m[at] > 0) & ~kept
        near = gone & (cv2.dilate(t8[at], d_near) > 0)
        if not near.any():
            return at, None
        n, lab = cv2.connectedComponents(gone.view(np.uint8), connectivity=8)
        hit = np.zeros(n, bool)                         # the parts touching what was taken
        hit[lab[near]] = True
        hit[0] = False
        if hit[lab[sides]].any() or (unsure is not None and hit[lab[unsure]].any()):
            return None
        return at, hit[lab]

    # The pixels taken are few and spread: only windows around them are looked at (wider ones when
    # a part is larger), the whole image when they would cover much of it
    cell = TRIM_CELL
    ys, xs = np.divmod(np.flatnonzero(taken), W)
    grid = np.zeros((H // cell + 1, W // cell + 1), np.uint8)
    grid[ys // cell, xs // cell] = 1
    n, _, st, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    boxes = [(x * cell, y * cell, (x + w) * cell, (y + h) * cell) for x, y, w, h in st[1:, :4].tolist()]
    found = []
    for grow in (r_near + 24, r_near + 120):
        wins = [(max(0, x0 - grow), max(0, y0 - grow), min(W, x1 + grow), min(H, y1 + grow)) for x0, y0, x1, y1 in boxes]
        if sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in wins) > 0.4 * H * W:
            break
        res = [parts(*w) for w in wins]
        found += [r for r in res if r is not None]
        boxes = [b for b, r in zip(boxes, res) if r is None]
        if not boxes:
            break
    if boxes:
        found = [parts(0, 0, W, H)]
    for at, gone in found:
        if gone is not None:
            m[at][gone] = 0
    return m


def exclusive_layers(masks: list, targets: list, p: Params, extra_area_mm2: float = 0.0,
                     keep: dict | None = None, exempts: list | None = None) -> list:
    """Exclusive stacking: each spot painted by one layer only. A spot several layers paint (the
    material limits closing a narrow gap or filling a small hole of one layer over another one)
    stays with the layer whose tone it is (`targets`), else with the darkest of them; the others
    give it up (trim_taken), except a lighter layer when `p.under_darker` (painted under, hidden by
    the darker one). `keep`: {layer: spots it keeps anyway} (the Overlap effect, on purpose).
    `exempts`: per layer, its exemptions of the minimum area (`area_exempt`)."""
    n = len(masks)
    if n < 2:
        return masks
    cnt = np.zeros(masks[0].shape, np.uint8)
    for m in masks:
        cnt += m > 0
    multi = cnt > 1
    if not multi.any():
        return masks
    owner = np.full(multi.shape, -1, np.int16)
    for k in range(n):                       # darkest painting it
        owner[multi & (masks[k] > 0)] = k
    for k in range(n):                       # the layer of its tone (targets are disjoint)
        owner[multi & (masks[k] > 0) & (targets[k] > 0)] = k
    out = list(masks)
    todo = []
    for k in range(n):
        take = multi & (masks[k] > 0) & (owner != k)
        if p.under_darker:
            take &= owner < k                # under a darker layer: kept
        if keep and k in keep:
            take &= ~(keep[k] > 0)
        if take.any():
            todo.append((k, take))
    # each layer gives up its own spots: trimmed in parallel
    trimmed = run_inner([(lambda k=k, take=take: trim_taken(masks[k], take, p, extra_area_mm2,
                                                            exempts[k] if exempts else None))
                         for k, take in todo])
    for (k, _), m in zip(todo, trimmed):
        out[k] = m
    return out


def _grow_layers(grown_f: list, gained: list, todo_f: np.ndarray, refused_f: list, tone_f: np.ndarray,
                 dist: np.ndarray, w: int) -> list:
    """Grows the layers together into the `todo` pixels, one pixel (4-neighbours) per step, until
    none can grow: a pixel reached by several layers in the same step goes to the one whose tone is
    the closest to its own (lowest layer index on a tie); a layer never takes the pixels `refused`
    to it. Only the front of each layer is followed (the gaps are a small part of the image): the
    steps work on pixel indices of arrays padded by one pixel (`*_f`: flat, `w` the width without the
    padding), so that neighbours never wrap. Updates `grown_f` (uint8), `todo_f` and `gained` (bool,
    not padded) in place; returns the pixels each layer received (flat indices)."""
    W = w + 2
    K = len(grown_f)
    steps = np.array([-W, -1, 1, W])
    # every candidate for a pixel has the pixel's tone: (tone distance, layer) orders them as the
    # rank of the layer for that tone, so one sort of pixel * K + rank picks the winners
    order = np.lexsort((np.broadcast_to(np.arange(K), dist.shape), dist), axis=1)   # per tone, best first
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(K), order.shape), axis=1)
    # first step from the whole masks (the pixels to fill next to them), then from the pixels each
    # layer just received
    ti = np.flatnonzero(todo_f)
    fronts = []
    for g in grown_f:
        near = (g[ti] > 0) | (g[ti - W] > 0) | (g[ti - 1] > 0) | (g[ti + 1] > 0) | (g[ti + W] > 0)
        fronts.append(ti[near])
    first = True
    won = [[] for _ in grown_f]
    while True:
        keys = []
        for k, f in enumerate(fronts):
            if not len(f):
                continue
            c = f if first else (f[:, None] + steps).ravel()
            c = c[todo_f[c] & ~refused_f[k][c]]
            if len(c):
                keys.append(c * K + rank[tone_f[c], k])
        first = False
        if not keys:
            break
        key = np.concatenate(keys)
        key.sort()                          # by pixel, then closest tone, then lowest layer
        idx = key // K
        keep = np.ones(len(idx), bool)
        keep[1:] = idx[1:] != idx[:-1]
        idx = idx[keep]
        kk = order[tone_f[idx], key[keep] % K]
        todo_f[idx] = False
        fronts = [idx[kk == k] for k in range(K)]
        for k, f in enumerate(fronts):
            won[k].append(f)
    won = [np.concatenate(parts) if parts else np.zeros(0, np.int64) for parts in won]
    for k, f in enumerate(won):
        grown_f[k][f] = 255
        gained[k][f // W - 1, f % W - 1] = True
    return won


def fill_gaps(masks: list, targets: list, labels: np.ndarray, palette: np.ndarray,
              tones: list, p: Params, zone: np.ndarray | None = None,
              refuse: dict | None = None) -> tuple[list, list]:
    """Exclusive layers: gives what the cleaning removed to the layers around it, so that the support
    does not show through. Each layer is cleaned alone and drops the pieces it cannot cut; they only
    stay cuttable as part of an opening they touch. The layers grow together into each gap, one pixel
    at a time: a strip between two tones is shared along its length instead of becoming a thin
    tongue of one of them. A pixel reached by several layers goes to the tone closest to its own.
    What a layer receives must respect the material limits: a part too thin for it is offered to the
    other layers. Parts no layer can take stay bare. Returns the masks and the targets (what each
    layer now has to paint, so that the pieces received are not reported as lost details).
    `zone`: what must be painted (default: the targets); `refuse`: {layer: pixels it must not take}."""
    if zone is None:
        zone = np.logical_or.reduce([t > 0 for t in targets])
    todo = zone & ~np.logical_or.reduce([m > 0 for m in masks])
    if not todo.any():
        return masks, targets
    r_open, r_close = p.min_opening_mm * p.px_per_mm / 2, p.min_strip_mm * p.px_per_mm / 2
    margin = int(max(r_open, r_close)) + 3
    ys, xs = np.nonzero(todo)
    y0, y1 = max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, todo.shape[0])
    x0, x1 = max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, todo.shape[1])
    h, w = y1 - y0, x1 - x0
    area = zone[y0:y1, x0:x1]
    lab = _lab(palette)
    dist = np.linalg.norm(lab[:, None] - lab[tones][None], axis=2)      # tone x layer

    def padded(a, dtype):
        """(flat copy of `a` padded by one pixel, view of `a` in it): kept from one growth to the next"""
        f = np.zeros((h + 2) * (w + 2), dtype)
        v = f.reshape(h + 2, w + 2)[1:-1, 1:-1]
        v[:] = a
        return f, v
    todo_f = padded(todo[y0:y1, x0:x1], bool)[0]
    tone_f = padded(labels[y0:y1, x0:x1], labels.dtype)[0]
    grown_f, grown = map(list, zip(*[padded(m[y0:y1, x0:x1], np.uint8) for m in masks]))
    refused_f = [padded(refuse[k][y0:y1, x0:x1] if refuse and k in refuse else False, bool)[0]
                 for k in range(len(masks))]                             # too thin for this layer
    gained = [np.zeros((h, w), bool) for _ in masks]

    def thin(k, new):
        """The pixels layer k just received (`new`) that are too thin for it. Tested around them only;
        what it received before still fits: it lies in the opening of the mask, which only grows."""
        if r_open < .5 or not len(new):
            return new[:0]
        y, x = new // (w + 2) - 1, new % (w + 2) - 1
        m = 2 * max(1, int(round(r_open))) + 1       # reach of the opening
        ya, xa = max(0, int(y.min()) - m), max(0, int(x.min()) - m)
        t = cv2.morphologyEx(grown[k][ya:int(y.max()) + m + 1, xa:int(x.max()) + m + 1], cv2.MORPH_OPEN, disk(r_open))
        return new[t[y - ya, x - xa] == 0]
    for _ in range(4):
        won = _grow_layers(grown_f, gained, todo_f, refused_f, tone_f, dist, w)
        # (each layer tested on its own: in parallel)
        back = run_inner([functools.partial(thin, k, f) for k, f in enumerate(won)])
        for k, f in enumerate(back):
            grown_f[k][f] = 0
            gained[k][f // (w + 2) - 1, f % (w + 2) - 1] = False
            refused_f[k][f] = True
            todo_f[f] = True
        if not any(len(f) for f in back):
            break

    def final(k):
        if not gained[k].any():
            return masks[k], targets[k]
        add = gained[k]
        if r_close >= .5:                # no material strip too narrow between the old and new parts
            add = add | ((cv2.morphologyEx(grown[k], cv2.MORPH_CLOSE, disk(r_close)) > 0) & area)
        m, t = masks[k].copy(), targets[k].copy()
        np.copyto(m[y0:y1, x0:x1], 255, where=add)
        np.copyto(t[y0:y1, x0:x1], 255, where=gained[k])
        return m, t
    out = run_inner([functools.partial(final, k) for k in range(len(masks))])
    return [m for m, _ in out], [t for _, t in out]


def merge_area_mm2(amount: float) -> float:
    """Largest visible area (mm²) a merge may change, from the "merge instead of bridges" setting
    (0..150, progressive scale): 0 = never merge, ~0.3 mm² at 1, ~5 mm² at 50, 90 mm² at 100,
    ~1560 mm² at 150."""
    if amount <= 0:
        return 0.0
    return 0.3 * 300.0 ** (min(amount, 150.0) / 100.0)


def _frame_label(lab: np.ndarray, stats: np.ndarray) -> int:
    """The frame among the material components (`lab`, `stats`: connectedComponentsWithStats of
    the material): the largest one touching the sheet edge (with no margin around the support, an
    opening may reach the sheet corner: the corner pixel is not always material), else the
    largest; 0 when there is no material."""
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    edge = edge[edge > 0]
    cand = edge if len(edge) else np.arange(1, len(stats))
    if not len(cand):
        return 0
    return int(cand[int(np.argmax(stats[cand, cv2.CC_STAT_AREA]))])


def fill_specks(opening: np.ndarray, p: Params) -> int:
    """Paints the material islands smaller than the minimum area (`min_area_mm2`): specks the
    exclusive stacking and the lines cut into a layer leave where they take pixels back (trim_taken
    removes the thin bits of opening around them, which can leave material touching the rest only
    diagonally, from a pixel up to a few mm²). The cleaning removes such holes (clean_mask), no
    merge may paint them when they touch another layer, and each would get a bridge of its own.
    Modifies `opening` in place; returns their number."""
    ppm = p.px_per_mm
    amax = p.min_area_mm2 * ppm * ppm
    if amax < 1:
        return 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((opening == 0).astype(np.uint8), connectivity=4)
    if n <= 2:
        return 0
    small = st[:, cv2.CC_STAT_AREA] < amax
    small[0] = False                     # the opening itself
    small[_frame_label(lab, st)] = False  # the material around the sheet
    if not small.any():
        return 0
    opening[small[lab]] = 255
    return int(small.sum())


def merge_zones(opening: np.ndarray, p: Params, hidden: np.ndarray | None = None,
                weight: float = 1.0, protect: np.ndarray | None = None,
                others: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Holds material islands by merging zones instead of bridges, when the change is small enough.

    A. closes a narrow channel of opening (narrower than `merge_channel_mm`) separating an island
       from the rest of the material: the island is welded along the whole narrow part;
    B. removes a small island: the openings around it merge and it gets painted.
    Cost of a merge = changed area not repainted by a later layer (`hidden`) x `weight` (visibility
    of this layer's paint over what is under it, 0..1); merges are applied from the cheapest, while
    the cost stays under `merge_area_mm2(p.merge_amount)` and the merge links separate groups.
    `protect`: areas no merge may change (key-detail lines cut into the layer); the islands touching
    them are kept too, unless `merge_line_islands` (the lines themselves are never closed).
    `others`: areas of other layers this layer may not paint (exclusive stacking): an island
    reaching them is not removed (B).
    Modifies `opening` in place; returns (mask of the changed areas, number of merges).
    """
    check_cancel()
    merged = np.zeros(opening.shape, bool)
    amax = merge_area_mm2(p.merge_amount) * p.px_per_mm ** 2
    if amax <= 0 or not (p.merge_channels or p.merge_islands):
        return merged, 0
    material = opening == 0
    mat8 = material.astype(np.uint8)
    n, lab, lab_stats, _ = cv2.connectedComponentsWithStats(mat8, connectivity=4)
    main = _frame_label(lab, lab_stats)
    if n <= 2:                          # no island
        return merged, 0
    w = max(float(weight), 0.05)

    def points(m8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(ys, xs) of the non-zero pixels of a uint8 mask (the islands and channels are small:
        working on their pixels only is much faster than on the whole sheet)."""
        pts = cv2.findNonZero(m8)
        if pts is None:
            return np.zeros(0, np.intp), np.zeros(0, np.intp)
        pts = pts.reshape(-1, 2)                  # (N, 1, 2) up to OpenCV 4, (N, 2) since 5
        return pts[:, 1].astype(np.intp), pts[:, 0].astype(np.intp)

    def vis_area(labels: np.ndarray, ys: np.ndarray, xs: np.ndarray, nl: int) -> np.ndarray:
        """Visible area (pixels not `hidden`) x w of each label, from all the pixels (ys, xs) of
        the labels needed (sums of 0 / 1: the same values as over the whole sheet)."""
        wts = None if hidden is None else (~hidden[ys, xs]).astype(np.float64)
        return np.bincount(labels[ys, xs], wts, minlength=nl).astype(np.float64) * w

    actions = []                        # (cost, kind, index, material labels linked)
    if p.merge_islands:
        iy, ix = points(cv2.bitwise_and(cv2.compare(lab, main, cv2.CMP_NE), mat8))   # every island pixel
        vis_lab = vis_area(lab, iy, ix, n)
        # islands kept (only the islands matter: the loop below skips the frame `main`)
        ring = set()
        if protect is not None and not p.merge_line_islands:   # islands bordering a protected line are kept
            near = cv2.dilate(protect.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ring = set(np.unique(lab[iy, ix][near[iy, ix]]).tolist())
        if others is not None:              # island over another layer's paint: kept
            ring |= set(np.unique(lab[iy, ix][others[iy, ix]]).tolist())
        for i in range(1, n):
            if i in ring:
                continue
            if i != main and vis_lab[i] <= amax:
                actions.append((float(vis_lab[i]), 1, i, (i,)))
    fills = []                          # (labels, stats) of the channels closed at each width
    # Channels are searched at several widths up to the maximum: closing with the widest disk alone
    # would also weld the narrow parts into large, costly pieces (a wider maximum must never give
    # fewer merges than a narrower one)
    wmax = p.merge_channel_mm
    widths = sorted({wmax} | {wmax * 0.6 ** k for k in range(1, 6) if wmax * 0.6 ** k >= p.min_opening_mm})
    pad = None
    open8 = np.ascontiguousarray(~material).view(np.uint8)       # where the channels may be filled
    if protect is not None:
        open8 = cv2.bitwise_and(open8, np.ascontiguousarray(~protect).view(np.uint8))
    for wd in (widths if p.merge_channels else []):
        r = wd * p.px_per_mm / 2
        if r >= 0.5:
            fill = cv2.bitwise_and(cv2.morphologyEx(mat8, cv2.MORPH_CLOSE, disk(r)), open8)
            nf, flab, fstats, _ = cv2.connectedComponentsWithStats(fill, connectivity=8)
            fi = len(fills)
            fills.append((flab, fstats))
            if nf > 1:
                fy, fx = points(fill)
                vis_f = vis_area(flab, fy, fx, nf)
                # material labels touching each filled part (4-neighbours)
                if pad is None:
                    pad = np.pad(lab, 1)
                fl = flab[fy, fx].astype(np.int64)
                codes = []
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nb = pad[fy + 1 + dy, fx + 1 + dx]
                    m = nb > 0
                    codes.append(fl[m] * n + nb[m])
                codes = np.unique(np.concatenate(codes))
                touch: dict[int, list] = {}
                for c in codes.tolist():
                    touch.setdefault(c // n, []).append(c % n)
                for j, labs in touch.items():
                    if len(labs) >= 2 and vis_f[j] <= amax:
                        actions.append((float(vis_f[j]), 0, (fi, j), tuple(labs)))
    if not actions:
        return merged, 0

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    size = [1] * n
    # A closed channel must weld the island at least as wide as the material strip minimum: a fill
    # linking two pieces of material only by a pinch (two corners almost touching) leaves a weld
    # far thinner, which `clean_mask` (run before the merges) no longer sees. Such a merge is
    # skipped and the island keeps its bridge (or a wider channel width closes it more broadly).
    weld_r = p.min_strip_mm * p.px_per_mm / 2
    weld_k = disk(weld_r) if weld_r >= 0.5 else None

    def weld_holds(sub, x, y, roots) -> bool:
        """True when the channel fill `sub` (box x, y) links at least two of the material groups
        `roots` through material at least `weld_r` * 2 wide, around the fill."""
        if weld_k is None:
            return True
        m = int(np.ceil(weld_r)) * 4 + 2
        ya, yb = max(0, y - m), min(opening.shape[0], y + sub.shape[0] + m)
        xa, xb = max(0, x - m), min(opening.shape[1], x + sub.shape[1] + m)
        mat = (opening[ya:yb, xa:xb] == 0).astype(np.uint8)
        mat[y - ya:y - ya + sub.shape[0], x - xa:x - xa + sub.shape[1]][sub] = 1
        strong = cv2.morphologyEx(mat, cv2.MORPH_OPEN, weld_k)
        nc, clab = cv2.connectedComponents(strong, connectivity=4)
        src = lab[ya:yb, xa:xb]
        sel = (clab > 0) & (src > 0)
        pairs = np.unique(clab[sel].astype(np.int64) * n + src[sel])
        seen: dict[int, set] = {}
        for c in pairs.tolist():
            r = find(c % n)
            if r in roots and (c % n) not in removed:
                seen.setdefault(c // n, set()).add(r)
        return any(len(s) >= 2 for s in seen.values())

    removed = set()                     # islands removed (B): they no longer link anything
    count = 0
    filled_any = False
    for cost, kind, idx, labs in sorted(actions):
        if kind == 1:                   # B: remove an island still alone (not linked yet)
            i = labs[0]
            if i in removed or find(i) != i or size[i] != 1 or find(i) == find(main):
                continue
            x, y, bw, bh = lab_stats[i, :4]
            sub = lab[y:y + bh, x:x + bw] == i
            opening[y:y + bh, x:x + bw][sub] = 255
            merged[y:y + bh, x:x + bw] |= sub
            removed.add(i)
            count += 1
        else:                           # A: close a channel if it links separate groups
            roots = {find(a) for a in labs if a not in removed}
            if len(roots) < 2:
                continue
            flab, fstats = fills[idx[0]]
            x, y, bw, bh = fstats[idx[1], :4]
            sub = flab[y:y + bh, x:x + bw] == idx[1]
            if not weld_holds(sub, x, y, roots):
                continue
            opening[y:y + bh, x:x + bw][sub] = 0
            merged[y:y + bh, x:x + bw] |= sub
            rl = list(roots)
            for a in rl[1:]:
                ra, rb = find(rl[0]), find(a)
                if ra != rb:
                    parent[rb] = ra
                    size[ra] += size[rb]
            filled_any = True
            count += 1
    if filled_any:
        # slivers of opening left too thin at the ends of the closed channels: material too
        ro = p.min_opening_mm * p.px_per_mm / 2
        if ro >= 0.5:
            near = cv2.dilate(merged.astype(np.uint8), disk(ro * 2 + 1)) > 0
            kept = cv2.morphologyEx(opening, cv2.MORPH_OPEN, disk(ro)) > 0
            sliver = near & (opening > 0) & ~kept
            if protect is not None:
                sliver &= ~protect
            opening[sliver] = 0
            merged |= sliver
    return merged, count


def _crosses(forbid: np.ndarray | None, a, q) -> bool:
    """Does the segment a -> q touch the `forbid` mask (bridges removed by hand)?"""
    if forbid is None:
        return False
    n = max(2, int(math.ceil(math.hypot(q[0] - a[0], q[1] - a[1]))) + 1)
    H, W = forbid.shape
    lx = np.linspace(a[0], q[0], n).round().astype(int).clip(0, W - 1)
    ly = np.linspace(a[1], q[1], n).round().astype(int).clip(0, H - 1)
    return bool(forbid[ly, lx].any())


def add_bridges(opening: np.ndarray, p: Params, hidden: np.ndarray | None = None,
                forbid: np.ndarray | None = None, extra: list | None = None, land=None,
                per_island: int = 1) -> list[tuple]:
    """Connects every material island to the frame. Modifies `opening` in place.

    `hidden`: mask of the areas repainted by a later layer;
    a bridge running there will be invisible in the final result -> preferred.
    `forbid`: mask no bridge may touch (automatic bridges removed by hand); an island with no
    other place is left without a bridge (counted as short).
    `per_island`: bridges each island gets (spread around it; 2 for the seams of `parts.py`). Further
    bridges, where an island moves too much, are structural (`add_struct_bridges`).
    `extra`: a list given -> one bridge per island only; each island owed more is appended as
    (x0, y0, mask of the island in its box, bridges still owed), for `add_struct_bridges` to place
    them from the far end of the island.
    `land(qx, qy)`: added to a bridge's score (px, as its length) for landing on the frame at
    (qx, qy) (`_steady_cost`: the bridges land on solid material); landing on another island costs
    its most.
    Returns (bridges [(x1, y1, x2, y2)] in pixels, number of islands, islands short of bridges).
    """
    ppm = p.px_per_mm
    bw = max(1, int(round(p.bridge_width_mm * ppm)))
    bridges = []
    n_islands = None
    short_islands = 0  # islands that could not get the requested number of bridges
    abandoned = []     # a pixel of each island left without a bridge (every place forbidden)

    for _ in range(2000):
        # One pass = components and distance map computed ONCE, then all pending islands
        # processed from nearest to farthest from the frame (much faster than recomputing
        # everything after each island). A bridge may stop on another island (chain): both
        # then form a group, linked to the frame in the next pass.
        check_cancel()
        material = (opening == 0).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(material, connectivity=4)
        main = _frame_label(lab, stats)
        pending = [i for i in range(1, n) if i != main]
        if n_islands is None:
            n_islands = len(pending)
        gone = {int(lab[y, x]) for x, y in abandoned}
        if gone:
            pending = [i for i in pending if i not in gone]
        if not pending:
            break
        is_main = lab == main
        src = np.where(is_main, 0, 255).astype(np.uint8)
        # distance to the frame + nearest frame point of every pixel (a single pass)
        dist, near_lbl = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(src == 0)
        near = NearestMain(is_main, near_lbl, zx, zy)
        order = []
        for i in pending:
            x, y, w, h, _a = stats[i]
            sub = np.where(lab[y:y + h, x:x + w] == i, dist[y:y + h, x:x + w], np.inf)
            j = int(np.argmin(sub))
            order.append((float(sub.flat[j]), i, x + j % w, y + j // w))
        order.sort()
        # only islands close to the frame are processed in this pass: farther ones wait
        # for their neighbours to be connected (shorter, chained bridges)
        reach = order[0][0] * 1.5 + 4 * ppm
        touched = set()              # islands already connected to another one during this pass
        drawn = False
        for dv, i, px, py in order:
            if dv > reach:
                break
            if i in touched:
                continue
            check_cancel()
            want = per_island
            if extra is not None and want > 1:
                x0, y0, w0, h0 = (int(v) for v in stats[i, :4])
                extra.append((x0, y0, lab[y0:y0 + h0, x0:x0 + w0] == i, want - 1))
                want = 1
            def allowed(cs):
                # not through a removed bridge, nor landing on an island left without a bridge
                if forbid is None:
                    return cs
                return [c for c in cs if c[2] is None or
                        (not _crosses(forbid, c[1], c[2]) and int(lab[c[2][1], c[2][0]]) not in gone)]
            cands = allowed(_candidates(lab, i, stats[i], cents[i], dist, near, hidden, dv, ppm,
                                        wide=want > 1, bw=bw))
            if not cands or min(c[0] for c in cands) >= 1e6:
                # no clean bridge near the island: search its whole outline, with no length limit
                far = allowed(_candidates(lab, i, stats[i], cents[i], dist, near, hidden, dv, ppm,
                                          wide=want > 1, bw=bw, unlimited=True))
                if far and min(c[0] for c in far) < 1e6:
                    cands = far
            if land is not None and cands:
                cands = [(sc + (land(*q) if lab[q[1], q[0]] == main else land.most), a_, q, an)
                         if q is not None and sc < 1e6 else (sc, a_, q, an) for sc, a_, q, an in cands]
            if not cands:
                q = near(px, py, dv)
                if q:
                    c = _clip_bridge(lab, i, px, py, q, bw)
                    q = c[0] if c else q
                cands = allowed([(dv, (px, py), q, 0.0)] if q else [])
                if not cands:              # every place forbidden: the island keeps no bridge
                    short_islands += 1
                    abandoned.append((px, py))
                    gone.add(i)            # no island of this pass may land on it either
                    drawn = True           # the next pass goes on with the other islands
                    continue
            chosen = _spread(cands, want)
            if len(chosen) < want:
                short_islands += 1
            for _s, (ax, ay), q, _a in chosen:
                if q is not None and (ax, ay) != q:
                    cv2.line(opening, (ax, ay), q, 0, thickness=bw, lineType=cv2.LINE_8)
                    bridges.append((ax, ay, q[0], q[1]))
                    drawn = True
                    other = int(lab[q[1], q[0]])
                    if other not in (0, main, i):   # landing on another island: group to connect next
                        touched.add(other)
        if not drawn:   # safety: nothing changed, avoid an endless loop
            break
    return bridges, n_islands or 0, short_islands


def _spread(cands: list, want: int) -> list:
    """Picks `want` bridges well spread around the island (angular gap), with the best score.

    "Clear" bridges come first (even if less well spread); those running along an edge
    (score >= 1e6) only complete the selection as a last resort.
    """
    clean = [c for c in cands if c[0] < 1e6]
    chosen = _spread_in(clean, want, [])
    # Not enough room around: a clear bridge close to another is better than one running along
    # an edge -> take the clear one with the widest angle from those already chosen.
    while chosen and len(chosen) < want:
        rest = [c for c in clean if c not in chosen and all(c[1] != d[1] for d in chosen)]
        if not rest:
            break
        gap = lambda c: min(abs((c[3] - d[3] + math.pi) % (2 * math.pi) - math.pi) for d in chosen)
        chosen.append(max(rest, key=lambda c: (round(gap(c), 2), -c[0])))
    if len(chosen) < want:
        chosen = _spread_in(cands, want, chosen)
    return chosen


def _spread_in(cands: list, want: int, chosen: list) -> list:
    chosen = list(chosen)
    if not cands:
        return chosen
    if not chosen:
        chosen = [min(cands, key=lambda c: c[0])]
    sep = 2 * math.pi / want * 0.75
    while len(chosen) < want and sep >= math.radians(25):
        ok = [c for c in cands if c not in chosen and all(
            abs((c[3] - d[3] + math.pi) % (2 * math.pi) - math.pi) >= sep for d in chosen)]
        if ok:
            chosen.append(min(ok, key=lambda c: c[0]))
        else:
            sep *= 0.75  # not enough room: accept closer bridges
    return chosen


class NearestMain:
    """Nearest frame point (main component) of a pixel, read from the labels of
    `distanceTransformWithLabels` (O(1)); falls back to a local search if the label is inconsistent."""

    def __init__(self, is_main, lbl, zx, zy):
        self.is_main, self.lbl, self.zx, self.zy = is_main, lbl, zx, zy

    def __call__(self, x, y, d):
        k = int(self.lbl[y, x]) - 1
        if 0 <= k < len(self.zx):
            qx, qy = int(self.zx[k]), int(self.zy[k])
            if self.is_main[qy, qx]:
                return qx, qy
        return _nearest(self.is_main, x, y, d)


def _nearest(is_main, x, y, d):
    R = int(math.ceil(d)) + 3
    H, W = is_main.shape
    x0, x1 = max(0, x - R), min(W, x + R + 1)
    y0, y1 = max(0, y - R), min(H, y + R + 1)
    ys, xs = np.nonzero(is_main[y0:y1, x0:x1])
    if len(xs) == 0:
        return None
    d2 = (xs + x0 - x) ** 2 + (ys + y0 - y) ** 2
    k = int(np.argmin(d2))
    return int(xs[k] + x0), int(ys[k] + y0)


def _clip_bridge(lab, i, ax, ay, q, bw=1):
    """Shortens the bridge [anchor -> q] so that it only crosses empty space.

    After leaving island `i`, the bridge stops on the first material it meets (frame or
    another island: islands are then chained). If it starts by crossing island `i` or
    crosses it again further on (anchor on a "back" face), the candidate is rejected (None).
    Otherwise returns (landing point, clear); clear = False if the bridge runs along or grazes material.
    """
    n = max(2, int(math.ceil(math.hypot(q[0] - ax, q[1] - ay))) + 1)
    lx = np.linspace(ax, q[0], n).round().astype(int)
    ly = np.linspace(ay, q[1], n).round().astype(int)
    v = lab[ly, lx]
    gap = np.flatnonzero(v == 0)
    if len(gap) == 0:          # material immediately adjacent
        return q, True
    s = gap[0]
    if s > 3:                  # the bridge would start by crossing the island (anchor on the far side)
        return None
    hit = np.flatnonzero(v[s:] != 0)
    if len(hit) == 0:
        return q, _clear_of_material(lab, i, ax, ay, q, bw)
    h = s + hit[0]
    if v[h] == i:
        return None
    q = int(lx[h]), int(ly[h])
    return q, _clear_of_material(lab, i, ax, ay, q, bw)


def _clear_of_material(lab, i, ax, ay, q, bw):
    """Does the bridge keep away from material outside its two attachments?

    The bridge is widened by a clearance on each side; outside the attachment discs around
    the anchor (radius 1.5 x widened half width: the bridge must leave the island at more than
    ~40° from its edge) and the landing point (radius 2 x, ~30°), this band must touch no
    material. This discards bridges that run along or graze an edge, even when they stay
    entirely in empty space and look "stuck" to the island.
    """
    half = bw / 2 + max(2.0, bw / 2)          # half width + clearance
    r_dep = 1.5 * half + 1
    r_att = 2 * half + 1
    H, W = lab.shape
    r = int(math.ceil(half)) + 1
    x0, x1 = max(0, min(ax, q[0]) - r), min(W, max(ax, q[0]) + r + 1)
    y0, y1 = max(0, min(ay, q[1]) - r), min(H, max(ay, q[1]) + r + 1)
    band = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.line(band, (ax - x0, ay - y0), (q[0] - x0, q[1] - y0), 1, thickness=max(1, int(round(2 * half))))
    cv2.circle(band, (ax - x0, ay - y0), int(r_dep), 0, -1)
    cv2.circle(band, (q[0] - x0, q[1] - y0), int(r_att), 0, -1)
    touch = int((band.astype(bool) & (lab[y0:y1, x0:x1] != 0)).sum())
    return touch <= 1


def _candidates(lab, i, st, cent, dist, near, hidden, dmin, ppm, max_pts=96, wide=False, bw=1,
                unlimited=False):
    """Candidate bridges from the island edge: (score, anchor, frame point, angle).

    Score = length weighted by the visible share of the bridge (not repainted afterwards).
    """
    x, y, w, h, _ = st
    m = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
    border = m & ~cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(border)
    if len(xs) == 0:
        return []
    xs = xs + x
    ys = ys + y
    dd = dist[ys, xs]
    # Several bridges requested: accept longer bridges so they can be spread
    limit = np.inf if unlimited else max(3 * dmin, dmin + 12 * ppm) * (4 if wide else 1)
    ok = dd <= limit
    xs, ys, dd = xs[ok], ys[ok], dd[ok]
    if len(xs) > max_pts:
        step = len(xs) / max_pts
        sel = (np.arange(max_pts) * step).astype(int)
        # always keep the nearest point
        sel = np.unique(np.append(sel, int(np.argmin(dd))))
        xs, ys, dd = xs[sel], ys[sel], dd[sel]
    out = []
    for ax, ay, d in zip(xs.tolist(), ys.tolist(), dd.tolist()):
        q = near(ax, ay, d)
        if q is None:
            continue
        c = _clip_bridge(lab, i, ax, ay, q, bw)
        if c is None:   # the bridge would cross back over the island itself
            continue
        q, clean = c
        length = math.hypot(q[0] - ax, q[1] - ay)
        vis = 1.0
        if hidden is not None and length > 0:
            n = max(2, int(length))
            lx = np.linspace(ax, q[0], n).round().astype(int)
            ly = np.linspace(ay, q[1], n).round().astype(int)
            vis = 1.0 - float(hidden[ly, lx].mean())
        score = (length + 1) * (0.15 + 0.85 * vis)
        if not clean:   # runs along an edge: last resort only
            score += 1e6
        out.append((score, (ax, ay), q, math.atan2(ay - cent[1], ax - cent[0])))
    return out


# --------------------------------------------------------------------------
# 4b. Structural bridges: material that is attached, but badly held
# --------------------------------------------------------------------------
# A part of the sheet may touch the frame and still be badly held: a piece held at one point turns
# on it, a large piece hangs from a narrow strip, a long thin strip bends; sprayed, it moves out of
# place. The mechanical analysis (mechanics.py) measures how much each part of the material moves
# relative to the material next to it, against a reference piece (`mech_piece_mm`, held by a single
# bridge on its side): its mobility. At each round, every local maximum of mobility at least 1
# (MECH_PEAK_MM apart) gets a bridge leaving the material within MECH_ANCHOR_MM of it, the shortest
# (and most hidden) onto material that moves less (by MECH_LAND_SHARE of the jump at least); then
# the analysis is made again with the new bridges, MECH_ROUNDS rounds at most. What is still mobile
# after them (no room for a bridge) is a weak spot. Island and manual bridges are material like
# any other. Settings: `struct_bridges` (on / off), `mech_piece_mm`, `bridge_max_mm` (a piece
# surrounded by a wide opening, a face in the hair, needs long bridges).
MECH_ROUNDS = 4            # rounds of bridges (an analysis each, and one more to check the last)
MECH_PEAK_MM = 10.0        # mobility peaks at least this far apart each get a bridge in a round
MECH_ANCHOR_MM = 3.0       # a bridge leaves the material within this distance of its peak
MECH_LAND_SHARE = 0.5      # it lands on material moving less, by this share of the peak's mobility
MECH_AREA_LEVEL = 0.5      # a mobile area: joined elements at least this mobile (one bridge a round)
MECH_HINGE_MM = 40.0       # a piece held by a single bridge: looked for this far from it
MECH_STEADY_MM = 10.0      # island bridges: bridge length a landing moving as much as the limit costs
MECH_CLOSE_MM = 6.0        # two structural bridges this close (middles): the later one, if not needed
MECH_SECONDARY = 0.25      # a bridge for a peak below this share of its round's highest: taken off if not needed
# a bridge longer than this (or none) next to its peak: looked for all along the mobile area too,
# by its length in line with the motion (`_eff_len`); the distance from the peak counts this much
MECH_LONG_MM = 5.0
MECH_FAR_ANCHOR = 0.25
MECH_SOLID_MM = 2.0        # ... both its ends within MECH_SOLID_NEAR_MM of material this wide (not on a
MECH_SOLID_NEAR_MM = 1.5   # thin line: an earring's wire held a face's ear, then needed a bridge itself)
SPAN_BRIDGE_MAX_MM = 15.0  # longest structural bridge by default (setting `bridge_max_mm`)
SPAN_MAX_BRIDGES = 150     # per layer (safety)
_K8 = np.ones((3, 3), np.uint8)


RAY_VIS_BLOCK = 256   # candidate bridges whose visible share is computed together (see _ray_bridge)
RAY_TRY_MAX = 400     # most candidates grazing an edge tried before giving up
RAY_CHUNK = 32        # steps of the rays marched together (see _ray_hits)


def _ray_hits(work: np.ndarray, xs, ys, dx, dy, maxlen: int) -> np.ndarray:
    """Rays from the edge points (xs, ys) in the directions (dx, dy), of `maxlen` steps of 1 px:
    for each (point, direction) pair, point-major, the step index (0-based) of the first material
    pixel of `work` met after the ray left the material, -1 when the ray does not leave the
    material within its first 4 steps or meets no material before `maxlen` or the sheet edge.
    The rays are marched RAY_CHUNK steps at a time, those that landed or left the sheet are
    dropped (a straight ray never comes back into the sheet): most land within a few mm, so the
    arrays no longer scale with `maxlen` (the longest structural bridge)."""
    H, W = work.shape
    flat = np.ascontiguousarray(work).ravel()
    n, A = len(xs), len(dx)
    X, Y = np.repeat(np.asarray(xs), A), np.repeat(np.asarray(ys), A)
    DX, DY = np.tile(dx, n), np.tile(dy, n)
    hit = np.full(n * A, -1, np.int64)
    g0 = np.zeros(n * A, np.int64)          # step at which each ray leaves the material
    alive = np.arange(n * A)
    start = 0
    while len(alive) and start < maxlen:
        stop = min(maxlen, start + max(4, RAY_CHUNK))
        steps = np.arange(start + 1, stop + 1, dtype=np.float32)
        px = np.rint(X[alive, None] + DX[alive, None] * steps).astype(np.int32)
        py = np.rint(Y[alive, None] + DY[alive, None] * steps).astype(np.int32)
        inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        m = np.take(flat, np.clip(py, 0, H - 1) * W + np.clip(px, 0, W - 1)) > 0
        if start == 0:                       # the ray must leave the material at once
            e4 = (~m & inb)[:, :4]
            leaves = e4.any(axis=1)
            g0[alive] = np.argmax(e4, axis=1)
            alive, m, inb = alive[leaves], m[leaves], inb[leaves]
        after = m & inb & (np.arange(start, stop)[None, :] > g0[alive][:, None])
        found = after.any(axis=1)
        hit[alive[found]] = start + np.argmax(after[found], axis=1)
        alive = alive[~found & inb[:, -1]]
        start = stop
    return hit


def _ray_bridge(work, xs, ys, maxlen, land_ok, hidden, bw, away=None, n_ang=48, avoid=None, focus=None,
                forbid=None, cost=None):
    """Best straight bridge leaving the material at one of the edge points (xs, ys), crossing an
    opening up to the first material met, where `land_ok(ax, ay, qx, qy, length)` (arrays -> bool
    array) accepts it. `away`: unit vector, only directions within 60° of it. Score = length weighted
    by the visible share (as `_candidates`); bridges running along an edge are rejected.
    `avoid`: (existing bridges [(x1, y1, x2, y2)], radius px): a bridge whose middle is that close to
    the middle of one of them is a last resort. `focus`: (x, y) the point to hold; the distance
    from the anchor to it counts like the length of the bridge. `forbid`: mask no bridge may touch
    (bridges removed by hand). `cost(ax, ay, qx, qy)`: added to the rank (px, as the length).
    Returns ((ax, ay), (qx, qy)) or None."""
    if len(xs) == 0:
        return None
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    dx, dy = np.cos(ang), np.sin(ang)
    if away is not None:
        keep = dx * away[0] + dy * away[1] >= 0.5
        dx, dy = dx[keep], dy[keep]
    hit = _ray_hits(work, xs, ys, dx, dy, int(maxlen))
    k = np.flatnonzero(hit >= 0)
    if len(k) == 0:
        return None
    ci, ai, hh = k // len(dx), k % len(dx), hit[k]
    ax, ay = xs[ci], ys[ci]
    st = (hh + 1).astype(np.float32)               # the landing step (as the rays were marched)
    qx = np.rint(ax + dx[ai] * st).astype(np.int32)
    qy = np.rint(ay + dy[ai] * st).astype(np.int32)
    length = (hh + 1).astype(np.float32)
    good = land_ok(ax, ay, qx, qy, length)
    if not good.any():
        return None
    ax, ay, qx, qy, length = ax[good], ay[good], qx[good], qy[good], length[good]
    off = np.zeros(len(length), np.float64) if focus is None else np.hypot(ax - focus[0], ay - focus[1])
    if cost is not None:
        off = off + np.asarray(cost(ax, ay, qx, qy), np.float64)
    if avoid is not None and avoid[0]:          # near an existing bridge: last resort
        near = np.zeros(len(length), bool)
        mx, my = (ax + qx) / 2, (ay + qy) / 2
        for x1, y1, x2, y2, *_ in avoid[0]:
            near |= np.hypot(mx - (x1 + x2) / 2, my - (y1 + y2) / 2) < avoid[1]
        off = off + near * 1e6
    # Score of every candidate: (length + 1) x (0.15 + 0.85 x visible share) + off. The visible
    # share is computed only where it can still matter: a candidate scores at least
    # (length + 1) x 0.15 + off (wholly hidden), so the candidates are taken by that bound, by
    # blocks, and the best score found is tried once no candidate left can beat it. A candidate
    # grazing an edge (e.g. a ray crossing a small notch of the opening back onto the same piece)
    # or crossing a removed bridge is dropped and the next best tried, RAY_TRY_MAX at most.
    ln1 = length.astype(np.float64) + 1
    low = ln1 * (0.15 if hidden is not None else 1.0) + off
    order = np.argsort(low, kind="stable")
    heap, pos, tried = [], 0, 0
    while True:
        nxt = float(low[order[pos]]) if pos < len(order) else math.inf
        while heap and heap[0][0] < nxt:        # (equal scores: all in the heap, see below)
            _s, a, q = heapq.heappop(heap)
            if _clear_of_material(work, 1, a[0], a[1], q, bw) and not _crosses(forbid, a, q):
                return a, q
            tried += 1
            if tried >= RAY_TRY_MAX:
                return None
        if pos >= len(order):
            return None
        blk = order[pos:pos + RAY_VIS_BLOCK]
        pos += len(blk)
        vis = 1.0 if hidden is None else _seg_visible(hidden, ax[blk], ay[blk], qx[blk], qy[blk], length[blk])
        # equal scores: the anchor, then the landing point, decide
        for s, a0, a1, q0, q1 in zip((ln1[blk] * (0.15 + 0.85 * vis) + off[blk]).tolist(), ax[blk].tolist(),
                                     ay[blk].tolist(), qx[blk].tolist(), qy[blk].tolist()):
            heapq.heappush(heap, (s, (a0, a1), (q0, q1)))


def _seg_visible(hidden: np.ndarray, ax, ay, qx, qy, length) -> np.ndarray:
    """Visible share (not `hidden`) of each segment (ax, ay) -> (qx, qy), sampled at
    max(2, int(length)) points evenly spaced, ends included (as `_candidates`)."""
    n = np.maximum(2, length.astype(np.int64))
    seg = np.repeat(np.arange(len(n)), n)
    j = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    t = j / (n - 1)[seg]
    H, W = hidden.shape
    x = np.clip(np.round(ax[seg] + (qx[seg] - ax[seg]) * t).astype(np.int64), 0, W - 1)
    y = np.clip(np.round(ay[seg] + (qy[seg] - ay[seg]) * t).astype(np.int64), 0, H - 1)
    return 1.0 - np.bincount(seg, weights=hidden[y, x].astype(np.float64), minlength=len(n)) / n


SUPPORT_NEAR = 0.75   # support map: orange from this share of the limit of the structural bridges


def support_map(res: "Result", L: "Layer") -> np.ndarray | None:
    """How well the material of a layer is held (BGRA overlay, sheet size; None without material):
    its mobility (see mechanics.py), against the reference piece `mech_piece_mm`: transparent where
    it hardly moves (below 0.05), then green, yellow up to SUPPORT_NEAR of the limit, orange only
    from there to as mobile as the reference piece (the limit of the structural bridges: an orange
    at half the limit looked like a missing bridge), red beyond (a bridge is missing there: only
    where none found room, or when the structural bridges are off)."""
    work = (L.opening == 0).astype(np.uint8)
    if not work.any():
        return None
    mob = mech.mobility(work, res.params, list(L.bridges))
    t = np.log10(np.maximum(mob.idx, 1e-6))
    # green (0.1) -> yellow (0.3 to SUPPORT_NEAR) -> orange (limit) | red beyond -> dark red (3), BGR
    near = float(np.log10(SUPPORT_NEAR))
    stops = np.array([[-1.0, 60, 180, 40], [-0.5, 0, 210, 240], [near, 0, 210, 240], [0.0, 0, 140, 255],
                      [0.0001, 30, 30, 230], [0.5, 40, 0, 120]], np.float32)
    out = np.zeros(mob.idx.shape + (4,), np.uint8)
    out[..., :3] = np.stack([np.interp(t, stops[:, 0], stops[:, c]) for c in (1, 2, 3)], -1).astype(np.uint8)
    out[..., 3] = np.where(mob.cells, np.interp(t, [-1.3, -1.0], [0, 190]), 0).astype(np.uint8)
    H, W = work.shape
    f = mob.f
    out = np.repeat(np.repeat(out, f, axis=0), f, axis=1)[:H, :W]
    out[..., 3][work == 0] = 0                     # openings stay clear (the grid is coarser)
    return out


def _eff_len(mob, case: int, bw: float, most: float, ax, ay, qx, qy) -> np.ndarray:
    """Length (px) of a bridge in line with the motion that would hold as much as the bridges
    (ax, ay) -> (qx, qy), `bw` px wide, under the load direction `case`: a thin bridge holds along
    its length (stiffness ~ 1 / length), across it only by bending, (width / length)^2 of that.
    The motion is the anchor's relative to the landing; none: in line. At most `most`."""
    ax, ay, qx, qy = (np.asarray(a, np.float64) for a in (ax, ay, qx, qy))
    ux, uy = mob.vec(case, ax, ay)
    vx, vy = mob.vec(case, qx, qy)
    dx, dy = ux - vx, uy - vy
    ex, ey = qx - ax, qy - ay
    ln = np.maximum(np.hypot(ex, ey), 1.0)
    dd = dx * dx + dy * dy
    cos2 = np.where(dd > 1e-12, (dx * ex + dy * ey) ** 2 / (ln * ln * np.maximum(dd, 1e-30)), 1.0)
    t = np.minimum(1.0, (bw / ln) ** 2)
    return np.minimum(ln / np.maximum(cos2 + t * (1 - cos2), 1e-6), most)


def add_struct_bridges(opening: np.ndarray, p: Params, hidden: np.ndarray | None = None,
                       forbid: np.ndarray | None = None, supports: list | None = None,
                       owed: list | None = None) -> tuple[list, list, int]:
    """Structural bridges (see above), after the island and manual bridges (`supports`, already cut
    in `opening`: they hold as any material). Modifies `opening` in place. `forbid`: mask no bridge
    may touch (bridges removed by hand). `owed`: island bridges still to place (`add_bridges` with
    `extra`): one per island and per round, from where the island moves most, before the others.
    Returns (bridges [(x1, y1, x2, y2)] in pixels, weak spots still mobile after the last round
    [(x, y, radius)] in pixels, islands still owed a bridge, number of owed island bridges placed)."""
    if not p.bridges or not p.struct_bridges:
        return [], [], len(owed or ()), 0
    ppm = p.px_per_mm
    bw = max(1, int(round(p.bridge_width_mm * ppm)))
    maxlen = p.bridge_max_mm * ppm
    H, W = opening.shape
    start = opening.copy()
    work = (opening == 0).astype(np.uint8)
    onb = np.zeros((H, W), np.uint8)          # no bridge starts or lands on another one
    for b in supports or ():
        _draw_seg(onb, b, 1, bw + 4)
    bridges, given = [], []
    peak_r, anchor_r = MECH_PEAK_MM * ppm, MECH_ANCHOR_MM * ppm

    def draw(a, q):
        cv2.line(opening, a, q, 0, thickness=bw)
        cv2.line(work, a, q, 1, thickness=bw)
        cv2.line(onb, a, q, 1, thickness=bw + 4)
        bridges.append((a[0], a[1], q[0], q[1]))

    owed = [list(o) for o in owed or ()]
    short = n_owed = 0
    solid_r = (max(1, int(round(MECH_SOLID_MM * ppm / 2))), max(1, int(round(MECH_SOLID_NEAR_MM * ppm))))

    def solid_map():
        # material within MECH_SOLID_NEAR_MM of material at least MECH_SOLID_MM wide
        dt = cv2.distanceTransform(work, cv2.DIST_L2, 5)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * solid_r[1] + 1,) * 2)
        return cv2.dilate((dt >= solid_r[0]).astype(np.uint8), k) > 0
    kept = set()                              # bridges never taken off (owed island bridges)
    secondary = set()                         # bridges for a peak far below the round's highest
    mob = None
    rounds = MECH_ROUNDS + max([o[3] for o in owed] + [0])
    for rnd in range(rounds + 1):
        check_cancel()
        mob = mech.mobility(work, p, list(supports or ()) + bridges)
        peaks = mob.peaks(1.0, peak_r)
        owing = [o for o in owed if o[3] > 0]
        if rnd == rounds or not (peaks or owing):
            break
        # per load direction, the displacement of an anchor (the most around its element) and of a
        # landing point (the least: the first material pixel may fall just off the grid's material)
        inf = np.float32(np.inf)
        Ma = [cv2.dilate(np.where(mob.cells, M, -inf), _K8) for M in mob.M]
        Ml = [cv2.erode(np.where(mob.cells, M, inf), _K8) for M in mob.M]
        Ja = cv2.dilate(np.where(mob.cells, mob.idx, -inf).astype(np.float32), _K8)
        Jl = cv2.erode(np.where(mob.cells, mob.idx, inf).astype(np.float32), _K8)
        placed = []
        # one bridge per mobile area in a round (the most mobile point of it): a bridge holds the
        # whole area, often; what it does not is seen at the next round
        claimed = np.zeros(mob.cells.shape, bool)
        f = mob.f
        todo = []
        solid = None
        for o in owing:
            # an island owed a bridge: from its most mobile point, even below the limit
            x0, y0, m, _n = o
            ox, oy = x0 % f, y0 % f            # aligned on the elements
            hh, ww = -(-(m.shape[0] + oy) // f) * f, -(-(m.shape[1] + ox) // f) * f
            al = np.zeros((hh, ww), np.uint8)
            al[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
            cells = al.reshape(hh // f, f, ww // f, f).max(axis=(1, 3))
            ey_, ex_ = np.nonzero(cells)
            cy, cx = ey_ + y0 // f, ex_ + x0 // f
            ok_ = (cy < mob.cells.shape[0]) & (cx < mob.cells.shape[1])
            cy, cx = cy[ok_], cx[ok_]
            ok_ = mob.cells[cy, cx]
            if not ok_.any():
                o[3] = 0
                short += 1
                continue
            cy, cx = cy[ok_], cx[ok_]
            k = int(np.argmax(mob.idx[cy, cx]))
            v = float(mob.idx[cy[k], cx[k]])
            area = np.zeros(mob.cells.shape, bool)
            area[cy, cx] = True
            todo.append(((cx[k] + 0.5) * f, (cy[k] + 0.5) * f, v, int(mob.case[cy[k], cx[k]]), o, area))
        todo += [(x, y, v, c, None, None) for x, y, v, c in peaks]
        top = max([v for _x, _y, v, _c in peaks] + [0.0])
        for x, y, v, c, o, island in todo:
            if len(bridges) >= SPAN_MAX_BRIDGES:
                break
            if o is None and (any(math.hypot(x - gx, y - gy) < gr for gx, gy, gr in given)
                              or claimed[mob.cell(x, y)]):
                continue
            area = mob.region(x, y, MECH_AREA_LEVEL) if v >= MECH_AREA_LEVEL else np.zeros_like(claimed)
            if island is not None:
                area |= island
            claimed |= area
            focus = (x, y)
            fx = fy = np.zeros(0, int)         # edge of the piece turning on a bridge (`pivot`)
            pivot = []
            if o is not None:
                # an island: the most mobile point is often at its bridge (the hinge); from the end
                # of the island farthest from its bridges
                x0, y0, m, _n = o
                pivot = [b for b in list(supports or ()) + bridges if _on_mask(m, x0, y0, b)]
                area = island
                if pivot:
                    fx, fy = _edge_in(work, area, mob.f)
            else:
                # a hinge: a bridge near the peak that alone holds a piece (cut, the piece is loose:
                # an island on one bridge). The mobility peaks there; another bridge next to it would
                # hold little: from the far end of that piece instead
                near_b = sorted((b for b in list(supports or ()) + bridges if _seg_dist(x, y, b) <= peak_r),
                                key=lambda b: float(_seg_dist(x, y, b)))
                for b in near_b:
                    fx, fy = _hanging(work, b, bw, MECH_HINGE_MM * ppm)
                    if len(fx):
                        pivot = [b]
                        break
                else:
                    # or a bridge tying the mobile area to steadier material (a piece held there and by
                    # a part that moves itself); not one inside the area (a small piece hung at the
                    # free end of a strip: the strip itself needs holding there)
                    pivot = [b for b in near_b if _touches(area, b, mob.f) and not _inside(area, b, mob.f)]
                    if pivot:
                        fx, fy = _edge_in(work, area, mob.f)
            tries = []                         # (anchors x, y, focus), in order
            if pivot:
                if len(fx):
                    d = np.min([_seg_dist(fx, fy, b) for b in pivot], axis=0)
                    keep = d >= max(anchor_r, 0.6 * float(d.max()))
                    f_ = int(np.argmax(d))
                    tries.append((fx[keep], fy[keep], (float(fx[f_]), float(fy[f_]))))
            # next to the peak (no room at the far end: better than nothing)
            ex, ey = _edge_near(work, x, y, anchor_r)
            if len(ex):                        # on the moving side
                keep = Ja[mob.cell(ex, ey)] >= 0.5 * v
                ex, ey = ex[keep], ey[keep]
            tries.append((ex, ey, focus))

            def ok(ax, ay, qx, qy, ln, Mac=Ma[c], Mlc=Ml[c], v=v, steady=True, o=o):
                lq = mob.cell(qx, qy)
                good = ((onb[ay, ax] == 0) & (onb[qy, qx] == 0)
                        & (Mlc[lq] <= Mac[mob.cell(ax, ay)] - MECH_LAND_SHARE * v))
                if o is not None:              # off the island itself
                    x0, y0, m, _n = o
                    rx, ry = qx - x0, qy - y0
                    inb = (rx >= 0) & (ry >= 0) & (rx < m.shape[1]) & (ry < m.shape[0])
                    self_ = np.zeros(len(qx), bool)
                    self_[inb] = m[ry[inb], rx[inb]]
                    good &= ~self_
                return good & (Jl[lq] < MECH_AREA_LEVEL) if steady else good
            # onto material that is not mobile itself first (a bridge between two loose parts
            # often holds neither: the next round put another one next to it, and again), away
            # from the structural bridges already there
            near = (bridges, MECH_ANCHOR_MM * ppm)
            # an island's own bridge: below the limit nothing is mobile, and the nearest material
            # is often a part that moves with the island (the mouth for a chin): onto solid
            # material (as `_steady_cost`)
            cost = None if o is None else functools.partial(_land_cost, Ml[c], mob, MECH_STEADY_MM * ppm)
            b = None
            for ex, ey, focus in tries:
                b = _ray_bridge(work, ex, ey, maxlen, ok, hidden, bw, focus=focus, forbid=forbid, avoid=near,
                                cost=cost)
                if b is None:
                    b = _ray_bridge(work, ex, ey, maxlen, functools.partial(ok, steady=False), hidden, bw,
                                    focus=focus, forbid=forbid, avoid=near, cost=cost)
                if b is not None:
                    break
            if o is None and not pivot and (b is None or math.dist(*b) > MECH_LONG_MM * ppm):
                # no short bridge next to the peak: a long thin bridge holds along its length only
                # (one across the motion barely holds; the next round put another one next to it,
                # a face swinging sideways got a fan of bridges up from its forehead). From all
                # along the mobile area (a large piece), by the length in line with the motion
                if solid is None:
                    solid = solid_map()
                ex, ey = _edge_in(work, area, mob.f, most=400)
                if len(ex):
                    keep = (Ja[mob.cell(ex, ey)] >= 0.5 * v) & solid[ey, ex]
                    ex, ey = ex[keep], ey[keep]
                eff = functools.partial(_eff_len, mob, c, bw, 50 * maxlen)

                def ok_solid(ax, ay, qx, qy, ln, steady=True):
                    return ok(ax, ay, qx, qy, ln, steady=steady) & solid[qy, qx]
                # (a long bridge next to another one, side by side: last resort)
                near_long = (bridges, MECH_PEAK_MM * ppm)

                def score(ax, ay, qx, qy, x=x, y=y):
                    return eff(ax, ay, qx, qy) + MECH_FAR_ANCHOR * np.hypot(np.asarray(ax) - x, np.asarray(ay) - y)

                def extra(ax, ay, qx, qy):        # added to the length by _ray_bridge
                    return score(ax, ay, qx, qy) - np.hypot(np.asarray(qx) - ax, np.asarray(qy) - ay)
                b2 = None
                if len(ex):
                    b2 = _ray_bridge(work, ex, ey, maxlen, ok_solid, hidden, bw, forbid=forbid, avoid=near_long,
                                     cost=extra)
                    if b2 is None:
                        b2 = _ray_bridge(work, ex, ey, maxlen, functools.partial(ok_solid, steady=False), hidden, bw,
                                         forbid=forbid, avoid=near_long, cost=extra)
                if b2 is not None and (b is None or score(*b2[0], *b2[1]) < score(*b[0], *b[1])):
                    b = b2
            if b is None:
                if o is not None:
                    short += 1
                    o[3] = 0
                else:
                    given.append((x, y, peak_r / 2))
                continue
            draw(*b)
            placed.append(bridges[-1])
            if o is None and v < MECH_SECONDARY * top:
                secondary.add(len(bridges) - 1)
            if o is not None:
                o[3] -= 1
                n_owed += 1
                kept.add(len(bridges) - 1)
        if not placed and not any(o[3] > 0 for o in owed):
            break
    if mob is not None:
        bridges, mob = _thin_close(opening, start, bridges, kept, list(supports or ()), p, mob, secondary)
    short += sum(1 for o in owed if o[3] > 0)
    weak = [(float(x), float(y), float(peak_r / 2)) for x, y, _v, _c in mob.peaks(1.0, peak_r)] if mob else []
    return bridges, weak, short, n_owed


def _thin_close(opening, start, bridges, kept, supports, p, mob, secondary=()):
    """Close pairs of structural bridges (middles within MECH_CLOSE_MM): the bridges of a round are
    placed together, one per mobile area, and a later round adds one next to an earlier bridge
    for what still moves there; the bridges placed elsewhere on the same piece often hold it
    already in the end. The later bridge of each pair is taken off (not those in `kept`), with the
    `secondary` ones (a peak far below its round's highest: a large piece swinging freely bends the
    material around it, a mouth in a face, which no longer moves once the piece is held), and the
    sheet analysed again: one is needed where the material within MECH_PEAK_MM of it is then
    mobile beyond the limit (and more than with it). Those are put back and the sheet checked
    once more (all bridges kept if that check fails, or if a weak spot appears anywhere else). Tried: taking off the
    earlier bridge of a pair instead when the later one is needed (1 bridge less on 5 projects,
    20 % slower than this pass). `opening` (`start` + the bridges) is redrawn. Returns (bridges, mobility of the
    final sheet)."""
    ppm = p.px_per_mm
    mids = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in bridges]
    close = MECH_CLOSE_MM * ppm
    drop = []
    for j in range(len(bridges)):
        if j in kept:
            continue
        if any(i not in drop and math.hypot(mids[i][0] - mids[j][0], mids[i][1] - mids[j][1]) < close
               for i in range(j)):
            drop.append(j)
    drop = sorted(set(drop) | (set(secondary) - set(kept)))
    if not drop:
        return bridges, mob
    bw = max(1, int(round(p.bridge_width_mm * ppm)))

    def sheet(bs):
        opening[:] = start
        for b in bs:
            cv2.line(opening, b[:2], b[2:4], 0, thickness=bw)
        return (opening == 0).astype(np.uint8)

    def worst(m, k):
        # within MECH_PEAK_MM of the bridge (all along it: a long one leaves far from its middle)
        b = bridges[k]
        r = MECH_PEAK_MM * ppm / m.f
        (ay, by), (ax, bx) = m.cell([b[0], b[2]], [b[1], b[3]])
        h, w = m.cells.shape
        y0, y1 = max(0, int(min(ay, by) - r)), min(h, int(max(ay, by) + r) + 1)
        x0, x1 = max(0, int(min(ax, bx) - r)), min(w, int(max(ax, bx) + r) + 1)
        near = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.line(near, (int(ax - x0), int(ay - y0)), (int(bx - x0), int(by - y0)), 1, 2 * int(r) + 1)
        near = (near > 0) & m.cells[y0:y1, x0:x1]
        return float(m.idx[y0:y1, x0:x1][near].max()) if near.any() else 0.0

    def needed(m, ks):
        return [k for k in ks if worst(m, k) >= 1.0 and worst(m, k) > worst(mob, k) + 0.01]

    peak_r = MECH_PEAK_MM * ppm
    weak = [(x, y) for x, y, _v, _c in mob.peaks(1.0, peak_r)]

    def new_weak(m):
        # anywhere on the sheet: a bridge holding a large piece (a long one across a wide opening)
        # steadies it far from its middle
        return any(all(math.hypot(x - wx, y - wy) >= peak_r / 2 for wx, wy in weak)
                   for x, y, _v, _c in m.peaks(1.0, peak_r))

    def analyse(off):
        check_cancel()
        bs = [b for k, b in enumerate(bridges) if k not in off]
        return bs, mech.mobility(sheet(bs), p, supports + bs)

    off = set(drop)
    bs, m = analyse(off)
    back = needed(m, drop)
    if not back and not new_weak(m):
        return bs, m
    off -= set(back)
    if off and back:                           # what is needed put back, checked once more
        bs, m = analyse(off)
        if not needed(m, sorted(off)) and not new_weak(m):
            return bs, m
    sheet(bridges)
    return bridges, mob


def _land_cost(Ml, mob, most, ax, ay, qx, qy):
    return most * np.clip(Ml[mob.cell(qx, qy)], 0, 1)


def _hanging(work: np.ndarray, b, bw: int, r: float, most: int = 300) -> tuple:
    """Edge pixels (x, y) of the piece of material the bridge `b` alone holds (cut, the piece is loose
    within `r` px of the bridge), or empty arrays (the material is held elsewhere too, or the piece
    is larger than that)."""
    H, W = work.shape
    mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    x0, x1, y0, y1 = max(0, int(mx - r)), min(W, int(mx + r)), max(0, int(my - r)), min(H, int(my + r))
    sub = (work[y0:y1, x0:x1] > 0).astype(np.uint8)
    a, q = np.array(b[:2], float), np.array(b[2:4], float)
    u = q - a
    u = u / max(1e-9, float(np.hypot(*u)))
    cv2.line(sub, (int(round(a[0])) - x0, int(round(a[1])) - y0), (int(round(q[0])) - x0, int(round(q[1])) - y0),
             0, thickness=bw)
    n, lab = cv2.connectedComponents(sub, connectivity=4)
    h, w = sub.shape
    for e in (a - u * bw, q + u * bw):           # the material just past each end
        ex, ey = int(round(e[0])) - x0, int(round(e[1])) - y0
        r0 = bw + 2
        win = lab[max(0, ey - r0):ey + r0 + 1, max(0, ex - r0):ex + r0 + 1]
        ks = np.unique(win[win > 0])
        for k in ks:
            comp = lab == k
            if comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any():
                continue                         # reaches the window: held elsewhere
            e_ = comp & (cv2.erode(comp.astype(np.uint8), _K8) == 0)
            py, px = np.nonzero(e_)
            if len(px) > most:
                sel = np.linspace(0, len(px) - 1, most).astype(int)
                px, py = px[sel], py[sel]
            return px + x0, py + y0
    return np.zeros(0, int), np.zeros(0, int)


def _inside(area: np.ndarray, b, f: int) -> bool:
    """Are both ends of the bridge `b` in the elements `area`?"""
    h, w = area.shape
    return all(area[min(h - 1, int(ey) // f), min(w - 1, int(ex) // f)] for ex, ey in ((b[0], b[1]), (b[2], b[3])))


def _touches(area: np.ndarray, b, f: int) -> bool:
    """Does an end of the bridge `b` (pixels) fall in or next to the elements `area` (bool, analysis
    grid of `f` pixels an element)?"""
    h, w = area.shape
    for ex, ey in ((b[0], b[1]), (b[2], b[3])):
        cy, cx = int(ey) // f, int(ex) // f
        if area[max(0, cy - 1):min(h, cy + 2), max(0, cx - 1):min(w, cx + 2)].any():
            return True
    return False


def _on_mask(m: np.ndarray, x0: int, y0: int, b, r: int = 2) -> bool:
    """Does an end of the bridge `b` touch (within `r` px) the mask `m` placed at (x0, y0)?"""
    for ex, ey in ((b[0], b[1]), (b[2], b[3])):
        cx, cy = int(round(ex)) - x0, int(round(ey)) - y0
        sub = m[max(0, cy - r):max(0, cy + r + 1), max(0, cx - r):max(0, cx + r + 1)]
        if sub.size and sub.any():
            return True
    return False


def _seg_dist(x, y, b) -> np.ndarray:
    """Distance from the point(s) (x, y) to the segment of the bridge `b`."""
    ax, ay, qx, qy = (float(v) for v in b[:4])
    dx, dy = qx - ax, qy - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else np.clip(((np.asarray(x) - ax) * dx + (np.asarray(y) - ay) * dy) / L2, 0, 1)
    return np.hypot(np.asarray(x) - (ax + t * dx), np.asarray(y) - (ay + t * dy))


def _edge_in(work: np.ndarray, area: np.ndarray, f: int, most: int = 200) -> tuple:
    """Edge pixels of the material `work` in the elements `area` (bool, analysis grid of `f`
    pixels an element), at most `most` (evenly picked)."""
    ys, xs = np.nonzero(area)
    if not len(ys):
        return np.zeros(0, int), np.zeros(0, int)
    H, W = work.shape
    x0, x1 = max(0, xs.min() * f - 1), min(W, (xs.max() + 1) * f + 1)
    y0, y1 = max(0, ys.min() * f - 1), min(H, (ys.max() + 1) * f + 1)
    sub = work[y0:y1, x0:x1]
    e = (sub > 0) & (cv2.erode(sub, _K8, borderType=cv2.BORDER_REPLICATE) == 0)
    ey, ex = np.nonzero(e)
    ex, ey = ex + x0, ey + y0
    keep = area[np.clip(ey // f, 0, area.shape[0] - 1), np.clip(ex // f, 0, area.shape[1] - 1)]
    ex, ey = ex[keep], ey[keep]
    if len(ex) > most:
        sel = np.linspace(0, len(ex) - 1, most).astype(int)
        ex, ey = ex[sel], ey[sel]
    return ex, ey


def _edge_near(work: np.ndarray, x: float, y: float, r: float, most: int = 200) -> tuple:
    """Edge pixels of the material `work` within `r` of (x, y), at most `most` (evenly picked)."""
    H, W = work.shape
    x0, x1 = max(0, int(x - r) - 1), min(W, int(x + r) + 2)
    y0, y1 = max(0, int(y - r) - 1), min(H, int(y + r) + 2)
    sub = work[y0:y1, x0:x1]
    if sub.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    e = (sub > 0) & (cv2.erode(sub, _K8, borderType=cv2.BORDER_REPLICATE) == 0)
    ey, ex = np.nonzero(e)
    ex, ey = ex + x0, ey + y0
    keep = (ex - x) ** 2 + (ey - y) ** 2 <= r * r
    ex, ey = ex[keep], ey[keep]
    if len(ex) > most:
        sel = np.linspace(0, len(ex) - 1, most).astype(int)
        ex, ey = ex[sel], ey[sel]
    return ex, ey


def _weak_mm(weak: list, p: Params) -> tuple:
    """Weak spots [(x, y, radius)] from pixels to sheet mm, rounded (for the interface)."""
    return tuple(tuple(round(v / p.px_per_mm, 2) for v in w) for w in weak)


def _draw_seg(img: np.ndarray, b, value, bw: int, s: float = 1.0) -> None:
    """Draws the bridge `b` on `img`, its coordinates scaled by `s`: (x1, y1, x2, y2) a line of
    `bw` pixels; (x1, y1, x2, y2, width in pixels) a screen bridge, square ends (they stop at the
    edges of their line)."""
    if len(b) > 4:
        x1, y1, x2, y2, w = (float(t) * s for t in b[:5])
        L = math.hypot(x2 - x1, y2 - y1) or 1.0
        nx, ny = -(y2 - y1) / L * w / 2, (x2 - x1) / L * w / 2
        pts = np.array([[x1 + nx, y1 + ny], [x2 + nx, y2 + ny], [x2 - nx, y2 - ny], [x1 - nx, y1 - ny]])
        cv2.fillConvexPoly(img, np.rint(pts * 16).astype(np.int32), value, cv2.LINE_8, 4)
    else:
        cv2.line(img, (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s)), value, thickness=bw)


def cut_screen_bridges(opening: np.ndarray, segs: list | None, p: Params,
                       forbid: np.ndarray | None = None) -> list:
    """Halftone lines: cuts the screen bridges `segs` (see halftone_masks) before the automatic
    bridges (their own setting, `halftone_bridges`, on even without the automatic ones), except
    those crossing an automatic bridge removed by hand (`forbid`). Modifies `opening` in place;
    returns the bridges cut."""
    if not segs:
        return []
    out = []
    for b in segs:
        if forbid is not None and _crosses(forbid, (int(round(b[0])), int(round(b[1]))),
                                           (int(round(b[2])), int(round(b[3])))):
            continue
        _draw_seg(opening, b, 0, 1)
        out.append(b)
    return out


def _steady_cost(opening: np.ndarray, p: Params, supports=None):
    """Landing cost of the island bridges (`add_bridges`, `land`): the sheet without its islands is
    analysed; landing on material that moves as much as the limit (a large piece barely held, the
    mouth around a chin) costs MECH_STEADY_MM of bridge, on solid material almost nothing.
    Returns cost(qx, qy) -> px, with `.most` the highest cost, or None (no island)."""
    material = (opening == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(material, connectivity=4)
    main = _frame_label(lab, st)
    if n <= 2 or not main:
        return None
    mob = mech.mobility((lab == main).astype(np.uint8), p, list(supports or ()))
    Mx = cv2.erode(np.where(mob.cells, mob.M.max(axis=0), np.inf).astype(np.float32), _K8)
    most = MECH_STEADY_MM * p.px_per_mm

    def cost(qx, qy):
        return most * float(min(1.0, Mx[mob.cell(qx, qy)]))
    cost.most = most
    return cost


def hold_material(opening: np.ndarray, p: Params, hidden: np.ndarray | None = None,
                  forbid: np.ndarray | None = None, supports: list | None = None, per_island: int = 1) -> tuple:
    """Island bridges, then structural bridges. Modifies `opening` in place. `forbid`: mask no
    bridge may touch (automatic bridges removed by hand). `supports`: manual bridges already cut.
    `per_island`: bridges each island gets at least (`add_bridges`).
    Returns (bridges, islands, short islands, structural bridges, weak spots without a bridge
    [(x, y, radius)] in pixels)."""
    if not p.bridges:
        return [], 0, 0, 0, []
    owed = [] if p.struct_bridges else None   # further bridges of the islands: from the analysis
    if p.island_bridges:
        land = _steady_cost(opening, p, supports) if p.struct_bridges else None
        bridges, n_isl, n_short = add_bridges(opening, p, hidden, forbid, owed, land, per_island)
        work = opening
    else:
        # island bridges off: the islands stay loose on purpose. The structural bridges are searched
        # as if they were openings (none tries to hold them), then cut into the real opening.
        bridges, n_short = [], 0
        material = (opening == 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(material, connectivity=4)
        main = _frame_label(lab, st)
        isl = (lab > 0) & (lab != main)
        n_isl = max(0, n - 1 - (1 if main else 0))
        work = opening.copy()
        work[isl] = 255
    before = work.copy() if work is not opening else None
    sb, weak, short, n_owed = add_struct_bridges(work, p, hidden, forbid, list(supports or []) + bridges, owed)
    n_short += short
    if before is not None:
        cut = work != before
        opening[cut] = work[cut]
    return bridges + sb, n_isl, n_short, len(sb) - n_owed, weak


# --------------------------------------------------------------------------
# Manual bridges: segments drawn by hand on a stencil, stored in `Params.manual_bridges`:
#   [{"id": "m1", "layer": 2, "kind": "color", "ref": "#8a7b6c", "pts": [u1, v1, u2, v2]}]
# pts: both ends in fractions of the source image (they follow the crop, scale and position of
# the image; may lie outside 0..1, on the sheet around the image). The layer is identified by its
# number and by what it paints, `ref`: computed tone colour (kind "color"), outline layer key A, B…
# (kind "outline", separate outline stencil), stroke colour (kind "line", line style) or PRIMER_REF
# (kind "primer", the primer stencil, layer 0).
# At each computation a bridge is:
#   ok       - drawn (counted with the layer's bridges);
#   useless  - its layer was found but the segment crosses no opening: no effect, kept;
#   layer    - obsolete: no layer paints that tone any more (colour drift > MANUAL_DE);
#   outside  - obsolete: an end lies off the stencil sheet;
#   void     - obsolete: an end has no material of the layer within the snap tolerance
#              (drawing it would leave a tab hanging in the opening).
# Obsolete bridges are ignored but kept, so undoing the change makes them active again.
# A colour bridge with "part": k was drawn on stencil k of a layer cut into several (parts.py): it
# is cut in that stencil only (a bridge without it, in each stencil it crosses).
# An entry with "type": "block" is an automatic bridge removed by hand: its segment, widened by a
# margin (BLOCK_MARGIN_MM, at least twice the bridge width), is a zone no automatic bridge of the
# layer may touch (state ok, layer or outside only).
# A bridge with "after": true is cut after the merges and the automatic bridges, which are then
# placed as if it did not exist (they stay where they were); otherwise it is cut first and the
# automatic bridges adapt to it (an island it holds needs no other bridge). A removed automatic bridge
# with "after": true does not forbid a zone: the automatic bridges are computed as usual, then the
# ones it crosses are taken off (the opening reopened there), the others stay where they are
# (state useless when no automatic bridge is there any more).
# --------------------------------------------------------------------------
MANUAL_DE = 15.0           # largest colour drift (ΔE) of a layer's tone still taken as the same layer
_MANUAL_ID = re.compile(r"^m\d{1,6}$")
MANUAL_KINDS = ("color", "outline", "line", "primer")
PRIMER_REF = "P"           # `ref` of the manual bridges of the primer stencil
BLOCK_MARGIN_MM = 2.0      # removed bridge: margin on each side kept free of automatic bridges


def parse_manual_bridges(txt: str) -> list[dict]:
    """Valid entries of a `manual_bridges` JSON text (others dropped), in canonical form."""
    try:
        data = json.loads(txt) if txt else []
    except ValueError:
        return []
    out, seen = [], set()
    for b in data if isinstance(data, list) else []:
        if not isinstance(b, dict):
            continue
        bid, kind, ref, pts = str(b.get("id", "")), b.get("kind"), str(b.get("ref") or ""), b.get("pts")
        typ = b.get("type", "bridge")
        if not _MANUAL_ID.match(bid) or bid in seen or kind not in MANUAL_KINDS or typ not in ("bridge", "block"):
            continue
        try:
            layer = int(b.get("layer"))
            pts = [float(v) for v in pts]
        except (TypeError, ValueError):
            continue
        if kind == "primer":
            layer = 0
        if not (kind == "primer" or 1 <= layer <= 99) or len(pts) != 4 or not all(math.isfinite(v) for v in pts):
            continue
        if kind == "outline":
            if not _GROUP.match(ref):
                continue
        elif kind == "primer":
            if ref != PRIMER_REF:
                continue
        else:
            ref = _hex(ref, "")
            if not ref:
                continue
        seen.add(bid)
        extra = ({"type": "block"} if typ == "block" else {}) | ({"after": True} if b.get("after") is True else {})
        part = b.get("part")
        if kind == "color" and isinstance(part, int) and not isinstance(part, bool) and 1 <= part <= 9:
            extra["part"] = part           # drawn on that stencil of a layer cut into several
        out.append({"id": bid, **extra, "layer": layer, "kind": kind,
                    "ref": ref, "pts": [round(float(np.clip(v, -2.0, 3.0)), 6) for v in pts]})
    return out


def assign_manual(bridges: list[dict], refs: list[tuple]) -> dict[int, list[dict]]:
    """Layer of each bridge: {layer index: [bridges]}. `refs`: [(index, kind, ref)] of the layers
    computed, ref = BGR tone colour (color, line), outline layer key (outline) or PRIMER_REF. A colour bridge
    keeps its layer number while that layer's tone stays within MANUAL_DE of the one it was drawn
    on, otherwise goes to the layer of the nearest tone within MANUAL_DE (layers added or removed);
    bridges of no layer are left out."""
    out: dict[int, list[dict]] = {}
    for b in bridges:
        cands = [(i, r) for i, k, r in refs if k == b["kind"]]
        if b["kind"] in ("outline", "primer"):
            hit = next((i for i, r in cands if r == b["ref"]), None)
        else:
            ref = _lab(hex_to_bgr(b["ref"]).astype(np.uint8))[0]
            d = {i: float(np.linalg.norm(_lab(np.asarray(r, np.uint8))[0] - ref)) for i, r in cands}
            ok = {i: v for i, v in d.items() if v <= MANUAL_DE}
            hit = b["layer"] if b["layer"] in ok else (min(ok, key=ok.get) if ok else None)
        if hit is not None:
            out.setdefault(hit, []).append(b)
    return out


def manual_segments(bridges: list[dict], src_map, img_off: tuple, img_size: tuple) -> list[tuple]:
    """[(id, type, x1, y1, x2, y2)] in sheet pixels (floats), followed by the stencil of the layer
    for a bridge drawn on one stencil of a layer cut into several (see _parts_job). `src_map`: ((x0, y0, x1, y1) part of the
    source used for the computed image area, (width, height) of the source); `img_off`, `img_size`:
    that area in the sheet (pixels)."""
    (sx0, sy0, sx1, sy1), (sw, sh) = src_map
    X0, Y0 = img_off
    W, H = img_size
    fx, fy = W / max(1e-9, sx1 - sx0), H / max(1e-9, sy1 - sy0)
    out = []
    for b in bridges:
        u1, v1, u2, v2 = b["pts"]
        typ = b.get("type", "bridge")
        if b.get("after"):
            typ = "lateblock" if typ == "block" else "late"
        out.append((b["id"], typ, X0 + (u1 * sw - sx0) * fx, Y0 + (v1 * sh - sy0) * fy,
                    X0 + (u2 * sw - sx0) * fx, Y0 + (v2 * sh - sy0) * fy, *([b["part"]] if b.get("part") else [])))
    return out


def apply_manual_bridges(opening: np.ndarray, segs: list[tuple], p: Params, late: bool = False) -> tuple[list, list, object]:
    """Draws the manual bridges `segs` ([(id, type, x1, y1, x2, y2)], sheet pixels) as material in
    `opening` (modified in place). An end lying in an opening is moved to the nearest material
    within the snap tolerance (the bridge width, at least 1 mm), so that small moves of the edges
    keep the bridge. Returns (bridges drawn [(x1, y1, x2, y2)], states [(id, state, x1, y1, x2, y2)]
    with the ends as used (pixels), mask of the removed automatic bridges ("block" entries: no
    automatic bridge may touch it) or None). `late`: only the bridges cut after the automatic ones
    (type "late"), otherwise all the others."""
    segs = [(sid, "bridge" if t == "late" else t, *r) for sid, t, *r in segs
            if (t == "late" if late else t in ("bridge", "block"))]
    if not segs:
        return [], [], None
    Hs, Ws = opening.shape
    ppm = p.px_per_mm
    bw = max(1, int(round(p.bridge_width_mm * ppm)))
    tol = max(bw, ppm)
    r = int(math.ceil(tol))
    drawn, states, forbid = [], [], None
    for bid, typ, x1, y1, x2, y2 in segs:
        if typ == "block":
            if not all(0 <= int(round(x)) < Ws and 0 <= int(round(y)) < Hs for x, y in ((x1, y1), (x2, y2))):
                states.append((bid, "outside", x1, y1, x2, y2))
                continue
            if forbid is None:
                forbid = np.zeros((Hs, Ws), np.uint8)
            margin = max(2 * bw, BLOCK_MARGIN_MM * ppm)
            cv2.line(forbid, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1,
                     thickness=int(round(bw + 2 * margin)))
            states.append((bid, "ok", x1, y1, x2, y2))
            continue
        ends = []
        for x, y in ((x1, y1), (x2, y2)):
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < Ws and 0 <= yi < Hs):
                ends = None
                break
            if opening[yi, xi] == 0:
                ends.append((xi, yi))
                continue
            wx0, wy0 = max(0, xi - r), max(0, yi - r)
            ys, xs = np.nonzero(opening[wy0:yi + r + 1, wx0:xi + r + 1] == 0)
            d2 = (xs + wx0 - xi) ** 2 + (ys + wy0 - yi) ** 2
            if len(d2) == 0 or d2.min() > tol * tol:
                ends.append(None)
            else:
                k = int(np.argmin(d2))
                ends.append((int(xs[k] + wx0), int(ys[k] + wy0)))
        if ends is None:
            states.append((bid, "outside", x1, y1, x2, y2))
            continue
        if None in ends:
            states.append((bid, "void", x1, y1, x2, y2))
            continue
        (ax, ay), (bx, by) = ends
        # does the bridge cross an opening? (window around the segment)
        m = bw + 2
        wx0, wy0 = max(0, min(ax, bx) - m), max(0, min(ay, by) - m)
        wx1, wy1 = min(Ws, max(ax, bx) + m + 1), min(Hs, max(ay, by) + m + 1)
        band = np.zeros((wy1 - wy0, wx1 - wx0), np.uint8)
        cv2.line(band, (ax - wx0, ay - wy0), (bx - wx0, by - wy0), 1, thickness=bw)
        if not (band.astype(bool) & (opening[wy0:wy1, wx0:wx1] > 0)).any():
            states.append((bid, "useless", ax, ay, bx, by))
            continue
        cv2.line(opening, (ax, ay), (bx, by), 0, thickness=bw, lineType=cv2.LINE_8)
        drawn.append((ax, ay, bx, by))
        states.append((bid, "ok", ax, ay, bx, by))
    return drawn, states, (forbid > 0 if forbid is not None else None)


def late_manual(opening: np.ndarray, pre: np.ndarray | None, held: tuple, segs: list[tuple],
                p: Params, early: list = ()) -> tuple[tuple, list, list]:
    """After the automatic bridges (`held`, from hold_material): takes off the automatic bridges
    crossed by the removed bridges of type "lateblock" (the opening `pre`, as before the automatic
    bridges, is put back there; the other bridges are untouched), then cuts the manual bridges of
    type "late". `early`: the manual bridges cut before the automatic ones (supports too).
    Modifies `opening` in place; it is then final. Returns (held without the bridges taken off,
    with a sixth item: the loose pieces, see loose_pieces; manual bridges drawn, states)."""
    bridges, n_isl, n_short, n_struct, n_weak = held
    states = []
    blocks = [sg for sg in segs if sg[1] == "lateblock"]
    if blocks and pre is not None:
        Hs, Ws = opening.shape
        bw = max(1, int(round(p.bridge_width_mm * p.px_per_mm)))
        gone = set()
        for bid, _t, x1, y1, x2, y2 in blocks:
            if not all(0 <= int(round(x)) < Ws and 0 <= int(round(y)) < Hs for x, y in ((x1, y1), (x2, y2))):
                states.append((bid, "outside", x1, y1, x2, y2))
                continue
            # the automatic bridge(s) with both ends near the removed one's (either way round): the
            # same bridge, give or take the rounding of the stored ends, not a neighbour
            tol = max(2.0, bw)

            def same(a0, a1, b0, b1):
                d1 = max(math.hypot(a0 - x1, a1 - y1), math.hypot(b0 - x2, b1 - y2))
                d2 = max(math.hypot(a0 - x2, a1 - y2), math.hypot(b0 - x1, b1 - y1))
                return min(d1, d2) <= tol
            hit = [k for k, br in enumerate(bridges) if same(*br[:4])]
            gone.update(hit)
            states.append((bid, "ok" if hit else "useless", x1, y1, x2, y2))
        if gone:
            first_struct = len(bridges) - n_struct      # structural bridges come last
            m = np.zeros((Hs, Ws), np.uint8)
            for k in gone:
                _draw_seg(m, bridges[k], 1, bw)
            opening[(m > 0) & (pre > 0)] = 255
            kept = [br for k, br in enumerate(bridges) if k not in gone]
            for br in kept:                           # bridges sharing pixels with a removed one
                _draw_seg(opening, br, 0, bw)
            n_struct -= sum(1 for k in gone if k >= first_struct)
            bridges = kept
    drawn, st2, _ = apply_manual_bridges(opening, segs, p, late=True)
    if drawn and n_weak:                 # weak spots a late manual bridge now holds
        n_weak = _still_weak(opening, list(early) + bridges + drawn, n_weak, p)
    return (bridges, n_isl, n_short, n_struct, n_weak, loose_pieces(opening, p)), drawn, states + st2


LOOSE_MIN_MM2 = 0.25       # smaller bits of material are not counted as loose pieces


def loose_pieces(opening: np.ndarray, p: Params) -> int:
    """Pieces of material (at least LOOSE_MIN_MM2) joined to the frame by nothing in the final
    opening: they fall once cut. Whatever left them (an automatic bridge removed by hand with
    "keep the other bridges", an island with no allowed place for a bridge): a last check of the
    stencil. 0 when the automatic or the island bridges are off (or paused): the islands are then
    loose on purpose."""
    if not p.bridges or not p.island_bridges:
        return 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((opening == 0).astype(np.uint8), connectivity=4)
    if n <= 2:
        return 0
    big = st[:, cv2.CC_STAT_AREA] >= LOOSE_MIN_MM2 * p.px_per_mm ** 2
    big[0] = False
    big[_frame_label(lab, st)] = False
    return int(big.sum())


def _still_weak(opening: np.ndarray, bridges: list, weak: list, p: Params) -> list:
    """Weak spots [(x, y, radius)] where the material is still as mobile as the reference piece
    (as on the support map) once the bridges cut in `opening` (`bridges` among them) hold it."""
    mob = mech.mobility((opening == 0).astype(np.uint8), p, list(bridges))
    h, w = mob.idx.shape
    out = []
    for wk in weak:
        cx, cy, r = wk[0] / mob.f, wk[1] / mob.f, max(1.0, wk[2] / mob.f)
        x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        m = mob.cells[y0:y1, x0:x1] & ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r)
        if m.any() and float(mob.idx[y0:y1, x0:x1][m].max()) >= 1.0:
            out.append(wk)
    return out


def needs_pre(segs: list[tuple]) -> bool:
    """Is a copy of the opening before the automatic bridges needed (see late_manual)?"""
    return any(sg[1] == "lateblock" for sg in segs)


class ManualBridges:
    """Manual bridges of one computation: which layer gets each one, and their states."""

    def __init__(self, p: Params, src_map, img_off: tuple, img_size: tuple):
        self.p = p
        self.bridges = parse_manual_bridges(p.manual_bridges) if src_map is not None else []
        self.src_map, self.img_off, self.img_size = src_map, img_off, img_size
        self.states: dict = {}
        self.layer_of: dict = {}

    def assign(self, kind: str, refs: list[tuple]) -> dict[int, list[dict]]:
        """{layer index: [bridges]} for the layers `refs` [(index, ref)] of one kind."""
        return assign_manual([b for b in self.bridges if b["kind"] == kind], [(i, kind, r) for i, r in refs])

    def apply(self, opening: np.ndarray, index: int, bridges: list[dict], late: bool = False) -> tuple:
        """(bridges drawn, mask of the removed automatic bridges or None); `late`: the bridges cut
        after the automatic ones"""
        drawn, states, forbid = apply_manual_bridges(opening, self.segments(bridges), self.p, late)
        self.record(index, states)
        return drawn, forbid

    def late(self, opening: np.ndarray, pre, index: int, bridges: list[dict], held: tuple,
             early: list = ()) -> tuple:
        """See late_manual: (held, manual bridges drawn); `early`: manual bridges drawn by `apply`."""
        held, drawn, states = late_manual(opening, pre, held, self.segments(bridges), self.p, early)
        self.record(index, states)
        return held, drawn

    def segments(self, bridges: list[dict]) -> list[tuple]:
        if not bridges:
            return []
        return manual_segments(bridges, self.src_map, self.img_off, self.img_size)

    def record(self, index: int, states: list) -> None:
        for bid, *st in states:
            self.states[bid] = tuple(st)
            self.layer_of[bid] = index

    def report(self) -> tuple:
        return tuple(manual_report(self.bridges, self.states, self.layer_of, self.p.px_per_mm))


def manual_report(bridges: list[dict], states: dict, layer_of: dict, ppm: float) -> list[dict]:
    """State of every manual bridge for the interface: {id, layer (index or None), state,
    seg (sheet mm, ends as used / as drawn)}. `states`: {id: (state, x1, y1, x2, y2) pixels};
    `layer_of`: {id: layer index}; a bridge of no layer gets the state "layer"."""
    out = []
    for b in bridges:
        st = states.get(b["id"])
        late = {"after": True} if b.get("after") else {}
        if st is None:
            out.append({"id": b["id"], "type": b.get("type", "bridge"), **late, "layer": None, "state": "layer", "seg": None})
        else:
            out.append({"id": b["id"], "type": b.get("type", "bridge"), **late, "layer": layer_of.get(b["id"]),
                        "state": st[0], "seg": [round(v / ppm, 2) for v in st[1:]]})
    return out


# --------------------------------------------------------------------------
# 5. Vectorisation
# --------------------------------------------------------------------------

def vectorize(opening: np.ndarray, p: Params) -> list[np.ndarray]:
    """Closed outlines in mm (list of Nx2 arrays)."""
    check_cancel()
    ppm = p.px_per_mm
    cnts, _ = cv2.findContours(opening, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    sigma = max(0.8, 0.2 * ppm)
    eps = max(0.3, p.tolerance_mm * ppm)
    field = None
    out = []
    for c in cnts:
        if len(c) < 6:
            continue
        if field is None:
            field = _edge_field(opening)
        pts = _subpixel_edge(c[:, 0, :].astype(np.float32), *field)
        pts = _smooth_closed(pts, sigma)
        approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, True)[:, 0, :]
        if len(approx) < 3:
            continue
        out.append((approx + 0.5) / ppm)
    return out


EDGE_SIGMA_PX = 0.7     # blur of the opening mask whose 0.5 level gives the sub-pixel outline


def _edge_field(opening: np.ndarray) -> tuple:
    """Opening mask blurred (0..1) and its gradient, for _subpixel_edge."""
    f = cv2.GaussianBlur((opening > 0).astype(np.float32), (0, 0), EDGE_SIGMA_PX)
    return f, cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)


_REMAP_ROWS = 16384        # points sampled per cv2.remap call (its maps must stay under 32767 rows)


def _subpixel_edge(pts: np.ndarray, f: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Outline points moved onto the edge of the pixels. `findContours` gives the centres of the
    opening's border pixels, half a pixel inside the edge (and on a staircase): the openings came out
    ~1 px narrower than computed. Each point moves along the normal (gradient of the blurred mask)
    to where the blurred mask crosses 0.5; where there is none (strand 1 px wide, no clear normal),
    it moves half a pixel, or stays when the normal is undefined."""
    def sx(img, x, y):
        # one map row per point: OpenCV refuses maps of SHRT_MAX (32767) rows or more (a long
        # outline, e.g. zone limits of the line style), so long outlines are sampled in slices
        # (each point is interpolated on its own: same values)
        return np.concatenate([cv2.remap(img, x[i:i + _REMAP_ROWS], y[i:i + _REMAP_ROWS], cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                               for i in range(0, max(1, len(x)), _REMAP_ROWS)])
    x, y = pts[:, :1].copy(), pts[:, 1:].copy()
    nx, ny = -sx(gx, x, y), -sx(gy, x, y)              # outwards: the mask decreases
    n = np.hypot(nx, ny)
    ok = n > 1e-3
    nx, ny = np.where(ok, nx / np.maximum(n, 1e-6), 0), np.where(ok, ny / np.maximum(n, 1e-6), 0)
    step = 0.125
    ts = np.arange(-1.0, 1.5 + step / 2, step, dtype=np.float32)[None, :]
    v = sx(f, (x + ts * nx).astype(np.float32), (y + ts * ny).astype(np.float32))
    a, b = v[:, :-1], v[:, 1:]
    cross = (a >= 0.5) & (b < 0.5)
    tc = ts[:, :-1] + step * np.clip((a - 0.5) / np.maximum(a - b, 1e-6), 0, 1)
    tc = np.where(cross, tc, np.inf)
    k = np.argmin(np.abs(tc - 0.5), axis=1)
    t = tc[np.arange(len(pts)), k]
    t = np.where(np.isfinite(t), t, 0.5)
    t = np.where(ok[:, 0], t, 0.0)[:, None]
    return np.concatenate([x + t * nx, y + t * ny], axis=1).astype(np.float32)


def _smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    n = len(pts)
    r = int(min(3 * sigma, (n - 1) // 2))
    if r < 1:
        return pts
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    ext = np.concatenate([pts[-r:], pts, pts[:r]])
    xs = np.convolve(ext[:, 0], k, mode="valid")
    ys = np.convolve(ext[:, 1], k, mode="valid")
    return np.stack([xs, ys], axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

@dataclass
class Layer:
    index: int               # 1..n (spraying order)
    color: np.ndarray        # BGR
    target: np.ndarray       # target mask (image area)
    opening: np.ndarray      # final opening mask (whole sheet)
    lost: np.ndarray         # details lost to the constraints (image area)
    bridges: list
    paths: list              # outlines in mm (sheet coordinates)
    islands: int = 0         # number of islands connected by bridges
    short_islands: int = 0   # islands that could not get the requested minimum of bridges
    struct_bridges: int = 0  # structural bridges (included in `bridges`), see add_struct_bridges
    weak_spots: int = 0      # parts held from one side only that got no structural bridge
    weak_points: tuple = ()  # where they are: (x, y, radius) in sheet mm
    loose_pieces: int = 0    # pieces of material joined to the frame by nothing (see loose_pieces)
    kind: str = "color"    # "color" (flat colour), "outline" (key-detail outlines) or "primer" (index 0, see primer_layer)
    merged: np.ndarray | None = None   # areas changed by merges instead of bridges (whole sheet)
    n_merged: int = 0        # number of merges (closed channels + removed islands)
    tone: int | None = None  # index of the tone it paints in prepared.palette (colour layers)
    sources: tuple = ()      # line stencils of the "line" style: details:<group> | silhouette | zones | tone<n>
    group: str = ""          # outline stencil: key of its outline layer (A, B...)
    manual_bridges: int = 0  # manual bridges drawn (included in `bridges`), see apply_manual_bridges
    # opening pixels the bridges (manual and automatic) cut (whole sheet, bool), so that
    # opening_without_bridges puts back exactly those; None in results saved before it existed
    bridge_cut: np.ndarray | None = None
    # stencil cut into pieces (split.LayerSplit): seams of this layer, made for one plan and one
    # opening (kept while both stay the same); None = not computed
    split: object = None
    # Layer cut into several stencils (Params.layer_parts, see parts.py): one Layer per stencil
    # (`part` 1, 2...: stencil "3.1", "3.2"...), None = a single stencil. The layer itself then
    # stands for the paint: its opening is their union, its bridges and paths theirs (see `stencils`)
    parts: list | None = None
    part: int = 0            # stencil of its layer (1..), 0 = the layer itself
    part_report: dict | None = None   # how the layer was shared (parts.split_layer)


@dataclass
class Result:
    params: Params
    prepared: Prepared
    layers: list
    support_color: np.ndarray    # BGR
    support_label: int | None    # tone left to the support (no stencil)
    sheet_mm: tuple              # (width, height) of the stencil sheet
    support_mm: tuple
    image_mm: tuple
    support_px: tuple            # (width, height)
    img_off_px: tuple            # (x, y) of the image in the sheet
    sup_off_px: tuple = (0, 0)   # (x, y) of the support's top-left corner in the sheet (may be < 0)
    # ((x0, y0, x1, y1) part of the source used, (width, height) of the source): set by app.compute,
    # to place what is drawn on the source (seam guides); () in results saved before it existed
    src_map: tuple = ()
    sheet_rect_mm: tuple = (0.0, 0.0, 0.0, 0.0)  # sheet in support coordinates (x0, y0, x1, y1)
    detect_sim: np.ndarray | None = None  # simulated render the key-detail search compared against
    lines_added: int = 0         # key-detail lines merged into the colour layers
    zone_lines: dict = field(default_factory=dict)   # whole lines: {zone id: (lines kept, lines detected)}
    detect_painted: np.ndarray | None = None  # layer painting each pixel before the lines were merged
    detect_sim_pre: np.ndarray | None = None  # same render without the layer effects (None = no effect)
    manual: tuple = ()           # state of each manual bridge (see manual_report)

    @property
    def sup_off_mm(self) -> tuple:
        return (-self.sheet_rect_mm[0], -self.sheet_rect_mm[1])


def _lab(bgr: np.ndarray) -> np.ndarray:
    arr = np.asarray(bgr, np.float32).reshape(1, -1, 3) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def merge_line_islands(opening: np.ndarray, p: Params, color, support) -> tuple[np.ndarray, int]:
    """"Merge instead of bridges" for a line stencil (lines-only style, separate outline stencil):
    small islands enclosed by lines are painted (opened) instead of being held by bridges; the
    lines themselves are never closed (no channel merge across a line). Same cost and scale as the
    colour layers. Modifies `opening` in place; returns (mask of the changed areas, number of merges)."""
    de = float(np.linalg.norm(_lab(np.asarray(color, np.uint8)) - _lab(np.asarray(support, np.uint8))))
    return merge_zones(opening, replace(p, merge_line_islands=True), None,
                       float(np.clip(de / 40.0, 0.15, 1.0)), opening > 0)


def colors_only(p: Params) -> bool:
    """True when the layer paints (`layer_colors`) do not change the cut: flat-colour or halftone
    style (the screen follows the tones measured on the image, not the paints), no merge (weighted
    by the colour difference), no key-detail search (made against the simulated render of the
    paints), no silhouette limited to weak edges (same). A change of paint alone can then reuse the
    geometry of the previous result (see `recolor`)."""
    merges = p.merge_amount > 0 and (p.merge_channels or p.merge_islands)
    return (p.stencil_style != "line" and not merges and not p.outline
            and not (p.outline_subject and p.outline_subject_weak))


def recolor(res: "Result", p: Params) -> "Result":
    """Previous result with the paints of `p.layer_colors` and `p.primer_color` (same openings, bridges and paths):
    only valid when `colors_only(p)` and nothing but `layer_colors` changed."""
    paints = parse_layer_colors(p.layer_colors)

    def paint(L, color):             # a layer cut into several stencils: theirs too
        return replace(L, color=color, parts=[replace(P, color=color) for P in L.parts] if L.parts else None)
    layers = [paint(L, hex_to_bgr(p.primer_color)) if L.kind == "primer"
              else L if L.kind == "outline" or L.tone is None
              else paint(L, paints.get(L.index, res.prepared.palette[L.tone]))
              for L in res.layers]
    return replace(res, params=p, layers=layers)


def job_params(p: Params) -> Params:
    """Settings of the colour layer jobs: in the halftone style, no channel merge (the dots are
    narrow openings it would close)."""
    return replace(p, merge_channels=False) if p.stencil_style == "halftone" else p


def layer_job(job):
    """Merges + manual bridges + bridges + vectorisation of one layer (module-level function: can
    run in another process). `protect`: areas no merge may change (lines added to the layer);
    `weight`: see merge_zones; `manual`: manual bridges of the layer (see apply_manual_bridges);
    an eighth item, the screen bridges of a halftone layer (see cut_screen_bridges), first of
    its automatic bridges; a ninth, (stencils, seam mm, overlap mm) of a layer cut into several
    stencils (see _parts_job), its result then has a ninth item.
    The manual bridges come after the merges: they only strengthen the stencil (retouched like the
    automatic ones), so what the layer paints once its bridges are retouched (its opening after the
    merges) never depends on them, nor do the outline stencils, the primer or the other layers."""
    opening, hidden, p, weight, protect, manual, others, *more = job
    screen = more[0] if more else None
    share = more[1] if len(more) > 1 else None
    if p.stencil_style != "halftone":       # (a screen keeps its small islands of material on purpose)
        fill_specks(opening, p)             # specks left by the stacking: painted, never bridged
    merged, n_merged = merge_zones(opening, p, hidden, weight, protect, others)
    s = opening.copy()                      # what the layer paints once its bridges are retouched
    if share:
        from . import parts as partsmod
        n, seam, ov, relaxed, extra = (*share, False, 0.0)[:5]
        split = partsmod.split_layer(opening, p, n, seam, ov, relaxed=relaxed)
        if split is not None:
            return _parts_job(s, split, hidden, p, manual, merged, n_merged)
        if relaxed:                         # stays one stencil: its material limits after all
            opening[:] = strict_again(opening, p, extra)
            s = opening.copy()
    manual = [sg[:6] for sg in manual]      # the stencil a bridge was drawn on: one stencil here
    m_drawn, m_states, forbid = apply_manual_bridges(opening, manual, p)
    pre = opening.copy() if needs_pre(manual) else None
    sc = cut_screen_bridges(opening, screen, p, forbid)
    held = hold_material(opening, p, hidden, forbid, m_drawn + sc)
    if sc:                                  # first of the automatic bridges (structural ones last)
        held = (sc + held[0], *held[1:])
    held, l_drawn, l_states = late_manual(opening, pre, held, manual, p, m_drawn)   # automatic bridges kept
    return (opening, held, vectorize(opening, p), merged, n_merged, (m_drawn + l_drawn, m_states + l_states),
            _bridge_cut(s, opening))


_STATE_RANK = {"ok": 0, "useless": 1, "void": 2, "outside": 3}


def _parts_job(s: np.ndarray, split: tuple, hidden: np.ndarray | None, p: Params, manual: list,
               merged, n_merged: int) -> tuple:
    """layer_job of a layer cut into several stencils: each stencil (`split`, see
    parts.split_layer) gets its manual bridges (those drawn on it, and those drawn on the whole layer),
    bridges (preferably where another stencil of the layer paints: invisible there) and paths. The
    layer's own result is their union (opening, bridges, paths; the opening pixels no stencil paints
    any more are its `bridge_cut`), with a ninth item: ([(opening, held, paths, (manual bridges
    drawn, states), bridge_cut)] of each stencil, report of the split)."""
    shares, report = split
    paints = [m > 0 for m in shares]

    def stencil(k, m):
        check_cancel()
        others = np.logical_or.reduce([x for j, x in enumerate(paints) if j != k])
        hid = others if hidden is None else (hidden | others)
        segs = [sg[:6] for sg in manual if len(sg) < 7 or sg[6] == k + 1]
        o = m.copy()
        m_drawn, m_states, forbid = apply_manual_bridges(o, segs, p)
        pre = o.copy() if needs_pre(segs) else None
        held = hold_material(o, p, hid, forbid, m_drawn)
        held, l_drawn, l_states = late_manual(o, pre, held, segs, p, m_drawn)
        return o, held, vectorize(o, p), (m_drawn + l_drawn, m_states + l_states), _bridge_cut(m, o)
    if PARALLEL == "none" or len(shares) < 2:
        out = [stencil(k, m) for k, m in enumerate(shares)]
    else:
        # the stencils in parallel (their structural bridges: mostly the factorisations, which
        # release the GIL); own threads, not run_threads' pool (this runs inside a layer job)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(shares), thread_name_prefix="stencil") as ex:
            futures = [ex.submit(contextvars.copy_context().run, stencil, k, m) for k, m in enumerate(shares)]
            out = [f.result() for f in futures]
    union = np.zeros_like(s)
    for o, *_ in out:
        union |= o
    held = ([b for _, h, *_r in out for b in h[0]], sum(h[1] for _, h, *_r in out),
            sum(h[2] for _, h, *_r in out), sum(h[3] for _, h, *_r in out),
            [w for _, h, *_r in out for w in h[4]], sum(h[5] for _, h, *_r in out))
    drawn = [b for *_a, (d, _st), _c in out for b in d]
    states: dict = {}                       # a bridge applied to several stencils: its best state
    for *_a, (_d, st), _c in out:
        for t in st:
            if t[0] not in states or _STATE_RANK.get(t[1], 9) < _STATE_RANK.get(states[t[0]][1], 9):
                states[t[0]] = t
    paths = [pts for _o, _h, pa, *_r in out for pts in pa]
    return (union, held, paths, merged, n_merged, (drawn, list(states.values())), _bridge_cut(s, union),
            (out, report))


def struct_off(p: Params) -> set:
    """Numbers of the stencils without structural bridges (Params.layer_struct_off)."""
    return {int(t) for t in re.split(r"[;,\s]+", p.layer_struct_off or "") if t.strip().isdigit()}


def layer_params(p: Params, n: int) -> Params:
    """Settings of the bridges of the stencil numbered `n` (its card; 0 the primer): without
    structural bridges when it is in Params.layer_struct_off."""
    return replace(p, struct_bridges=False) if p.struct_bridges and n in struct_off(p) else p


def layer_shares(p: Params) -> dict:
    """{layer number: (stencils, seam mm, overlap mm, relaxed)} of the colour layers cut into several stencils
    (Params.layer_parts); only in the flat-colour style."""
    if p.stencil_style != "fill" or not p.layer_parts:
        return {}
    from . import parts as partsmod
    return partsmod.parse_layer_parts(p.layer_parts)


def part_layers(L: "Layer", out: list, p: Params) -> list:
    """The stencils of the layer `L` cut into several (results of _parts_job): one Layer each, its
    paint, tone, target and lost details those of the layer (its merges shown on the layer only)."""
    parts = []
    for k, (o, (bridges, n_isl, n_short, n_struct, n_weak, n_loose), paths, (drawn, _st), cut) in enumerate(out):
        parts.append(replace(L, opening=o, bridges=list(drawn) + bridges, paths=paths, islands=n_isl,
                             short_islands=n_short, struct_bridges=n_struct, weak_spots=len(n_weak),
                             loose_pieces=n_loose,
                             weak_points=_weak_mm(n_weak, p), n_merged=0, manual_bridges=len(drawn),
                             bridge_cut=cut, split=None, parts=None, part=k + 1, part_report=None))
    return parts


def stencils(res: "Result") -> list:
    """The stencils to cut, in spraying order: the layers, a layer cut into several stencils
    replaced by them (Layer.parts). What a layer paints stays with `res.layers`."""
    out = []
    for L in res.layers:
        out.extend(L.parts if getattr(L, "parts", None) else [L])
    return out


def stencil_name(L: "Layer") -> str:
    """Number of a stencil: "3", or "3.1" for the first stencil of layer 3 cut into several."""
    part = getattr(L, "part", 0)
    return f"{L.index}.{part}" if part else str(L.index)


def _bridge_cut(before: np.ndarray, opening: np.ndarray) -> np.ndarray | None:
    """Layer.bridge_cut: the opening pixels of `before` (the opening after the merges, before any
    bridge) that the bridges made material in `opening`, None = none."""
    cut = (before > 0) & (opening == 0)
    return cut if cut.any() else None


# --------------------------------------------------------------------------
# Halftone style: the colour layers render the continuous tones of the image with a screen
# --------------------------------------------------------------------------
# Each pixel of the image is placed, by its lightness, on the chain of the tones sprayed one over
# the other (what shows before the first layer, then the tone of each layer, light to dark): between
# tone k-1 and tone k, layer k covers the share t of the surface with its dots, over layer k-1 (flat
# there). The hue counts through the tone zones only (which tone a pixel is near).
# A stencil keeps a strip of material between two dots, so a screen cannot cover more than
# `cmax`; beyond half the way from it to 1, the layer is cut flat, and the coverage bends towards
# `cmax` before (halftone_knee) so that the darkest screened tones keep a gradient. Below the
# smallest dot that can be cut, the dots are thinned out (ordered dithering) instead of shrinking.
# Below a given size the dots are spread out instead of shrinking (ordered dithering, `halftone_mod`).
# The edges of the dots and lines are dithered at the pixel: their sizes are right on average
# instead of moving by whole pixels (bands), and the cut outline follows the mean edge.

_BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16


def _bayer(n: int) -> np.ndarray:
    """Ordered dither thresholds of an n x n Bayer matrix (n a power of 2), in (0, 1)."""
    m = np.zeros((1, 1), np.int32)
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m.astype(np.float32) + 0.5) / (n * n)


_BAYER8 = _bayer(8)           # dots spread out by density: 64 levels
HALFTONE_MODS = ("size", "density", "both")
HALFTONE_MARGIN_PX = 1.5   # margin on the material limits: their opening / closing must not join or drop dots
HALFTONE_NARROW = 2.0      # largest / smallest size of the screen below which a warning advises a larger pitch
HALFTONE_NEVER_FLAT = 1.01 # coverage asked for "never flat": above any tone (t <= 1)


def halftone_limits(p: Params) -> dict:
    """Screen geometry allowed by the material: pitch (mm, enlarged when the material does not leave
    room for a dot and a strip), smallest and largest dot (Ø, side or line width, mm), the coverage
    they give (cmin, cdot), the largest coverage of the screen (cmax: the largest dots, or the
    lines they join into) and the coverage above which the layer is cut flat (cfull)."""
    ppm = p.px_per_mm
    margin = HALFTONE_MARGIN_PX / ppm
    # material left between two dots or lines: the one chosen, never less than the material's
    strip = max(p.halftone_gap_mm, p.min_strip_mm) + margin
    dmin = max(p.halftone_dmin_mm, p.min_opening_mm) + margin
    pitch = max(p.halftone_pitch_mm, dmin + strip + 0.1)
    dmax = pitch - strip
    shape = p.halftone_shape

    def cov(d):
        if shape == "round":
            return math.pi * d * d / (4 * pitch * pitch)
        if shape == "square":
            return (d / pitch) ** 2
        return d / pitch
    cmin, cdot = cov(dmin), cov(dmax)
    # below this size the dots are spread out (density) instead of shrinking: the smallest dot
    # (size), the largest (density: all the dots the same size) or half way (both)
    mod = p.halftone_mod if shape != "lines" else "size"
    dsw = {"size": dmin, "density": dmax, "both": (dmin + dmax) / 2}[mod]
    csw = cov(dsw)
    join = p.halftone_join and shape != "lines"
    cmax = dmax / pitch if join else cdot          # joined: lines as wide as the largest dot
    # continuous lines: from the thinnest to the widest, never flat; dots: flat beyond the share
    # chosen (100 % = never), else half way from the largest coverage of the screen to 1
    if shape == "lines" or p.halftone_flat_pct >= 100:
        cfull = HALFTONE_NEVER_FLAT if shape != "lines" else 1.0
    elif p.halftone_flat_pct > 0:
        cfull = p.halftone_flat_pct / 100.0
    else:
        cfull = (1 + cmax) / 2
    # a screen whose largest size is not at least twice its smallest one hardly shows any gradient:
    # advised pitch for a largest size three times the smallest (rounded up to 0.5 mm)
    advised = math.ceil((3 * dmin + strip) * 2) / 2
    return dict(pitch=pitch, requested=p.halftone_pitch_mm, dmin=dmin, dmax=dmax, strip=strip,
                cmin=cmin, cdot=cdot, cmax=cmax, cfull=cfull, join=join, dsw=dsw, csw=csw,
                narrow=dmax < HALFTONE_NARROW * dmin, advised=advised)


def _capsule_lut(w: float, pitch: float, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Round dots joining into lines: (coverage of the cell, length) of a capsule of width `w`
    stretched along u from a disc (length w) to a full line (length pitch + w), clipped to its cell."""
    lens = np.linspace(w, pitch + w, n)
    us = (np.arange(400) + 0.5) / 400 * pitch - pitch / 2
    covs = []
    for ln in lens:
        e = np.maximum(np.abs(us) - (ln - w) / 2, 0)
        h = np.sqrt(np.maximum((w / 2) ** 2 - e ** 2, 0))
        covs.append(float((2 * h).mean() / pitch))
    return np.array(covs), lens


def _halftone_dot(shape: str, c: np.ndarray, lim: dict) -> tuple[np.ndarray, np.ndarray]:
    """(width across the u direction, length along it) of the dot covering the share c of its cell
    (mm; width = length for a disc or a square). Past the largest dot, joined dots stretch along u
    into lines (`lim["join"]`), else they stay at the largest size."""
    pitch, dmax = lim["pitch"], lim["dmax"]
    if shape == "round":
        d = np.minimum(2 * pitch * np.sqrt(c / math.pi), dmax)
    else:
        d = np.minimum(pitch * np.sqrt(c), dmax)
    w, ln = d, d.copy()
    if lim["join"]:
        more = c > lim["cdot"]
        if more.any():
            if shape == "round":
                covs, lens = _capsule_lut(dmax, pitch)
                ln[more] = np.interp(c[more], covs, lens)
            else:                                   # rectangle: reaches the cell border at c = dmax / pitch
                ln[more] = np.minimum(c[more] * pitch * pitch / dmax, pitch * 1.001)
    return w, ln


def halftone_knee(c: np.ndarray, lim: dict) -> np.ndarray:
    """Coverage the screen gives for the coverage `c` asked: the same up to a knee, then rising
    more slowly to the largest coverage `cmax`, reached where the layer turns flat (`cfull`):
    the darkest screened tones keep a gradient instead of all ending at the largest size."""
    cmax, cfull = lim["cmax"], lim["cfull"]
    c0 = max(0.0, 2 * cmax - cfull)
    if cfull - c0 < 1e-6:
        return np.minimum(c, cmax)
    return np.where(c > c0, c0 + (np.minimum(c, cfull) - c0) * (cmax - c0) / (cfull - c0), c)


def halftone_chain(prep: Prepared, color_ids: list, sup: int | None,
                   support) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Lab of the chain, float L* 0..100: what shows before the first layer, i.e. the tone left to
    the support or else the support, then the tone of each colour layer; inside of the image (subject);
    L* of the prepared image). The tones are measured on the prepared image, the one the screen
    follows."""
    lab = cv2.cvtColor(prep.resized.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    inside = prep.fg if prep.fg is not None else np.ones(prep.labels.shape, bool)

    def mean(ci):
        z = (prep.labels == ci) & inside
        return lab[z].mean(axis=0) if z.any() else _lab(prep.palette[ci])[0]
    first = mean(sup) if sup is not None else _lab(support)[0]
    chain = np.array([first] + [mean(ci) for ci in color_ids], np.float32)
    return chain, inside, lab[..., 0].copy()


HALFTONE_RANGE_PCT = 1.0       # the ends of the chain reach the tones of the image but these extremes (%)
HALFTONE_NEUTRAL_C = 6.0       # hue guard: a tone with less chroma than this (grey, black) goes with any hue
HALFTONE_HUE_DEG = 45.0        # ... two chromatic tones farther apart in hue do not mix in a screen


def halftone_stretch(chainL: np.ndarray, L: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Ends of the chain moved out to the tones of the image (but the extreme `HALFTONE_RANGE_PCT` %):
    the last layer goes flat at the darkest tone only, instead of past the mean of the darkest tone
    zone. With a single stencil, the screen also starts at the lightest tone (a one-colour halftone
    of the whole image); with several, the light end stays the tone left to the support, so that the
    highlights of a light zone (skin) do not open onto the bare support."""
    out = chainL.copy()
    vals = L[inside] if inside.any() else L.ravel()
    lo, hi = np.percentile(vals, (HALFTONE_RANGE_PCT, 100 - HALFTONE_RANGE_PCT))
    if len(out) == 2 and out[0] > out[1]:         # one stencil, light support: from the lightest tone
        out[0] = max(out[0], hi)
    if len(out) > 1 and out[-1] < out[-2]:        # towards the darkest tone of the image
        out[-1] = min(out[-1], lo)
    return out


def halftone_compatible(chain: np.ndarray) -> np.ndarray:
    """ok[i, j]: a zone of tone i may be screened with tone j of the chain (hue guard): the neutral
    tones (little chroma) go with any tone, two chromatic tones go together when their hues are
    close. The first tone (tone left to the support) counts too: a skin zone does not open onto the
    bare support where it is nearly as light as a bluish background."""
    a, b = chain[:, 1], chain[:, 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    d = np.abs((hue[:, None] - hue[None, :] + 180) % 360 - 180)
    neutral = chroma < HALFTONE_NEUTRAL_C
    ok = (d <= HALFTONE_HUE_DEG) | neutral[:, None] | neutral[None, :]
    return ok


HALFTONE_OFF_ZONE = 0.5    # L*: a segment away from the pixel's own tone is taken only when nearer by this


def halftone_position(L: np.ndarray, k_of: np.ndarray, chain: np.ndarray,
                      ok: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Place of each pixel on the chain of tones, by its lightness: (segment 1..n, i.e. between tone
    k-1 and tone k, int8; position t along it, 0 = tone k-1 .. 1 = tone k, float32). `k_of`: chain
    index of the pixel's tone zone; the segments on either side of it are preferred, so that a chain
    that folds back in lightness (light paints on a dark support) is followed through the zones,
    while a gradient crossing the limit of two zones stays continuous (same segment on both sides).
    `ok` (see halftone_compatible): a pixel whose segment reaches a tone of another hue than its
    zone's is left at the tone of its zone instead (flat), so that no screen of a foreign colour
    shows over it."""
    H, W = L.shape
    best = np.full((H, W), np.inf, np.float32)
    seg = np.ones((H, W), np.int8)
    tt = np.zeros((H, W), np.float32)
    for k in range(1, len(chain)):
        check_cancel()
        a, b = float(chain[k - 1]), float(chain[k])
        if abs(a - b) < 1e-3:               # two tones of the same lightness: reached at once
            t = np.ones((H, W), np.float32)
        else:
            t = np.clip((a - L) / (a - b), 0, 1).astype(np.float32)
        cost = np.abs(L - (a + t * (b - a))) + np.where((k_of == k) | (k_of == k - 1), 0, HALFTONE_OFF_ZONE)
        upd = cost < best
        best[upd] = cost[upd]
        seg[upd] = k
        tt[upd] = t[upd]
    if ok is not None and not ok.all():
        si = seg.astype(np.intp)
        bad = ~(ok[k_of, si - 1] & ok[k_of, si])
        if bad.any():
            seg = np.where(bad, np.maximum(k_of, 1), seg).astype(np.int8)
            tt = np.where(bad, (k_of > 0).astype(np.float32), tt)
    return seg, tt


def halftone_masks(prep: Prepared, p: Params, color_ids: list, sup: int | None, support,
                   extra_area_mm2: float = 0.0, covered: dict | None = None,
                   bridges: dict | None = None) -> list:
    """Halftone style: the opening of each colour layer (image area, uint8 0/255), before the
    material cleaning of `effects.clean_after`. The screen is anchored to the support (the same grid
    for every layer). `covered`: filled with {layer position: line pixels left uncut because a
    darker line covers them} (lines, "covered"; see halftone_under_bridges). `bridges`: filled
    with {layer position: screen bridges [(x1, y1, x2, y2, width)] in image pixels}, cut by the
    layer job with the automatic bridges (see cut_screen_bridges).
    The layers are nested (see `cumulative`): under everything darker than its
    tone, a layer keeps its widest lines or largest dots, the darker layers painting theirs in their
    middle, or is flat (dots, `halftone_flat_under`)."""
    n = len(color_ids)
    if not n:
        return []
    ppm = p.px_per_mm
    H, W = prep.labels.shape
    lim = halftone_limits(p)
    pitch, dmin, dmax, strip = lim["pitch"], lim["dmin"], lim["dmax"], lim["strip"]
    cmin, cfull = lim["cmin"], lim["cfull"]
    chain, inside_img, L_img = halftone_chain(prep, color_ids, sup, support)
    shape = p.halftone_shape
    # tones at the scale of the screen: a plain blur, about the area of a cell (not zone by zone:
    # the limits of the tone zones would show as steps in the gradients)
    L = cv2.GaussianBlur(L_img, (0, 0), max(0.5, 0.35 * pitch * ppm))
    if shape != "lines":
        del L_img
    chainL = halftone_stretch(chain[:, 0], L, inside_img)
    del inside_img
    k_of = np.zeros(max(len(prep.palette), int(prep.labels.max()) + 1), np.int8)   # tone -> chain index
    for li, ci in enumerate(color_ids):
        k_of[ci] = li + 1
    k_of = k_of[prep.labels]
    # hue guard with several stencils only (one stencil screens the whole image in its colour)
    ok = halftone_compatible(chain) if p.halftone_hue_guard and not prep.gray and n > 1 else None
    seg, t = halftone_position(L, k_of, chainL, ok)
    del L
    # painted flat zones stay flat: the tone of their zone, without screen
    flat = prep.flat_zones.copy() if prep.flat_zones is not None else None
    for z in (prep.flat_forced_zones or {}).values():
        flat = z.copy() if flat is None else (flat | z)
    if flat is not None:
        seg = np.where(flat, np.maximum(k_of, 1), seg).astype(np.int8)
        t = np.where(flat, (k_of > 0).astype(np.float32), t)
    check_cancel()
    inside = prep.fg
    th = math.radians(p.halftone_angle)
    c, s = math.cos(th), math.sin(th)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    X = (xs + 0.5 + prep.off_px[0]) / ppm
    Y = (ys + 0.5 + prep.off_px[1]) / ppm
    del xs, ys
    u = X * c + Y * s
    v = -X * s + Y * c
    del X, Y
    # dots, several stencils, how the dots of the layers meet (`halftone_overlap`):
    #  overlap: the darker dots laid in the middle of the lighter ones;
    #  offset: no dot over another one: the grid of every other layer is shifted half a cell
    #    diagonally (its dots in the gaps of the previous one), the dots of two successive tones are
    #    laid side by side (the lighter ones shrink as the darker ones grow) and each dot shrinks to
    #    stay clear of the layers laid before it;
    #  darkest: same grid, a lighter dot that would touch a darker dot or flat part is left out
    #    whole (a dot hollowed by a darker one would leave an island of material); the layers are
    #    made from the darkest one.
    # Over a flat part (`halftone_flat_under`) the dots overlap on purpose: overlap only.
    # Lines: overlap (darker lines in the middle of the lighter ones), covered (the same, but a
    # lighter line is not cut where a darker one is as wide: same render, less cutting, a stronger
    # stencil) or darkest (the lighter line stops where the darker one starts: the line changes
    # colour along it); "offset" has no room between the lines (the strip of material), taken as
    # darkest. Dots: "covered" is taken as overlap.
    if n < 2:
        mode = "overlap"
    elif shape == "lines":
        mode = {"offset": "darkest"}.get(p.halftone_overlap, p.halftone_overlap)
    else:
        mode = p.halftone_overlap if not p.halftone_flat_under else "overlap"
        mode = "overlap" if mode == "covered" else mode
    no_overlap = mode == "offset"
    if no_overlap:                          # round dots only: joined lines would leave no gap
        lim = halftone_limits(replace(p, halftone_join=False))
        cmin, cfull = lim["cmin"], lim["cfull"]

    def grid(o: float = 0.0):
        """Cells of the screen shifted by `o` mm along u and v: (centre of each pixel's cell in image
        pixels x, y; dither threshold of the cell; distance to the centre along u, along v, mm)."""
        iu = np.floor((u - o) / pitch)
        iv = np.floor((v - o) / pitch)
        cu = (iu + 0.5) * pitch + o         # centre of the grid cell
        cv_ = (iv + 0.5) * pitch + o
        gx = np.clip(np.floor((cu * c - cv_ * s) * ppm - prep.off_px[0]), 0, W - 1).astype(np.int32)
        gy = np.clip(np.floor((cu * s + cv_ * c) * ppm - prep.off_px[1]), 0, H - 1).astype(np.int32)
        gb = _BAYER8[np.mod(iu, 8).astype(np.int8), np.mod(iv, 8).astype(np.int8)]
        return gx, gy, gb, np.abs(u - cu), np.abs(v - cv_)
    if shape == "lines":
        # continuous lines: the width is read on the centre line of each band, from the image
        # blurred a little (not zone by zone: no limit of the tone zones shows along a line), so
        # that it follows the image along the line and stays the same across it
        cu = (np.floor(u / pitch) + 0.5) * pitch
        mx = ((cu * c - v * s) * ppm - prep.off_px[0] - 0.5).astype(np.float32)
        my = ((cu * s + v * c) * ppm - prep.off_px[1] - 0.5).astype(np.float32)
        del cu
        Lc = cv2.remap(cv2.GaussianBlur(L_img, (0, 0), max(0.5, 0.25 * pitch * ppm)), mx, my,
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ix = np.clip(np.rint(mx), 0, W - 1).astype(np.int32)
        iy = np.clip(np.rint(my), 0, H - 1).astype(np.int32)
        del mx, my, L_img
        seg_c, t_c = halftone_position(Lc, k_of[iy, ix], chainL, ok)
        if flat is not None:
            fc = flat[iy, ix]
            seg_c = np.where(fc, np.maximum(k_of[iy, ix], 1), seg_c).astype(np.int8)
            t_c = np.where(fc, (k_of[iy, ix] > 0).astype(np.float32), t_c)
        del Lc, ix, iy
    del k_of
    # lines: au = distance to the centre line of the band
    px, py, bay, au, av = base = grid()
    # pixel dither of the edges: a pixel is opened in proportion to its share inside the shape, so
    # that the widths are right on average instead of moving by whole pixels (bands of equal width)
    edge_dither = 0.5 - _BAYER4[np.arange(H)[:, None] % 4, np.arange(W)[None, :] % 4]
    # dots: under the darker tones a layer is flat (`halftone_flat_under`: the darker dots on its
    # colour, the truest render) or keeps its largest dots, the darker ones in their middle
    under_flat = p.halftone_flat_under

    def flat_part(k: int) -> tuple:
        """(flat part of layer k, uint8 0/255; room left beside it for the screen, mm)."""
        if shape == "lines":
            # no flat part: under the darker tones the layer keeps its widest lines, the darker
            # layers paint theirs in their middle (lines with a darker core); painted flat zones
            # stay flat
            full = flat & (seg >= k) if flat is not None else np.zeros((H, W), bool)
        else:
            # flat in its own tones beyond the threshold (never at 100 %), and under the darker
            # tones when asked; painted flat zones stay flat
            full = (seg == k) & (t >= cfull)
            if under_flat:
                full |= seg > k
            if flat is not None:
                full |= flat & (seg >= k)
        if inside is not None:
            full &= inside
        full = clean_mask(mask255(full), p, extra_area_mm2)
        room = cv2.distanceTransform((full == 0).astype(np.uint8), cv2.DIST_L2, 5) / ppm - strip
        return full, room

    def line_geom(k: int) -> tuple:
        """Lines: (flat part of layer k; signed distance to the edge of its line, mm, without its
        bridges; "covered": the same for the line as it would be cut where a darker one covers
        it, else None)."""
        full, room = flat_part(k)
        # from the thinnest line (lightest tone of the layer) to the widest one (its tone)
        # under the darker tones: the widest line (darker ones in its middle), or none (darkest:
        # the whole width left to the darker line, a hollowed line would leave an island)
        cov = np.where(seg_c == k, t_c, np.where(seg_c > k, -1.0 if mode == "darkest" else 1.0, -1.0))
        sd_all = None
        if mode == "covered":
            # widest darker line at each point: the next layer at its width in its own tones,
            # every darker layer at its widest beyond them; this layer's line is at its widest
            # under the darker tones: left uncut where a darker one is as wide
            dark = np.where(seg_c == k + 1, dmin + (dmax - dmin) * t_c, np.where(seg_c > k + 1, dmax, 0))
            # covered: the rim of the light line left on each side of the darker one is not wider
            # than the margin chosen (the spray blurs it away)
            cover = dmax - 2 * p.halftone_cover_margin_mm - HALFTONE_COVER_TOL_MM
            gone = ((seg_c > k) & (dark >= cover)).astype(np.uint8)
            # the light line goes on under the ends of the darker one (the larger of the minimum
            # opening and strip), whose corners and ends the material limits round off
            # (halftone_clean): hidden there, it fills them (render checked identical)
            r = max(p.min_opening_mm, p.min_strip_mm) * ppm + HALFTONE_MARGIN_PX
            gone = cv2.erode(gone, disk(r)) > 0
            if bridge_dist is not None and under_br:
                # kept open under the bridges of the darker lines (and a little past them)
                for j in range(k + 1, n + 1):
                    gone &= bridge_dist(j) > bw / 2 + r / ppm
            # the line as it would be cut without it (for the bridges of the darker lines)
            full_w = np.minimum(np.where(cov >= 0, dmin + (dmax - dmin) * np.clip(cov, 0, 1), 0), 2 * room)
            sd_all = np.where(full_w >= dmin, full_w / 2 - au, -np.inf)
            del full_w, dark
            cov = np.where(gone, -1.0, cov)
            del gone
        if k == 1 and p.halftone_trim:
            # only where the bare support is not light enough: no line below the threshold,
            # the thinnest line at it
            tau = p.halftone_trim_pct / 100.0
            cov = np.where(seg_c == 1, np.where(t_c < tau, -1.0, (t_c - tau) / (1 - tau)), cov)
        size = np.where(cov >= 0, dmin + (dmax - dmin) * np.clip(cov, 0, 1), 0)
        size = np.minimum(size, 2 * room)           # tapers off before the flat part
        sd = np.where(size >= dmin, size / 2 - au, -np.inf)
        return full, sd, sd_all

    geo = {}                                # layer -> line_geom, made ahead for the bridges

    def geom(k: int) -> tuple:
        if k not in geo:
            geo[k] = line_geom(k)
        return geo[k]

    # lines: bridges across them (`halftone_bridges`), cut by the layer jobs with the automatic
    # bridges (see cut_screen_bridges). Each stretch of line actually cut (between
    # the edges of the image, flat parts, masked zones, light tones where the line stops) gets as
    # many bridges as it needs for no stretch of open line to be longer than `halftone_bridge_max_mm`,
    # spread evenly along it; shifted by half a period from one line to the next
    # (`halftone_bridge_stagger`) and by a share of it from one layer to the next (under a bridge of
    # a darker line, the lighter one stays open)
    bridge_dist = None
    screen_br = shape == "lines" and p.halftone_bridges
    # lines, "covered": the lighter line kept under the bridges of the darker ones (screen bridges on)
    under_br = p.halftone_under_bridges and screen_br
    if screen_br:
        bw = max(p.halftone_bridge_w_mm, p.min_strip_mm + HALFTONE_MARGIN_PX / ppm)
        lmax = max(p.halftone_bridge_max_mm, bw + dmin)
        band = np.floor(u / pitch)
        b0 = int(band.min())
        ib = (band - b0).astype(np.int32)
        nb = int(ib.max()) + 1
        del band
        along = v                           # position along the line (mm)
        hb = 1.0 / ppm                      # stretches found on bins of one pixel along the lines
        a0 = float(along.min())
        ia = np.floor((along - a0) / hb).astype(np.int32)
        nbins = int(ia.max()) + 1
        # a gap of a pixel or two (dithered edges) does not part two stretches; any wider gap of
        # material is an end of line, which the bridges keep away from
        gk = 3
        bdc, bcc = {}, {}                   # layer -> distance to its bridges, their middles
        limit_in = None if inside is None else np.where(inside, np.uint8(255), np.uint8(0))

        def bridge_centres(k: int) -> tuple:
            """Middles of the bridges of layer k: (position along the line, mm; band index - b0)."""
            if k in bcc:
                return bcc[k]
            op = geom(k)[1] * ppm + edge_dither >= 0
            if inside is not None:
                op &= inside
            # the line as it will be cut: cleaned like the layer (halftone_clean), which rubs off a
            # sliver of line left beside a masked zone (no stretch across it) and keeps a narrow neck
            # (one stretch on either side of it)
            op = halftone_clean(np.where(op, np.uint8(255), np.uint8(0)), p, limit_in) > 0
            occ = np.zeros((nb, nbins), np.uint8)
            occ[ib[op], ia[op]] = 1
            del op
            occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((1, gk), np.uint8))
            z = np.zeros((nb, nbins + 2), np.int8)
            z[:, 1:-1] = occ
            d = np.diff(z, axis=1)
            del z, occ
            row, s0 = np.nonzero(d == 1)
            _, e0 = np.nonzero(d == -1)     # same row order: the stretches pair up
            del d
            a = a0 + s0 * hb                # start of each stretch, its length (mm)
            ell = (e0 - s0) * hb
            # bridges at a fixed period: exactly lmax of open line between two of them; the rest of
            # the stretch goes to its two ends, whose open pieces are kept between lmax / 2 (from the
            # end to the middle of the bridge) and lmax: e1 + e2 + (m - 1) per = ell, each e within
            # [lmax / 2, lmax + bw / 2], a range of half a period, so one count m always fits
            per = lmax + bw
            e_lo, e_hi = lmax / 2, lmax + bw / 2
            m = np.maximum(np.ceil((ell - 2 * e_hi) / per - 1e-9) + 1, 1)
            e = (ell - (m - 1) * per) / 2       # both ends alike...
            # ... unless there is room to shift the bridges onto the screen's own grid of bridges:
            # shifted by a share of the period from one layer to the next and by half a period from
            # one line to the next (`halftone_bridge_stagger`), as far as both ends stay in range
            share = (k - 1) / n + (0.5 * np.mod(row + b0, 2) if p.halftone_bridge_stagger else 0)
            want = np.mod(share * per - (a + e) + per / 2, per) - per / 2
            slack = np.maximum(np.minimum(e - e_lo, e_hi - e), 0)
            first = a + e + np.clip(want, -slack, slack)
            cnt = np.where(ell > lmax, m, 0).astype(np.int64)
            ri = np.repeat(np.arange(len(a)), cnt)
            j = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            bcc[k] = (first[ri] + j * per, row[ri])
            return bcc[k]

        def bridge_dist(k: int) -> np.ndarray:
            """Distance (mm), along the line, to the middle of the nearest bridge of layer k (inf
            where its band has none)."""
            if k in bdc:
                return bdc[k]
            x, row = bridge_centres(k)
            if not len(x):
                bdc[k] = np.full((H, W), np.inf, np.float32)
                return bdc[k]
            # nearest bridge of each bin of its band, then the distance pixel by pixel
            span = (nbins + 2) * hb + 4 * (lmax + bw)
            key = row * span + (x - a0)
            o = np.argsort(key, kind="stable")
            key, x, row = key[o], x[o], row[o]
            rr = np.repeat(np.arange(nb), nbins)
            ck = rr * span + (np.tile(np.arange(nbins), nb) + 0.5) * hb
            i = np.searchsorted(key, ck)
            lo, hi = np.clip(i - 1, 0, len(key) - 1), np.clip(i, 0, len(key) - 1)
            dlo = np.where(row[lo] == rr, np.abs(key[lo] - ck), np.inf)
            dhi = np.where(row[hi] == rr, np.abs(key[hi] - ck), np.inf)
            near = np.where(dlo <= dhi, x[lo], x[hi])
            near = np.where(np.isfinite(np.minimum(dlo, dhi)), near, np.nan).astype(np.float32)
            del i, lo, hi, dlo, dhi, ck, rr
            dist = np.abs(along - near.reshape(nb, nbins)[ib, ia])
            bdc[k] = np.where(np.isnan(dist), np.float32(np.inf), dist).astype(np.float32)
            return bdc[k]

        def bridge_segments(k: int, sd: np.ndarray) -> list:
            """Screen bridges of layer k: [(x1, y1, x2, y2, width)] in image pixels, across the
            line, as long as the widest part of the line under the bridge (+ a pixel each side):
            they cut nothing else, a flat part beside the line keeps its edge."""
            x, row = bridge_centres(k)
            if not len(x):
                return []
            uc = (row + b0 + 0.5) * pitch
            half = np.zeros(len(x))
            for dv in (-bw / 2, 0.0, bw / 2):       # half width of the line (sd + au on its middle)
                vx = x + dv
                px_ = np.clip(np.rint((uc * c - vx * s) * ppm - prep.off_px[0] - 0.5), 0, W - 1).astype(np.int32)
                py_ = np.clip(np.rint((uc * s + vx * c) * ppm - prep.off_px[1] - 0.5), 0, H - 1).astype(np.int32)
                h_ = sd[py_, px_] + au[py_, px_]
                half = np.maximum(half, np.where(np.isfinite(h_), h_, 0))
            half = np.where(half > 0, half, dmax / 2) + 1.0 / ppm
            segs = []
            for xc, ucc, hw in zip(x, uc, half):
                ends = []
                for uu in (ucc - hw, ucc + hw):
                    ends += [round((uu * c - xc * s) * ppm - prep.off_px[0] - 0.5, 2),
                             round((uu * s + xc * c) * ppm - prep.off_px[1] - 0.5, 2)]
                segs.append((*ends, round(bw * ppm, 2)))
            return segs
    if not no_overlap:
        del u, v
    out = []
    for k in (range(n, 0, -1) if mode == "darkest" else range(1, n + 1)):
        check_cancel()
        line_all = None
        if shape == "lines":
            full, sd, sd_all = geom(k)
            if bridge_dist is not None:     # bridges across the line: cut by the layer job
                if bridges is not None:
                    bridges[k - 1] = bridge_segments(k, sd)
                bdc.pop(k, None)            # the lighter layers that need it are made
            geo.pop(k, None)
            if sd_all is not None:
                line_all = sd_all * ppm + edge_dither >= 0
            del sd_all
            cov = room = None
        else:
            full, room = flat_part(k)
            if no_overlap:                  # every other layer on the shifted grid
                px, py, bay, au, av = grid(pitch / 2) if k % 2 == 0 else base
            sc, tc = seg[py, px], t[py, px]
            if no_overlap:
                # side by side: between this tone and the next one, the dots of this layer shrink
                # as those of the next one grow in their gaps; beyond, none
                cov = np.where(sc == k, halftone_knee(tc, lim), np.where(sc == k + 1, lim["cdot"] * (1 - tc), 0))
            else:                           # under the darker tones: the largest dots
                cov = np.where(sc == k, halftone_knee(tc, lim), np.where((not under_flat) & (sc > k), lim["cmax"], 0))
            del sc, tc
            w, ln = _halftone_dot(shape, cov, lim)
            # spread out instead of shrinking (below the size where the density takes over)
            tiny = cov < lim["csw"]
            w = np.where(tiny, np.where(cov > lim["csw"] * bay, lim["dsw"], 0), w)
            ln = np.where(tiny, w, ln)
            # kept a strip away from the flat part: the dot shrinks to fit (half its length, or half
            # the diagonal of a rectangle, within the room around its centre)
            ext = ln if shape == "round" else np.hypot(ln, w)
            fit = room[py, px]
            clear = None
            if mode != "overlap" and out:   # ... and clear of the layers made before it
                prev = np.zeros((H, W), np.uint8)
                for m_prev in out:
                    prev |= m_prev
                clear = (cv2.distanceTransform((prev == 0).astype(np.uint8), cv2.DIST_L2, 5) / ppm)[py, px]
                clear -= HALFTONE_MARGIN_PX / ppm
                del prev
                if no_overlap:              # side by side: the dot shrinks to fit
                    fit = np.minimum(fit, clear)
            f = np.clip(2 * fit / np.maximum(ext, 1e-6), 0, 1)
            if mode == "darkest" and clear is not None:
                f = np.where(ext * f / 2 <= clear, f, 0)   # touching a darker one: left out whole
            del fit, clear
            w, ln = w * f, ln * f
            if shape == "round":
                e = np.maximum(au - (ln - w) / 2, 0)
                sd = w / 2 - np.sqrt(e * e + av * av)
            else:
                sd = np.minimum(ln / 2 - au, w / 2 - av)
            sd = np.where(w >= dmin, sd, -np.inf)
            del w, ln, ext, f, tiny
        dots = sd * ppm + edge_dither >= 0              # signed distance to the edge, in pixels
        if line_all is not None and covered is not None:
            left = line_all & ~dots
            if inside is not None:
                left &= inside
            if left.any():
                covered[k - 1] = left
        del cov, room, sd, line_all
        m = (full > 0) | dots
        if inside is not None:
            m &= inside
        out.append(mask255(m))
    return out[::-1] if mode == "darkest" else out


def halftone_under_bridges(covered: dict, layers: list, p: Params, box: tuple) -> dict:
    """Lines "covered": the pieces of the lighter lines left uncut (`covered` of halftone_masks)
    that go back under the bridges of the darker lines, which would otherwise show the bare support
    there instead of the lighter colour: {layer position: pieces (image area, bool)}. A piece goes
    on a little past the bridge under the darker line. `layers`: the colour layers, `box`: (x, y,
    width, height) of the image area in the sheet."""
    X0, Y0, W, H = box
    r = max(p.min_opening_mm, p.min_strip_mm) * p.px_per_mm + HALFTONE_MARGIN_PX
    out = {}
    for li, left in sorted(covered.items()):
        cut = None
        for L in layers[li + 1:]:
            if L.bridge_cut is not None:
                c = L.bridge_cut[Y0:Y0 + H, X0:X0 + W]
                cut = c.copy() if cut is None else (cut | c)
        if cut is None or not cut.any():
            continue
        piece = left & (cv2.dilate(cut.astype(np.uint8), disk(r)) > 0)
        if piece.any():
            out[li] = piece
    return out


def halftone_clean(mask: np.ndarray, p: Params, limit: np.ndarray | None) -> np.ndarray:
    """Material limits of a halftone layer (`effects.clean_after`, which keeps the small openings),
    with the dithered edge pixels it rubbed off put back: the opening and closing round them away,
    while the screen already keeps its sizes clear of the limits (`HALFTONE_MARGIN_PX`)."""
    c = fxmod.clean_after(mask, p, limit)
    c = c | (mask & cv2.dilate(c, np.ones((3, 3), np.uint8)))
    # what they put back may enclose a few pixels of material: filled (pieces of material too small
    # to hold, as in clean_after)
    amin = max(4, int(p.min_area_mm2 * p.px_per_mm ** 2))
    n, lab, st, _ = cv2.connectedComponentsWithStats(255 - c, connectivity=4)
    H, W = c.shape
    x, y, w, h, a = (st[:, i] for i in range(5))
    small = (a < amin) & (x > 0) & (y > 0) & (x + w < W) & (y + h < H)
    small[0] = False
    if small.any():
        c = np.where(small[lab], np.uint8(255), c)
    return c


# True: the first computation of the colour layers keeps its bridges when an exclusive outline
# stencil makes them computed twice (former behaviour: the outline stencil is then searched on the
# render with the bridges; about 1.5 s slower on a large sheet)
FIRST_PASS_BRIDGES = False


# Parallelism between layers: "thread" (default), "process" (separate processes), or "none" (serial)
PARALLEL = os.environ.get("OVERSPRAYLAB_PARALLEL", "thread")
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
        n = max(1, min(8, (os.cpu_count() or 2) - 1))
        _POOL = ProcessPoolExecutor(n) if PARALLEL == "process" else ThreadPoolExecutor(n)
    return _POOL


_THREADS = None


def _thread_pool():
    global _THREADS
    if _THREADS is None:
        from concurrent.futures import ThreadPoolExecutor
        _THREADS = ThreadPoolExecutor(max(2, min(8, (os.cpu_count() or 2) - 1)), thread_name_prefix="work")
    return _THREADS


def run_threads(funcs: list) -> list:
    """Runs independent functions in threads (OpenCV, numpy, onnxruntime and the PNG encoding
    release the GIL) and returns their results in order; serial with OVERSPRAYLAB_PARALLEL=none.
    Each thread sees the cancellation of the current computation. The functions must not call
    run_threads themselves (a full pool would wait on itself)."""
    if PARALLEL == "none" or len(funcs) < 2:
        return [f() for f in funcs]
    futures = [_thread_pool().submit(contextvars.copy_context().run, f) for f in funcs]
    return [f.result() for f in futures]


_INNER = None
_INNER_LOCK = threading.Lock()
BAND_ROWS = 96             # rows of a band (run_bands): small enough for its arrays to stay in the cache


def _inner_pool():
    global _INNER
    with _INNER_LOCK:
        if _INNER is None:
            from concurrent.futures import ThreadPoolExecutor
            _INNER = ThreadPoolExecutor(max(2, min(8, (os.cpu_count() or 2) - 1)), thread_name_prefix="inner")
    return _INNER


def run_inner(funcs: list) -> list:
    """run_threads for the small independent steps of one function (a layer each, a band of the
    sheet each): its own pool, so it may be called from anywhere, a run_threads function or a layer
    job included. The functions must not call run_inner themselves."""
    if PARALLEL == "none" or len(funcs) < 2:
        return [f() for f in funcs]
    futures = [_inner_pool().submit(contextvars.copy_context().run, f) for f in funcs]
    return [f.result() for f in futures]


def run_bands(func, h: int) -> None:
    """run_inner over the `h` rows of an image in bands: `func(rows)` (a slice) fills its rows of an
    array made by the caller. For steps that treat each pixel on its own."""
    run_inner([functools.partial(func, slice(a, min(a + BAND_ROWS, h))) for a in range(0, h, BAND_ROWS)])


# Results of the last layer jobs, by content of their inputs: a change that leaves a layer as it
# was (e.g. an effect of another layer) does not recompute its merges, bridges and paths.
_JOB_CACHE: dict = {}
_JOB_CACHE_MAX = 24
# fields with no influence on layer_job (or already reflected in its masks)
_JOB_KEY_SKIP = {"layer_colors", "layer_effects", "layer_parts", "layer_struct_off", "spray_mm", "manual_bridges",
                 "primer", "primer_color", "primer_inset_mm", "primer_lines"}


def _buffer(a: np.ndarray) -> memoryview:
    """Bytes of an array for a hash, without the copy of tobytes()."""
    return memoryview(np.ascontiguousarray(a)).cast("B")


def _job_key(job) -> bytes:
    import hashlib
    opening, hidden, p, weight, protect, manual, others, *more = job
    h = hashlib.blake2b(digest_size=20)
    for a in (opening, hidden, protect, others):
        if a is None:
            h.update(b"-")
        else:
            h.update(repr((a.shape, a.dtype.str)).encode())
            h.update(_buffer(a))
    h.update(repr((round(weight, 6), manual, more, [(f.name, getattr(p, f.name)) for f in fields(p)
                                      if f.name not in _JOB_KEY_SKIP])).encode())
    return h.digest()


def _run_jobs(jobs: list) -> list:
    if PARALLEL == "none" or len(jobs) < 2:
        return [layer_job(j) for j in jobs]
    try:
        pool = _pool()
        if PARALLEL == "process":      # a job already started in another process runs to its end
            futures = [pool.submit(layer_job, j) for j in jobs]
        else:                          # each thread sees the cancellation of this computation
            futures = [pool.submit(contextvars.copy_context().run, layer_job, j) for j in jobs]
        pending = set(futures)
        try:
            while pending:
                _, pending = wait_futures(pending, timeout=0.05)
                check_cancel()
        except Cancelled:
            for f in futures:
                f.cancel()
            raise
        return [f.result() for f in futures]
    except Exception:                  # pool unavailable (e.g. child process killed): serial
        return [layer_job(j) for j in jobs]


def run_layer_jobs(jobs: list) -> list:
    keys = run_inner([(lambda j=j: _job_key(j)) for j in jobs])     # (hashlib releases the GIL)
    todo = [i for i, k in enumerate(keys) if k not in _JOB_CACHE]
    done = _run_jobs([jobs[i] for i in todo])
    for i, r in zip(todo, done):
        _JOB_CACHE[keys[i]] = r
    out = [_JOB_CACHE[k] for k in keys]
    for k in keys:                     # most recently used last
        _JOB_CACHE[k] = _JOB_CACHE.pop(k)
    while len(_JOB_CACHE) > _JOB_CACHE_MAX:
        _JOB_CACHE.pop(next(iter(_JOB_CACHE)))
    return out


def build(prep: Prepared, p: Params, outline_region: np.ndarray | None = None,
          zone_regions: dict | None = None, src_map: tuple | None = None, keep: dict | None = None) -> Result:
    """`zone_regions`: {zone id: boolean mask (image area) limiting the key-detail search of the
    zone, or None = whole image}; without it, `outline_region` is the first zone's.
    `src_map`: ((x0, y0, x1, y1) part of the source image computed, (width, height) of the
    source), to place the manual bridges (None: manual bridges ignored).
    `keep`: filled with what `rebridge` needs to redo only the layers whose manual bridges change
    (left empty for the line style)."""
    labels = prep.labels
    H, W = labels.shape
    ppm = p.px_per_mm
    SW = int(round(p.support_w_mm * ppm))
    SH = int(round(p.support_h_mm * ppm))
    # Sheet in support coordinates (the visible part of the image is derived from the preparation)
    vis = (prep.off_px[0] / ppm, prep.off_px[1] / ppm, (prep.off_px[0] + W) / ppm, (prep.off_px[1] + H) / ppm)
    sx0, sy0, sx1, sy1 = sheet_rect(p, vis)
    ox, oy = int(round(-sx0 * ppm)), int(round(-sy0 * ppm))       # support in the sheet
    sheet_shape = (max(int(round((sy1 - sy0) * ppm)), oy + prep.off_px[1] + H + 1),
                   max(int(round((sx1 - sx0) * ppm)), ox + prep.off_px[0] + W + 1))
    X0, Y0 = ox + prep.off_px[0], oy + prep.off_px[1]
    support = hex_to_bgr(p.support_color)
    manual = ManualBridges(p, src_map, (X0, Y0), (W, H))

    n_colors = len(prep.palette)
    sup = None
    if getattr(prep, "picked", False):
        sup = prep.rest
    elif p.skip_support and n_colors > 1:
        d = np.linalg.norm(_lab(prep.palette) - _lab(support), axis=1)
        sup = int(np.argmin(d))
    color_ids = [i for i in range(n_colors) if i != sup]
    extra_area = p.detail_settings()[3]
    exempts = area_exempt(prep, p, color_ids)    # forced flat zones without the detail supplement

    def place(mask: np.ndarray) -> np.ndarray:
        full = np.zeros(sheet_shape, np.uint8)
        full[Y0:Y0 + H, X0:X0 + W] = mask
        return full

    # Lines: key-detail zones (`outline`) and/or silhouette (`outline_subject`), each can be on
    # without the other; each one goes to an outline layer or into the colour layers.
    entries, groups = outline_entries(p, prep, zone_regions, outline_region)
    _prefetch_lines(prep, p, entries, groups, support)

    targets, cleaned_all = [], []
    if p.stencil_style == "line":
        color_ids = []
    halftone = p.stencil_style == "halftone"
    pj = job_params(p)
    if halftone:
        # the screen is made within the material limits: cleaned without dropping the small openings
        ht_covered = {}                    # lines "covered": light lines left uncut, for the bridges
        ht_bridges = {}                    # lines: screen bridges of each layer (image pixels)
        targets = halftone_masks(prep, p, color_ids, sup, support, extra_area,
                                 ht_covered if p.halftone_under_bridges and p.halftone_bridges else None,
                                 ht_bridges)
        limit = None if prep.fg is None else mask255(prep.fg)
        cleaned_all = run_threads([(lambda t=t: halftone_clean(t, p, limit)) for t in targets])
    for li, ci in enumerate(color_ids if not halftone else []):
        if cumulative(p):
            t = np.isin(labels, color_ids[li:])
        else:
            t = labels == ci
        if prep.fg is not None:            # removed background: left as bare support
            t &= prep.fg
        targets.append(mask255(t))
    # layers cut into several stencils: cleaned relaxed (strips their stencils can hold)
    shares = layer_shares(p)
    relax = {li for li in range(len(color_ids)) if shares.get(li + 1, (0, 0, 0, False))[3]} if not halftone else set()
    if not halftone:
        # the layers are cleaned independently of each other: in parallel
        cleaned_all = run_threads([(lambda t=t, e=e, r=li in relax: clean_mask(t, p, extra_area, e, r))
                                   for li, (t, e) in enumerate(zip(targets, exempts))])
    if p.fill_gaps and not cumulative(p) and cleaned_all:   # cumulative: the layer below shows
        cleaned_all, targets = fill_gaps(cleaned_all, targets, labels, prep.palette, color_ids, p)

    # Effects of the layers (each layer its own stack), applied before lines, merges and bridges
    fx_all = fxmod.parse(p.layer_effects)  # also the outline stencils (numbered after the colour layers)
    fx = fx_all if color_ids else {}
    pre_fx = list(cleaned_all)            # without effects: what the "removed details" are compared to
    base_masks = list(cleaned_all)        # colour layers before their effects (key details "before effects")
    fx_under = {}                         # Overlap effect: under the next layers on purpose
    fx_given = {}                         # areas the effects removed, given to the layers around
    if fx:
        limit = None if prep.fg is None else mask255(prep.fg)
        cleaned_all = fxmod.apply_all(cleaned_all, fx, p, prep.resized, prep.off_px, limit,
                                      fxmod.options(p.layer_effects), fx_under, fx_given, prep.fx_areas, run_inner)
    excl = not cumulative(p)
    if excl:                              # each spot painted by one layer only (material limits)
        cleaned_all = exclusive_layers(cleaned_all, targets, p, extra_area, fx_under, exempts)
    if fx_given and p.fill_gaps:
        # the material limits dropped the parts too thin for the layer they were given to: shared
        # between the layers they touch, the layer an effect removed them from only as a last resort
        for refuse in (fx_given["lost"], None):
            cleaned_all, _ = fill_gaps(cleaned_all, targets, labels, prep.palette, color_ids, p,
                                       fx_given["zone"], refuse)

    paints = parse_layer_colors(p.layer_colors)
    colors = [paints.get(li + 1, prep.palette[ci]) for li, ci in enumerate(color_ids)]

    def make_result(layers, **kw):
        kw.setdefault("manual", manual.report())
        return Result(params=p, prepared=prep, layers=layers, support_color=support, support_label=sup,
                      sheet_mm=(sheet_shape[1] / ppm, sheet_shape[0] / ppm),
                      support_mm=(SW / ppm, SH / ppm), image_mm=(W / ppm, H / ppm),
                      support_px=(SW, SH), img_off_px=(X0, Y0), sup_off_px=(ox, oy),
                      sheet_rect_mm=(sx0, sy0, sx0 + sheet_shape[1] / ppm, sy0 + sheet_shape[0] / ppm), **kw)

    if p.stencil_style == "line":
        layers = line_stencils(prep, p, entries, groups, support, place, fx_all, manual)
        primer = primer_layer(layers, p, manual, None, (X0, Y0, W, H))
        return make_result(([primer] if primer is not None else []) + layers, zone_lines=_zone_lines(entries))

    # Key-detail lines merged into the colour layers (instead of a separate outline stencil):
    # searched against the render of the layers before bridges, then added to the chosen layer.
    detect_sim, detect_painted, lines_added, strokes = None, None, 0, {}
    into = [e for e in entries if into_layers(e[2])]
    # render of the colour layers before their effects, for the zones that search "before effects"
    need_pre = bool(fx) and any(e[0].outline_ref == "layers" for e in entries)
    flat = np.empty((H, W, 3), np.uint8)       # "image alone": compared with the bare support
    flat[:] = np.asarray(support, np.uint8)

    def ref_sim(pe, post, pre):
        if pe.outline_ref == "image":
            return flat
        return pre if (pe.outline_ref == "layers" and pre is not None) else post
    detect_sim_pre = None

    def render(masks):
        return image_sim(make_result([Layer(index=li + 1, color=colors[li], target=targets[li], opening=place(c),
                                            lost=c, bridges=[], paths=[]) for li, c in enumerate(masks)]))
    if into and color_ids:
        detect_sim = render(cleaned_all)
        if need_pre:
            detect_sim_pre = render(base_masks)
        painted = np.full((H, W), -1, np.int32)      # last layer painting each pixel (-1 = support)
        for li, c in enumerate(cleaned_all):
            painted[c > 0] = li
        # the zones are independent: searched in parallel, their strokes merged in their order
        found = run_threads([
            (lambda pe=pe, reg=reg: lines_into_layers(prep, ref_sim(pe, detect_sim, detect_sim_pre), pe, reg,
                                                      color_ids, painted))
            for pe, reg, _, _ in into])
        alone = {}                        # lines removed from the other layers (outline_exclusive)
        for (pe, _, _, _), (s, n_added) in zip(into, found):
            lines_added += n_added
            for li, stroke in s.items():
                strokes[li] = stroke if li not in strokes else (strokes[li] | stroke)
                if excl and pe.outline_exclusive:
                    alone[li] = stroke if li not in alone else (alone[li] | stroke)
        detect_painted = painted
        cleaned_lines = {}                # layer -> (stroke, its line cleaned): not cleaned twice

        def with_line(li, stroke):        # each layer with its own lines: cleaned in parallel
            line = clean_mask(stroke, p)
            return line, clean_mask(cleaned_all[li] | line, p, relaxed=li in relax)
        lined = run_threads([functools.partial(with_line, li, stroke) for li, stroke in strokes.items()])
        for (li, stroke), (line, with_l) in zip(strokes.items(), lined):
            cleaned_lines[li] = (stroke, line)
            targets[li] = targets[li] | stroke
            before = cleaned_all[li]
            cleaned_all[li] = with_l
            if li + 1 in fx:
                pre_fx[li] = pre_fx[li] | line
            if excl:
                # what the cleaning added around the line over another layer: given back (over a
                # lighter one always, over a darker one unless the layer may paint under it)
                extra = (cleaned_all[li] > 0) & (before == 0) & (line == 0)
                for k, other in enumerate(cleaned_all):
                    if k != li and (k < li or not p.under_darker):
                        extra_k = extra & (other > 0)
                        if extra_k.any():
                            cleaned_all[li] = trim_taken(cleaned_all[li], extra_k, p)
        for li, stroke in alone.items():  # only their layer paints these lines
            s0, l0 = cleaned_lines.get(li, (None, None))
            same = s0 is not None and (s0 is stroke or np.array_equal(s0, stroke))
            line = ((l0 if same else clean_mask(stroke, p)) > 0) & (cleaned_all[li] > 0)
            others = [k for k in range(len(cleaned_all)) if k != li and (cleaned_all[k][line] > 0).any()]
            # each of the other layers gives up the lines on its own: trimmed in parallel
            trimmed = run_inner([(lambda k=k: trim_taken(cleaned_all[k], line, p, extra_area, exempts[k]))
                                 for k in others])
            for k, m in zip(others, trimmed):
                cleaned_all[k] = m
                targets[k] = np.where(line, np.uint8(0), targets[k])
                pre_fx[k] = np.where(line, np.uint8(0), pre_fx[k])

    # Each layer (bridges + vectorisation) is independent of the others: computed in parallel
    by_layer = manual.assign("color", [(li + 1, prep.palette[ci]) for li, ci in enumerate(color_ids)])

    def layer_job_of(li, ci, forbid_extra=None):
        check_cancel()
        cleaned = cleaned_all[li]
        hidden = None
        if li + 1 < len(color_ids):
            later = np.zeros_like(cleaned)
            for c2 in cleaned_all[li + 1:]:
                later |= c2
            hidden = place(later) > 0
        # visibility of a merge: contrast between this paint and what shows without it
        under = colors[li - 1] if (cumulative(p) and li > 0) else support
        de = float(np.linalg.norm(_lab(colors[li]) - _lab(under)))
        protect = place(strokes[li]) > 0 if li in strokes else None
        # exclusive: the merges may not paint the areas of the lighter layers (nor of the darker
        # ones, unless the layer may paint under them)
        others = None
        if excl and len(color_ids) > 1:
            o = np.zeros_like(cleaned)
            for k, c2 in enumerate(cleaned_all):
                if k < li or (k > li and not p.under_darker):
                    o |= c2
            others = place(o) > 0 if o.any() else None
        if forbid_extra is not None:      # outline stencils excluded from the colour layers
            others = forbid_extra if others is None else (others | forbid_extra)
        screen = [(x1 + X0, y1 + Y0, x2 + X0, y2 + Y0, w)
                  for x1, y1, x2, y2, w in ht_bridges.get(li, [])] if halftone else []
        # layer cut into several stencils: (stencils, seam, overlap, relaxed, detail supplement)
        share = (*shares[li + 1][:3], li in relax, extra_area) if li + 1 in shares else None
        more = [screen or None, share] if share else ([screen] if screen else [])
        # (the layer's own settings: its structural bridges may be off)
        return (place(cleaned), hidden, layer_params(pj, li + 1), float(np.clip(de / 40.0, 0.15, 1.0)), protect,
                manual.segments(by_layer.get(li + 1, [])), others, *more)

    place_off = (X0, Y0)

    def color_layer(li, ci, result, mb=manual):
        (opening, (bridges, n_isl, n_short, n_struct, n_weak, n_loose), paths, merged, n_merged,
         (m_drawn, m_states), cut, *split) = result
        mb.record(li + 1, m_states)
        target, cleaned = targets[li], cleaned_all[li]
        lost = cv2.bitwise_xor(pre_fx[li] if li + 1 in fx else cleaned, target)
        L = Layer(index=li + 1, color=colors[li], target=target, opening=opening, lost=lost,
                  bridges=list(m_drawn) + bridges, paths=paths,
                  islands=n_isl, short_islands=n_short, struct_bridges=n_struct, weak_spots=len(n_weak), weak_points=_weak_mm(n_weak, p),
                  loose_pieces=n_loose,
                  merged=merged, n_merged=n_merged, tone=ci, manual_bridges=len(m_drawn),
                  bridge_cut=cut)
        if split:
            L.parts, L.part_report = part_layers(L, split[0][0], p), split[0][1]
            # what its stencils paint (strips closed in a stencil included) against the target
            X0_, Y0_ = place_off
            done = _retouched_opening(opening, cut)[Y0_:Y0_ + H, X0_:X0_ + W]
            L.lost = cv2.bitwise_xor(done, target)
            for P in L.parts:
                P.lost = L.lost
        return L

    # Outline stencils, painted last, above all layers: one per outline layer (A, B...), made of
    # the zones (and silhouette) sent to it
    order = [g for g in groups if any(e[2] == g for e in entries)]
    # An outline stencil excluded from the colour layers (exclusive stacking) makes them computed
    # twice: first for the render it is searched on, then without its lines (below). The first
    # computation skips the automatic bridges (render of the sheet once they are retouched): they
    # are computed once, in the second one, which every colour layer then goes through.
    two_pass = bool(excl and color_ids and any(group_exclusive(p, groups[g]) for g in order))
    p_first = replace(pj, bridges=False) if two_pass and p.bridges and not FIRST_PASS_BRIDGES else None
    jobs1 = run_inner([functools.partial(layer_job_of, li, ci) for li, ci in enumerate(color_ids)])
    # A layer cut into several stencils is one stencil in the first computation: what it paints once
    # its bridges are retouched is its opening after the merges either way, and it is computed again
    # (second_jobs) with its stencils. Not when relaxed: its stencils close strips, or it is cleaned
    # again strictly.
    alone = {li for li, j in enumerate(jobs1) if two_pass and len(j) > 8 and not j[8][3]}
    # layer_job changes the opening of its job: jobs1 kept as is for the second computation
    results = run_layer_jobs([(j[0].copy(), j[1], p_first or j[2], *(j[3:8] if li in alone else j[3:]))
                              for li, j in enumerate(jobs1)])
    layers = [color_layer(li, ci, r) for (li, ci), r in zip(enumerate(color_ids), results)]
    if halftone and ht_covered:
        # a bridge of a darker line would show the bare support where the lighter line is left
        # uncut beneath: the lighter line goes back under it, and that layer is computed again
        # from the darkest one: the bridges of a layer computed again are those the lighter ones see
        for li in sorted(ht_covered, reverse=True):
            piece = halftone_under_bridges({li: ht_covered[li]}, layers, p, (X0, Y0, W, H)).get(li)
            if piece is None:
                continue
            u = np.where(piece, np.uint8(255), np.uint8(0))
            limit = None if prep.fg is None else mask255(prep.fg)
            cleaned_all[li] = halftone_clean(cleaned_all[li] | u, p, limit)   # no stray pixel of material
            targets[li] = targets[li] | u
            jobs1[li] = layer_job_of(li, color_ids[li])
            j = jobs1[li]
            layers[li] = color_layer(li, color_ids[li], run_layer_jobs([(j[0].copy(), j[1], p_first or j[2], *j[3:])])[0])
    res = make_result(layers, detect_sim=detect_sim, detect_painted=detect_painted, lines_added=lines_added,
                      detect_sim_pre=detect_sim_pre, zone_lines=_zone_lines(entries))

    out_masks = []                         # outline stencils done (image area), for their effects
    excluded = None                        # outline stencils excluded from the colour layers (image area)
    pending = []                           # (index in layers, bridges + paths of an outline stencil)
    outline_info = []                      # what rebridge needs to redo an outline stencil

    def outline_tail(mb, o, mine):
        """Merges of the outline stencil `o` (dict made below), from its opening before them: (what
        it paints if exclusive, function making its manual bridges, bridges and paths, which
        returns its Layer). What it paints once its bridges are retouched is its opening after the
        merges: its bridges, manual ones included, never change it (see layer_job)."""
        opening = o["base"].copy()
        n_out = o["n_out"]
        merged, n_merged = merge_line_islands(opening, p, o["color"], support)
        s = opening.copy()
        part = (s[Y0:Y0 + H, X0:X0 + W] > 0) if o["exclusive"] else None

        def finish():
            m_drawn, forbid = mb.apply(opening, n_out, mine)
            pre = opening.copy() if needs_pre(mb.segments(mine)) else None
            held = hold_material(opening, layer_params(p, n_out), None, forbid, m_drawn)
            held, l_drawn = mb.late(opening, pre, n_out, mine, held, m_drawn)
            bridges, n_isl, n_short, n_struct, n_weak, n_loose = held
            drawn = m_drawn + l_drawn
            return Layer(index=n_out, color=o["color"], target=o["target"], opening=opening,
                         lost=o["lost"], bridges=drawn + bridges, paths=vectorize(opening, p),
                         islands=n_isl, short_islands=n_short, struct_bridges=n_struct, weak_spots=len(n_weak), weak_points=_weak_mm(n_weak, p),
                         loose_pieces=n_loose,
                         merged=merged, n_merged=n_merged,
                         kind="outline", group=o["g"], manual_bridges=len(drawn), bridge_cut=_bridge_cut(s, opening))
        return part, finish

    sim = sim_pre = None
    for g in order:
        check_cancel()
        if sim is None:
            # the outline stencils come on top; searched on the render of the colour layers once
            # their bridges are retouched (opening_without_bridges): the bridges, manual ones
            # included, never change the lines (see layer_job, rebridge)
            sim = res.detect_sim = image_sim(_retouched(res), keep=True)
            if need_pre:           # same render (lines added to the layers included), effects left out
                pre = [base_masks[li] | strokes[li] if li in strokes else base_masks[li] for li in range(len(base_masks))]
                sim_pre = res.detect_sim_pre = render(pre)
        color = outline_color(prep, support, group_params(p, groups[g]))
        dark = outline_is_dark(color, support)
        target, gap_zones, w_sil = None, None, 0.0
        in_group = [e for e in entries if e[2] == g]       # its zones: searched in parallel
        found = run_threads([(lambda pe=pe, reg=reg: detect_key_details(prep, ref_sim(pe, sim, sim_pre), pe, reg, dark))
                             for pe, reg, _, _ in in_group])
        for (pe, reg, dest, is_sil), t in zip(in_group, found):
            sim_e = ref_sim(pe, sim, sim_pre)
            target = t if target is None else (target | t)
            if is_sil:
                _, gap_zones = subject_silhouette(prep, pe, sim_e, gaps=True)
                w_sil = max(pe.outline_width_mm, pe.min_opening_mm * 1.05)
        if gap_zones is not None:          # interruptions of the silhouette: no other line there either
            target[cv2.dilate(gap_zones.astype(np.uint8), disk(w_sil * ppm / 2)) > 0] = 0
        if target is not None and target.any():
            cleaned = clean_mask(target, p)
            lost = cv2.bitwise_xor(cleaned, target)
            n_out = len(layers) + 1
            if fx_all.get(n_out):          # effects of the outline stencil: on it alone
                cleaned = fxmod.apply_alone(cleaned, fx_all[n_out], p, prep.resized, prep.off_px,
                                            cleaned_all + out_masks, prep.fx_areas)
            out_masks.append(cleaned)
            o = dict(pos=len(layers), n_out=n_out, g=g, base=place(cleaned), color=color, target=target,
                     lost=lost, exclusive=bool(excl and color_ids and group_exclusive(p, groups[g])))
            mine = manual.assign("outline", [(n_out, g)]).get(n_out, [])
            o["segs"] = manual.segments(mine)
            part, finish = outline_tail(manual, o, mine)
            if part is not None:
                excluded = part if excluded is None else (excluded | part)
            outline_info.append(o)
            pending.append((len(layers), finish))
            layers.append(None)            # filled below

    saved = (list(cleaned_all), list(targets), list(pre_fx))
    finals = {}                            # jobs of the second computation (not run, kept as is)

    def second_jobs(excluded):
        """(colour layers computed again, their jobs). Outline stencils `excluded` (image area): only
        they paint their lines, so the colour layers painting under them are computed without them
        (bridges, merges and paths), their merges kept off the lines. A first computation without
        the bridges: every colour layer, the others with the same masks as the first time; so are
        the layers computed as one stencil the first time (`alone`)."""
        cleaned_all[:], targets[:], pre_fx[:] = (list(v) for v in saved)
        redo, ex_sheet = [], None
        if excluded is not None:
            ex_sheet = place(excluded.astype(np.uint8) * 255) > 0
            for li in range(len(color_ids)):     # what it paints once its bridges are retouched
                img_part = _retouched_opening(layers[li].opening, layers[li].bridge_cut)[Y0:Y0 + H, X0:X0 + W] > 0
                if (img_part & excluded).any() or (cleaned_all[li][excluded] > 0).any():
                    redo.append(li)
            trimmed = run_inner([(lambda li=li: trim_taken(cleaned_all[li], excluded, p, extra_area, exempts[li]))
                                 for li in redo])
            for li, m in zip(redo, trimmed):
                cleaned_all[li] = m
                targets[li] = np.where(excluded, np.uint8(0), targets[li])
                pre_fx[li] = np.where(excluded, np.uint8(0), pre_fx[li])
        todo = list(range(len(color_ids))) if p_first is not None else sorted(set(redo) | alone)
        finals.clear()
        for li in todo:                   # layer_job changes the opening of its job: run on a copy
            finals[li] = layer_job_of(li, color_ids[li], ex_sheet) if li in redo else jobs1[li]
        return todo, [(finals[li][0].copy(), *finals[li][1:]) for li in todo]

    def outlines():
        return [(i, fin()) for i, fin in pending]

    if pending and PARALLEL != "none":
        # The bridges and paths of the outline stencils are made while the colour layers are
        # computed again without them (what they paint does not depend on their bridges)
        job = _thread_pool().submit(contextvars.copy_context().run, outlines)
        todo, jobs = second_jobs(excluded)
        again = run_layer_jobs(jobs) if jobs else []
        done = job.result()
    else:
        done = outlines()
        todo, jobs = second_jobs(excluded)
        again = run_layer_jobs(jobs) if jobs else []
    for i, L in done:
        layers[i] = L
    for li, r in zip(todo, again):
        layers[li] = color_layer(li, color_ids[li], r)
    res.zone_lines = _zone_lines(entries)       # counted once every zone has been searched
    # primer stencil: under what the colour layers (and the outline stencils if asked) finally paint
    painted = None
    if p.primer and color_ids:
        t = np.zeros((H, W), np.uint8)
        for tg in targets:
            t |= tg
        painted = place(t) > 0
    primer = primer_layer(layers, p, manual, painted, (X0, Y0, W, H))
    if primer is not None:
        res.layers = [primer, *layers]
    res.manual = manual.report()                # with the outline stencils and the primer
    if keep is not None and src_map is not None:
        keep.update(
            manual_args=(src_map, (X0, Y0), (W, H)),
            refs=[(li + 1, prep.palette[ci]) for li, ci in enumerate(color_ids)], color_ids=list(color_ids),
            jobs={li: finals.get(li, jobs1[li]) for li in range(len(color_ids))},   # last computation of each
            # halftone layers whose lines go back under the bridges of the darker ones
            ht_under=set(ht_covered) if halftone else set(),
            outlines=outline_info, tail=outline_tail, color_layer=color_layer,
            states=_states_by_layer(manual), painted=painted, img_box=(X0, Y0, W, H))
    return res


def primer_opening(layers: list, p: Params, painted: np.ndarray | None) -> np.ndarray | None:
    """Openings of the primer stencil (whole sheet, uint8 0 / 255), None when nothing is painted:
    what the colour layers paint once their bridges are retouched (effects, merges and lines
    included; the outline stencils too with `p.primer_lines`), the thin gaps the material limits
    leave between two layers filled where a layer is meant to paint (`painted`, whole sheet, bool:
    their targets; never where the image leaves the support bare), then shrunk by
    `p.primer_inset_mm` (a primer edge showing past a colour is far more visible than a colour edge
    on the support) and cleaned with the material limits."""
    check_cancel()
    u = None
    for L in layers:
        if L.kind == "primer" or (L.kind == "outline" and not p.primer_lines):
            continue
        o = _retouched_opening(L.opening, L.bridge_cut) > 0
        u = o if u is None else (u | o)
    if u is None or not u.any():
        return None
    ppm = p.px_per_mm
    m = u.astype(np.uint8) * 255
    r = p.min_strip_mm * ppm / 2
    if painted is not None and r >= 0.5:
        m[(cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(r)) > 0) & painted] = 255
    r = p.primer_inset_mm * ppm
    if r >= 0.5:
        m = cv2.erode(m, disk(r))
    m = clean_mask(m, p)
    return m if m.any() else None


def primer_layer(layers: list, p: Params, mb: "ManualBridges", painted: np.ndarray | None,
                 img_box: tuple) -> "Layer | None":
    """Primer stencil (index 0, sprayed first) under the final `layers`, or None (off, or nothing
    painted): its openings (primer_opening), then its manual bridges, bridges and paths like a
    colour layer, without merges (a merge would paint primer where no colour covers it).
    `img_box`: (x, y, width, height) of the image area in the sheet."""
    if not p.primer:
        return None
    base = primer_opening(layers, p, painted)
    if base is None:
        return None
    mine = mb.assign("primer", [(0, PRIMER_REF)]).get(0, [])
    job = (base, None, replace(layer_params(p, 0), merge_amount=0.0), 1.0, None, mb.segments(mine), None)
    (opening, (bridges, n_isl, n_short, n_struct, n_weak, n_loose), paths, _merged, _n,
     (m_drawn, m_states), cut) = run_layer_jobs([job])[0]
    mb.record(0, m_states)
    X0, Y0, W, H = img_box
    return Layer(index=0, color=hex_to_bgr(p.primer_color), target=base[Y0:Y0 + H, X0:X0 + W].copy(),
                 opening=opening, lost=np.zeros((H, W), np.uint8), bridges=list(m_drawn) + bridges, paths=paths,
                 islands=n_isl, short_islands=n_short, struct_bridges=n_struct, weak_spots=len(n_weak),
                 loose_pieces=n_loose,
                 weak_points=_weak_mm(n_weak, p), kind="primer", manual_bridges=len(m_drawn), bridge_cut=cut)


def _retouched_opening(opening: np.ndarray, cut) -> np.ndarray:
    """Opening once the bridges are retouched (painted over): the pixels they cut (`cut`, see
    Layer.bridge_cut, None = none) put back."""
    return opening if cut is None else np.where(cut, np.uint8(255), opening)


def _retouched(res: Result) -> Result:
    """`res` (just built) with the openings of its layers as after their bridges are retouched."""
    return replace(res, layers=[replace(L, opening=_retouched_opening(L.opening, L.bridge_cut)) for L in res.layers])


def _states_by_layer(mb: "ManualBridges") -> dict:
    """{layer index: [(id, *state)]} of the manual bridges recorded in `mb`."""
    out: dict = {}
    for bid, st in mb.states.items():
        out.setdefault(mb.layer_of[bid], []).append((bid, *st))
    return out


def rebridge(old: Result, p: Params, ctx: dict) -> tuple | None:
    """`build` when only the manual bridges changed since `old`, made with `ctx` (its `keep`): only
    the layers whose manual bridges changed are computed again: a manual bridge never changes what
    a layer paints once its bridges are retouched (see layer_job), so neither the key-detail lines
    searched on that render, nor the exclusive stacking, nor the primer openings change. None
    (build needed) in the halftone style when a lighter layer's lines go back under the bridges of
    a darker layer whose manual bridges changed (halftone_under_bridges).
    Returns (result, ctx of that result)."""
    mb = ManualBridges(p, *ctx["manual_args"])
    pj = job_params(p)
    body = [L for L in old.layers if L.kind != "primer"]    # positions as in build (primer added last)
    by_layer = mb.assign("color", ctx["refs"])
    jobs = dict(ctx["jobs"])
    changed = []
    for li, j in ctx["jobs"].items():
        segs = mb.segments(by_layer.get(li + 1, []))
        if segs != j[5]:
            changed.append(li)
            jobs[li] = (j[0], j[1], layer_params(pj, li + 1), j[3], j[4], segs, j[6], *j[7:])
    if any(k < li for k in ctx["ht_under"] for li in changed):
        return None
    outlines, redo_out = [], []
    for o in ctx["outlines"]:
        mine = mb.assign("outline", [(o["n_out"], o["g"])]).get(o["n_out"], [])
        segs = mb.segments(mine)
        if segs != o["segs"]:
            o = dict(o, segs=segs)
            redo_out.append((o, mine))
        outlines.append(o)
    fin = run_layer_jobs([(jobs[li][0].copy(), *jobs[li][1:]) for li in changed]) if changed else []
    # outline stencils: their merges, manual bridges, bridges and paths
    done = run_threads([(lambda o=o, mine=mine: ctx["tail"](mb, o, mine)[1]()) for o, mine in redo_out])
    layers = list(body)
    for li, r in zip(changed, fin):
        layers[li] = ctx["color_layer"](li, ctx["color_ids"][li], r, mb)
    for (o, _), L in zip(redo_out, done):
        layers[o["pos"]] = L
    # the primer: its own manual bridges (its layer job is cached: unchanged, it costs only the
    # comparison of its inputs)
    primer = primer_layer(layers, p, mb, ctx.get("painted"), ctx["img_box"])
    # states of the bridges of the layers kept as they were
    redone = {li + 1 for li in changed} | {o["n_out"] for o, _ in redo_out} | {0}
    for index, states in ctx["states"].items():
        if index not in redone:
            mb.record(index, states)
    res = replace(old, params=p, layers=([primer] if primer is not None else []) + layers, manual=mb.report())
    return res, dict(ctx, jobs=jobs, outlines=outlines, states=_states_by_layer(mb))


# --------------------------------------------------------------------------
# Key-detail zones: each zone (painted area, or the whole image) has its own detection settings and
# a destination: an outline layer (A, B... several zones sent to the same one are merged into one
# stencil) or the colour layers (darkest / nearest / "L<n>" = the layer at position n). The colour belongs to the outline layer.
#   {"zones": [{"id": "z1", "name": "Zone 1", "on": true, "method": "canny", "sensitivity": 50,
#               "width_mm": 0.8, "min_length_mm": 4, "dest": "A"}],
#    "groups": {"A": {"auto": true, "color": "#1e1e1e"}}, "sil_dest": "A"}
# --------------------------------------------------------------------------
_ZONE_ID = re.compile(r"^z\d{1,3}$")
_GROUP = re.compile(r"^[A-Z]$")


def _hex(v, default):
    v = str(v or "").strip().lower()
    return v if len(v) == 7 and v.startswith("#") and all(c in "0123456789abcdef" for c in v[1:]) else default


def outline_plan(p: Params) -> tuple[list, dict, str]:
    """(zones, groups, silhouette destination). Without `outline_zones`: one zone made of the
    outline_* settings (projects of earlier versions), its destination from `outline_target`."""
    legacy = "A" if p.outline_target == "stencil" else p.outline_target
    groups = {"A": {"auto": bool(p.outline_auto_color), "color": _hex(p.outline_color, "#1e1e1e")}}
    zones = [dict(id="z1", name="Zone 1", on=True, method=p.outline_method, sensitivity=p.outline_sensitivity,
                  width_mm=p.outline_width_mm, min_length_mm=p.outline_min_length_mm, dest=legacy,
                  ref=p.outline_ref, whole=bool(p.outline_whole_lines), line_sens=p.outline_line_sens,
                  close=p.outline_close_lines, channel=p.outline_channel, follow_mm=p.outline_follow_mm,
                  clahe=p.outline_clahe, excl="", gap_every_mm=p.outline_gap_every_mm,
                  gap_mm=p.outline_gap_mm, gap_jitter=p.outline_gap_jitter, picks=p.outline_picks)]
    sil = legacy
    try:
        data = json.loads(p.outline_zones) if p.outline_zones else None
    except (ValueError, TypeError):
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("zones"), list) or not data["zones"]:
        return zones, groups, sil
    ok_dest = lambda d: into_layers(d) or (isinstance(d, str) and bool(_GROUP.match(d)))
    groups = {}
    for k, g in (data.get("groups") or {}).items():
        if isinstance(k, str) and _GROUP.match(k) and isinstance(g, dict):
            groups[k] = {"auto": g.get("auto") is not False, "color": _hex(g.get("color"), "#1e1e1e"),
                         "excl": g.get("excl") if g.get("excl") in ("on", "off") else ""}
    zones = []
    seen = set()
    gap_every = lambda v: 5.0 if 0 < v < 5 else v
    for z in data["zones"][:20]:
        if not isinstance(z, dict) or not _ZONE_ID.match(str(z.get("id", ""))) or z["id"] in seen:
            continue
        seen.add(z["id"])

        def num(k, lo, hi, d):
            try:
                v = float(z.get(k, d))
            except (TypeError, ValueError):
                v = d
            return float(np.clip(v, lo, hi)) if math.isfinite(v) else d
        dest = z.get("dest") if ok_dest(z.get("dest")) else "A"
        zones.append(dict(id=z["id"], name=str(z.get("name") or z["id"])[:40], on=z.get("on") is not False,
                          method=z.get("method") if z.get("method") in OUTLINE_METHODS else "canny",
                          sensitivity=num("sensitivity", 0, 100, 50.0),
                          width_mm=num("width_mm", 0.2, 10, 0.8), min_length_mm=num("min_length_mm", 0, 200, 4.0),
                          dest=dest, ref=z.get("ref") if z.get("ref") in OUTLINE_REFS else "layers",
                          close=z.get("close") if z.get("close") in CLOSE_LINES else "",
                          channel=z.get("channel") if z.get("channel") in OUTLINE_CHANNELS else "light",
                          whole=z.get("whole") is True, line_sens=num("line_sens", 0, 100, 50.0),
                          follow_mm=num("follow_mm", 0, 50, HYST_MM_DOG), clahe=num("clahe", 0, 100, 0.0),
                          gap_every_mm=gap_every(num("gap_every_mm", 0, 1000, 0.0)),
                          gap_mm=num("gap_mm", 0.3, 20, 1.5),
                          gap_jitter=num("gap_jitter", 0, GAP_JITTER_MAX, 0.0),
                          excl=z.get("excl") if z.get("excl") in ("on", "off") else "",
                          picks=picks_text(parse_picks(z.get("picks")))))
    if not zones:
        return outline_plan(replace(p, outline_zones=""))
    sil = data.get("sil_dest") if ok_dest(data.get("sil_dest")) else zones[0]["dest"]
    for d in [z["dest"] for z in zones] + [sil]:
        if _GROUP.match(d) and d not in groups:
            groups[d] = {"auto": True, "color": "#1e1e1e"}
    groups = dict(sorted(groups.items()))
    return zones, groups, sil


# Picked lines of a zone: clicks in the detection preview (Masks tab) that force a detected line
# into the selection ("+") or out of it ("-"), whatever the sensitivity, the lost contrast and the
# minimum length. Without "w": the branch of the candidate line under the click, between two
# crossings; with "w": the whole candidate line (all its branches). The point is kept in fractions
# of the source image (it follows the crop, scale and position); at each detection it takes the
# candidate line within PICK_TOL_MM, or nothing (a point that no longer hits a line is kept).
PICK_MODES = ("+", "+w", "-", "-w")
PICK_TOL_MM = 1.5
MAX_PICKS = 300


def parse_picks(v) -> list[list]:
    """Valid picks [[u, v, mode]] of a JSON text (or list), others dropped."""
    try:
        data = json.loads(v) if isinstance(v, str) and v else (v or [])
    except ValueError:
        return []
    out = []
    for e in data if isinstance(data, list) else []:
        if not isinstance(e, (list, tuple)) or len(e) != 3 or e[2] not in PICK_MODES:
            continue
        try:
            u, w = float(e[0]), float(e[1])
        except (TypeError, ValueError):
            continue
        if math.isfinite(u) and math.isfinite(w) and -1 <= u <= 2 and -1 <= w <= 2:
            out.append([round(u, 6), round(w, 6), e[2]])
    return out[:MAX_PICKS]


def picks_text(picks: list) -> str:
    return json.dumps(picks, separators=(",", ":")) if picks else ""


def _picked_lines(edges: np.ndarray, p: Params, prep: "Prepared") -> tuple:
    """(forced, excluded, hits, owner) of the zone's picks (`p.outline_picks`) on the candidate
    lines `edges`: masks of the lines forced into / out of the selection (None without picks), per
    pick whether it found a line, and the pick (index + 1, 0 = none) that decided each pixel (the
    detection preview highlights the pick of the line under the pointer). An exclusion wins over a
    forcing on the same pixels."""
    picks = parse_picks(p.outline_picks)
    if not picks or prep.src_map is None:
        return None, None, [False] * len(picks), None
    (sx0, sy0, sx1, sy1), (sw, sh) = prep.src_map
    H, W = edges.shape
    fx, fy = W / max(1e-9, sx1 - sx0), H / max(1e-9, sy1 - sy0)
    e8 = edges.view(np.uint8) if edges.dtype == bool else (edges > 0).astype(np.uint8)
    # branches = candidate lines cut at their crossings: pixels from which 3 lines or more leave
    # (crossing number: 0 -> 1 transitions around the pixel; a step of a diagonal line has 2)
    P, w = np.pad(e8, 1).ravel(), W + 2
    at = np.flatnonzero(P)
    ring = P[at[:, None] + np.array([-w, 1 - w, 1, w + 1, w, w - 1, -1, -w - 1])]
    cross = ((ring == 0) & (np.roll(ring, -1, axis=1) == 1)).sum(axis=1)
    multi = np.zeros(P.size, np.uint8)
    multi[at[cross >= 3]] = 1
    k3 = np.ones((3, 3), np.uint8)
    # (with its neighbours: the arms of a crossing also touch each other diagonally around it)
    junction = edges & (cv2.dilate(multi.reshape(H + 2, w)[1:-1, 1:-1].copy(), k3) > 0)
    branch = edges & ~junction
    lab_w = lab_b = None
    tol = max(3, int(round(PICK_TOL_MM * p.px_per_mm)))
    forced, excluded = np.zeros((H, W), bool), np.zeros((H, W), bool)
    own_f, own_x = np.zeros((H, W), np.uint16), np.zeros((H, W), np.uint16)
    hits = []
    for u, v, mode in picks:
        whole = mode.endswith("w")
        x, y = (u * sw - sx0) * fx, (v * sh - sy0) * fy
        xa, xb = max(0, int(x) - tol), min(W, int(x) + tol + 2)
        ya, yb = max(0, int(y) - tol), min(H, int(y) + tol + 2)
        ys, xs = np.nonzero((edges if whole else branch)[ya:yb, xa:xb]) if xa < xb and ya < yb else ((), ())
        if not len(ys):
            hits.append(False)
            continue
        d = (ys + ya - y) ** 2 + (xs + xa - x) ** 2
        k = int(np.argmin(d))
        if d[k] > tol * tol:
            hits.append(False)
            continue
        py, px = int(ys[k] + ya), int(xs[k] + xa)
        if whole:
            if lab_w is None:
                lab_w = cv2.connectedComponents(e8, connectivity=8)[1]
            m = lab_w == lab_w[py, px]
        else:
            if lab_b is None:
                lab_b = cv2.connectedComponents(branch.astype(np.uint8), connectivity=8)[1]
            m = lab_b == lab_b[py, px]
            m |= junction & (cv2.dilate(m.view(np.uint8), k3) > 0)   # its ends
        (forced if mode.startswith("+") else excluded)[m] = True
        (own_f if mode.startswith("+") else own_x)[m] = len(hits) + 1
        hits.append(True)
    owner = np.where(excluded, own_x, np.where(forced, own_f, 0)).astype(np.uint16)
    return forced & ~excluded, excluded, hits, owner


def zone_params(p: Params, z: dict) -> Params:
    """Settings of the key-detail search of one zone (the silhouette is a separate entry)."""
    return replace(p, outline=True, outline_subject=False, outline_method=z["method"],
                   outline_sensitivity=z["sensitivity"], outline_width_mm=z["width_mm"],
                   outline_min_length_mm=z["min_length_mm"], outline_ref=z["ref"], outline_whole_lines=z["whole"],
                   outline_line_sens=z["line_sens"], outline_close_lines=z["close"], outline_channel=z["channel"],
                   outline_follow_mm=z["follow_mm"], outline_clahe=z["clahe"],
                   outline_gap_every_mm=z["gap_every_mm"], outline_gap_mm=z["gap_mm"],
                   outline_gap_jitter=z["gap_jitter"], outline_picks=z.get("picks", ""),
                   outline_exclusive=p.outline_exclusive if not z.get("excl") else z["excl"] == "on",
                   outline_target="stencil" if _GROUP.match(z["dest"]) else z["dest"])


def group_exclusive(p: Params, g: dict) -> bool:
    """Outline layer excluded from the colour layers (exclusive stacking): its "excl" ("on" / "off"),
    else the general setting `outline_exclusive`."""
    e = g.get("excl", "")
    return p.outline_exclusive if e not in ("on", "off") else e == "on"


def group_params(p: Params, g: dict) -> Params:
    return replace(p, outline_auto_color=g["auto"], outline_color=g["color"])


def _sil_excl(p: Params) -> str:
    """Silhouette cut into a colour layer, excluded from the other layers: "" = the general setting
    (`outline_exclusive`), "on" / "off" (key "sil_excl" of `outline_zones`)."""
    try:
        data = json.loads(p.outline_zones) if p.outline_zones else None
    except (ValueError, TypeError):
        data = None
    v = data.get("sil_excl") if isinstance(data, dict) else None
    return v if v in ("on", "off") else ""


def outline_entries(p: Params, prep: "Prepared", zone_regions: dict | None,
                    outline_region: np.ndarray | None) -> tuple[list, dict]:
    """Searches to run: [(params, region, destination, is_silhouette)] + groups. Region of a zone:
    its painted mask (`zone_regions`; without it, `outline_region` for the first zone), limited to
    the subject when the background is removed."""
    zones, groups, sil_dest = outline_plan(p)
    entries = []
    if p.outline:
        for z in zones:
            if not z["on"]:
                continue
            if zone_regions is not None:
                r = zone_regions.get(z["id"])
            else:
                r = outline_region if z["id"] == "z1" else None
            if prep.fg is not None:
                r = prep.fg if r is None else (r.astype(bool) & prep.fg)
            pz = zone_params(p, z)
            object.__setattr__(pz, "_zone", z["id"])          # to report its line counts
            entries.append((pz, r, z["dest"], False))
    if p.outline_subject:
        excl = _sil_excl(p)
        entries.append((replace(p, outline=False, outline_subject=True, outline_ref="layers",
                                outline_exclusive=p.outline_exclusive if not excl else excl == "on",
                                outline_width_mm=silhouette_width(p),
                                outline_target="stencil" if _GROUP.match(sil_dest) else sil_dest),
                        None, sil_dest, True))
    return entries, groups


def outline_color(prep: Prepared, support: np.ndarray, p: Params) -> np.ndarray:
    """Line colour: chosen by the user, or the palette tone with the most contrast against the support."""
    if not p.outline_auto_color:
        return hex_to_bgr(p.outline_color).astype(np.uint8)
    L_sup = _lab(support)[0, 0]
    L_pal = _lab(prep.palette)[:, 0]
    return prep.palette[int(np.argmax(np.abs(L_pal - L_sup)))]


def outline_is_dark(color: np.ndarray, support: np.ndarray) -> bool:
    """True when the outline paint is darker than the support: the lines to find are dark ones."""
    lc = _lab(np.asarray(color, np.uint8).reshape(1, 3))[0, 0]
    ls = _lab(np.asarray(support, np.uint8).reshape(1, 3))[0, 0]
    return float(lc) <= float(ls)


def _crest(resp: np.ndarray, floor: float) -> np.ndarray:
    """One-pixel-wide crest lines of a line strength map: points above `floor` that are a maximum
    across the line (non-maximum suppression along the direction of strongest curvature)."""
    g = cv2.GaussianBlur(resp, (0, 0), 1.0)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    # direction across the crest = eigenvector of the most negative curvature
    ang = 0.5 * np.arctan2(2 * dxy, dxx - dyy) + np.pi / 2
    q = np.round(ang / (np.pi / 4)).astype(np.int32) % 4       # 0, 45, 90, 135 degrees
    keep = resp > floor
    pad = np.pad(g, 1, mode="edge")
    H, W = g.shape
    for k, (dx, dy) in enumerate(((1, 0), (1, 1), (0, 1), (-1, 1))):
        a = pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        b = pad[1 - dy:1 - dy + H, 1 - dx:1 - dx + W]
        keep &= (q != k) | ((g >= a) & (g >= b))
    return keep


def _line_response(L: np.ndarray, ppm: float, method: str, dark: bool,
                   scales: tuple = (0.12, 0.25, 0.45)) -> np.ndarray:
    """Line strength map (L* units, >= 0) for the "xdog" and "ridge" methods.

    xdog : difference of Gaussians, positive on the dark (or light) side of an edge and inside thin
           dark (light) lines -> a single line drawn along each contour, like a pen drawing.
    ridge: multi-scale Hessian (largest curvature across the line, scale-normalised) -> the centre
           line of thin dark (light) strokes (lashes, wrinkles, hair), where Canny finds both edges.
    """
    sign = 1.0 if dark else -1.0
    if method == "xdog":
        sig = max(0.8, 0.15 * ppm)
        d = cv2.GaussianBlur(L, (0, 0), 1.6 * sig) - cv2.GaussianBlur(L, (0, 0), sig)
        return _along_contours(np.maximum(sign * d, 0), L, ppm)
    resp = np.zeros(L.shape, np.float32)
    for smm in scales:                           # default: line widths of ~0.3 to ~1.2 mm
        sig = max(0.8, smm * ppm)
        g = cv2.GaussianBlur(L, (0, 0), sig)
        dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        tr, root = dxx + dyy, np.sqrt((dxx - dyy) ** 2 + 4 * dxy * dxy)
        lam = (tr + root) / 2 if dark else -(tr - root) / 2   # curvature across the line
        # a step edge also curves on one side: weaken where the slope is strong (off-centre)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
        r = np.maximum(lam, 0) * sig * sig
        slope = np.sqrt(gx * gx + gy * gy) * sig
        resp = np.maximum(resp, r * np.exp(-(slope / (r + 1e-3)) ** 2 / 2))
    return resp


def _along_contours(resp: np.ndarray, L: np.ndarray, ppm: float, length_mm: float = 1.5,
                    n: int = 12) -> np.ndarray:
    """Line strength averaged along the local direction of the contours (structure tensor of `L`,
    Gaussian weights over ~`length_mm`): the strength of a line no longer flickers from point to
    point, so it is kept in one piece, while isolated responses (texture, grain) fade."""
    sig = max(1.0, 0.3 * ppm)
    g = cv2.GaussianBlur(L, (0, 0), sig)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2 * sig)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2 * sig)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2 * sig)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2           # direction along the contour
    pos = (ang / (np.pi / n)) % n                                    # ... among n directions
    half = max(2, int(round(length_mm * ppm / 2)))
    out = np.zeros_like(resp)
    for k in range(n):
        th = k * np.pi / n
        ker = np.zeros((2 * half + 3, 2 * half + 3), np.float32)
        for t in np.linspace(-half, half, 8 * half + 1):             # line kernel, bilinear splat
            x, y = half + 1 + t * np.cos(th), half + 1 + t * np.sin(th)
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            fx, fy, w = x - x0, y - y0, np.exp(-(t / (half / 1.5)) ** 2 / 2)
            ker[y0, x0] += w * (1 - fx) * (1 - fy); ker[y0, x0 + 1] += w * fx * (1 - fy)
            ker[y0 + 1, x0] += w * (1 - fx) * fy; ker[y0 + 1, x0 + 1] += w * fx * fy
        # each point blends its two nearest directions (a hard choice breaks curved lines where
        # the direction changes bin)
        d = np.abs(pos - k)
        wk = np.maximum(0.0, 1.0 - np.minimum(d, n - d)).astype(np.float32)
        out += wk * cv2.filter2D(resp, cv2.CV_32F, ker / ker.sum())
    return out


def _contrast_factor(L: np.ndarray, region: np.ndarray | None) -> float:
    """Factor (0.3..1) applied to the noise floor of the DoG: 1 for an image of ordinary contrast
    (5th to 95th percentile of L* 70 units apart or more), lower for a flatter one, down to 0.3.
    Measured inside the zone when one is painted."""
    v = L[region.astype(bool)] if region is not None and region.any() else L
    return float(np.clip((np.percentile(v, 95) - np.percentile(v, 5)) / 70.0, 0.3, 1.0))


FDOG_SMOOTH_MM = 2.0     # FDoG: length (sigma) of the averaging along the flow of the contours
FDOG_STEP_PX = 2.0       # ... step of the streamlines (1 px: hardly better, twice as slow)
FDOG_PPM = 6.0           # ... computed at this resolution at most (px/mm), then enlarged
_FDOG_CACHE: OrderedDict = OrderedDict()     # FDoG strength maps of the last images (slow to compute)
_FDOG_LOCK = threading.Lock()


def _fdog_strength(chans: list, ppm: float, dark: bool) -> np.ndarray:
    """Line strength of the flow-based DoG (FDoG, after Kang, Lee & Chui 2007): the DoG of each
    channel (max over the channels), averaged along the streamlines of the contours over
    ~FDOG_SMOOTH_MM on each side. Unlike `_along_contours` (straight segments), the streamlines
    bend with the contours, so curved lines (curls, rounded ends, letters) stay continuous with a
    short hysteresis. The direction comes from the smoothed structure tensor of the first channel
    (an iterative Edge Tangent Flow gave the same lines, rounded the T-junctions and was 3x
    slower). Cached: the detection preview recomputes it at each change of sensitivity."""
    check_cancel()
    h = blake2b(digest_size=16)
    for c in chans:
        h.update(np.ascontiguousarray(c, np.float32).tobytes())
    key = (h.hexdigest(), chans[0].shape, round(ppm, 3), dark)
    with _FDOG_LOCK:
        if key in _FDOG_CACHE:
            _FDOG_CACHE.move_to_end(key)
            return _FDOG_CACHE[key]
    sign = 1.0 if dark else -1.0
    sc = max(0.8, 0.15 * ppm)
    resp = None
    for c in chans:
        c = c.astype(np.float32)
        d = np.maximum(sign * (cv2.GaussianBlur(c, (0, 0), 1.6 * sc) - cv2.GaussianBlur(c, (0, 0), sc)), 0)
        resp = d if resp is None else np.maximum(resp, d)
    L = chans[0].astype(np.float32)
    # The averaging along the streamlines is a smoothing over ~FDOG_SMOOTH_MM: above FDOG_PPM it
    # runs on a reduced grid (the DoG itself stays at full resolution, its scales in mm unchanged)
    full = L.shape
    if ppm > FDOG_PPM * 1.05:
        s = FDOG_PPM / ppm
        size = (max(8, round(full[1] * s)), max(8, round(full[0] * s)))
        # Measured at 8 and 10 px/mm against the full computation: lines within 1 px of each other
        # (98-99 % on test_visage) and 2x faster. Adding back what the reduction takes from the DoG
        # (peaks of sharp lines 4-13 % lower) brought back grain and changed more of the selection.
        flow = _fdog_flow(cv2.resize(resp, size, interpolation=cv2.INTER_AREA),
                          cv2.resize(L, size, interpolation=cv2.INTER_AREA), FDOG_PPM)
        out = np.maximum(cv2.resize(flow, (full[1], full[0]), interpolation=cv2.INTER_CUBIC), 0)
    else:
        out = _fdog_flow(resp, L, ppm)
    with _FDOG_LOCK:
        _FDOG_CACHE[key] = out
        while len(_FDOG_CACHE) > 4:
            _FDOG_CACHE.popitem(last=False)
    return out


def _fdog_flow(resp: np.ndarray, L: np.ndarray, ppm: float) -> np.ndarray:
    """`resp` averaged along the streamlines of the contours of `L` (see _fdog_strength)."""
    # tangent of the contours (structure tensor of the first channel)
    sig = max(1.0, 0.3 * ppm)
    g = cv2.GaussianBlur(L, (0, 0), max(0.8, 0.15 * ppm))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    tx, ty = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    H, W = L.shape
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    samp = lambda img, mx, my: cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sm = max(1.0, FDOG_SMOOTH_MM * ppm)
    acc, wsum = resp.copy(), 1.0
    for sgn in (1.0, -1.0):              # both ways along the streamline through each pixel
        px, py = X.copy(), Y.copy()
        dx, dy = sgn * tx, sgn * ty
        for i in range(1, int(np.ceil(2 * sm / FDOG_STEP_PX)) + 1):
            check_cancel()
            px += FDOG_STEP_PX * dx; py += FDOG_STEP_PX * dy
            ntx, nty = samp(tx, px, py), samp(ty, px, py)
            flip = (ntx * dx + nty * dy) < 0          # the tangent has no sign: keep going forward
            ntx[flip] *= -1; nty[flip] *= -1
            n = cv2.magnitude(ntx, nty)
            ok = n > 1e-6                            # undefined direction: keep the previous one
            dx = np.where(ok, ntx / np.maximum(n, 1e-6), dx)
            dy = np.where(ok, nty / np.maximum(n, 1e-6), dy)
            u = i * FDOG_STEP_PX
            w = float(np.exp(-u * u / (2 * sm * sm)))
            acc += w * samp(resp, px, py); wsum += w
    return (acc / np.float32(wsum)).astype(np.float32)


# methods whose hysteresis reach is the zone setting `outline_follow_mm` (others: HYST_MM)
FOLLOW_METHODS = ("xdog", "fdog", "teed")
# TEED: logit above which a pixel is on a line (background ~ -0.2), strength = logit x this
TEED_EDGE, TEED_SCALE = 0.5, 10.0
# noise floor of each method (L* units): weaker responses are never candidates
_LINE_FLOOR = {"xdog": 1.5, "fdog": 1.5, "ridge": 2.0}
# hysteresis of the key-detail selection (see detect_key_details)
HYST_MM, HYST_LOSS, HYST_SCORE = 4.0, 0.6, 0.4
# DoG: its line strength is averaged along the contours (_along_contours), so a line near the
# selection limit is above or below it over long stretches: it is followed farther (default of
# the zone setting `outline_follow_mm`; with 4 mm, long clean lines get wide gaps)
HYST_MM_DOG = 12.0
# Canny / ridges: seeds = share of the sensitivity / up to this (see hyst_seed_share). Measured on
# test images: 9 / 5 keep about as much line at a sensitivity as without the hysteresis; 3 / 2
# keep about 2 to 3 times more at sensitivity 50 (chosen: the same amount looked no different)
HYST_SEED_DIV = {"canny": 3.0, "ridge": 2.0}


def thin_features(L100: np.ndarray, ppm: float, floor: float = 6.0) -> np.ndarray:
    """Thin dark or light strokes (~0.5 to ~2.5 mm wide: eyes, eyebrows, nostrils, strands) that
    the majority filter would swallow: band of strong Hessian ridge response, small specks removed."""
    scales = (0.25, 0.5, 0.9)
    # = max of _line_response(L100, ppm, "ridge", dark, scales) for dark True and False: the same
    # operations, the Hessian and the slope computed once for both
    dark, light = np.zeros(L100.shape, np.float32), np.zeros(L100.shape, np.float32)
    for smm in scales:
        sig = max(0.8, smm * ppm)
        g = cv2.GaussianBlur(L100, (0, 0), sig)
        slopes = run_inner([functools.partial(cv2.Sobel, g, cv2.CV_32F, dx, dy, ksize=3)
                            for dx, dy in ((2, 0), (0, 2), (1, 1), (1, 0), (0, 1))])

        def respond(rows):
            dxx, dyy, dxy, gx, gy = (s[rows] for s in slopes)
            tr, root = dxx + dyy, np.sqrt((dxx - dyy) ** 2 + 4 * dxy * dxy)
            gx, gy = gx / 8, gy / 8
            slope = np.sqrt(gx * gx + gy * gy) * sig
            for lam, resp in (((tr + root) / 2, dark[rows]), (-(tr - root) / 2, light[rows])):
                r = np.maximum(lam, 0) * sig * sig
                np.maximum(resp, r * np.exp(-(slope / (r + 1e-3)) ** 2 / 2), out=resp)
        run_bands(respond, len(L100))
    r = np.maximum(dark, light)
    m = (r > floor).astype(np.uint8) * 255
    return remove_small(m, max(4, int(1.0 * ppm * ppm))) > 0


def lines_into_layers(prep: Prepared, sim: np.ndarray, p: Params, region: np.ndarray | None,
                      color_ids: list, painted: np.ndarray, stages: bool = False):
    """Key-detail lines to add to the colour layers: {layer position: stroke mask (image area)}.

    `painted`: position of the last layer painting each pixel once cut (-1 = bare support).
    Lines are placed piece by piece, a piece being the part of a line over one same layer (the
    lightest one under its stroke): each piece goes to a layer painted after that one (darker
    tone, otherwise the paint would not show): the darkest layer, or (`nearest`) the one whose
    tone is closest to the piece's colour in the original, so a line may change layer on its way.
    Pieces over an area already painted by the last layer are left out (they are already cut), as
    are pieces too short to show once cut. (A whole line given to the layer most frequent under it
    lost e.g. a mouth line half over a light chin, half over the dark mask.) A given layer ("L<n>",
    beyond the last = the last): the parts of the lines over a layer painted after it are left out
    (they would be covered). With `stages`, returns the detection stages instead, the stroke
    limited to the lines added and `present` = lines already in the layers (or covered)."""
    st = detect_key_details(prep, sim, p, region, dark=True, stages=True)
    width = max(p.outline_width_mm, p.min_opening_mm * 1.05)
    k = disk(width * p.px_per_mm / 2)
    k_sil = disk(silhouette_width(p) * p.px_per_mm / 2)
    # The silhouette (one long closed line) is placed piece by piece below; the other lines whole
    # (the one of the detection: same settings and render)
    sil = st["sil"]
    if _LAYER_DEST.match(p.outline_target or ""):
        return _lines_into_layer(st, sil, k, min(int(p.outline_target[1:]), len(color_ids)) - 1,
                                 painted, stages, k_sil)
    kept = st["kept"] & ~sil if sil is not None else st["kept"]
    n, comp = cv2.connectedComponents(kept.astype(np.uint8), connectivity=8)
    if n <= 1 and sil is None:
        return dict(st, present=np.zeros_like(st["kept"])) if stages else ({}, 0)
    ys, xs = np.nonzero(comp)
    c = comp[ys, xs]
    pal = _lab(prep.palette)
    out, added = {}, 0
    present = np.zeros(comp.shape, bool)
    if len(ys):
        # pieces = (line, lightest layer under its stroke); layers are sorted light -> dark
        nl = len(color_ids)
        under = cv2.erode(painted.astype(np.int16), k)[ys, xs].astype(np.int64)
        pids, inv = np.unique(c.astype(np.int64) * (nl + 1) + under + 1, return_inverse=True)
        inv = inv.ravel()
        # mean colour of each piece in the original photo (the tone colours are measured there too)
        lab = _lab(original(prep)[ys, xs]).astype(np.float64)
        tot = np.bincount(inv, minlength=len(pids)).astype(np.float64)
        mean = np.stack([np.bincount(inv, lab[:, ch], minlength=len(pids)) for ch in range(3)], 1) \
            / np.maximum(tot, 1)[:, None]
        assign = np.full(len(pids), -1, np.int32)
        for j, pid in enumerate(pids.tolist()):
            cands = list(range(pid % (nl + 1), nl))      # layers painted after the one under the piece
            if not cands:
                continue
            if p.outline_target == "nearest":
                assign[j] = min(cands, key=lambda li: float(np.sum((pal[color_ids[li]] - mean[j]) ** 2)))
            else:
                assign[j] = cands[-1]
        a = assign[inv]
        keep = np.zeros(comp.shape, bool)
        min_size = max(2, k.shape[0])
        for li in sorted(set(assign[assign >= 0].tolist())):
            m = np.zeros(comp.shape, np.uint8)
            sel = a == li
            m[ys[sel], xs[sel]] = 1
            # pieces too short to show once cut (shorter than the stroke width): dropped
            nc, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            ok = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= min_size
            ok[0] = False
            m = ok[cc]
            if m.any():
                out[li] = cv2.dilate(m.astype(np.uint8) * 255, k)
                keep |= m
        present = (comp > 0) & ~keep
        added = len(np.unique(comp[keep]))              # lines with at least one piece added
    if sil is not None:
        # Silhouette: each piece goes to a layer darker than the lightest one painted under its
        # stroke (both sides of the edge), so that it shows at least on the lighter side; only the
        # pieces running entirely over the last layer are left out (already cut there).
        under = cv2.erode(painted.astype(np.int16), k_sil)       # lightest layer under the stroke
        orig = _lab(original(prep)).astype(np.float64).reshape(*sil.shape, 3)
        for v in np.unique(under[sil]):
            piece = sil & (under == v)
            cands = list(range(int(v) + 1, len(color_ids)))
            if not cands:
                present |= piece
                continue
            if p.outline_target == "nearest":
                mc = orig[piece].mean(axis=0)
                li = min(cands, key=lambda c: float(np.sum((pal[color_ids[c]] - mc) ** 2)))
            else:
                li = cands[-1]
            m = cv2.dilate(piece.astype(np.uint8) * 255, k_sil)
            out[li] = m if li not in out else (out[li] | m)
            added += 1
    if stages:
        stroke = np.zeros(comp.shape, bool)
        for m in out.values():
            stroke |= m > 0
        return dict(st, stroke=stroke, present=present)
    return out, added


def _lines_into_layer(st: dict, sil, k: np.ndarray, li: int, painted: np.ndarray, stages: bool,
                      k_sil: np.ndarray | None = None):
    """Lines (and silhouette) cut into the colour layer at position `li`: only where the lightest
    layer under the stroke is painted before it (elsewhere the line is already cut or would be
    covered by a later layer). Same return values as `lines_into_layers`."""
    line = st["kept"] | sil if sil is not None else st["kept"].copy()
    keep = np.zeros_like(line)
    if li >= 0 and line.any():
        under = cv2.erode(painted.astype(np.int16), k)           # lightest layer under the stroke
        keep = line & (under < li)
        # pieces left by the cut shorter than the stroke width: dropped (nothing would show)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
        size = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        ok = size >= max(2, k.shape[0])
        ok[0] = False
        keep = ok[comp]
    present = line & ~keep
    stroke = cv2.dilate(keep.astype(np.uint8) * 255, k)
    if sil is not None and k_sil is not None and k_sil.shape != k.shape:   # silhouette: its own width
        stroke = cv2.dilate(mask255(keep & ~sil), k) \
            | cv2.dilate(mask255(keep & sil), k_sil)
    if stages:
        return dict(st, stroke=stroke > 0, present=present)
    if not keep.any():
        return {}, 0
    return {li: stroke}, cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)[0] - 1


def outline_keep_share(sensitivity: float) -> float:
    """Share of the candidate edge points kept by the outline sensitivity (0..100), progressive
    scale: 1 % at 0, 95 % at 100, each step multiplies it by ~1.05."""
    return 0.01 * 95.0 ** (float(np.clip(sensitivity, 0, 100)) / 100.0)


def hyst_seed_share(method: str, keep_share: float) -> float:
    """Share of the candidate points the selection starts from, before the hysteresis extends them
    along their lines. DoG: the share of the sensitivity (its scale was calibrated with the
    hysteresis). Canny / ridges: fewer (`HYST_SEED_DIV`), otherwise a sensitivity would keep far
    more line than when they were selected point by point."""
    d0 = HYST_SEED_DIV.get(method)
    if d0 is None:
        return keep_share
    # the divisor fades out towards the top of the scale, where nearly every point is kept anyway
    return keep_share / (1.0 + (d0 - 1.0) * (1.0 - keep_share) ** 3)


GAP_JITTER_MAX = 80.0                   # % (beyond, two interruptions may fall on the same place)


def _gap_spacings(n: int, jitter: float, seed: int) -> np.ndarray:
    """`n` relative distances between interruptions (1 = the distance set), each varying at random
    by up to `jitter` % either way. Seeded: the same settings give the same stencils."""
    if jitter <= 0 or n <= 0:
        return np.ones(max(n, 0))
    u = np.random.default_rng(seed).uniform(-1.0, 1.0, n)
    return 1.0 + (jitter / 100.0) * u


def gap_lines(line: np.ndarray, ppm: float, every_mm: float, gap_mm: float,
              width_mm: float, jitter: float = 0.0) -> tuple[np.ndarray, np.ndarray | None]:
    """Interrupts any line drawing (one-pixel lines, drawn `width_mm` wide) every `every_mm`
    measured along each line (varying at random by up to `jitter` % so that the line does not look
    dotted) over `gap_mm`, so that long or closed lines do not cut pieces out. Returns (line, zones
    of the interruptions).
    Each line is followed from one of its ends (any point of a closed one): the interruptions fall
    where the distance along the line crosses every_mm / 2, then every every_mm (each branch of a
    fork gets its own); a closed line shorter than that gets one, opposite its start. (Measured in a
    straight line over all the lines at once, two lines side by side shared their interruptions:
    the two edges of an arm, a few mm apart, got one every 35 mm between them.)"""
    every = every_mm * ppm
    if every <= 0 or not line.any():
        return line, None
    r = max(1, int(round((gap_mm + width_mm) * ppm / 2)))
    m = np.ascontiguousarray(line, dtype=bool)
    H, W = m.shape
    ys, xs = np.nonzero(m)
    n = len(ys)
    idx = np.full((H + 2, W + 2), -1, np.int64)
    idx[ys + 1, xs + 1] = np.arange(n)
    offs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    nb = np.stack([idx[ys + 1 + dy, xs + 1 + dx] for dy, dx in offs], axis=1)     # (n, 8), -1 = none
    deg = (nb >= 0).sum(axis=1)
    ncomp, comp_img = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    comp = comp_img[ys, xs]
    # start of each line: its first end in raster order, otherwise (closed line) its first point
    seeds = {}
    for i in np.flatnonzero(deg <= 1).tolist():
        seeds.setdefault(int(comp[i]), i)
    first = np.full(ncomp, -1, np.int64)
    first[comp[::-1]] = np.arange(n)[::-1]          # first point of each line
    for c in range(1, ncomp):
        seeds.setdefault(c, int(first[c]))
    # distance along the lines from the starts (Dijkstra on the line pixels, 8-connected)
    dist = [math.inf] * n
    heap = []
    for i in seeds.values():
        dist[i] = 0.0
        heap.append((0.0, i))
    nbl = nb.tolist()
    steps = (1.0, 1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0))
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j, w in zip(nbl[i], steps):
            if j >= 0 and d + w < dist[j]:
                dist[j] = d + w
                heapq.heappush(heap, (d + w, j))
    D = np.asarray(dist)
    D[~np.isfinite(D)] = 0.0
    # band of each point: number of interruption distances of its line it lies beyond
    band = np.zeros(n, np.int64)
    order = np.argsort(comp, kind="stable")
    bounds = np.searchsorted(comp[order], np.arange(1, ncomp + 1))
    for c in range(1, ncomp):
        sel = order[bounds[c - 1]:bounds[c]]
        k = int(D[sel].max() // (every * 0.2)) + 2      # enough distances even at -80 %
        w = _gap_spacings(k, jitter, c)
        at = (np.cumsum(w) - 0.5 * w[0]) * every
        band[sel] = np.searchsorted(at, D[sel], side="right")
    # an interruption where the band goes up from a neighbour: one per crossing (cluster of points)
    nb_band = np.where(nb >= 0, band[np.maximum(nb, 0)], np.iinfo(np.int64).max)
    cross = band > nb_band.min(axis=1)
    cm = np.zeros((H, W), np.uint8)
    cm[ys[cross], xs[cross]] = 1
    nc, cl = cv2.connectedComponents(cm, connectivity=8)
    centres = []
    if nc > 1:
        cidx = np.flatnonzero(cross)
        lab = cl[ys[cidx], xs[cidx]]
        _, pick = np.unique(lab, return_index=True)
        centres = [(int(xs[i]), int(ys[i])) for i in cidx[pick]]
    has = np.zeros(ncomp, bool)
    has[comp[cross]] = True
    for c in range(1, ncomp):                      # closed line too short: one, opposite its start
        if not has[c] and deg[seeds[c]] >= 2:
            sel = order[bounds[c - 1]:bounds[c]]
            far = int(sel[np.argmax(D[sel])])
            if D[far] * 2 >= 4 * r:                  # a real loop, not a blob
                centres.append((int(xs[far]), int(ys[far])))
    zones = np.zeros(line.shape, np.uint8)
    for x, y in centres:
        cv2.circle(zones, (x, y), r, 1, -1)
    zones = zones > 0
    return line & ~zones, zones


def _absorb_small_zones(lab: np.ndarray, min_px: float) -> np.ndarray:
    """Label map where the zones smaller than `min_px` pixels take the tone of the zones around them
    (each pixel the one of the nearest pixel kept: a small zone between two may be shared)."""
    small = np.zeros(lab.shape, bool)
    for t in np.unique(lab).tolist():
        check_cancel()
        _, cc, st, _ = cv2.connectedComponentsWithStats((lab == t).astype(np.uint8), connectivity=4)
        tiny = st[:, cv2.CC_STAT_AREA] < min_px
        tiny[0] = False                 # component 0: the other tones
        if tiny.any():
            small |= tiny[cc]
    if not small.any() or small.all():
        return lab
    _, near = cv2.distanceTransformWithLabels(small.astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(~small)
    lut = np.zeros(int(near.max()) + 1, lab.dtype)
    lut[near[ys, xs]] = lab[ys, xs]
    out = lab.copy()
    out[small] = lut[near[small]]
    return out


def _smooth_zones(lab: np.ndarray, sigma: float) -> np.ndarray:
    """Label map with smoother limits: each pixel takes the tone most present around it (Gaussian
    weights of standard deviation `sigma` pixels)."""
    best = np.full(lab.shape, -1.0, np.float32)
    out = lab.copy()
    for t in np.unique(lab).tolist():
        check_cancel()
        s = cv2.GaussianBlur((lab == t).astype(np.float32), (0, 0), sigma)
        upd = s > best
        out[upd] = t
        best[upd] = s[upd]
    return out


def _nearest_line(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For every pixel: distance (px) to the nearest pixel of `line` and the position of that pixel
    in (ys, xs) = np.nonzero(line). Returns (distance, position, ys, xs)."""
    dist, near = cv2.distanceTransformWithLabels((~line).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(line)
    pos = np.zeros(int(near.max()) + 1, np.int64)
    pos[near[ys, xs]] = np.arange(len(ys))
    return dist, pos[near], ys, xs


def zone_limits(prep: Prepared, p: Params, support) -> tuple:
    """Limits between the tone zones (colouring-book lines), with the colouring book's own settings:
    small zones absorbed, zones smoothed, limits between close tones left out, only inside the
    chosen mask, edge of the area coloured. Returns (one-pixel line, darker of the two tones each
    line pixel separates, contrast across it (ΔE), label map the limits were traced on)."""
    ppm = p.px_per_mm
    lab = prep.labels
    if p.line_zones_min_area_mm2 > 0:
        lab = _absorb_small_zones(lab, p.line_zones_min_area_mm2 * ppm * ppm)
    if p.line_zones_smooth_mm > 0:
        lab = _smooth_zones(lab, p.line_zones_smooth_mm * ppm)
    pal = _lab(prep.palette)
    Lt = pal[:, 0]
    dmat = np.linalg.norm(pal[:, None, :] - pal[None, :, :], axis=2).astype(np.float32)
    line = np.zeros(lab.shape, bool)
    darker = np.full(lab.shape, -1, np.int32)
    de = np.zeros(lab.shape, np.float32)
    for a, b, sl in ((lab[:, :-1], lab[:, 1:], (slice(None), slice(1, None))),
                     (lab[:-1], lab[1:], (slice(1, None), slice(None)))):
        diff = a != b
        dab = dmat[a, b]
        if p.line_zones_min_de > 0:     # close tones: no limit between them
            diff &= dab >= p.line_zones_min_de
        d = np.where(Lt[a] <= Lt[b], a, b)
        line[sl] |= diff
        darker[sl][diff] = d[diff]
        de[sl][diff] = dab[diff]
    area = None                         # removed background and chosen mask: only the limits inside
    for m in (prep.fg, getattr(prep, "zones_area", None)):
        if m is not None:
            area = m if area is None else (area & m)
    if area is not None:
        line &= cv2.erode(area.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bd = max(2, int(round(0.5 * ppm)))  # the image's own edge is not a limit
    line[:bd, :] = False; line[-bd:, :] = False; line[:, :bd] = False; line[:, -bd:] = False
    if p.line_zones_frame:              # edge of the area coloured, its stroke inside it
        w = max(p.line_zones_width_mm, p.line_zones_width_max_mm, p.min_opening_mm * 1.05)
        r = max(bd, int(math.ceil(w * ppm / 2)) + 1)
        inside = np.ones(lab.shape, np.uint8) if area is None else area.astype(np.uint8)
        inside = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] > r
        edge = inside & ~(cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        line |= edge
        darker[edge] = lab[edge]        # the tone of the zone it closes, its contrast with the support
        de[edge] = np.linalg.norm(pal - _lab(support)[0], axis=1).astype(np.float32)[lab[edge]]
    n, lab_c, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), connectivity=8)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = length >= max(2, int(p.line_zones_min_length_mm * ppm))
    keep[0] = False
    return keep[lab_c], darker, de, lab


def line_stencils(prep: Prepared, p: Params, entries: list, groups: dict, support: np.ndarray,
                  place, fx: dict | None = None, manual: "ManualBridges | None" = None) -> list:
    """Stencils of the "line" style: no flat colour, only lines, one stencil per line colour
    (sprayed from the lightest to the darkest). Sources: key details found against the bare
    support, silhouette of a mask, limits between the tone zones (colouring book).
    `fx`: effects per stencil number (see `effects.parse`), each applied to its stencil alone.
    `manual`: manual bridges, matched to the stencils by their colour."""
    H, W = prep.labels.shape
    ppm = p.px_per_mm
    flat = np.empty((H, W, 3), np.uint8)
    flat[:] = np.asarray(support, np.uint8)
    def gcol(g):                        # colour of an outline layer (no colour layers here:
        g = g if g in groups else next(iter(groups), None)   # darkest / nearest = the first one)
        pg = group_params(p, groups[g]) if g else p
        return g or "A", np.asarray(outline_color(prep, support, pg), np.uint8)

    def colour(h):                      # own colour, or automatic: the most contrast with the support
        return (hex_to_bgr(h).astype(np.uint8) if h.startswith("#")
                else np.asarray(outline_color(prep, support, replace(p, outline_auto_color=True)), np.uint8))

    parts = []                          # (one-pixel line, colour, source, line width mm)
    zones = np.zeros((H, W), bool)
    for pe, reg, dest, is_sil in entries:
        if is_sil:
            continue
        g, c = gcol(dest)
        st = detect_key_details(prep, flat, pe, reg, outline_is_dark(c, support), stages=True)
        w = max(pe.outline_width_mm, p.min_opening_mm * 1.05)
        ln, z = st["kept"], st["gap_zones"]     # interrupted by detect_key_details
        parts.append((ln, c, "details:" + g, w))
        if z is not None:
            zones |= z
    if p.outline_subject:
        ln, z = subject_silhouette(prep, p, None, gaps=True)
        if ln is not None:
            parts.append((ln, colour(p.line_sil_color), "silhouette", silhouette_width(p)))
            if z is not None:
                zones |= z
    if p.line_zones:                    # colouring book: its own settings only
        wz = max(p.line_zones_width_mm, p.min_opening_mm * 1.05)
        wz2 = max(p.line_zones_width_max_mm, wz) if p.line_zones_width_max_mm > 0 else wz
        ln, darker, de, zlab = zone_limits(prep, p, support)
        ln, z = gap_lines(ln, ppm, p.line_zones_gap_every_mm, p.line_zones_gap_mm, wz2,
                          p.line_zones_gap_jitter)
        if z is not None:
            zones |= z
        wmap = None                     # width (mm) of each line pixel, growing with the contrast
        if wz2 > wz and ln.any():
            lo, hi = float(de[ln].min()), float(de[ln].max())
            wmap = wz + (wz2 - wz) * np.clip((de - lo) / max(hi - lo, 1e-6), 0, 1)
        stroke = None                   # None: each line pixel drawn as a disk of the width, centred
        if wmap is not None or p.line_zones_pos != "center":
            def stroke(sub, wmap=wmap, wz=wz, darker=darker, zlab=zlab):
                """Stroke of the limits `sub`: their width at the nearest limit pixel, centred on the
                limit or all on the side of its darker / lighter zone."""
                dist, k, ys, xs = _nearest_line(sub)
                w = (wmap[ys, xs] if wmap is not None else np.full(len(ys), wz, np.float32)) * ppm
                wk = w[k]
                if p.line_zones_pos == "center":
                    band = dist <= wk / 2
                else:
                    # + 1 px: as wide as a centred stroke, which also holds the limit pixel
                    dark = zlab == darker[ys, xs][k]
                    band = (dist <= wk + 1) & (dark if p.line_zones_pos == "dark" else ~dark)
                return band.astype(np.uint8) * 255
        if p.line_zones_color == "tones":
            paints = parse_tone_colors(p.layer_colors)
            for t in np.unique(darker[ln]).tolist():
                if t >= 0:
                    c = paints.get(t, prep.palette[t].astype(np.uint8))
                    parts.append((ln & (darker == t), c, f"tone{t}", wz2, stroke))
        else:
            c = (hex_to_bgr(p.line_zones_color).astype(np.uint8) if p.line_zones_color.startswith("#")
                 else np.asarray(outline_color(prep, support, replace(p, outline_auto_color=True)), np.uint8))
            parts.append((ln, c, "zones", wz2, stroke))
    wmax = max([pt[3] for pt in parts] + [p.min_opening_mm * 1.05])
    # the interruptions of a line stay free of every other line
    free = ~(cv2.dilate(zones.astype(np.uint8), disk(wmax * ppm / 2)) > 0)
    by_colour: dict[str, list] = {}
    for ln, c, src, w, *make in parts:
        ln = ln & free
        if not ln.any():
            continue
        g = by_colour.setdefault(bgr_hex(c), [np.zeros((H, W), np.uint8), [], np.asarray(c, np.uint8)])
        if make and make[0] is not None:    # own stroke (colouring book: width, position)
            g[0] |= make[0](ln)
        else:                               # each line its own width
            g[0] |= cv2.dilate(ln.astype(np.uint8) * 255, disk(w * ppm / 2))
        if src not in g[1]:
            g[1].append(src)
    order = sorted(by_colour.values(), key=lambda g: -float(_lab(g[2].reshape(1, 3))[0, 0]))  # light first
    layers, done = [], []
    by_layer = manual.assign("line", [(i + 1, c) for i, (_t, _s, c) in enumerate(order)]) if manual else {}
    for i, (target, srcs, c) in enumerate(order):
        cleaned = clean_mask(target, p)
        lost = cv2.bitwise_xor(cleaned, target)
        if fx and fx.get(i + 1):
            cleaned = fxmod.apply_alone(cleaned, fx[i + 1], p, prep.resized, prep.off_px, done, prep.fx_areas)
        done.append(cleaned)
        opening = place(cleaned)
        mine = by_layer.get(i + 1, [])
        merged, n_merged = merge_line_islands(opening, p, c, support)
        s = opening.copy()                 # manual bridges after the merges (see layer_job)
        m_drawn, forbid = manual.apply(opening, i + 1, mine) if manual else ([], None)
        pre = opening.copy() if manual and needs_pre(manual.segments(mine)) else None
        held = hold_material(opening, layer_params(p, i + 1), None, forbid, m_drawn)
        if manual:
            held, l_drawn = manual.late(opening, pre, i + 1, mine, held, m_drawn)
            m_drawn = m_drawn + l_drawn
        else:
            held = (*held, loose_pieces(opening, p))
        cut = _bridge_cut(s, opening)
        bridges, n_isl, n_short, n_struct, n_weak, n_loose = held
        layers.append(Layer(index=i + 1, color=c, target=target, opening=opening,
                            lost=lost, bridges=m_drawn + bridges,
                            paths=vectorize(opening, p), islands=n_isl, short_islands=n_short,
                            struct_bridges=n_struct, weak_spots=len(n_weak), weak_points=_weak_mm(n_weak, p),
                            loose_pieces=n_loose,
                            merged=merged, n_merged=n_merged, kind="outline", sources=tuple(srcs),
                            manual_bridges=len(m_drawn), bridge_cut=cut))
    return layers


def silhouette_width(p: Params) -> float:
    """Width of the silhouette stroke: its own (0, settings of earlier versions: that of the key-detail
    lines); at least the minimum opening."""
    return max(p.outline_subject_width_mm or p.outline_width_mm, p.min_opening_mm * 1.05)


def subject_silhouette(prep: Prepared, p: Params, sim: np.ndarray | None = None,
                       gaps: bool = False):
    """One-pixel line along the outline of the selected subject (option `outline_subject`):
    smoothed, not drawn along the image edges, pieces shorter than the minimum line length removed.
    `outline_subject_pos`: the stroke is centred on the outline, or the line is moved by half the
    stroke width so that the stroke lies just outside or just inside it.

    `outline_subject_weak` + `sim` (simulated render of the colour layers): only the parts of the
    edge that the render shows poorly (colour difference across the edge below `outline_subject_de`).
    `outline_subject_gap_every_mm`: the line is interrupted at regular intervals along its length
    (varying at random by up to `outline_subject_gap_jitter` %), so that a closed silhouette does not cut the subject out as one big island (each interruption
    is a built-in bridge). With `gaps`, returns (line, zones of the interruptions) - the other
    lines must leave these zones empty too - otherwise the line alone."""
    none = (None, None) if gaps else None
    subj = prep.subject
    if subj is None and p.outline_subject_mask == "subject":
        subj = prep.fg                      # without the server: the cut-out subject
    if not p.outline_subject or subj is None or not subj.any() or subj.all():
        return none
    ppm = p.px_per_mm
    edge = cv2.GaussianBlur(subj.astype(np.float32), (0, 0), max(0.8, 0.4 * ppm)) > 0.5
    k3 = np.ones((3, 3), np.uint8)
    b = max(2, int(round(0.5 * ppm)))       # the image's own edge is not an outline

    def border(a: np.ndarray) -> np.ndarray:
        ln = a & ~cv2.erode(a.astype(np.uint8), k3).astype(bool)
        ln[:b, :] = False; ln[-b:, :] = False; ln[:, :b] = False; ln[:, -b:] = False
        return ln

    width = silhouette_width(p)
    half = disk(width * ppm / 2)            # the structuring element of the stroke
    shift = 0
    m = edge
    if p.outline_subject_pos != "center":
        shift = half.shape[0] // 2
        if p.outline_subject_pos == "outside":   # one pixel more: the stroke starts just past the edge
            m = cv2.dilate(cv2.dilate(edge.astype(np.uint8), half), k3) > 0
        else:
            m = cv2.erode(edge.astype(np.uint8), half) > 0
        if not m.any():                     # subject thinner than the stroke
            return none
    line = border(m)
    min_px = max(2, int(p.outline_subject_min_length_mm * ppm))
    if p.outline_subject_weak and sim is not None and line.any():
        # colour of the render on each side of the edge (normalised Gaussian means, ~1.5 mm)
        lab = cv2.cvtColor(np.asarray(sim, np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        sig = max(1.0, 1.5 * ppm)
        sides = []
        for w in (edge.astype(np.float32), (~edge).astype(np.float32)):
            den = cv2.GaussianBlur(w, (0, 0), sig) + 1e-6
            sides.append(np.dstack([cv2.GaussianBlur(lab[..., c] * w, (0, 0), sig) / den for c in range(3)]))
        de = np.sqrt(((sides[0] - sides[1]) ** 2).sum(axis=2))
        weak = border(edge) & (de < p.outline_subject_de)   # measured on the outline itself
        # bridge short strong parts (a few mm) so the line is not chopped into dashes
        line &= cv2.dilate(weak.astype(np.uint8), disk(max(1.0, 1.5 * ppm) + shift)) > 0
    n, lab_c, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), connectivity=8)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = length >= min_px
    keep[0] = False
    line = keep[lab_c]
    if not line.any():
        return none
    zones = None
    every = p.outline_subject_gap_every_mm * ppm
    if every > 0:
        r = (p.outline_subject_gap_mm + width) * ppm / 2     # stroke half-width + half the gap
        centres = []
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for ci, c in enumerate(contours):
            pts = c[:, 0, :]
            on = line[pts[:, 1], pts[:, 0]]
            if not on.any():
                continue
            closed = bool(on.all())
            # runs of contour points on the kept line (the contour is cyclic: start at a gap)
            if not closed:
                k0 = int(np.argmin(on))
                pts, on = np.roll(pts, -k0, axis=0), np.roll(on, -k0)
            idx = np.flatnonzero(on)
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            for ri, run in enumerate(runs):
                q = pts[run].astype(np.float64)
                steps = np.hypot(*np.diff(q, axis=0).T)
                if closed:
                    steps = np.append(steps, np.hypot(*(q[0] - q[-1])))
                s_ = np.concatenate([[0.0], np.cumsum(steps)])
                L = float(s_[-1])
                # k pieces of line between the interruptions, of random relative lengths w
                if closed:
                    k = max(1, int(round(L / every)))
                    w = _gap_spacings(k, p.outline_subject_gap_jitter, 1000 * ci + ri)
                    at = (np.concatenate([[0.0], np.cumsum(w)[:-1]]) + 0.5 * w[0]) * L / w.sum()
                else:
                    k = int(L // every) + 1
                    w = _gap_spacings(k, p.outline_subject_gap_jitter, 1000 * ci + ri)
                    at = np.cumsum(w)[:-1] * L / w.sum()
                for a in at:
                    j = min(int(np.searchsorted(s_, a)), len(q) - 1)
                    centres.append(q[j])
        if centres:
            zones = np.zeros(line.shape, np.uint8)
            for x, y in centres:
                cv2.circle(zones, (int(round(x)), int(round(y))), max(1, int(round(r))), 1, -1)
            zones = zones > 0
            line &= ~zones
    if gaps:
        return (line, zones) if line.any() else none
    return line if line.any() else None


def _zone_lines(entries: list) -> dict:
    """Line counts of the whole-line zones of the last search: {zone id: (kept, detected)}."""
    out = {}
    for pe, *_ in entries:
        c = getattr(pe, "_line_counts", None)
        if c is not None and getattr(pe, "_zone", None):
            out[pe._zone] = c
    return out


LINE_FLOOR = 0.05      # whole lines: weakest relative mark reached at sensitivity 100


def line_threshold(sens: float) -> float:
    """Whole lines: minimum mark of a line, as a share of the mark of the most marked lines of the
    zone (90th percentile of the line marks), for a detection sensitivity 0..100. Logarithmic
    (contrast is perceived as ratios): 100 % at 0, ~22 % at 50, 5 % at 100."""
    return LINE_FLOOR ** (float(np.clip(sens, 0, 100)) / 100.0)


def line_sensitivity(rel: np.ndarray) -> np.ndarray:
    """Inverse of line_threshold: sensitivity from which a line of relative mark `rel` is kept."""
    return np.clip(100.0 * np.log(np.maximum(rel, 1e-9)) / np.log(LINE_FLOOR), 0, 100)


def _line_marks(cand: np.ndarray, score: np.ndarray, ppm: float, min_len_mm: float):
    """Candidate points grouped into lines (small gaps rejoined): (labels, ids of the lines long
    enough, mark of each line = median importance of its points)."""
    joined = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, disk(max(1.0, 0.3 * ppm)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    if n <= 1:
        return lab, np.zeros(0, np.int64), np.zeros(max(n, 1))
    lab_c = lab[cand]
    cnt = np.bincount(lab_c, minlength=n)
    order = np.argsort(lab_c, kind="stable")
    labs, vals = lab_c[order], score[cand][order]
    starts = np.searchsorted(labs, np.arange(n))
    ends = np.searchsorted(labs, np.arange(n), side="right")
    med = np.zeros(n)
    for i in range(1, n):
        if ends[i] > starts[i]:
            med[i] = float(np.median(vals[starts[i]:ends[i]]))
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    ok = (length >= max(2, int(min_len_mm * ppm))) & (cnt > 0)
    ok[0] = False
    return lab, np.flatnonzero(ok), med


def _whole_lines(cand: np.ndarray, score: np.ndarray, sens: float, ppm: float,
                 min_len_mm: float) -> tuple[np.ndarray, tuple]:
    """Selection by whole lines in the zone: each line whose mark reaches the detection threshold
    (`line_threshold(sens)` x the mark of the most marked lines of the zone) is kept, whole. Lines
    shorter than the minimum length are not candidates. Returns (points, (kept, detected, steps))."""
    lab, ids, med = _line_marks(cand, score, ppm, min_len_mm)
    if not len(ids):
        return np.zeros(cand.shape, bool), (0, 0, [])
    ref = float(np.percentile(med[ids], 90))
    keep = np.zeros(len(med), bool)
    keep[ids[med[ids] >= line_threshold(sens) * ref]] = True
    # sensitivity from which each line appears (marks on the slider)
    steps = sorted(round(float(x), 1) for x in line_sensitivity(med[ids] / max(ref, 1e-9)))
    return cand & keep[lab], (int(keep.sum()), len(ids), steps)


def _thin(m: np.ndarray) -> np.ndarray:
    """One-pixel centre lines of a mask (Zhang-Suen thinning)."""
    img = m.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(x.astype(np.int16) for x in nb[:8])
            A = sum(((nb[i] == 0) & (nb[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c1, c2 = p2 * p4 * p6, p4 * p6 * p8
            else:
                c1, c2 = p2 * p4 * p8, p2 * p6 * p8
            rm = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & (c1 == 0) & (c2 == 0)
            if rm.any():
                img[rm] = 0
                changed = True
        if not changed:
            return img > 0


def _close_lines(lines: np.ndarray, stroke: np.ndarray, p: Params, region: np.ndarray | None):
    """Lines of a zone closer to each other than the minimum material strip: the material limits
    would open the strip between them (a flat area). Strip by strip, the two pieces of line along
    it are replaced by one: their median line (`median`), or the piece farther from / closer to
    the centre of the zone (`outer` / `inner`); the other lines are left alone.
    Returns (lines, stroke)."""
    ppm = p.px_per_mm
    r_close = p.min_strip_mm * ppm / 2
    if r_close < 0.5 or not stroke.any():
        return lines, stroke
    closed = cv2.morphologyEx(stroke, cv2.MORPH_CLOSE, disk(r_close)) > 0
    fill = closed & (stroke == 0)
    if not fill.any():
        return lines, stroke
    w_px = max(p.outline_width_mm, p.min_opening_mm * 1.05) * ppm
    mode = p.outline_close_lines
    ref = region if region is not None and region.any() else lines
    cy, cx = (float(v.mean()) for v in np.nonzero(ref))       # centre of the zone
    out = lines.copy()
    H, W = lines.shape
    m = int(np.ceil(w_px + 4))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 3:
            continue
        ya, yb, xa, xb = max(0, y - m), min(H, y + h + m), max(0, x - m), min(W, x + w + m)
        strip = (lab[ya:yb, xa:xb] == i).astype(np.uint8)
        along = cv2.dilate(strip, disk(w_px / 2 + 2)) > 0          # the strip and the two strokes beside it
        sides = lines[ya:yb, xa:xb] & along                        # the pieces of line along the strip
        if not sides.any():
            continue
        if mode == "median":
            band = (closed[ya:yb, xa:xb] & along) | (strip > 0)
            centre = _thin(band)
            out[ya:yb, xa:xb] = (out[ya:yb, xa:xb] & ~sides) | centre
            continue
        k, pl_ = cv2.connectedComponents(sides.astype(np.uint8), connectivity=8)
        if k <= 2:                       # a single piece (the two lines join here): left as is
            continue
        py, px = np.nonzero(sides)
        dist = np.hypot(px + xa - cx, py + ya - cy)
        lbl = pl_[py, px]
        mean = np.bincount(lbl, dist, minlength=k) / np.maximum(np.bincount(lbl, minlength=k), 1)
        cand = np.arange(1, k)
        keep = cand[np.argmax(mean[1:])] if mode == "outer" else cand[np.argmin(mean[1:])]
        drop = sides & (pl_ != keep)
        out[ya:yb, xa:xb] &= ~drop
    stroke = cv2.dilate(out.astype(np.uint8) * 255, disk(w_px / 2))
    return out, stroke


def detail_image(prep: Prepared, p: Params) -> np.ndarray:
    """Image the key-detail lines of a zone are looked for in: the preprocessed image, plus the
    zone's own local contrast (`outline_clahe`, same scale as `pre_clahe`), which the layers never see."""
    if p.outline_clahe <= 0:
        return prep.resized
    lab = cv2.cvtColor(prep.resized, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.0 + p.outline_clahe / 100.0 * 4.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


_GRAD_CACHE: OrderedDict = OrderedDict()    # local contrast of the last images (see _image_grad)
_GRAD_LOCK = threading.Lock()


def _image_grad(img: np.ndarray, ppm: float, make) -> np.ndarray:
    """Local contrast of an image (`make()`: gradient magnitude of its L*a*b*), cached by content:
    the zones and the silhouette of one computation measure it on the same images (original,
    render of the layers), each zone once otherwise. Read-only (shared)."""
    h = blake2b(digest_size=16)
    h.update(_buffer(img))
    key = (h.hexdigest(), img.shape, img.dtype.str, round(ppm, 3))
    with _GRAD_LOCK:
        if key in _GRAD_CACHE:
            _GRAD_CACHE.move_to_end(key)
            return _GRAD_CACHE[key]
    g = make()
    g.setflags(write=False)
    with _GRAD_LOCK:
        _GRAD_CACHE[key] = g
        while len(_GRAD_CACHE) > 4:
            _GRAD_CACHE.popitem(last=False)
    return g


_BYTE01 = np.arange(256, dtype=np.float32) / 255.0


def _lab01(img: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (float) of a BGR 8-bit image."""
    return cv2.cvtColor(cv2.LUT(img, _BYTE01), cv2.COLOR_BGR2LAB)


def _lab_grad(labimg: np.ndarray, ppm: float) -> np.ndarray:
    """Gradient magnitude of a L*a*b* image (local contrast, the three channels together)."""
    sig = max(0.7, 0.12 * ppm)

    def slope2(c):
        ch = cv2.GaussianBlur(labimg[..., c], (0, 0), sig)
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        return gx * gx + gy * gy
    g2, *more = run_inner([functools.partial(slope2, c) for c in range(3)])
    for g in more:                        # (summed in the order of the channels)
        g2 += g
    return np.sqrt(g2, out=g2)


def _follow(sel: np.ndarray, weak: np.ndarray, steps: int) -> np.ndarray:
    """`sel` grown inside `weak` (bool), one pixel (8 neighbours) per step. Only the front is
    followed: the lines are a small part of the image, that many dilations of it are slow."""
    H, W = sel.shape
    w = W + 2                             # padded by one pixel: the neighbours never wrap
    out, free = np.zeros((H + 2, w), bool), np.zeros((H + 2, w), bool)
    out[1:-1, 1:-1] = sel
    free[1:-1, 1:-1] = weak & ~sel
    of, ff = out.ravel(), free.ravel()
    around = np.array([-w - 1, -w, 1 - w, -1, 1, w - 1, w, w + 1])
    front = np.flatnonzero(ff)
    front = front[of[front[:, None] + around].any(axis=1)]
    for _ in range(steps):
        if not len(front):
            break
        of[front] = True
        ff[front] = False
        near = (front[:, None] + around).ravel()
        front = np.unique(near[ff[near]])
    return out[1:-1, 1:-1].copy()


# Candidate lines of the last zones (step 1 of detect_key_details, from the image alone): computed
# in advance while the colour layers are made (_prefetch_lines), and kept for the next computations
# (most changes leave the image and the zone's method as they are). Keyed by the content of the
# preprocessed image (a change of the tones, their number or the detail, prepares the same one again)
# and the settings involved.
_CAND_CACHE: OrderedDict = OrderedDict()     # key -> Future of (ref, strength, edges)
_CAND_LOCK = threading.Lock()
_CAND_MAX = 3


def image_digest(prep: Prepared) -> str:
    if not prep.digest:
        prep.digest = blake2b(_buffer(prep.resized), digest_size=16).hexdigest()
    return prep.digest


def _cand_key(prep: Prepared, p: Params, dark: bool, region: np.ndarray | None) -> tuple:
    method = p.outline_method
    rkey = None
    if method in ("xdog", "fdog") and region is not None:   # their noise floor is measured in the zone
        h = blake2b(digest_size=16)
        h.update(_buffer(region))
        rkey = (h.hexdigest(), region.shape)
    return (image_digest(prep), prep.resized.shape, round(p.px_per_mm, 3), float(p.outline_clahe), method,
            None if method == "teed" else p.outline_channel,
            bool(dark) if method in ("xdog", "fdog", "ridge") else None, rkey)


def _compute_candidates(prep: Prepared, p: Params, dark: bool, region: np.ndarray | None) -> tuple:
    """(image searched, line strength, candidate line points) of a zone, by its method (see
    detect_key_details); read-only arrays."""
    ppm = p.px_per_mm
    method = p.outline_method
    ref = detail_image(prep, p)
    lab_ref = None if method == "teed" else _lab01(ref)
    check_cancel()
    if method == "teed":
        # learned edges (TEED): one centre line per edge (crest of the network's smoothed
        # logits; a skeleton of its lines gave the same lines 5x slower); the strength is the
        # network's confidence, so the sensitivity keeps the surest lines first. The channel
        # setting is not used (the network looks at the colour image).
        lg = teed.logits(ref)
        strength = np.maximum(cv2.GaussianBlur(lg, (0, 0), 1.0), 0) * TEED_SCALE
        edges = _crest(strength, TEED_EDGE * TEED_SCALE)
    elif method == "canny":
        # Canny on the luminance AND on the colour channels (a, b), to also catch details as
        # bright as their surroundings; "colour" only: on a and b (a shadow mostly changes L*).
        lab8 = cv2.cvtColor(cv2.bilateralFilter(ref, 7, 40, 5), cv2.COLOR_BGR2LAB)
        edges = np.zeros(ref.shape[:2], bool)
        chans = (1, 2) if p.outline_channel == "colour" else (0, 1, 2)
        for c, (lo, hi) in enumerate(((12, 32), (8, 20), (8, 20))):
            if c in chans:
                edges |= cv2.Canny(lab8[..., c], lo, hi, L2gradient=True) > 0
        if p.outline_channel == "colour":
            g_ab = lab_ref.copy(); g_ab[..., 0] = 0
            strength = _lab_grad(g_ab, ppm)
        else:
            strength = _image_grad(ref, ppm, lambda: _lab_grad(lab_ref, ppm))
    else:
        # chroma (C*): a black / grey line is a low-chroma line on coloured areas, whatever the
        # lighting, while the edge of a shadow over a colour is weak in it
        chroma = np.hypot(lab_ref[..., 1], lab_ref[..., 2]).astype(np.float32)
        chans = {"colour": [chroma], "both": [lab_ref[..., 0], chroma]}.get(p.outline_channel, [lab_ref[..., 0]])
        if method == "fdog":
            strength = _fdog_strength(chans, ppm, dark)
        else:
            strength = _line_response(chans[0], ppm, method, dark)
            for ch in chans[1:]:
                check_cancel()
                strength = np.maximum(strength, _line_response(ch, ppm, method, dark))
        floor = _LINE_FLOOR[method]
        if method in ("xdog", "fdog"):   # faint lines of a low-contrast image stay candidates
            floor *= _contrast_factor(lab_ref[..., 0], region)
        edges = _crest(strength, floor)
    edges.setflags(write=False)          # shared by the zones and computations (copied to change)
    return ref, strength, edges


def _line_candidates(prep: Prepared, p: Params, dark: bool, region: np.ndarray | None) -> tuple:
    """Cached _compute_candidates: a computation already running (e.g. started in advance) is
    waited for instead of being run twice."""
    key = _cand_key(prep, p, dark, region)
    for _ in range(3):
        with _CAND_LOCK:
            fut, mine = _CAND_CACHE.get(key), False
            if fut is not None:
                _CAND_CACHE.move_to_end(key)
            else:
                fut, mine = Future(), True
                _CAND_CACHE[key] = fut
                while len(_CAND_CACHE) > _CAND_MAX:
                    _CAND_CACHE.popitem(last=False)
        if mine:
            try:
                fut.set_result(_compute_candidates(prep, p, dark, region))
            except BaseException as e:
                fut.set_exception(e)
                with _CAND_LOCK:
                    if _CAND_CACHE.get(key) is fut:
                        del _CAND_CACHE[key]
                raise
            return fut.result()
        try:
            return fut.result()
        except Cancelled:                # another computation, cancelled while making it: again
            continue
    return _compute_candidates(prep, p, dark, region)


def _prefetch_lines(prep: Prepared, p: Params, entries: list, groups: dict, support: np.ndarray) -> None:
    """Starts the candidate lines of the key-detail zones and the local contrast of the original
    in the background as soon as the computation starts (they depend on the image only): they are
    found while the colour layers are cleaned and cut, and the detection then finds them in the
    caches (_line_candidates, _image_grad).
    Not cancelled with the computation (the next one usually needs the same); errors are left to
    the detection itself. `prep` may have no palette yet (prefetch_early): the zones whose lines
    depend on an automatic outline colour are then left for later."""
    if PARALLEL == "none" or not entries:
        return
    # local contrast of the original photo, which every detection compares the render with
    orig = prep.raw if prep.raw is not None else prep.resized
    ppm = p.px_per_mm
    rec = timings.current()             # computation timed: the prefetch reports to it too

    def contrast():
        try:
            with timings.use(rec):
                _image_grad(orig, ppm, lambda: _lab_grad(_lab01(orig), ppm))
        except Exception:
            pass
    _thread_pool().submit(contrast)
    for pe, reg, dest, _is_sil in entries:
        if not pe.outline:
            continue
        # polarity of the lines looked for, as the detection will ask for it (see build)
        if p.stencil_style == "line":
            g = dest if dest in groups else next(iter(groups), None)
            pg = group_params(p, groups[g]) if g else p
        elif into_layers(dest):
            pg = None                   # lines cut into the colour layers: dark lines
        elif dest in groups:
            pg = group_params(p, groups[dest])
        else:
            continue
        if pg is None or (prep.palette is None and pe.outline_method in ("canny", "teed")):
            dark = True                 # (no polarity for these methods, see _cand_key)
        elif prep.palette is None and pg.outline_auto_color:
            continue
        else:
            dark = outline_is_dark(outline_color(prep, support, pg), support)

        def run(pe=pe, reg=reg, dark=dark):
            try:
                with timings.use(rec):
                    _line_candidates(prep, pe, dark, reg)
            except Exception:
                pass
        _thread_pool().submit(run)


def prefetch_early(resized: np.ndarray, raw: np.ndarray, fg: np.ndarray | None, p: Params,
                   zone_regions: dict | None) -> None:
    """_prefetch_lines while the tones are still computed (see `prepare`, on_image)."""
    prep = Prepared(resized=resized, labels=None, palette=None, gray=False, raw=raw, fg=fg)
    entries, groups = outline_entries(p, prep, zone_regions, None)
    _prefetch_lines(prep, p, entries, groups, hex_to_bgr(p.support_color))


def detect_key_details(prep: Prepared, sim: np.ndarray, p: Params,
                       region: np.ndarray | None = None, dark: bool = True,
                       stages: bool = False):
    """Key details of the image that the flat render (simplification + airbrush blur) makes disappear.

    1. Candidate lines of the original, by the chosen method (`p.outline_method`):
       canny = sharp edges (thresholds on L*, a*, b*); xdog = drawn line (difference of Gaussians);
       fdog = drawn line averaged along the flow of the contours; ridge = centre line of thin
       strokes (Hessian); teed = learned edges (TEED network). `dark`: polarity of the lines
       for xdog / fdog / ridge.
    2. Only those where the local contrast of the simulated render is clearly lower than the
       original's are kept (lost or faded detail).
    3. Lines that are too short are removed, then thickened to the line width.
    Returns a mask (image area) of the outline stencil openings; with `stages`, a dict of the
    intermediate masks (for the detection preview): detected, selected, kept, short, stroke.
    """
    ppm = p.px_per_mm
    method = p.outline_method
    check_cancel()
    # 1. Candidate lines (none when only the silhouette is drawn): from the image alone, cached
    #    (and usually computed in advance, see _prefetch_lines)
    if p.outline:
        ref, strength, edges = _line_candidates(prep, p, dark, region)
        edges = edges.copy()
    else:
        ref = detail_image(prep, p)
        strength = _image_grad(ref, ppm, lambda: _lab_grad(_lab01(ref), ppm))
        edges = np.zeros(ref.shape[:2], bool)
    check_cancel()
    g_sim = _image_grad(sim, ppm, lambda: _lab_grad(_lab01(sim), ppm))
    check_cancel()
    # the paints reproduce the original photo: the loss of contrast is measured against it
    # (lines are still detected on the preprocessed image, sharper and more contrasted)
    orig = prep.raw if prep.raw is not None else prep.resized
    g_orig = _image_grad(orig, ppm, lambda: _lab_grad(_lab01(orig), ppm))
    check_cancel()
    b = max(2, int(round(0.5 * ppm)))   # no line on the edge of the image itself
    edges[:b, :] = False; edges[-b:, :] = False; edges[:, :b] = False; edges[:, -b:] = False
    if region is not None:               # mask painted by the user: search only inside
        edges &= region.astype(bool)
    # lines picked in the detection preview: forced into / out of the selection
    forced, excluded, hits, owner = _picked_lines(edges, p, prep)
    has_forced = forced is not None and bool(forced.any())

    def result(sel, kept, short, stroke):
        if not stages:
            return stroke
        return dict(detected=edges, selected=sel, kept=kept, short=short, stroke=stroke > 0, sil=sil,
                    forced=forced, excluded=excluded, hits=hits, pick_owner=owner)

    # 2. Loss of sharpness: share of the original's local contrast missing from the simulated render
    loss = np.clip((g_orig - g_sim) / (g_orig + 1e-3), 0, 1)
    loss = cv2.dilate(loss, disk(max(1.0, 0.4 * ppm)))      # edge position tolerance

    # 3. Point-by-point selection: importance = line strength x lost share.
    #    The sensitivity sets the share of edge points kept (from most to least important), on a
    #    progressive scale (1 % at 0, ~10 % at 50, 95 % at 100: fine control of the few-lines end).
    #    Minimum lost share: 0.5 up to 15 % kept, then down to 0.2 at 95 % (as before version 1.2).
    keep_share = outline_keep_share(p.outline_sensitivity)
    loss_min = 0.5 - 0.3 * float(np.clip((keep_share - 0.15) / 0.8, 0, 1))
    cand = edges & (loss >= loss_min)
    # effective width: never less than the material's minimum opening (otherwise not cuttable)
    width = max(p.outline_width_mm, p.min_opening_mm * 1.05)
    check_cancel()
    sil, gaps = subject_silhouette(prep, p, sim, gaps=True)   # selected subject's outline, always kept
    check_cancel()
    if not cand.any() and not has_forced:
        z = np.zeros(ref.shape[:2], bool)
        if sil is None:
            return result(z, z, z, np.zeros(ref.shape[:2], np.uint8))
        return result(z, sil, z, cv2.dilate(sil.astype(np.uint8) * 255, disk(silhouette_width(p) * ppm / 2)))
    score = strength * loss
    thr = (float(np.percentile(score[cand], 100 * (1 - hyst_seed_share(method, keep_share))))
           if cand.any() else np.inf)     # only forced lines
    sel = cand & (score >= thr)
    # Hysteresis along the lines: a selected point extends along its candidate line (up to
    # HYST_MM; DoG / FDoG / TEED: the zone setting outline_follow_mm) where the line stays nearly as
    # important. The importance of a line fluctuates
    # along it (the colour layers partly keep the edge it runs along): without this it is
    # selected in dashes that the minimum length removes. Canny and ridges start from fewer
    # points (`hyst_seed_share`), which sets how much line a sensitivity keeps.
    weak = edges & (loss >= HYST_LOSS * loss_min) & (score >= HYST_SCORE * thr)
    sel = _follow(sel, weak, int(round((p.outline_follow_mm if method in FOLLOW_METHODS else HYST_MM) * ppm)))
    if p.outline_whole_lines:
        # whole lines: their own detection sensitivity, a minimum mark measured against the most
        # marked lines of the zone
        sel, counts = _whole_lines(cand, score, p.outline_line_sens, ppm, p.outline_min_length_mm)
        object.__setattr__(p, "_line_counts", counts)
    if forced is not None:               # picked lines: whatever the sensitivity and the lost contrast
        sel = (sel | forced) & ~excluded
    # rejoin small gaps along a same line, then remove pieces that are too short
    e8 = cv2.morphologyEx(sel.astype(np.uint8) * 255, cv2.MORPH_CLOSE, disk(max(1.0, 0.3 * ppm)))
    n, lab_e, stats, _ = cv2.connectedComponentsWithStats(e8, connectivity=8)
    min_px = max(2, int(p.outline_min_length_mm * ppm))
    # approximate length of a line = its largest dimension
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = length >= min_px
    keep[0] = False
    short = (e8 > 0) & ~keep[lab_e]
    e8 = keep[lab_e].astype(np.uint8) * 255
    if forced is not None:               # forced lines: whatever their length; excluded ones stay out
        e8[forced] = 255
        e8[excluded] = 0
        short &= ~forced & ~excluded
    if gaps is not None:                # interruptions of the silhouette: no other line there either
        e8[cv2.dilate(gaps.astype(np.uint8), disk(width * ppm / 2)) > 0] = 0
    if sil is not None:
        e8[sil] = 255

    def draw(e8):
        stroke = cv2.dilate(e8, disk(width * ppm / 2))
        if sil is not None and silhouette_width(p) != width:     # the silhouette has its own width
            stroke = cv2.dilate(mask255((e8 > 0) & ~sil), disk(width * ppm / 2)) \
                | cv2.dilate(mask255((e8 > 0) & sil), disk(silhouette_width(p) * ppm / 2))
        return stroke
    stroke = draw(e8)
    if p.outline_close_lines:
        lines_1px = e8 > 0
        for _ in range(3):              # three lines close together need more than one pass
            before = int(lines_1px.sum())
            lines_1px, stroke = _close_lines(lines_1px, stroke, p, region)
            if int(lines_1px.sum()) == before:
                break
        e8 = lines_1px.astype(np.uint8) * 255
    # Interruptions of the zone's lines (`outline_gap_every_mm`), in every style and destination:
    # each one leaves material that holds what a long or closed line cuts out, like a bridge. The
    # silhouette keeps its own interruptions.
    gap_zones = None
    if p.outline_gap_every_mm > 0 and e8.any():
        own = (e8 > 0) & ~sil if sil is not None else e8 > 0
        cut, gap_zones = gap_lines(own, ppm, p.outline_gap_every_mm, p.outline_gap_mm, width,
                                   p.outline_gap_jitter)
        if gap_zones is not None:
            e8 = mask255(cut | ((e8 > 0) & sil) if sil is not None else cut)
            stroke = cv2.bitwise_and(stroke, draw(e8))
    out = result(sel, e8 > 0, short, stroke)
    if stages:
        out["gap_zones"] = gap_zones
    return out


def outline_detection(res: Result, p: Params, region: np.ndarray | None = None) -> dict:
    """Detection stages of the outline stencil for the preview, from a computed result and the
    current outline settings of `p` (colour layers and simulated render are the result's)."""
    p = replace(res.params, **{f.name: getattr(p, f.name) for f in fields(Params)
                               if f.name.startswith("outline")})
    prep = res.prepared
    if prep.fg is not None:
        region = prep.fg if region is None else (region.astype(bool) & prep.fg)
    sim = res.detect_sim_pre if (p.outline_ref == "layers" and res.detect_sim_pre is not None) else res.detect_sim
    if sim is None:      # outline off in the last computation: render of its colour layers
        sim = image_sim(replace(res, layers=[L for L in res.layers if L.kind not in ("outline", "primer")]))
    if p.outline_ref == "image":       # the image alone: compared with the bare support
        sim = np.empty(sim.shape, np.uint8)
        sim[:] = np.asarray(res.support_color, np.uint8)
    if p.outline_target == "stencil" or p.stencil_style == "line":
        if p.stencil_style == "line":   # lines searched against the bare support
            sim = np.empty(sim.shape, np.uint8)
            sim[:] = np.asarray(res.support_color, np.uint8)
        dark = outline_is_dark(outline_color(prep, res.support_color, p), res.support_color)
        return dict(detect_key_details(prep, sim, p, region, dark, stages=True), present=None)
    colour = [L for L in res.layers if L.kind not in ("outline", "primer")]
    color_ids = [i for i in range(len(prep.palette)) if i != res.support_label][:len(colour)]
    painted = res.detect_painted
    if painted is None:  # lines not merged in the last computation: its colour layers as cut
        H, W = prep.labels.shape
        X0, Y0 = res.img_off_px
        painted = np.full((H, W), -1, np.int32)
        for li, L in enumerate(colour):
            painted[L.opening[Y0:Y0 + H, X0:X0 + W] > 0] = li
    return lines_into_layers(prep, sim, p, region, color_ids, painted, stages=True)

# --------------------------------------------------------------------------
# Registration marks (exact geometry in mm, sheet coordinates)
# --------------------------------------------------------------------------

CORNER_NAMES = ("haut-gauche", "haut-droite", "bas-gauche", "bas-droite")


def _reg_layout(res: Result) -> tuple[str, list[tuple], float, list[str]]:
    """Effective shape, mark centres (sheet coordinates, mm) and width of the free band.

    Returns (shape, [(name, cx, cy, sx, sy)], band, warnings); (sx, sy) = inward direction.
    Piece by piece (pieces_alone): no mark (band 0: no layer notch either).
    """
    p = res.params
    if pieces_alone(res):
        return p.reg_shape, [], 0.0, []
    a = p.reg_size_mm
    t = max(1.0, min(a / 5, 2.5))
    W, H = res.sheet_mm
    warns = []
    shape = p.reg_shape
    if p.sheet_mode == "around":
        m = p.margin_mm
        ox, oy = res.sup_off_mm
        sw, sh = res.support_mm
        x0, y0, x1, y1 = ox, oy, ox + sw, oy + sh
        corners = [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]
        if shape == "equerre" and p.reg_corners and m < t + 1:
            warns.append(f"Marge de la feuille trop petite pour des équerres (il faut au moins {t + 1:.1f} mm) : "
                         "repères en croix à la place.")
            shape = "croix"
        pts = []
        for name, (cx, cy, sx, sy) in zip(CORNER_NAMES, corners[:p.reg_corners]):
            if shape == "equerre":
                pts.append((name, cx, cy, sx, sy))
            elif m >= a + 2:
                pts.append((name, cx - sx * m / 2, cy - sy * m / 2, sx, sy))          # in the margin
            else:
                pts.append((name, cx + sx * (a / 2 + 1), cy + sy * (a / 2 + 1), sx, sy))  # in the support corner
                if p.inner_margin_mm < a + 2 and not warns:
                    warns.append("Les repères sont placés dans les angles du support et risquent de "
                                 "chevaucher l'image : augmentez la marge de la feuille ou la marge autour de l'image ajustée.")
        return shape, pts, m, warns
    # Sheet laid INSIDE the support: no support corner to aim at -> crosses (or holes) in the border,
    # transferred in pencil onto the support using the dimensions.
    if shape == "equerre":
        shape = "croix"
    bx = (res.img_off_px[0]) / p.px_per_mm                       # actual border on the left…
    by = (res.img_off_px[1]) / p.px_per_mm
    bx2 = W - bx - res.image_mm[0]
    by2 = H - by - res.image_mm[1]
    band = max(0.0, min(bx, by, bx2, by2))
    corners = [(0, 0, 1, 1), (W, 0, -1, 1), (0, H, 1, -1), (W, H, -1, -1)]
    off = band / 2 if band >= a + 2 else a / 2 + 1
    if band < a + 2:
        warns.append(f"Bordure de la feuille trop étroite pour les repères ({band:.0f} mm, il en faut "
                     f"{a + 2:.0f}) : ils risquent de chevaucher le motif. Augmentez la bordure.")
    pts = [(name, cx + sx * off, cy + sy * off, sx, sy)
           for name, (cx, cy, sx, sy) in zip(CORNER_NAMES, corners[:p.reg_corners])]
    return shape, pts, band, warns


def registration_shapes(res: Result, layer_index: int | None = None, part: int = 0) -> tuple[list[dict], list[str]]:
    """Shapes to cut for registration. Layer notches: one per layer number, then for a stencil of a
    layer cut into several (`part`, see parts.py) an empty slot and one notch per stencil number.

    - equerre (L-bracket): L-shaped slot outside each support corner. The stencil is
      in place when the support corner exactly meets the inner corner of the L.
    - croix (cross): cross window -> the cross is transferred in pencil onto the support (at the
      given dimensions when the sheet is laid inside the support), then each layer is aligned on it.
    - rond (round): hole for registration pegs (diameter = size).
    - triangle: equilateral triangle window (side = size, point up), used as the cross.
    3 corners: the bottom-right corner is omitted, which acts as a key.
    """
    p = res.params
    a = p.reg_size_mm
    t = max(1.0, min(a / 5, 2.5))
    shape, pts, band, warns = _reg_layout(res)
    shapes = []
    for _name, px, py, sx, sy in pts:
        if shape == "equerre":
            rel = [(-t, -t), (a, -t), (a, 0), (0, 0), (0, a), (-t, a)]
            shapes.append({"type": "poly", "pts": [(px + sx * u, py + sy * v) for u, v in rel]})
        elif shape == "rond":
            shapes.append({"type": "circle", "cx": px, "cy": py, "r": a / 2})
        elif shape == "triangle":
            hh = a * 3 ** 0.5 / 4                  # half the height: centred as the cross
            shapes.append({"type": "poly", "pts": [(px, py - hh), (px + a / 2, py + hh), (px - a / 2, py + hh)]})
        else:
            half, w = a / 2, t / 2
            rel = [(-w, -half), (w, -half), (w, -w), (half, -w), (half, w), (w, w),
                   (w, half), (-w, half), (-w, w), (-half, w), (-half, -w), (-w, -w)]
            shapes.append({"type": "poly", "pts": [(px + u, py + v) for u, v in rel]})
    if p.layer_notches and layer_index and band >= 5:
        s = min(2.0, band / 6)
        gap = s * 0.8
        slots = [True] * layer_index + ([False] + [True] * part if part else [])
        total = len(slots) * s + (len(slots) - 1) * gap
        xs = res.sheet_mm[0] / 2 - total / 2
        cy = band / 2
        for k in (k for k, on in enumerate(slots) if on):
            x = xs + k * (s + gap)
            shapes.append({"type": "poly", "pts": [(x, cy - s / 2), (x + s, cy - s / 2),
                                                   (x + s, cy + s / 2), (x, cy + s / 2)]})
    return shapes, warns


def reg_shapes_json(shapes: list[dict]) -> list[dict]:
    """Registration shapes (sheet coordinates, mm) rounded for the browser."""
    out = []
    for s in shapes:
        if s["type"] == "poly":
            out.append({"type": "poly", "pts": [[round(x, 2), round(y, 2)] for x, y in s["pts"]]})
        else:
            out.append({"type": "circle", "cx": round(s["cx"], 2), "cy": round(s["cy"], 2), "r": round(s["r"], 2)})
    return out


def positioning(res: Result) -> dict:
    """Ruler dimensions (sheet laid inside the support), origin = support's top-left corner (mm).

    A cross is pencilled on the support at each dimension, then each layer is laid by
    aligning its cross windows on these marks.
    """
    p = res.params
    sw, sh = res.support_mm
    sx0, sy0, sx1, sy1 = res.sheet_rect_mm
    shape, pts, _band, _w = _reg_layout(res)
    marks = []
    for name, px, py, _sx, _sy in pts:
        x, y = sx0 + px, sy0 + py
        marks.append({"coin": name, "x": round(x, 1), "y": round(y, 1),
                      "depuis_droite": round(sw - x, 1), "depuis_bas": round(sh - y, 1),
                      "sur_support": bool(0 <= x <= sw and 0 <= y <= sh)})
    return {
        "mode": p.sheet_mode,
        "repere": "coin haut-gauche du support",
        "forme": shape,
        "feuille": {"gauche": round(sx0, 1), "haut": round(sy0, 1),
                    "droite": round(sw - sx1, 1), "bas": round(sh - sy1, 1),
                    "largeur": round(sx1 - sx0, 1), "hauteur": round(sy1 - sy0, 1)},
        "reperes": marks,
    }


# --------------------------------------------------------------------------
# 6. Previews
# --------------------------------------------------------------------------

# Render of the colour layers on the sheet (float canvas) kept from the detection of the outline
# stencils, which are painted last: the render of the whole result (ΔE) only adds them to it.
# One entry, taken (removed) by the render that uses it; it holds the openings it was made from,
# so their ids cannot be reused while it lives.
_SIM_PREFIX: list = []
_SIM_LOCK = threading.Lock()
SIM_AHEAD = 4              # layers of the render blurred at the same time (a float sheet each)


def simulate_sheet(res: Result, keep: bool = False) -> np.ndarray:
    """Airbrush render simulation on the sheet (the only place paint goes through).
    `keep`: the float render is kept for a later render of the same layers plus others painted
    after them (see _SIM_PREFIX)."""
    p = res.params
    first = res.layers[0].opening if res.layers else None
    shape = first.shape if first is not None else (int(round(res.sheet_mm[1] * p.px_per_mm)),
                                                   int(round(res.sheet_mm[0] * p.px_per_mm)))
    sig = max(0.3, p.spray_mm * p.px_per_mm)
    setting = (shape, sig, tuple(np.asarray(res.support_color, np.float64).tolist()))
    layers = list(res.layers)
    start = 0
    canvas = None
    with _SIM_LOCK:
        if _SIM_PREFIX:
            pre_set, pre_layers, pre_canvas = _SIM_PREFIX[0]
            n = len(pre_layers)
            if (pre_set == setting and 0 < n <= len(layers)
                    and all(a[0] is L.opening and np.array_equal(a[1], L.color) for a, L in zip(pre_layers, layers))):
                _SIM_PREFIX.clear()
                canvas, start = pre_canvas, n
    if canvas is None:
        canvas = np.empty(shape + (3,), np.float32)
        canvas[:] = res.support_color
    # Only around the openings of each layer: the blur is zero farther than its kernel radius
    # (OpenCV: ksize = round(8 sigma + 1) | 1 for float images), and with a margin at least that
    # wide the blur inside the window is the same as on the whole sheet. Same arithmetic as
    # canvas * (1 - a) + colour * a, in place.
    r = (int(round(sig * 8 + 1)) | 1) // 2 + 2
    H, W = shape

    def spray(L):
        """(blurred opening, its window, colour) of a layer; None when it paints nothing."""
        check_cancel()
        x, y, w, h = cv2.boundingRect(L.opening)
        if w == 0 or h == 0:
            return None
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(W, x + w + r), min(H, y + h + r)
        mask = cv2.GaussianBlur(L.opening[y0:y1, x0:x1].astype(np.float32) / 255.0, (0, 0), sig)
        return mask, x0, y0, x1, y1, tuple(float(c) for c in np.asarray(L.color, np.float32)) + (0.0,)

    def paint(sprays, rows):
        """The layers, in their order, over some rows of the canvas. canvas * (1 - a) + colour * a with
        OpenCV on 3-channel copies of a: the same float32 operations as numpy, without its slow
        broadcast of a over the 3 channels."""
        for mask, x0, y0, x1, y1, col in sprays:
            r0, r1 = max(y0, rows.start), min(y1, rows.stop)
            if r0 >= r1:
                continue
            a = 0.97 * mask[r0 - y0:r1 - y0]
            sub = canvas[r0:r1, x0:x1]
            cv2.multiply(sub, cv2.merge([1 - a] * 3), dst=sub)
            cv2.add(sub, cv2.multiply(cv2.merge([a] * 3), col), dst=sub)

    # the blurs are independent; each pixel then goes through the same operations: by bands
    for i in range(start, len(layers), SIM_AHEAD):
        sprays = run_inner([functools.partial(spray, L) for L in layers[i:i + SIM_AHEAD]])
        check_cancel()
        run_bands(functools.partial(paint, [s for s in sprays if s is not None]), H)
    out = np.empty(canvas.shape, np.uint8)

    def to_bytes(rows):
        out[rows] = np.clip(canvas[rows], 0, 255).astype(np.uint8)
    run_bands(to_bytes, H)
    if keep and layers:
        with _SIM_LOCK:
            _SIM_PREFIX[:] = [(setting, [(L.opening, np.array(L.color)) for L in layers], canvas)]
    return out


def image_sim(res: Result, sheet_sim: np.ndarray | None = None, keep: bool = False) -> np.ndarray:
    """Simulated render of the image area only (`keep`: see simulate_sheet)."""
    sim = simulate_sheet(res, keep) if sheet_sim is None else sheet_sim
    H, W = res.prepared.labels.shape
    X0, Y0 = res.img_off_px
    return sim[Y0:Y0 + H, X0:X0 + W]


def support_overlap(res: Result) -> tuple[tuple, tuple]:
    """Common area of sheet and support: (x0, y0, x1, y1) in the support and offset to the sheet."""
    SW, SH = res.support_px
    ox, oy = res.sup_off_px
    if res.layers:
        Hs, Ws = res.layers[0].opening.shape
    else:
        Ws, Hs = int(round(res.sheet_mm[0] * res.params.px_per_mm)), int(round(res.sheet_mm[1] * res.params.px_per_mm))
    x0, y0 = max(0, -ox), max(0, -oy)
    x1, y1 = min(SW, Ws - ox), min(SH, Hs - oy)
    return (x0, y0, max(x0, x1), max(y0, y1)), (ox, oy)


def sheet_to_support(res: Result, arr: np.ndarray, fill=0) -> np.ndarray:
    """Copies a "sheet" array to the support size (the rest is filled with `fill`)."""
    SW, SH = res.support_px
    out = np.empty((SH, SW) + arr.shape[2:], arr.dtype)
    out[:] = fill
    (x0, y0, x1, y1), (ox, oy) = support_overlap(res)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = arr[y0 + oy:y1 + oy, x0 + ox:x1 + ox]
    return out


def simulate(res: Result) -> np.ndarray:
    """Airbrush render simulation over the whole support."""
    return sheet_to_support(res, simulate_sheet(res), res.support_color.astype(np.uint8))


def image_crop(res: Result, sim: np.ndarray) -> np.ndarray:
    """Image area in a support-sized render."""
    H, W = res.prepared.labels.shape
    ox, oy = res.prepared.off_px
    return sim[oy:oy + H, ox:ox + W]


def quantized_view(res: Result) -> np.ndarray:
    pal = res.prepared.palette.copy()
    if res.support_label is not None:
        pal[res.support_label] = res.support_color
    return pal[res.prepared.labels]


def layer_view(res: Result, L: Layer, sheet_bgr=(200, 211, 220), bridges: bool = True,
               lost: bool = True, marks: bool = True) -> np.ndarray:
    """Stencil view: material, openings, bridges (red), lost details (orange), registration.

    `bridges` / `lost` = False: view without these highlights (see `layer_overlays` to get them separately).
    `marks` = False: without the registration marks (see `reg_shapes_json` to draw them separately).
    """
    p = res.params
    ppm = p.px_per_mm
    SW, SH = res.support_px
    ox, oy = res.sup_off_px
    # number of the colour of each pixel, then the colours: 0 material, 1 support outline (visual
    # guide, not cut), 2 opening, 3 its edge
    num = np.zeros(L.opening.shape, np.uint8)
    cv2.rectangle(num, (ox, oy), (ox + SW - 1, oy + SH - 1), 1, 1)
    np.copyto(num, 2, where=L.opening > 0)
    edge = cv2.morphologyEx(L.opening, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    np.copyto(num, 3, where=edge)
    light = (L.color.astype(np.float32) * 0.55 + 255 * 0.45).astype(np.uint8)
    lut = np.zeros((256, 1, 3), np.uint8)
    lut[:4, 0] = sheet_bgr, (150, 150, 150), light, (40, 40, 40)
    img = cv2.LUT(cv2.merge([num] * 3), lut)
    if lost:
        sel = _lost_mask(res, L, edge)
        img[sel] = (img[sel] * (1 - LOST_ALPHA) + np.array(LOST_BGR) * LOST_ALPHA).astype(np.uint8)
    if bridges:
        _draw_bridges(img, res, L, BRIDGE_BGR)
    shapes, _ = registration_shapes(res, L.index, getattr(L, "part", 0)) if marks else ([], [])
    for s in shapes:
        if s["type"] == "poly":
            pts = (np.array(s["pts"]) * ppm).round().astype(np.int32)
            cv2.fillPoly(img, [pts], (255, 255, 255))
            cv2.polylines(img, [pts], True, (40, 40, 40), 1)
        else:
            c = (int(round(s["cx"] * ppm)), int(round(s["cy"] * ppm)))
            r = int(round(s["r"] * ppm))
            cv2.circle(img, c, r, (255, 255, 255), -1)
            cv2.circle(img, c, r, (40, 40, 40), 1)
    if p.sheet_outline:
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (40, 40, 40), 1)
    return img


BRIDGE_BGR = (40, 40, 230)
LOST_BGR = (0, 140, 255)
LOST_ALPHA = 0.6
MERGE_BGR = (200, 60, 150)      # violet: zones merged instead of a bridge
MERGE_ALPHA = 0.75
FLAT_BGR = (166, 184, 20)       # teal: painted flat zones of the layer
FLAT_ALPHA = 0.35


def _flat_mask(res: Result, L: Layer) -> np.ndarray | None:
    """Painted flat zones that apply to a colour layer, sheet size: the "auto" zones where they
    ended in this layer's tone, and the zones forced into this layer. None when there is none."""
    prep = res.prepared
    if L.kind == "outline" or L.tone is None:
        return None
    m = None
    if prep.flat_zones is not None:
        m = prep.flat_zones & (prep.labels == L.tone)
    forced = (prep.flat_forced_zones or {}).get(L.tone)
    if forced is not None:
        m = forced if m is None else (m | forced)
    if m is None or not m.any():
        return None
    H, W = m.shape
    X0, Y0 = res.img_off_px
    out = np.zeros(L.opening.shape, bool)
    Hs, Ws = out.shape
    x0, y0, x1, y1 = max(0, X0), max(0, Y0), min(Ws, X0 + W), min(Hs, Y0 + H)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out if out.any() else None


def _lost_mask(res: Result, L: Layer, edge: np.ndarray | None = None) -> np.ndarray:
    H, W = res.prepared.labels.shape
    X0, Y0 = res.img_off_px
    m = np.zeros(L.opening.shape, bool)
    m[Y0:Y0 + H, X0:X0 + W] = L.lost > 0
    if edge is None:
        edge = cv2.morphologyEx(L.opening, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return m & ~edge


def _draw_bridges(img: np.ndarray, res: Result, L: Layer, color) -> None:
    bw = max(1, int(round(res.params.bridge_width_mm * res.params.px_per_mm)))
    for b in L.bridges:
        _draw_seg(img, b, color, bw)


def opening_without_bridges(res: Result, L: Layer) -> np.ndarray:
    """Openings of a layer with its bridges painted over, as after retouching them: the opening
    pixels the bridges cut (Layer.bridge_cut) are put back. Results saved before it existed: the
    bridge strokes limited to a closing of the opening at the bridge width (this missed the base
    of the bridges, where a disk of the closing fits across the bridge and the material it joins)."""
    if not L.bridges:
        return L.opening
    cut = getattr(L, "bridge_cut", None)
    if cut is not None:
        return np.where(cut, np.uint8(255), L.opening)
    a = np.zeros(L.opening.shape, np.uint8)
    _draw_bridges(a, res, L, 255)
    bw = max(1, int(round(res.params.bridge_width_mm * res.params.px_per_mm)))
    closed = cv2.morphologyEx(L.opening, cv2.MORPH_CLOSE, disk(bw / 2 + 1))
    return np.maximum(L.opening, cv2.bitwise_and(a, closed))


def layer_overlays(res: Result, L: Layer) -> tuple:
    """Overlays (colour, opacity 0..255 at sheet size) of the bridges, removed details, merged zones
    and painted flat zones (None when the layer has none), to stack on
    `layer_view(..., bridges=False, lost=False)` so they can be shown or hidden."""
    # colour everywhere, only transparency varies: sharp edges once the image is downscaled
    def alpha(m, share):
        return np.where(m, np.uint8(round(255 * share)), np.uint8(0))
    br = np.zeros(L.opening.shape, np.uint8)
    _draw_bridges(br, res, L, 255)
    lo = alpha(_lost_mask(res, L), LOST_ALPHA)
    mg = None if L.merged is None or not L.n_merged else alpha(L.merged, MERGE_ALPHA)
    fz = _flat_mask(res, L)
    fl = None
    if fz is not None:
        # light fill and a solid outline: the zone stays readable over the layer
        u8 = fz.astype(np.uint8)
        edge = cv2.morphologyEx(u8, cv2.MORPH_GRADIENT, disk(max(1.0, res.params.px_per_mm * 0.25))) > 0
        fl = np.where(edge, np.uint8(255), alpha(fz, FLAT_ALPHA))
    return tuple(None if a is None else (bgr, a)
                 for bgr, a in ((BRIDGE_BGR, br), (LOST_BGR, lo), (MERGE_BGR, mg), (FLAT_BGR, fl)))


def delta_e(res: Result, sheet_sim: np.ndarray | None = None) -> float:
    """Mean difference (Lab ΔE) between the original image and the simulated render, over the image area."""
    a, b = _lab01(original(res.prepared)), _lab01(image_sim(res, sheet_sim))
    if res.prepared.gray:
        return float(np.abs(a[..., 0] - b[..., 0]).mean())
    d = np.empty(a.shape[:2], np.float32)

    def diff(rows):
        np.sqrt(((a[rows] - b[rows]) ** 2).sum(axis=2), out=d[rows])
    run_bands(diff, len(d))
    return float(d.mean())


def layer_stats(L: Layer) -> dict:
    length = 0.0
    nodes = 0
    for pts in L.paths:
        d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
        length += float(np.hypot(d[:, 0], d[:, 1]).sum())
        nodes += len(pts)
    return {
        "paths": len(L.paths),
        "nodes": nodes,
        "bridges": len(L.bridges),
        "merged": L.n_merged,
        "islands": L.islands,
        "kind": L.kind,
        "short_islands": L.short_islands,
        "struct_bridges": L.struct_bridges,
        "manual_bridges": getattr(L, "manual_bridges", 0),
        "weak_spots": L.weak_spots,
        "loose_pieces": getattr(L, "loose_pieces", 0),   # (results saved before it existed: 0)
        "cut_length_m": round(length / 1000, 2),
        "lost_pct": round(100 * float((L.lost > 0).mean()), 1),
    }
