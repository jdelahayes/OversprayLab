# OversprayLab – notes for Claude

See README.md for what the app does and how it is organised. This file only lists the rules that
are not obvious from the code.

## Run

- Server: `.venv/Scripts/python app.py` → http://127.0.0.1:5000 (or `start.bat`; `start.sh` on Linux/macOS; both pass `--open`, and without `OVERSPRAYLAB_PORT` a busy 5000 falls back to 5002-5009).
- Restart the server after any Python change (`app.py`, `overspraylab/*.py`); `static/` is served live.
- `OVERSPRAYLAB_PORT=5001` runs a second instance; tests go there, 5000 is the author's own instance.
- Layer computation is parallel; `OVERSPRAYLAB_PARALLEL=thread|process|none` (`none` helps debugging).
- Slow computation: the preference "Log computation times" (Preferences button, left panel) appends one JSON line per computation
  to `timings.jsonl` in the project folder (per function: calls, summed seconds, first start, last
  end; settings changed; overlapping computations; bridges pause asked and what kept the bridges).
  Functions timed: `timings.instrument` calls at the end of `app.py` (`overspraylab/timings.py`);
  add new heavy functions there.

## Translations (main pitfall)

- **UI source strings are French.** `static/index.html` (HTML text, attributes, JS strings, TIPS)
  is written in French and translated at runtime by `static/i18n.js` (exact-match `EN` dictionary
  plus regex patterns, applied by a MutationObserver). Default language is English.
- Every new or changed UI text, tooltip or server message shown in the UI **must get an entry in
  `i18n.js`**, otherwise English users see French. Elements marked `data-noi18n` are skipped.
- `I18N.start()` must stay after the code that builds the DOM (setupColumns, applyTips,
  setupAccordion) in `init`.
- Exports work the other way round: `overspraylab/svg_export.py` strings are English, wrapped in
  `T()`, with French in `_FR`; the language comes from `?lang=` (contextvar `_LANG`).
- Keys of `infos.json` (`…_infos.json` in earlier exports) are a file format (project re-opening): never translate or rename them.
- `tools/extract_strings.py` lists French strings to check coverage.

## Silhouette Studio compatibility (Inkscape export)

Hard-won constraints, verified by the author in Silhouette Studio – do not "clean up":
- embedded images are JPEG at full resolution, with **no `clip-path`**;
- hidden layers carry both `style="display:none"` and the `display="none"` attribute;
- the occasional black/partial render image when zooming in Silhouette is a Silhouette bug;
- Silhouette skips part of the shapes of a layer made of many separate polygons: `silhouette.svg`
  keeps **one single compound `<path>` per layer** (openings + sheet outline + marks). Generating
  `.studio3` files directly was investigated and is not needed.

## Object selection (MobileSAM)

- `overspraylab/semantic.py`: optional `onnxruntime`; models downloaded on first use into `models/`
  (git-ignored), pinned by size + SHA-256. Never commit the `.onnx` files.
- Embedding cached per session (`sess["sem"]`); a subject mask containing an object selection is
  "exact" (`subject_exact`, project key `masque_sujet_exact`): used as is, no GrabCut.
- Exception: `overspraylab/edge_model/teed_biped7.onnx` (TEED, 250 kB, MIT, licence file next to it)
  is committed on purpose (author's choice: no official ONNX exists to download). Regenerate it
  with `tools/export_teed_onnx.py` (needs PyTorch in a separate environment, never in `.venv`).

## Key-detail selection

- Every method selects with a hysteresis along the lines. Canny and ridges start from fewer points
  (`hyst_seed_share`, `HYST_SEED_DIV`): the divisors set how much line a sensitivity keeps (the
  author chose about 2 to 3 times more than the former point-by-point selection at sensitivity 50);
  re-measure before changing either.
- DoG: the strength is averaged along the contours (`_along_contours`), which needs a longer
  hysteresis reach: the zone setting `outline_follow_mm` (zone key `follow_mm`, default
  `HYST_MM_DOG` = 12, also for zones saved before it existed). With the 4 mm of the other methods,
  long clean lines (logos) come out with wide gaps at medium sensitivity. Tried and rejected for the DoG: several scales and
  hue channels (double lines on sharp contours), denoising (no visible gain).
- FDoG (`fdog`, `_fdog_strength`): DoG averaged along curved streamlines of the structure-tensor
  flow (2 mm, 2 px steps); needs only 4 mm of following. Slow (~3 s on a 3 Mpx zone), so its
  strength map is cached (LRU of 4, keyed by a hash of the channels). An iterative ETF flow gave
  the same lines, rounded T-junctions and was 3x slower: not used.
- Step 1 of `detect_key_details` (candidate lines + strength, image only) is cached and started in
  the background as soon as the image is preprocessed, while `prepare` still computes the tones
  (`prefetch_early`; again at the start of `build`, `_prefetch_lines`), keyed by the content of
  `prep.resized` (`image_digest`: the number of layers or the detail do not change it) and the zone
  settings it uses (`_cand_key`): a new setting that
  changes the candidates must be added to that key.
- An outline stencil excluded from the colour layers (exclusive stacking) makes `build` compute the
  colour layers twice: the first time without the automatic bridges (`FIRST_PASS_BRIDGES`, author's
  choice: the lines are searched on the render once the bridges are retouched), the second time
  with them, while the outline stencils get their own bridges in parallel.
- Manual bridges only strengthen a stencil (author's choice): in every layer they are cut **after
  the merges** (`layer_job`, outline and line stencils), so what a layer paints once its bridges are
  retouched (its opening after the merges, `bridge_cut` = everything the bridges cut) never depends
  on them. The outline stencils are searched on that render (`_retouched`), the exclusive stacking
  and the primer use it too: a manual bridge changes only its own layer. That lets `pl.rebridge`
  (called by `compute` when only `manual_bridges` changed) redo just the layers whose manual bridges
  changed, from what `build(keep=...)` kept (`sess["rebridge"]`, never saved in a snapshot); it
  returns None (full build) only in the halftone style when lighter lines go back under the bridges
  of a changed darker layer (`halftone_under_bridges`). A new build step that depends on the
  bridges must be taken into account there.
- `layer_job` paints the material islands smaller than `min_area_mm2` before the merges
  (`fill_specks`): the exclusive stacking and the lines cut into a layer (`trim_taken`) leave specks
  of a pixel or more touching another layer, which no merge may paint and each got a micro-bridge.
  Not in the halftone style (its screen keeps small islands of material on purpose).
- Primer stencil (`primer_layer`, kind "primer", index 0, first in `res.layers`): made last, in
  `build` and in `rebridge`, from what the final layers paint once retouched. It is never numbered
  with the colour layers (`layer_colors`, effects and `L<n>` destinations skip it; its colour is
  `primer_color`, its manual bridges kind "primer", ref "P"); code that takes `res.layers[i]` as
  colour layer i must skip it.
- TEED (`teed`, `overspraylab/teed.py`): strength = network logits (not the sigmoid, which
  saturates at 1 on every line and leaves the sensitivity without effect); lines = crest of the
  smoothed logits (a skeleton gave the same lines 5x slower). Uses `outline_follow_mm`
  (advised 8 mm); the zone's channel setting is ignored (hidden in the UI).

## Speed of the steps before the bridges

- Whole-image steps are the cost here (a few ms each, many of them): `mask255(b)` instead of
  `np.where(b, 255, 0).astype(np.uint8)` (64-bit detour), a table `keep[lab]` instead of `np.isin`,
  flat indices when few pixels change (`pass_on`, `_follow`, `fill_gaps`), `run_bands` for per-pixel
  arithmetic (bands small enough for the cache). `run_inner` / `run_bands` must not be nested.
- `trim_taken` works in windows around the pixels taken; a part or a piece cut by the side of its window
  makes it start again wider, then on the whole image: same result as on the whole image, always.
- All of it was checked bit for bit against the former code (openings, lost details, answer of
  `/api/compute`) on 8 projects and ~240 settings: keep it so when changing these functions.

## Colour modes

- "hue" and "picks" have no luminance thresholds: `auto_thresholds` is empty, the client hides them (`noThresholds`).
- "picks" (`color_picks`, one layer per colour, no k-means): the server sets `n_layers` from it; without any
  point the tones are automatic. `skip_support` does not apply: the bare tone is `Prepared.rest` (captured by
  no colour, `picks_rest`). A point may carry the id of a mask ("c<n>", `sess["pickmasks"]`, file key
  `masques_points_couleur`): given at its first stroke, never reused in the session (undo). `/api/picks_preview` runs the same `pick_refs` / `pick_labels` on a reduced image.

## Excluded areas of the masks

- `sess["exmasks"]` (ids `EXCL_ID`, file key `masques_exclusion`, client `EXV`, mask keys "ex:<id>"): kept
  apart from the mask they are taken out of. Offered where an empty mask means "everywhere" (key-detail
  zones, colour points, effects, general flat mask = the automatic flat areas) and for the subject; elsewhere
  erasing is enough. Read the masks through `with_exclusion` / `zone_regions` / `pick_masks` / `fx_areas`,
  never raw.
- Mask of an effect: key "m" of the effect in `layer_effects` ("e<n>", `sess["fxmasks"]`, file key
  `masques_effets`), id given as for the points. `effects.run_effect` restores everything outside it, in the
  other layers too; a copied effect gets its own copy of the mask (`fxCloneMask`).

## Areas removed by the effects

- "Surrounding layer" (`freed` = "nearest"): `pass_on` gives them to the layers, then the material limits
  (`clean_after`, `exclusive_layers`) drop the thin parts; `build` runs `fill_gaps` again on what
  `apply_all` reports in `given`, the layer the effect removed them from only as a last resort (else
  the effect would be undone). Not for "bare support" / "lighter", nor for what a halo leaves bare.

## Structural bridges (mechanical analysis)

- `overspraylab/mechanics.py` (scipy): plane-stress finite elements at MECH_PPM (2/mm), the frame
  held, own weight along y and x; mobility = displacement minus the least one within 3 mm, divided
  by that of the reference piece (`mech_piece_mm`, one side bridge). `add_struct_bridges`: one
  bridge per mobile area (mobility >= 0.5 around a peak >= 1) per round, then the whole sheet is
  solved again (MECH_ROUNDS). The support map and `_still_weak` reuse the cached last analysis.
- A bridge lands first on material that is not mobile itself, away from the structural bridges
  already placed: a bridge between two loose parts (two pieces of a glasses rim) holds neither, and
  each round put another one next to it.
- The jump peaks at a hinge: a bridge near a mobility peak that alone holds a piece (`_hanging`: cut,
  the piece is loose within MECH_HINGE_MM). The new bridge leaves from the far end of that piece,
  not next to the hinge. Otherwise a bridge tying the mobile area to steadier material counts as a
  hinge of the area; one with both ends in the area does not (a small island hung at the free end
  of a strip: the strip needs its bridge there, at its free end, not at its attached end). Next to
  the peak only if the far end has no room.
- Long bridges (none within MECH_LONG_MM next to the peak): also looked for all along the mobile
  area (anchors moving at least half the peak), ranked by `_eff_len` – a thin bridge holds along its
  length, across it only by bending ((width / length)^2 of that): the length a bridge in line with
  the motion (the anchor's relative to the landing, `Mobility.vec`) would need to hold as much – plus
  MECH_FAR_ANCHOR of the distance from the peak; both ends on solid material (MECH_SOLID_MM wide
  within MECH_SOLID_NEAR_MM), next to another bridge (middles within MECH_PEAK_MM) a last resort.
  Kept if it ranks better than the bridge found next to the peak. Without it, a face swinging in
  the hair (Nina) got a fan of vertical bridges up from its forehead, which hold no sideways
  swing, and its left side bridges on its ear (the earring's wire held it, then needed one
  itself); now one on each side. Nina + Maya: default settings unchanged, `mech_across` 79 -> 72
  structural bridges (8 directions + refined: 63 -> 56).
- Close pairs (`_thin_close`, middles within MECH_CLOSE_MM): all come from a later round adding a
  bridge next to an earlier one for what still moves there, and in about half of them the later
  bridge is useless in the end – mostly held by a bridge placed in the same round elsewhere on the
  same piece (Hendrix chin: 30 mm away). After the rounds, the later bridge of each pair is taken
  off, the sheet analysed, the needed ones put back and checked (all kept if that check fails, or
  if a weak spot appears anywhere: a long bridge holding a large piece steadies it far away): on
  5 projects 9 bridges and 10 of 36 pairs fewer, no new weak spot, bridges ~10 % slower. The owed
  island bridges are never taken off. Taken off the same way: the bridges placed for a peak below
  MECH_SECONDARY (1/4) of its round's highest – a large piece swinging freely bends the material
  around it (Nina: the corner of the mouth and the underside of the chin at ~1 while the face is
  at 12), which stays still once the piece is held; "needed" looks all along the bridge, not only
  around its middle (a long one). Nina + Maya: nothing changes with the default settings, 2 to 4
  bridges fewer with `mech_across`. Tried and rejected: letting such a bridge wait a round (no
  extra analysis, but a new weak spot); taking off the earlier bridge when the later one is needed
  (1 bridge less, 20 % slower); predicting a bridge's effect without solving again, as a spring
  between its ends (Woodbury rank 2 on the kept factor, ~0.1 s): off by 1 to 4 next to it, where
  the jump also measures against the bridge's own material.
- Off for some stencils: `Params.layer_struct_off` ("2;4", numbers of the cards, 0 the primer; button
  in each card), applied by `layer_params` wherever a stencil's bridges are made (colour layer jobs
  and `rebridge`, outline and line stencils, primer). The job's own settings carry it (the field is
  in `_JOB_KEY_SKIP`): only the stencils toggled are computed again. A new place making a stencil's
  bridges must go through `layer_params`.
- Island bridges: one per island (author's choice: the settings "2 bridges above an area" and
  "minimum bridges per island" were removed; an island that moves too much gets structural
  bridges). With the structural bridges on, its landing is costed by `_steady_cost` (the sheet
  without its islands analysed: material moving as much as the limit costs MECH_STEADY_MM of
  bridge). The seams of `parts.py` need two per island (`hold_material(per_island=2)`): the second
  one goes to `add_struct_bridges` (`owed`), placed first in a round from the far end of the island.
- The bridges already cut must be passed to the analysis (`sim_grid(..., bridges)`): a bridge
  narrower than two elements falls in the void forced along the core of the opening, the analysis
  does not see it and new bridges pile up side by side at the same place.
- Tried and rejected: a local update (solving again only around the new bridges, the rest kept)
  is wrong – a bridge often steadies a whole large piece; plate bending (out of plane) is dominated
  by the sag of the whole sheet; AMG + CG ~250 iterations (thin strips), slower than a direct solve;
  PARDISO (MKL) 2-3x faster on 16 cores but 600 MB of dependency; GPU not worth it. Updating the
  solution for one more bridge instead of solving again (Woodbury on the ~30 unknowns a bridge
  touches): ~0.8 s a bridge, hardly cheaper; cut down to a few modes it is wrong next to the bridge
  (mobility off by up to 0.9); CHOLMOD's factor update (GPL Modify module) has no pip wheels for
  Windows.
- Speed: full material deeper than MECH_DEEP_MM is solved by 4x4 blocks (`_reduction`), each
  assembled directly as one bilinear element (same result as its 16 elements interpolated). The
  system is assembled straight in the unknowns, upper triangle only (`_assemble`; the nodes on a
  block's side through their corners), and the nodes inside the blocks are filled by bilinear
  upsampling: same displacements (1e-9) and bridges (20 stencils, 4 projects) as the former
  T^T K T product; solve 30 % faster alone, 40 % with layers in parallel, bridges of a stencil 23 %.
  ~0.5-0.8 s a solve for an A3 layer, two thirds of it the factorisation: qdldl (LDL^T, AMD
  ordering, one right-hand side at a time; ordering + symbolic part 0.06-0.25 s, not reusable from
  one round to the next as the new bridges change the pattern). It releases the GIL (layers, and
  the stencils of a layer cut into several, solve in parallel threads); MECH_PARALLEL (from the cores) bounds the factorisations at the same time,
  ~0.2 GB each for an A3 layer. Measured on an A3 layer (factorisation + 2 solves): scipy's SuperLU
  0.7 s alone, 1.5 s for 4 at once and 1.75 GB reserved each, qdldl 0.48 s / 0.62 s (same bridges
  on 20 layers, bridges of a build 22-33 % faster); CHOLMOD supernodal 0.37 s but no Windows wheels
  (scikit-sparse) or holding the GIL (cvxopt, GPL); cholespy, NGSolve: no gain.
  The cache keeps the displacement fields by memory (MECH_CACHE_MB), keyed without the reference
  piece (it only scales them): the support maps hit it, a new piece size reuses the first analyses.
  Tried and rejected: coarser blocks closer to the openings would stiffen the thin strips (bilinear
  elements lock in bending).
  Skipping the solid-landing analysis for the seams of `parts.py` placed them worse.
- Precision settings, for the author to compare, off by default: the
  defaults give the former analysis bit for bit (mobility, bridges and weak spots of 20 stencils).
  `mech_directions` 2 / 4 / 8 (`directions`): the two load cases combined into the diagonals
  (linear: no more solves; `Mobility.M` has a map per direction, `case` its index). With 2 only, a
  1 mm bridge at 45 degrees reads 0.28 instead of 0.40.
  `mech_refine_mm` (local refinement): `fine_grid` = sim_grid on elements half the size with the
  same core of the openings (an element it voids lies in one voided on the analysis grid);
  `refine_zone` = material narrower than the setting (opening on the fine grid) and the bridges,
  MECH_REFINE_MARGIN_MM around (1 mm; 2 mm placed the same bridges, 30 % slower), grown over the
  fine material that joins a piece of the mixed grid to the frame and where a fine element meets a
  current one at a corner only; `solve_fine`: a fine node on the side of a current element follows
  its two ends (the coarse blocks keep MECH_DEEP_MM from the zone: nothing chained). A zone element
  gets the mean displacement of its fine elements, its jump from the most mobile one (`_fields`).
  The reference piece is analysed the same way (its bridge refined: jump x1.45-1.58, so wide pieces
  read lower). Checked: the zone everywhere = the fine solve (3e-16), random zones = a generic
  transfer-matrix prototype (3e-13), fine everywhere on crops within 5 %. Besides thin strips
  bending more (2 bilinear elements across 1 mm: 12-15 % too stiff), the analysis grid loses pieces
  held by a tip or by gaps finer than an element (Maya: a leaf held by its tip, a glasses lens by
  the gaps of its outline): sim_grid drops them as loose islands and, joined at full resolution,
  they get no island bridge either; the refined analysis finds them very mobile (9 to 60). Without
  the first growth, the prototype let go a strip whose root the analysis grid cuts (mobility ~40).
  hold_material on 20 stencils (4 projects): current 207 structural bridges, 24 weak spots, 68 s;
  4 directions 215 / 26, +3 %; 8 directions 220 / 30, +9 %; refined 1.5 mm 165 / 23, x1.7 (8 + 1.5:
  x2.2); refined with a reference piece 10 % smaller (9 mm reads as the former 10 mm, x0.97-1.06)
  208 / 28: as many, fewer on wide material (gare 40 -> 29), more on thin strips and the pieces the
  analysis grid lost (Hendrix 24 -> 33, Maya 15 -> 20).
  `mech_across` (jump across the wide openings): within MECH_JUMP_MM, the edge of a large piece in
  a wide opening finds only its own material, moving with it (Nina Simone: a face held by the neck
  only, forehead 4.6 times the reference piece's displacement, mobility 0.14). `_reach`: rays
  (MECH_ACROSS_RAYS, sphere-traced on the void's distance map, ~0.07 s) from the edge elements to
  the first material within `bridge_max_mm`, kept when they cross void wider than MECH_JUMP_MM
  somewhere (a rule on the nearest material across instead dropped most of a jagged edge: bumps of
  its own piece within 3 mm); the bridges are void for it (as sources a long bridge flagged itself
  weak). `_jump_across`: the relative motion of the material across, from material moving less,
  less the element's rigid motion (translation + rotation) when that explains more of it (the
  plain difference bounds it): without that, a face swinging as a whole put bridges in its eyes,
  eyebrow and nose (relative motion ~ rotation x distance). y dofs flipped (see _ke): checked, a
  piece on one bridge is pure rotation with the flip. The reference piece is unchanged (1.5 mm gap).
  hold_material, Nina + Maya (10 stencils): 52 structural bridges -> 81 (+ 3 weak spots), x1.4;
  with 8 directions + refined 1.5 mm, 52 -> 67, no weak spot, x1.3 (motion per load case,
  combined per direction). Long bridges hold only along their length; the placement takes the
  shortest: on a forehead it puts vertical ones that do not hold a sideways swing, and a later
  round sometimes adds one 3 mm from the first.

## Layers cut into several stencils

- `overspraylab/parts.py`, setting `layer_parts` ("3=2:3:0.5:1", set on the layer cards, flat-colour
  style only). `res.layers` stays one Layer per paint (what it paints = union of its stencils, used by
  the render, stacking, lines, primer); its stencils are `Layer.parts` (part 1, 2...: "3.1", "3.2").
  Code that cuts, shows or exports stencils goes through `pl.stencils(res)` / `pl.stencil_name`.
- With "finer details" (4th value 1) such a layer is cleaned `relaxed` (`clean_mask`: strips down to
  RELAX_STRIP_MM, small holes kept);
  its stencils hold or close those strips; if it cannot be shared, `layer_job` cleans it again
  strictly (`strict_again`). Manual bridges with "part" apply to that stencil only.
- Notches of a stencil: the layer's, an empty slot, then the stencil number (`registration_shapes`).

## Projects folder and snapshots

- `overspraylab/projects.py`: one folder per project in `projets/` (git-ignored; `OVERSPRAYLAB_PROJECTS`
  moves it – tests must point it to a temporary folder, never to the author's `projets/`).
  `original.<ext>` = source image as loaded, never reduced (`sess["orig_raw"]`); each `snapshots/v<n>/`
  is written once (temp folder renamed) and never changed. Replacing a snapshot by the current
  version writes a whole new folder swapped with the old one (same id and label, new `uid`).
- `session.pkl.gz` = pickle of the session entries in `SESSION_DUMP` (app.py), restored as is so the
  next computation still reuses the geometry (identity of the masks in `sess["geom"]`). Bump
  `projects.SESSION_FORMAT` when those objects change incompatibly: older dumps are then ignored and
  the snapshot is recomputed. Unpickling an imported zip is not safe: accepted for now (author's
  choice), to be dealt with later.
- The client compares `snapKey()` with the key saved at the last snapshot / opening to know whether
  the current version is saved; display-only options (`VIEW_ONLY`) are not changes.
- Page reload (F5): `saveResume` (pagehide) keeps the SID and the interface state in sessionStorage
  (per tab); `resumeSession` asks `/api/session/resume` for the session still in memory, or reopens
  the version's last snapshot once the server was restarted. Client state that must survive a reload
  and is not in `uiState()` goes into `saveResume`.

## Testing in the browser

- Browser tests run in **Chrome** (Claude in Chrome extension), on the port 5001 instance; do not use
  Edge, headless or not. If the extension is not connected, say so instead of switching browser.
- Never alter the author's saved state: set `NO_REMEMBER = true` in the page before changing
  settings (otherwise localStorage `overspraylab.*` is overwritten; keys of the former name
  `stencilit.*` are migrated at the top of `i18n.js`), and back up / restore
  `presets_utilisateur.json` if a test saves presets or palettes.
- Use `samples/test_visage.png` (or `test_synthetique.png`). `samples/2400x0.jpg` is a personal
  photo (git-ignored): it may be used for local tests and calibration, but **must never be
  committed nor appear in screenshots, the README or any published output**.

## Conventions

- Code, comments, README and commit messages in English.
- Geometry is in mm; rasterisation at `px_per_mm`.
- Commit, tag or push only when asked. The GitHub repo (jdelahayes/OversprayLab) is public.
