# Plan: gray, dashed and dotted lines as lines (false positives first)

2026-11-08. Andrew: "is there any reason to not just set the light path to treat gray lines and dotted lines like solid
lines?", then "lets write a separate plan for gray, dashed and dotted lines, that starts with an analysis of false
positives". To be run in a new chat. Separate from the label-grid plan (`docs/PLAN_LABEL_GRID_2026-11-07.md`), which
is about answers in blank space.

**Prototyping, not shipping (Andrew, 2026-11-08):** "we are prototyping to see what works and how to improve scores ...
we can handle re-keying and versioning if we decide to make a permanent change". Put the fix where it works best,
including step2flat and the frozen reader; do not pick an add-on rule over a finder edit to keep caches. Use a scratch
finder cache for prototype runs; leave FINDER_LABEL / FINDER_MINOR and re-keying until Andrew keeps a change.

## What happens to such lines today

The finder has three readers (petey/synth/boxes.py `find_boxes` -> step2flat `pipeline.run`, then the additive rules in
`petey/synth/finder_addons.py`):

- **The vector lattice** (`step2flat/lattice.py` `segments`) takes every line and thin rectangle from pymupdf's
  `get_drawings` and ignores colour and dash style: a gray or dashed vector line already counts as solid.
- **Pattern fills are invisible.** Excel exports dotted cell borders as thin strips filled with a tiling dot pattern;
  `get_drawings` does not return them, so the lattice never sees them.
- **The raster reader** (`step2flat/frozen_reader.py` `binarize`) renders the page, keeps ink darker than paper - 22
  (lines paler than that are dropped), and deletes ink blobs under 14 px area and 6 px across (speckle, halftone dots,
  dot leaders). The dots of a dotted rule go with them.

Known pages (each link opens a field on that page):

- [bm__sd_3975684 p1](http://localhost:5005/#review/bm__sd_3975684/1): day rows split by dotted pattern-filled rules;
  light found one box per day instead of three rows. 98 pattern fills.
- [bm__pb_d00d7d27f903 p1](http://localhost:5005/#review/bm__pb_d00d7d27f903/1) (32 pattern fills),
  [bm__sd_1624694 p3](http://localhost:5005/#review/bm__sd_1624694/1) and
  [p5](http://localhost:5005/#review/bm__sd_1624694/95) (12, 10),
  [lib__ao040b p1](http://localhost:5005/#review/lib__ao040b/1_2) (6).
- Key pages with 5+ pattern fills: 5 pages, 410 fields; light 66% there against 87% elsewhere, FFDNet-L 88.6%,
  Gemini 98.9%. How many more pages lose dotted or pale rules in the raster reader is not counted yet.
- Not this plan: [nov3__pb_225ba4d2b260 p4](http://localhost:5005/#review/nov3__pb_225ba4d2b260/122) looked dotted
  but is typed spaced underscores ("_ _ /_ _/_ _ _ _"), handled by finder minor 5's typed-underscore rule (branch
  finder-misses). Leave typed characters out of every count below.

History: 2026-11-03 a stack check kept missing fields' lines because of dotted and pale rules (the ignored-fields
list for the key came out of that round); 2026-11-05 the typed-underscore case above; 2026-11-07 the pattern fills
(found while building the blank-space list, `petey-dataset/runs/inventory/formats/`).

## Step 1: false positives (read-only, before any code)

Question: if every gray, dashed, dotted and pale line counted as a solid rule, how many of them would sit where there
is no field, and what are they?

1. **Find every candidate line**, on the key and the tuning set pages (`$DS/runs/benchmark/key/pages`,
   `$DS/runs/benchmark/dev_key/pages`, `DS=~/Documents/code/petey-dataset`; these are cut as the light path sees them,
   widget appearances baked in). One class per source, so each can be kept or dropped on its own:
   - **dashed vector**: `get_drawings` paths with a dash pattern (the lattice uses them already);
   - **gray vector**: solid vector lines lighter than about 60% gray (the lattice uses them already);
   - **pattern fill**: lines visible on the rendered page but absent from `get_drawings` (find straight ink runs in a
     render, at 150-300 dpi, with a morphological line filter, and drop those a vector path explains); this catches
     pattern fills and anything else the vector read misses, whatever the PDF mechanism;
   - **dot row**: the blobs `binarize` deletes, kept only when 4+ of them sit evenly spaced in a straight horizontal
     or vertical row (gaps within ~30% of each other);
   - **pale rule**: straight ink runs between the paper level and the reader's threshold (paper - 22).
2. **Score each line against the key.** A line supports a field when it runs along a key field's bottom, top or side
   (within ~4 pt, covering 60%+ of that edge), or splits a key text field's neighbour rows (as on bm__sd_3975684).
   Otherwise it is a candidate false positive. Report per class: lines, lines supporting a field, fields supported,
   and the share with no field.
3. **Say what the no-field lines are.** Render a sample of 50 per class (all of them when fewer), the line in colour
   over the page, and sort by eye: dot leaders ("Name........"), halftone or shaded panels, table banding or grids in
   tables with nothing to fill (instructions, rate tables), cut / fold lines, decorative borders and frames, charts,
   watermarks, separators between sections, and lines along fields the key does not have. Count the last kind
   separately: by-eye "real field" calls run looser than Andrew's, so list them for him rather than counting them
   as wins.
4. **What the finder would do with them.** Lines are not boxes: a stray rule only hurts if it closes a cell or makes
   an underline candidate. Estimate the boxes each class would add (cells closed by the new lines that the lattice's
   size rules keep, underline bands above horizontal ones), and how many of those land on key fields the light path
   misses today (`$DS/runs/benchmark/predictions/light`) vs where the key has nothing.
5. **The current classes too.** Dashed and gray vector lines are already treated as solid: count the light path's
   present junk boxes that sit on them. If they are a junk source now, that argues for filtering them, not only for
   adding the others.

Report per field (Andrew reads results per field), S counts only, then by domain (runs/benchmark/domains.json). Show
Andrew the per-class table and the false-positive kinds, and let him pick which classes go ahead before any build.

## Step 2: build (after Andrew picks the classes)

- Pattern fills and pale rules: feed them to the lattice as segments (from the render, or from the page's content
  when the mechanism is clear).
- Dot rows: join them into lines in `binarize` before the speckle filter, so scattered dots stay filtered.
- Any class step 1 shows to be mostly junk: drop it, or keep it only where it closes a cell with solid lines.
- A test with every code change (`make test`, the pre-push gate).

## Step 3: measure

- Branch and worktree: builds go on a new branch in a separate worktree, not dev. Start from `finder-misses` (minor 5)
  unless Andrew prefers dev. Before any code edit, show Andrew the change and its expected reach and wait for his go.
- Tune thresholds (dot spacing, paleness, sizes) on the tuning set only: `eval/benchmark_light.py --key
  $DS/runs/benchmark/dev_key --out $DS/runs/benchmark/dev_predictions_dotted`.
- Score once on the key into a fresh arm (`--out $DS/runs/benchmark/predictions/light_dotted`; the runner skips pages
  already done, so never reuse a folder), with petey-dataset's `eval/benchmark_score.py`. S counts first: fields
  found, misses and junk per field; then the dotted / pale-line pages alone; then by domain. The key was rebuilt
  2026-11-07 13:45 (1,951 pages, 261 without a light prediction then): compare arms on the same pages.
- Write the result into docs/RESULTS.md (light path section); leave merging to Andrew.
