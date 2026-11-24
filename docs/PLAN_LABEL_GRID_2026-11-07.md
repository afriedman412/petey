# Plan: fields from labels where nothing is drawn

2026-11-07. Andrew's call, from reviewing the blank-space list: "most of them have *some* horizontal guidance in that
they are directly next to or below their labels. missing all of them is curious" and "can we infer a grid from the text
lines? we could do that if we aren't." To be run in a new chat.

## The problem

The light path's finder proposes a field only where something is drawn: cell borders and rules (step2flat's lattice),
drawn boxes (the frozen reader), and the additive rules in `petey/synth/finder_addons.py` (circles, glyph squares,
small squares, underlines, underscore runs; minor 5 adds typed underscore templates and white cells). It never uses
text lines as evidence. A field that is just space after or under a label gets no candidate, so the screen, the type
model and everything after never see it.

Measured on the key (runs/benchmark/key, pages as the key cuts them: widget borders baked in):

- 1,000 key text fields have nothing printed for them (no box, line, cell, comb or underscores), on 193 pages. The
  light path finds 68 of them, Gemini 784. On pages whose fields are mostly like this, light scores 71% against 85-97%
  on every other style (docs in petey-dataset: `docs/INVENTORY_FORMATS.md`, "Visual style" and "Does style affect
  every method the same?").
- Of 983 of them: **470 sit right after a label on the same line** ("Contact Name:* [ ]"), **264 directly below a
  label** ("16. Topographic setting:" with space under it), 249 neither (table rows with no label beside them).
- The catch: on those pages a line ending in ":" has a key field just to its right only 1,140 times in 1,943 (59%).
  The rest are headings, labels with the field below, or fields further along. Labels alone over-propose; the screen
  has to judge the candidates.

Pages to look at first (each links to a field on the page):

- [bm__sd_4799464 p2](http://localhost:5005/#review/bm__sd_4799464): 58 fields, labels in a column, answers beside
  or under them, two rules on the page. Light found 1 box (junk on a rule), Gemini 64.
- [fl__sd_490455 p1](http://localhost:5005/#review/fl__sd_490455): 37 fields, two columns of "Label:*" stacks, the
  boxes are widget borders that do not print. The grid Andrew means: each stack is a column of rows.
- [nov3__pb_e7c9c6bb7982](http://localhost:5005/#review/nov3__pb_e7c9c6bb7982) p1 / p2: 23 + 22.

The full list: `petey-dataset/runs/inventory/formats/blank_space_fields.md` (every field linked, light / Gemini
found or not). Every key text field's drawn style: `runs/inventory/formats/key_text_styles.json` (page_id, id, rect,
how, light / gemini-4-argon / ffdnet_l found). The classifier: `runs/inventory/formats/style.py`, `blank.py`.

**Prototyping, not shipping (Andrew, 2026-11-08):** "we are prototyping to see what works and how to improve scores ...
we can handle re-keying and versioning if we decide to make a permanent change". Put each fix where it works best,
including step2flat and the frozen reader; do not choose an add-on rule over a finder edit to keep caches. Run the
prototype with a scratch finder cache so the library's cached boxes are not overwritten, and leave versioning
(FINDER_LABEL / FINDER_MINOR, re-keying) until Andrew decides to keep a change.

## Fix 1: a label-grid rule

1. **Labels.** Text lines from the page's text layer (words, not widgets: page only). A label is a line that ends in
   ":" (optionally ":*" or a trailing "*"), or that starts with an item number ("15.", "a.", "(3)") and is short.
   Generic punctuation and numbering only: no rule keyed on particular words.
2. **Stacks = the grid.** Labels sharing a left edge (or a right edge, for right-aligned labels) within ~3 pt, stepping
   down at a near-regular pitch, 3 or more in a run. A stack is a column of rows; its field column runs from the
   stack's widest label (plus a small gap) to the left edge of the next stack or text to the right on the same rows,
   else the right margin (the page's text extent). Each row's field: that span, one text line tall, centred on the
   label's baseline row.
3. **Lone labels on a line** (not in a stack): a field from the label's end to the next text on the line or the
   margin, only when the gap is at least ~40 pt wide.
4. **Under a label.** A label that ends a line with empty space under it (no text for at least ~1.5 lines): a field
   below, from the label's left edge to the margin, down to the next text or rule. These are the multi-line answers
   (items 16-20 on bm__sd_4799464).
5. **Silent where something is drawn.** No candidate where any existing box (finder or earlier minor) overlaps the
   span, or where a rule, cell border or underscore run lies along it: those pages are handled already, and the 98%
   of key fields with printed guidance must not move.
6. **Through the screen.** The new boxes go through the light path's Jev is-field screen like any other candidate
   (`flat_light.screen`); expect to need the screen's cut checked on them, since they look different from drawn boxes.

## Dotted, gray and pattern-filled lines

Moved to their own plan (2026-11-08): `docs/PLAN_DOTTED_LINES_2026-11-08.md`, which starts with a false-positive
analysis.

Not in scope: table rows with no label beside them (the 249). Note them in the finder's misses list.

## Steps

1. Branch and worktree. Builds go on a new branch in a separate worktree, not dev. Start from `finder-misses`
   (minor 5, two commits ahead of dev, pushed) so this work stacks on it; ask Andrew if he would rather start from dev.
   Link runs / source_pdfs / models into the worktree as the other light-path worktrees do.
2. Before any code edit, show Andrew the rule's details and its expected reach and wait for his go (his standing rule).
3. Prototype read-only first: run fix 1's steps 1-5 over the 193 pages in the list and the rest of the key, and report (per
   field) how many of the 1,000 blank-space fields a candidate covers, and how many candidates land where the key has
   no field. Look at bm__sd_4799464 and fl__sd_490455 by eye.
4. Build fix 1 where it fits best (an add-on rule in `petey/synth/finder_addons.py` or in step2flat), with a test (every code change gets one; `make test` is the pre-push gate).
   Use a scratch finder cache for the prototype runs and clear it after each rule edit.
5. Tune thresholds (gap widths, stack pitch, the screen cut) on the tuning set only, never on the key. The key and
   tuning set live in petey-dataset (`DS=~/Documents/code/petey-dataset`): key `$DS/runs/benchmark/key`, tuning set
   `$DS/runs/benchmark/dev_key`, page PDFs under `<key>/pages`. `eval/benchmark_light.py` defaults to the dataset's
   key and predictions folder (fixed 2026-11-07); for the tuning set pass
   `--key $DS/runs/benchmark/dev_key --out $DS/runs/benchmark/dev_predictions_labelgrid`.
6. Score once on the key into a fresh arm: `--out $DS/runs/benchmark/predictions/light_labelgrid` (the runner skips pages
   already done, so never reuse the old folder), scored with petey-dataset's `eval/benchmark_score.py <predictions
   dir>`. Report S counts first (Andrew: only the structure counts for the benchmark): fields found, misses and junk,
   per field; then the blank-space fields alone; then by domain. The key was rebuilt 2026-11-07 13:45 (1,951 pages;
   261 have no light prediction yet), so compare the old and new arms on the same pages.
7. Write the result into docs/RESULTS.md (light path section) and the finder's misses list; leave merging to Andrew.

## Watch for

- Junk: headings ending in ":", instruction lines ("Please explain:"), labels whose answer is a checkbox group to the
  right. The screen is the guard; count junk per field before and after.
- Labels in table headers: inside a drawn table the lattice already proposes cells; step 5 should keep the rule out.
- Two-column forms: the right stack's labels bound the left stack's fields; check fl__sd_490455.
- Right-aligned label stacks (labels ending at a common x, field to the right): common on government forms.
- Review-page cost: the light path's boxes feed Add / remove; more candidates mean more to screen by hand.
