# Plan: stratify the k-fold on comb density and page simplicity (2026-11-25)

Andrew, 2026-11-25, after the first three folds of the outline-class recipe came in at 88.8 / 90.6 / 94.4 beside the
test side's 90.5: "write a plan to code a step into the k-fold split that validates for comb density and page
simplicity, so we can mitigate that spread? would that be invalid?" Nothing here is built.

## Is it valid?

Yes, with one honest change of meaning. Balancing folds on properties of the pages that are known before any model
runs is stratified k-fold, a standard thing; it leaks nothing (the properties come from the key's own labels and the
page's text layer, not from predictions) and it keeps the two rules that matter: a publisher or template group never
straddles folds, and fold 0 stays the test side exactly as the split defines it, so every number so far stands.

What changes: the fold-to-fold spread stops measuring "how much does the sample of forms move the score" and starts
measuring "how much does the training move it on a fixed mix of forms". That gives a tighter confidence interval on
the mean for a corpus of this composition. It does not say how the model would do on a corpus with twice the combs;
for that the per-slice numbers (below) are the honest answer, and they come out of the same runs. The thing that
would be invalid is re-cutting the test side itself after seeing scores on it; this plan never touches fold 0.

## What the current folds look like (build ec2d9dac, from the labels alone)

The folds are balanced on box count only (the 2026-11-22 rule), so composition drifts:

| fold | pages | boxes | comb cells (share) | text groups | printed | boxes a page |
|---|---|---|---|---|---|---|
| 0 = test side | 1,048 | 35,654 | 3,564 (10.0%) | 561 | 623 | 45.6 |
| 1 | 897 | 36,488 | 9,973 (27.3%) | 1,211 | 585 | 52.5 |
| 2 | 945 | 36,487 | 6,507 (17.8%) | 1,463 | 510 | 48.9 |
| 3 | 1,143 | 36,487 | 4,997 (13.7%) | 601 | 731 | 37.1 |
| 4 | 1,059 | 36,487 | 4,004 (11.0%) | 589 | 513 | 46.4 |
| 5 | 977 | 36,495 | 3,938 (10.8%) | 398 | 549 | 46.3 |
| 6 | 1,170 | 36,487 | 3,263 (8.9%) | 613 | 663 | 40.1 |

Fold 1 holds three times the comb share of fold 6 and scored lowest; fold 3 is the sparsest and scored highest. The
answers-found score is strict on combs (every cell found and grouped), so comb share alone explains most of the
spread.

## The step

1. **Per-form difficulty measures, from the key and the page only** (no model), computed in the build beside the
   fold weights (`petey_dataset/build.py`, where `weight` is today the form's box count):
   - comb cells: boxes in text groups (and the number of text groups);
   - page density: boxes per page with boxes;
   - open lines: fields the key marks `open` (no printed box of their own);
   - printed fields; choice fields;
   - words a page from the text layer (a simplicity proxy: dense instruction pages against sparse grids);
   - the publisher / template group, as now (never split).
2. **Balanced assignment on several targets at once.** `make_folds` today puts the heaviest group into the lightest
   fold by box count. Replace the one weight with a vector (boxes, comb cells, printed, open lines, pages), and assign
   each group, heaviest first, to the fold where the largest relative deviation from the per-fold target is smallest
   after the assignment (greedy, seeded, ties at random by seed; a few hundred groups, so a second of work). Fold 0 is
   fixed first; folds 1 to 6 share the rest. Record the per-fold composition table in `folds.json` and print it.
3. **A tolerance check, tested.** Each target within a band of its per-fold mean (proposed 10% for boxes and comb
   cells, 20% for printed and open lines, which are rarer); the test builds synthetic groups and asserts the bands,
   and asserts fold 0 is untouched and no group straddles.
4. **Report by slice as well as by fold.** `fold_eval.py` and the results doc gain a per-slice table over all folds
   pooled: comb-heavy pages (share of cells above a cut) against the rest, dense against sparse, pages with printed
   fields. That is where the "what if the corpus had more combs" question is answered, independent of how folds are
   cut.
5. **The build.** Folds are part of a build and a build is pinned to a commit, so the stratified folds arrive with a
   new commit of `build.py` and a rebuild (`scripts/build_dataset.py --classes 4`); the key by side is unchanged, so
   every train / val / test number stays comparable. The three folds already run (1 to 3 of the box-balanced cut)
   remain the first, unstratified round and are reported as such.
6. **The official k = 7** then runs on the stratified folds with the recipe that wins (fused or not), fold 0 = test
   side, as decided 2026-11-22; the confidence interval comes from folds 1 to 6; the test side is the headline.

## Cost

An hour of code and tests, a nine-minute rebuild, no new boxes. The runs cost what the k-fold costs anyway.

## Open for Andrew

- The targets and bands in step 3 (proposed above).
- Whether the comb-heavy slice should also be reported as its own headline beside the pooled number.

## Done (2026-11-25, same day; built and tested, NOT committed, NOT rebuilt)

**Code** (petey-dataset, uncommitted): `petey_dataset/build.py` gains `form_measures` (boxes, comb cells, text groups,
printed, choice, open lines from the built key's `open` marks, pages with boxes, words on them from the render pass),
`make_folds` on a vector of targets (`STRATIFY`: boxes 10%, comb cells 10%, text groups 20%, printed 20%, open 20%,
choice 10%, pages 10%; greedy heaviest first, then moves and swaps between folds while the summed squared relative
distance from the mean falls; ~10 s), `fold_check` (each fold against the bands, naming a group that is over the band
by itself), `composition_table` (printed by the build), and each fold's `measures` and `check` in `folds.json`;
`stratify` in the manifest's settings. Text groups and choice were added to the plan's targets (text groups because the
score counts each group as one answer: on boxes and cells alone, one fold took 1,388 text groups against ~690).
`tests/test_build.py`: four tests (balance on synthetic groups, beats boxes-only on comb cells, a too-big group named,
the measures); full suite 166 passed. `runs/grouping_2026-11-24/fold_eval.py --slices` (untracked, experiment): the
per-slice table.

**On build ec2d9dac's labels** (the folds the new code would cut; fold 0 unchanged, checked): every target within 1%
of the folds' mean, except two that groups make impossible:

- comb cells: [je__ssa_1696](http://localhost:5005/#review/je__ssa_1696) (25 VA and SSA forms) holds 6,781 cells, 125% of a fold's share by itself; its fold sits at
  +25 to +28% (the floor is +24%), the others at about -5%;
- text groups: [bm__pb_ff6870f63e10](http://localhost:5005/#review/bm__pb_ff6870f63e10) (27 Canada Revenue Agency forms) holds 836 text groups (a fold's share is 812), mostly two-cell
  groups; its fold ends at comb cells -21% and text groups +27%, the trade the cost picks.

Different seeds give folds as different from each other as the box-only cut does (pairs of forms placed together
in both: 0.40 to 0.45 stratified, 0.43 box-only), so a repeat with a new seed still means a new sample.

**The slices on the first three folds** (unstratified, cuts and outline cuts as in the results doc; file
`runs/grouping_2026-11-24/results_fold_slices_unstratified.txt`): answers found F1

| slice | fold 1 | fold 2 | fold 3 | pooled |
|---|---|---|---|---|
| comb-heavy (cells >= 20% of fields) | 74.3 (132 pages) | 77.3 (104) | 95.5 (224) | 84.2 (460) |
| some comb | 91.6 | 93.0 | 94.3 | 93.0 |
| no comb | 92.2 | 92.3 | 94.0 | 92.8 |
| dense (60+ fields) | 84.9 | 89.0 | 93.1 | 88.7 |
| sparse (under 20) | 85.8 | 83.9 | 90.0 | 87.3 |
| printed / no printed | 92.2 / 86.6 | 92.6 / 89.3 | 91.5 / 95.7 | 92.1 / 90.9 |

**What the spread actually is: three template groups.** Each fold's comb-heavy pages are mostly one group: fold 1
[je__ssa_1696](http://localhost:5005/#review/je__ssa_1696) (54 pages, F1 57.1), fold 2 [bm__pb_ff6870f63e10](http://localhost:5005/#review/bm__pb_ff6870f63e10) (31 pages, 79.0), fold 3 [je__g_28](http://localhost:5005/#review/je__g_28) (186 pages,
97.1; the group is 40% of fold 3's answers). Without those three groups the folds score **91.3 / 91.1 / 91.8**
(against 88.8 / 90.6 / 94.4 with them). Each of the three is too big to share a fold with another, so the stratified
cut will still give each its own fold: stratifying evens the counts but not this, and the spread will mostly stay.
What would address it is in the reporting, not the cut: score the three groups apart (or weight answers by group) and
give the interval over the rest. Not built; for Andrew.

Worst comb-heavy held-out pages of each (answers found F1, the fold's own model):
VA / SSA (fold 1): [lib__va_21_8940 p2](http://localhost:5005/#review/lib__va_21_8940/p2) 21.5,
[lib__va_21_10210 p1](http://localhost:5005/#review/lib__va_21_10210/p1) 21.7,
[je__va_21_4142 p4](http://localhost:5005/#review/je__va_21_4142/p4) 25.4,
[je__va_form_21_22a p1](http://localhost:5005/#review/je__va_form_21_22a/p1) 29.3,
[je__va_21p_534ez p13](http://localhost:5005/#review/je__va_21p_534ez/p13) 31.0.
Canada Revenue Agency (fold 2): [lib__cra_t777 p2](http://localhost:5005/#review/lib__cra_t777/p2) 19.4,
[lib__cra_t777 p3](http://localhost:5005/#review/lib__cra_t777/p3) 52.2,
[je__cra_t4a p1](http://localhost:5005/#review/je__cra_t4a/p1) 55.6,
[lib__cra_t4a_nr p1](http://localhost:5005/#review/lib__cra_t4a_nr/p1) 56.2,
[lib__cra-t1-on p1](http://localhost:5005/#review/lib__cra-t1-on/p1) 61.3.
USCIS (fold 3, 43 forms, 97.1 overall): [je__uscis_i_102 p5](http://localhost:5005/#review/je__uscis_i_102/p5) 51.1,
[je__uscis_i_765v p7](http://localhost:5005/#review/je__uscis_i_765v/p7) 51.1,
[je__uscis_i_864ez p8](http://localhost:5005/#review/je__uscis_i_864ez/p8) 63.0,
[lib__uscis_i_290b p1](http://localhost:5005/#review/lib__uscis_i_290b/p1) 71.6.

## The publisher cap (2026-11-25, Andrew: "build the cap"; built, uncommitted)

Andrew: the spread is publisher imbalance, so cap each publisher. Built in the scorer, not in training:
`petey_dataset/benchmark/score.py` `publisher_weights` (a publisher's pages in the scored set weigh min(pages, 20)
together, shared equally among its forms, each form's share equally among its pages; Andrew wanted the form-level
uniformity), `weighted`, `capped_report`, `PUBLISHER_CAP = 20`; the scorer's command line prints the capped headline
beside the plain report, overall and by side (`--cap 0` turns it off); `fold_eval.py` and `grouping_eval.py`
(experiment scripts) print it too, and a multi-fold `fold_eval.py` run ends with both by fold, mean and range. Cuts are
still picked on plain val scores. Publisher names cleaned first (same-words merge, 22 forms; leftovers in TODO.md).
Test added; suite 168 passed.

| | fold 1 | fold 2 | fold 3 | mean | range | test side (main model) |
|---|---|---|---|---|---|---|
| answers found, plain | 88.8 | 90.6 | 94.4 | 91.2 | 5.6 | 89.9 |
| publisher-capped (20) | 90.8 | 90.8 | 91.9 | 91.1 | 1.1 | 90.5 |

On the test side the cap barely moves anything (no one publisher dominates it); the folds holding the VA, CRA and
USCIS forms move most.
