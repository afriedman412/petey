# Handoff 2026-11-25: the grouping runs (outline-class model, pair model, three folds)

Session cef0b907, the evening of 2026-11-24 into 2026-11-25, working in petey-dataset and petey (both on `dev`,
everything pushed); review page at http://localhost:5005. Started from `HANDOFF_2026-11-24_combs.md` and ran
`PLAN_GROUPING_2026-11-24.md` step 5: the main model retrained with grouping built in, a separate pair grouping
model, and (Andrew, late evening) three folds of the k-fold on the same recipe. Results so far are in
`docs/RESULTS_GROUPING_2026-11-24.md`; this doc is the state. Supersedes the RESUME HERE notes of this session.

## State

**Pushed** (petey-dataset `dev`, this session, oldest first): `97ce9f4b` the dataset build's fourth class (a text
group's outline) and text groups in the label rows; `ec2d9dac` review records and the update-key skill wording (the
build commit); `687eeb8c` text-group scores in the scorer, the training scripts (four classes, the raised slot cap,
keep and stop by our val score), the comb rule in `DATASET_RULES.md`; `f7442e10` the speckle fix; `78087c1d` the
score hook's crash fix and RESUME; `071ff0a0` the scorer's report by side; and the fold-aware run scripts (the last
commit). petey: nothing committed.

**Uncommitted:** petey `docs/PLAN_GROUPING_2026-11-24.md` (a Done section), `docs/RESULTS_GROUPING_2026-11-24.md`
(new), this doc, `docs/HANDOFF_2026-11-24_combs.md` (last session's, never committed), `docs/TODO.md` (another
chat's edit mixed in; left). petey-review: the caption labeller deletion (Andrew's call, open since 11-19). The run
scripts of this session sit untracked in petey-dataset `runs/grouping_2026-11-24/` (Andrew's rule: experiments are
untracked; the results doc is the record).

**Tests:** petey-dataset full suite, 162 passed.

**Running at 12:20 am ET:**

| what | where | state | stops itself |
|---|---|---|---|
| fold 1 | `petey-res` (3.145.218.184, L4) | pass ~7 of up to 30, started 10:55 pm | yes, 30 min after predicting |
| fold 2 | `petey-probe` (18.188.245.28, A10G) | pass ~7, started 10:56 pm | yes |
| fold 3 | `petey-train` (3.143.111.175, now a g6.2xlarge) | started 12:08 am | yes |
| pair model end to end | `petey-probe`, beside fold 2 | started 12:07 am, ~20 min | no (leaves the box to fold 2) |
| home watchers | the Mac: `watch_detector.sh` x4, `launch_e2e.sh` | poll every 2 to 5 min | pull + score when a run is done |

The boxes get a new address at every start; the addresses above are tonight's. If the Mac sleeps, the watchers pause
and the boxes finish and stop on their own; in the morning start each box for a few minutes, re-run the watcher with
its new address (`runs/grouping_2026-11-24/watch_detector.sh <ip> <tag>`), and stop it again.

## Added after 1:30 am (Andrew awake, travelling tomorrow): the text branch and the fused model

Andrew: "can we train a model that considers the text around the fields it identifies for typing and grouping in one
step?", then "I want the single layout model", then "there's no reason we can't do both ... get whatever part will
take the longest up and running ASAP". A literature search first (`docs/LIT_TEXT_FUSED_DETECTION_2026-11-25.md`:
nobody has published this for form fields; the best-evidenced fusion for a DETR is painting word embeddings onto the
feature grid before the encoder, VGT / M2Doc).

- **The text branch** (built, trained, scored; `petey-dataset/runs/grouping_2026-11-24/onestep/`, outputs in
  `onestep_run/`): a small transformer over a page's boxes with the words around each; types and pairs in one pass.
  Results in the results doc: printed typing from words 73 on clean boxes, 64 on the main model's; grouping 86
  B-cubed (the image pair model 93). The all-offline combination (main model's boxes and choice types, text branch's
  text / printed, pair model's groups): answers found 91.6, printed 68.8.
- **The fused model** (built, smoke-tested, the full run launched ~3 am on `petey-train` beside fold 3; tag
  `ours4c_s1_fused`, predictions `rfdetr_build_ours4c_s1_fused_all`): RF-DETR with the page's words painted onto
  the backbone's feature grid (`fused/textfuse.py`, `fused/words.py`; `train.py --fuse`, `predict.py --words`,
  `train_build.sh FUSE=...`). Same recipe as the main run otherwise (four classes, 500 slots, speckle noise, kept and
  stopped by val answers found). Two trainings share the L4, so expect 12 to 15 min a pass, done mid-afternoon; the
  box stops itself after it (fold 3's own shutdown was disarmed in the right order this time). Home watcher:
  `watch_detector2.sh` -> `results_detector_ours4c_s1_fused.txt`. Compare with the main run's 90.5 / printed 46 (its
  own class) on the same test pages; the question the run answers is whether the words lift typing (printed) and
  what they do to boxes and groups.

## The afternoon's results (2026-11-25, 2:47 to 3:34 pm ET)

- **Fused model, test side**: answers found 90.6 at the main run's cut (90.2 at its own), boxes 92.1, **printed 73.3**
  (main run 45.8), text / choice level. All 30 passes, best val at pass 27. Publisher-capped 90.7 / printed 75.1.
- **Fused model + pair model** (the pair model grouping its boxes, run on the Mac): **answers found 91.5, printed 73.2,
  text groups B-cubed 92.8, combs whole 79.9%**. The all-offline pipeline to carry forward; details and the comparison
  table in the results doc.
- Folds 1 to 3 of the no-words recipe: 88.8 / 90.6 / 94.4 (publisher-capped 90.8 / 90.8 / 91.9; the spread is three
  template groups, see `PLAN_FOLD_STRATIFICATION_2026-11-25.md`'s Done section, built by another session).
- Closed: outline cuts below 0.30 (val likes them, test does not, on both runs).
- Boxes: all four stopped or stopping themselves; the Mac's address changed during the day (added to the security
  group as 99.73.106.88).

## What changed, in plain words

**Grouping is now something the main model does.** Besides text, choice and printed fields, the dataset build
(`--classes 4`) draws one more box around each text group (a comb's cells, a date in three boxes), and the model
learns it like any other class. After prediction a field joins the outline it sits in (80% of its area inside;
`runs/training/remote/outlines.py`), and that is the group. Choice groups are not drawn (Andrew, 11-24: "a different
type of logic"). Build commit `ec2d9dac`: home copy `runs/builds/ec2d9dac`, the box's own copy on `petey-train`;
identical on every label row and key page, 95 page images differ in bytes (a Linux / Mac render nuance, checked).

**The scorer reports text grouping apart** (`grouped (text)`: B-cubed, exact groups, by size, over the key's text
fields found as fields), and groups its report by side when the key has no sets. "Answers found" is the scorer's
fields found: a key text group is one answer, found when its fields are found and grouped together, or when one box
covers the whole comb.

**Keep and stop by our own score.** From pass 6, each pass's EMA weights are scored on the val side in the
background (predict, then our scorer at the best cut); the best pass is kept as `checkpoint_best_ours.pth` and the
run stops after 5 scored passes without gain (`train.py --score-val`; rfdetr's mAP stopping is off). The cap on
fields a page went from 300 to 500 slots (`--num-queries 500`; the start weights tiled). `train_build.sh` takes
AUG, EPOCHS, NQ, SCORE, WORKERS, RESUME, NOSTOP, and runs folds on their own valid pages.

**The pair grouping model.** Every text field against its 10 nearest within 400 pt, label = one key text group,
the 11-19 ResNet-18 trainer unchanged (`pairs_text.py`, `train_crops.py`, `group_pairs.py`, `pair_eval.py`; union-find
or average linkage at a cut picked on val).

**Bugs found and fixed along the way.** `speckle_noise` had never actually run on a box: the salt-and-pepper key was
registered only for the light and medium settings (the 11-23 "tested" claim rested on a unit test that read the
setting). The score hook's log attribute shadowed a Lightning method and crashed the main run at pass 7; the chain
fell through to predicting from pass 6 and shut the box down; fixed and the run resumed from its pass-7 checkpoint.
The pair model's inference prefetched every page ahead of the GPU and thrashed its box into unreachability; bounded.
My fold-3 waiter killed a chain's sleep before the script and fired the shutdown behind it ([[feedback-kill-chain-
before-sleep]]), stopping `petey-train` with the finished run's predictions on its disk; restarted, pulled, fold 3
relaunched (a second attempt had killed its own shell with a pkill by name). Each cost time, none cost results.

**Cleanup** (Andrew): `petey-train`'s old data copies and pulled run outputs removed, 118 to 78 GB used. Every removed
checkpoint and prediction set is at home.

## Numbers

Test side of the key by side (1,048 pages, 32,641 answers, 561 text groups), cuts picked on val, one seed.

| system | answers found F1 | P | R | fields found (no groups) | text groups B-cubed | exact groups |
|---|---|---|---|---|---|---|
| **ours, pass 24, with outlines** | **90.1** | 88.9 | 91.3 | 91.4 | 84.7 (P 93.3, R 77.6) | 66.9 |
| ours, same fields, outlines dropped | 86.5 | | | | | |
| ours at pass 6 (the partial result) | 86.6 | 83.9 | 89.4 | 88.1 | 81.5 | 58.8 |
| FFDNet-L (11-23 predictions) | 90.3 | 90.2 | 90.3 | 87.4 | one box a comb, never groups | |
| Gemini (11-23 predictions) | 93.5 | 93.5 | 93.5 | 93.4 | 95.4 | 82.5 |
| pair model on the key's own fields | 99.0 | 99.5 | 98.5 | | 90.0 (P 82.6, R 98.9) | 66.9 |

GPT covers only 264 test pages: there 92.5 answers found, text groups B-cubed 89.1 (joins conservatively); Gemini
95.4 and FFDNet-L 92.0 on the same pages. Per comb, how each system fails: `runs/grouping_2026-11-24/comb_outcomes.py`
(cells found all / some / none against whole / partial / no group) and the error sheets
`runs/grouping_2026-11-24/comb_errors/<system>/index.html` (a crop per comb not found whole, key cells green, the
system's fields red, its groups blue, review-page links).

Typed right 97.1; text 86.7, choice 92.4, **printed 43.2 (P 49.7, R 38.2)**: far below the 87 to 91 printed recall
of the 11-23 runs. Val answers found by pass: 7: 83.7, 13: 85.8, 18: 85.9, 24: 86.6 (best), 30: 86.5; all 30 passes
ran. About 8 min a pass on the L4 and the L40S alike (the run is data-loading bound), 12 min with the background
scoring. The pair model: 412,287 crops in 8 min, 15 min a training pass on the A10G, held-out pair F1 0.99.

## Tested and not tested

Tested: the four-class build (unit test and the real build, key matched page for page); the outline joining (unit
tests); the raised slot count and four classes loading and predicting on the box (a smoke test); the between-pass
scoring on the box (its val F1 matches the home scorer's shape); the pair crop maker on 40 home pages; the whole
chain end to end, since the runs ran. Not tested: average linkage was not better than union-find on the key's own
fields and was not tried end to end; the outline cut below 0.30; a second seed; any fold result yet.

## Open, in rough order

1. **Read the overnight results**: the pair model end to end is in (results doc): on the main model's own boxes it
   lifts test answers found 90.5 -> 91.6 and text-group B-cubed 84.7 -> 93.3, above FFDNet-L (90.3); run on the
   Mac (`pairs_run/pairs_det_mac`, `results_pairs_e2e.txt`). Still to come: `results_detector_fold{1,2,3}4c_s1.txt`
   (the spread; each fold scored on its own held-out forms) and the boxes' state (all stop themselves; stop any
   that didn't; fold 2 was resumed alone on petey-probe after the end-to-end step overloaded it).
2. **Printed: explained overnight** (results doc, "Printed (signatures): what the 43 was"). Not a finding failure: the
   signature fields are found, the model splits its vote between text and printed. Merging a box's types (now in
   `outlines.py`) lifts answers found to 90.5; the production signature step gives printed F1 76.3 offline, 82.0
   with Jev (the old model's boxes + judge: 79.7 vs ours 77.0 on shared pages). Cause: 2,880 printed training boxes
   against the old model's 20,093 (bulk signatures). Left: the bulk signatures back in as printed examples or
   oversampling, and a three-class run on this build to rule the outline class and 500 slots in or out. The
   folds were kept running (same split, their spread of answers found is unaffected).
3. **Decide the grouping step**: the pair model on the main model's boxes is the better grouper (item 1); open
   whether the outline class still earns its place in training (it may help the boxes themselves: a three-class
   run on this build would say) and whether outlines plus pair model beat the pair model alone.
4. The miss breakdown Andrew asked for (comb cells against standalone fields, open lines, printed, small fields, by
   domain; found-but-not-grouped apart from never-found): `runs/training/miss_analysis.py` and `miss_kinds.py` on
   the new key, plus `comb_outcomes.py`.
5. Then the plan's step 6: answers found, fields found and text grouping side by side by domain, and the k = 7
   k-fold on the recipe that wins (the three folds running are its first three).
6. Commit petey's docs (this handoff, the results doc, the plan's Done section) when Andrew is fine with it.

## Andrew's open calls

- **The two 5-fold rounds of the fused model** (balanced folds per `PLAN_FOLD_STRATIFICATION_2026-11-25.md`, and the
  box-balanced folds as now), if the fused test result looks good: about $50 to $70 in all. Andrew, 2026-11-25:
  "don't start this without my say so, I'm just planning out loud." Nothing starts until he says.

- Frontier comparisons stay off until our own numbers satisfy us (11-24: "they cost money, so we might as well wait");
  the 11-23 Gemini and GPT predictions were rescored for free.
- More validated forms as the next lever (11-24: "our easiest lever remaining is adding more data to the manual
  set"): when, and which forms.
- The six forms left out of the key on stale structure checks, review list 2, the caption labeller files, LTSim as
  the leakage measure: unchanged from the previous handoff.

## Working agreements from this session

- Training runs on remote boxes; the Mac does not train, and the boxes get their data from a box that has it or from
  S3, never uploaded from the Mac. Chains end in `sleep; shutdown`: kill the script first, never the sleep.
- Use the boxes we have before launching new ones (11-24: "we should have capacity on other boxes").
- Report times in Eastern.
- "Detector" means the main model, which finds, types and now groups; say "main model" to avoid the scare.
- When Andrew asks "how are we looking", the numbers, not the tables of error categories.
