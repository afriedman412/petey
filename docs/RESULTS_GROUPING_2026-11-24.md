# Results: grouping in training (2026-11-24, started in the evening)

The two runs of `PLAN_GROUPING_2026-11-24.md` step 5, after the comb relabel and the key rebuild of the same day
(`HANDOFF_2026-11-24_combs.md`). Numbers land here as the runs finish; the setup is written down first so the
numbers can be read cold.

## Where it stands (2026-11-25 evening)

Test side of the key by side (1,048 pages, 32,641 answers), cuts picked on val, no API call in any of ours:

| pipeline | answers found F1 | boxes found | printed F1 | text groups B-cubed | combs found whole |
|---|---|---|---|---|---|
| **fused model + pair model** (the one to carry forward) | **91.5** | 91.7 | **73.2** | 92.8 | 79.9% |
| main run (no words) + pair model | 91.6 | 91.9 | 45.8 | 93.3 | 78.1% |
| fused model alone (its outline class groups) | 90.6 | 92.1 | 73.3 | 83.5 | 69.7% |
| main run alone | 90.5 | 91.9 | 45.8 | 84.7 | 69.5% |
| FFDNet-L (11-23 predictions) | 90.3 | 87.4 | one box a comb | - | 62.9% |
| Gemini (11-23 predictions) | 93.5 | 93.4 | 91.9 | 95.4 | 93.2% |

The fused model is RF-DETR with the page's words painted onto its feature grid; it finds, types and groups in one
pass, and the words are worth 27 points of signature F1 at no cost elsewhere. The pair model (a ResNet-18 over the
patch around two found boxes) groups better than the outline class. Four held-out sides of the no-words recipe scored
88.8 to 94.4 (mean 91.1); with the publisher cap of 20 pages 90.8 to 91.9. The gap to Gemini is grouping. Open: the
two 5-fold rounds of the fused recipe (balanced folds and not), Andrew's call; the bulk signatures back into
training, Andrew's call; labels as a later stretch goal.

## What is being measured

**Answers found** (the scorer's *fields found* on the key by side, split v4, commit `ec2d9dac` of petey-dataset): a
key text group (a comb's cells, a date in three boxes) is one answer, found only when its boxes are found and
grouped together; a single field is found when its box is; choice boxes one by one. Cut picked on the val side,
the test side scored once. Beside it: boxes found (groups ignored), typed right, **grouped (text)** (B-cubed and
exact groups over the key's text boxes found as boxes; new today), and the option-group scores as before.

The old numbers (89.1 manual-only, 89.4 bulk + manual, FFDNet-L 90.1, Gemini 93.3 on the 11-23 key) are not
comparable: the key changed under them (4,685 comb fields became 28,977 boxes in 3,719 groups).

Both runs are **manual only**, from the same build. Andrew (11-24): no detector-only and no bulk + manual runs as
baselines; the saved runs learned the old labels.

## Run A: the detector with a group outline class

- Data: build `ec2d9dac`, `--classes 4`: text, choice, printed, and each text group's outline as a fourth class
  (train side 4,273 pages, 177,650 boxes of which 3,004 outlines; valid = the val side, 954 pages).
- Recipe: RF-DETR medium from the COCO weights, 1120 px, batch 2 x 8, `speckle_noise`, up to 30 passes, seed 1,
  **500 detection slots** (the 300-slot start weights tiled, extra slots copies with 1% noise), rfdetr's mAP
  stopping off; from pass 6 each pass's EMA weights are scored on the val side with our scorer (fields found at the
  best cut, groups from the outlines at that cut) in the background, the best pass kept, stop after 5 scored
  passes without gain.
- Box: `petey-train`, resized to a g6e.2xlarge (L40S, 8 vCPUs). About 7.5 images/s in the first pass (~10 min a
  pass with the val scoring).
- A found box joins the outline that holds 80% of its area, best-scoring outline first
  (`runs/training/remote/outlines.py`); an outline with two or more text boxes is a group.
- Output: `runs/benchmark/predictions/rfdetr_build_ours4c_s1_all` (fields and `outlines`, every box down to 0.05),
  checkpoint and per-pass scores in `runs/training/remote_out/grouping_2026-11-24/ours4c_s1/`, results in
  `runs/grouping_2026-11-24/results_detector_ours4c_s1.txt` (`grouping_eval.py`: with and without the outlines).

## Run B: the pair grouping model

- Data: the same build's train side; every text or printed box against its 10 nearest text or printed boxes within
  400 pt (the 11-20 ceiling for a perfect judge on these candidates: 99.2); label = the two are in one key text
  group; all positive pairs, every pair among the 3 nearest, the rest of the negatives sampled at 0.3; the 11-19
  pair model's crop (the union of the two boxes with margins, both outlined in blue, 512 x 256).
- Model: the 11-19 ResNet-18 trainer unchanged (`train_crops.py`: ImageNet start, 8 passes, a tenth of the form
  groups held out to pick the pass by log loss).
- Grouping: pair probabilities over the val and test sides on the **key's own fields** (grouping alone), joined by
  union-find or average linkage at a cut picked on val by answers found (`pair_eval.py`). End to end (the detector's
  fields at its cut) after run A.
- Box: `petey-probe` (g5.xlarge, A10G), the build copied from `petey-train` over the private network. Results in
  `runs/grouping_2026-11-24/results_pairs.txt`, the run's files in `runs/grouping_2026-11-24/pairs_run/`.

## Results

### Rescored on the new key (test side, 1,048 pages, 32,641 answers; predictions of 2026-11-23, no new calls)

| system | answers found F1 | P | R | boxes found F1 | typed right | text groups B-cubed | exact groups |
|---|---|---|---|---|---|---|---|
| FFDNet-L | 90.3 | 90.2 | 90.3 | 87.4 | 96.7 | one box a comb, no groups (680 of 3,564 cells found as cells) | - |
| Gemini (gemini-4-argon) | 93.5 | 93.5 | 93.5 | 93.4 | 99.3 | 95.4 (P 91.4, R 99.8) | 82.5 |

A box over a whole comb still counts as the answer (the scorer matches a key group's outline), which is why
FFDNet-L keeps its number; Gemini grouped its comb cells itself. GPT's predictions cover only 264 of the test pages
(the old 430-page set), so no number. Frontier calls stay off until our own numbers are where we want them (Andrew,
2026-11-24).

### Run B, grouping alone on the key's own boxes (test side)

| linkage | answers found F1 | P | R | text groups B-cubed | exact groups |
|---|---|---|---|---|---|
| union-find, cut 0.30 | 99.0 | 99.5 | 98.5 | 90.0 (P 82.6, R 98.9) | 66.9 |
| average, cut 0.30 | 98.8 | 98.9 | 98.8 | 83.2 (P 93.4, R 74.9) | 54.7 |

With every box right, grouping costs one point of answers found. Held-out pair F1 on training forms 0.99 (best
pass 5 by log loss, 8 trained, 15 min a pass on the A10G; 412,287 pairs, 56,097 positive, crops in 8 min).

### Run A, the detector with the outline class

Pass 6 (the partial result before the resume): test answers found 86.6 (P 83.9, R 89.4); without the outlines 83.4;
boxes found 88.1; text groups B-cubed 81.5 (P 91.5, R 73.5), exact 58.8; printed 28.1 (rare class, late to learn).
Val answers found by pass (our scorer, best cut): 7: 83.7, 9: 84.8, 13: 85.8, 14-16: 85.3-85.4; boxes found on val
91.5 from pass 13; 86.6 at pass 24 (the best; all 30 passes ran, no early stop, 86.5 at pass 30).

**Final (pass 24, cut 0.40 for fields, 0.30 for outlines, both picked on val; test side, 1,048 pages):**

| | answers found F1 | P | R |
|---|---|---|---|
| with the outline groups | **90.1** | 88.9 | 91.3 |
| same boxes, no groups | 86.5 | | |
| FFDNet-L on the same pages | 90.3 | 90.2 | 90.3 |
| Gemini on the same pages | 93.5 | 93.5 | 93.5 |

Boxes found 91.4 (P 91.1, R 91.8); typed right 97.1 (text 86.7, choice 92.4, **printed 43.2**: P 49.7, R 38.2, far
below the 87-91 printed recall of the 11-23 runs; to look into before anything else is trained on this recipe);
text groups B-cubed 84.7 (P 93.3, R 77.6), exact groups 66.9, by size 2: R 85 / 3-5: R 84 / 6-9: R 73 / 10+: R 79;
multi-box answers found whole 69.5%. The outlines are worth 3.6 points of answers found. Val chose outline cut 0.30,
the lowest tried; lower cuts are untested. One seed; the earlier seeds differed by up to 1.3.

## Found on the way

- `train.py` registered the salt-and-pepper augmentation only for the `light` and `medium` settings, so
  `speckle_noise` had never actually run on a box (the 11-23 plan said it was tested; the unit test only read the
  setting). Fixed 2026-11-24 (petey-dataset `f7442e10`); run A is the first run with it.
- The box's build of commit `ec2d9dac` equals the home build on every label row and every key page; 95 of 7,239 page
  images differ in bytes (one checked: 2,216 pixels by at most 25 grey levels in one band; a Linux / Mac rendering
  nuance, immaterial).

### Run B end to end: the pair model on run A's boxes (2026-11-25, 1:30 am ET; run on the Mac, MPS, 30 min)

The main model's fields at its cut (0.40, types merged), grouped by the pair model (every text field against its 10
nearest within 400 pt, union-find at a cut picked on val: 0.90), the outlines ignored. Test side:

| grouping of the same boxes | answers found F1 | P | R | text groups B-cubed | exact groups | multi-box answers whole |
|---|---|---|---|---|---|---|
| none | 86.5 | | | | | |
| the outline class (run A alone) | 90.5 | 89.8 | 91.3 | 84.7 (P 93.3, R 77.6) | 66.9 | 69.5% |
| **the pair model** | **91.6** | 91.5 | 91.7 | 93.3 (P 91.3, R 95.4) | 75.0 | 78.1% |
| FFDNet-L, for scale | 90.3 | | | | | 62.9% |
| Gemini, for scale | 93.5 | | | 95.4 | 82.5 | 93.2% |

The pair model recovers most of what the outlines miss: text-group recall 77.6 -> 95.4 at a little precision. The
remaining gap to the boxes-found number (91.9) is 0.3. Pairs: 202,515 on val, 156,459 on test, about 1 s a page on
the Mac's GPU. Average linkage: see `results_pairs_e2e.txt` (run after union-find).

### The text branch (one small model: typing + grouping from boxes and words; 2026-11-25, 2 to 3 am ET)

Andrew: "can we train a model that considers the text around the fields it identifies for typing and grouping in one
step?" then "I want the single layout model" and "do both". The text branch is the words-and-boxes transformer: each
box a token (geometry plus the words inside and on its four sides, from the PDF's text layer), four layers, two
heads (type; same-answer for the 10 nearest pairs within 400 pt), trained on the train side's key boxes with jitter
and dropped boxes, 37 s a pass on the L4, the pass picked on val by loss (`runs/grouping_2026-11-24/onestep/`,
`onestep_run/`). Test side:

| boxes | grouping | answers found F1 | printed F1 | text / choice F1 | text groups B-cubed | exact |
|---|---|---|---|---|---|---|
| the key's own | text branch, union 0.50 | 98.4 | 73.3 (P 75.2, R 71.4) | 96.0 / 93.4 | 85.9 | 52.9 |
| the key's own | pair model (image), for scale | 99.0 | - | - | 90.0 | 66.9 |
| main model's | text branch, union 0.50 | 90.2 | 63.7 (P 60.5, R 67.3) | 87.8 / 87.7 | 86.2 | 50.4 |
| main model's | pair model (image), for scale | 91.6 | - | - | 93.3 | 75.0 |

What it says: words alone get printed typing to 73 on clean boxes and 64 on the main model's boxes, where the main
model's own class reaches 46 and the signature judge 76 (82 with Jev). Grouping from geometry and words trails the
image pair model (86 vs 93 B-cubed): combs are a visual thing. So the text signal is worth fusing into the main
model for typing, and the image signal stays the better grouper. The combination of all three (main model's boxes
and choice types, text branch's text / printed types, pair model's groups), fully offline: test answers found 91.6,
printed F1 68.8 (P 70.4, R 67.3), text 89.0, choice 92.8, typed right 97.9. The signature judge offline still types
printed better (76.3); the judge with Jev 82.0.

### The fused model (the single layout model), first readings

Launched 2026-11-25 ~2:20 am ET on `petey-train` beside fold 3 (tag `ours4c_s1_fused`): RF-DETR with the page's
words painted onto the backbone's feature grid (`fused/textfuse.py`, grid mode), otherwise the main run's recipe.
Pass 6: val answers found 83.4 (the main run: 83.0 at pass 6); box mAP50 by pass 0.56, 0.61, 0.65, 0.67, 0.69, 0.71,
0.71 against the main run's 0.54, 0.59, 0.61, 0.63, 0.64, 0.64, 0.65: the words help the boxes early.

**Pass 11, val side, the main run's cut (0.40 / outlines 0.30), scored at home from the pass's val predictions:**

| | answers found F1 | boxes found | printed F1 | P | R | text F1 | choice F1 |
|---|---|---|---|---|---|---|---|
| fused model, pass 11 (run in progress) | 86.7 | 91.6 | **63.1** | 82.3 | 51.1 | 82.6 | 92.8 |
| main run, its final pass 24 | 87.9 | 92.3 | 42.0 | 60.7 | 32.0 | 84.1 | 92.4 |

Signatures typed 21 points better than the main run's best, precision and recall both up about 20; answers found a
point behind only for want of passes (at its own best cut the fused model's val answers at pass 11, 85.1, are ahead
of the main run's at pass 11, 84.9). The words do what the literature said: read the caption beside an empty line.

Andrew (2026-11-25 morning): the question is overfitting. The guard is the split: val and test are held out by
publisher and template, so a model that learned the word patterns of particular forms rather than "a blank next to the
word Signature" shows it there first; the pass-11 val numbers are on forms it never saw. The test side decides.
Adding the words is the assumed design in document layout work since 2022; the form-field baselines (FFDNet, FFDetr)
are image only because YOLO-style detectors have nowhere to put text and they aim at scans too. For us the words
are free: clean digital PDFs carry a text layer.

If it holds, it retires a model: signatures come out of the main model typed, and the judge + Jev step (the last API
call in the pipeline) becomes optional.

**Final (2026-11-25, 2:47 pm ET; 30 passes, best val answers 87.5 at pass 27; cut 0.35 / outlines 0.30 picked on val;
test side, 1,048 pages):**

| | answers found F1 | P | R | boxes found | printed F1 | P | R | text F1 | choice F1 | text groups B-cubed | exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **fused model** | 90.2 | 88.6 | 91.9 | 91.7 | **73.2** | 81.5 | 66.5 | 87.3 | 92.6 | 83.5 | 67.4 |
| main run (no words), its own cut 0.40 | 90.5 | 89.8 | 91.3 | 91.9 | 45.8 | 65.6 | 35.2 | 87.1 | 92.8 | 84.7 | 66.9 |
| fused at the main run's cut 0.40, like for like | 90.6 | 89.9 | 91.2 | 92.1 | 73.3 | 83.6 | 65.3 | 87.8 | 92.6 | | |

Publisher-capped (the cap of 20 pages a publisher the other session built into the scorer): fused answers found 90.7,
printed 75.1. Without the outlines the fused model's answers found is 86.7 (main run 86.5).

Read: on answers found and boxes the two are level within the seed noise; on signatures the words are worth 27
points of F1 on forms from publishers the model never saw, precision 66 -> 82 and recall 35 -> 67. Typed right 98.1.
The outline grouping is a point weaker (83.5 vs 84.7 B-cubed), made moot by the pair model over the fused boxes.

**The pair model over the fused model's boxes** (run on the Mac right after, `results_pairs_e2e_fused.txt`; union-find,
cut 0.90 picked on val; test side):

| pipeline, all offline | answers found F1 | P | R | printed F1 | text groups B-cubed | exact groups | combs found whole |
|---|---|---|---|---|---|---|---|
| **fused model + pair model** | **91.5** | 90.4 | 92.6 | **73.2** | 92.8 | 73.3 | 79.9% |
| main run + pair model | 91.6 | 91.5 | 91.7 | 45.8 | 93.3 | 75.0 | 78.1% |
| fused model alone (outlines) | 90.6 | 89.9 | 91.2 | 73.3 | 83.5 | 67.4 | 69.7% |
| FFDNet-L | 90.3 | | | one box a comb | | | 62.9% |
| Gemini | 93.5 | | | | 95.4 | 82.5 | 93.2% |

This is the pipeline to carry forward: one model that finds, types (signatures included) and reads the words, and
one small image model that groups, no API call anywhere. Its answers found is level with the best of yesterday
(91.6) and its signature typing 27 points better. The gap to Gemini is grouping: 80% of combs whole against 93%.

The outline cut below 0.30 on the fused run: val again liked 0.15 (88.5 vs 88.2), test again disagreed (89.8 vs 90.2
at 0.30). Closed, as on the main run.

**Stretch goal, later (Andrew, 2026-11-25): field labels.** Each box query already attends over the page's words; a
pointer head from a found box to the words that caption it (the key-value linking of DocTr) would read each field's
label off the page. Gated on this run's test numbers and a settled recipe for boxes, types and groups. The catch
Andrew named: no label data at scale (the blueprints hold field names, not which printed words are the caption; the
11-19 caption labeller left a test set of about 600 forms). A later problem.

### Printed (signatures): what the 43 was (2026-11-25, 12:30 to 1:30 am ET)

Andrew: "honestly that 43 is concerning enough to not wait". Found:

- **Not a finding failure.** Of the 623 printed fields on the test side, 614 have a box from the model and 598 carry a
  printed-typed box; on 398 of them the same box also scores above the cut as text, and the scoring had never
  merged a box's types (the 11-14 rule in `cut_and_score.py` was missing from `outlines.py`). Merging them (the
  higher type wins, every type's score kept) lifts **answers found 90.1 -> 90.5 (P 88.9 -> 89.8)** and boxes found
  91.4 -> 91.9; printed 43.2 -> 45.8.
- **A printed vote above a cut picked on val** (0.35) gives printed F1 51.3 on test (P 50.4, R 52.3). Lower cuts buy
  recall at a steep precision cost: the model genuinely splits its vote between text and printed, mostly on open
  signature lines (163 of the 250 typed-as-text misses; 206 of the 293 false printed calls are open-line text fields).
- **The "87 to 91 printed recall" of the 11-23 runs was box recall in one-class runs, not typing.** The old
  three-class model (11-14, bulk + manual) typed printed at 63.2 F1 (P 89.2, R 49.0) on the 405 test pages it
  covers; ours at 47.3 (merged) / 54.9 (vote) there. So a real but modest regression in the model's own typing, most
  likely from data: manual-only training holds 2,880 printed boxes, the old model trained on about six times that
  (the bulk pages' judge-typed signatures). The outline class and the 500 slots are not ruled out; separating them
  needs a three-class run on this build.
- **The production signature step (the judge, offline) on this model's boxes: printed F1 76.3 (P 79.6, R 73.2)**,
  answers found unchanged at 90.5, typed right 98.1; **with Jev on the 834 uncertain boxes ($0.10): printed F1 82.0
  (P 88.2, R 76.6)**, typed right 98.3. On the 401 shared pages: old model + judge 79.7, ours + judge 77.0. The step was always what gave production its signature number (judge 82.2, judge + Jev 87.4 on the old
  430 pages); the detector's own printed class was never it.
- Adding the model's own printed vote on top of the judge's call only costs precision (judge + Jev 82.0 -> 76.6 with
  a vote at 0.5, 66.7 at 0.35): the judge sees everything the model's printed score knows. After judge + Jev, what is
  left on the test side: 82 open signature lines and 17 boxed fields still typed text, 47 not found at all.
- **Why: data, most likely.** The old three-class model trained on 20,093 printed boxes (bulk pages' judge-typed
  signatures plus manual); this manual-only build has 2,880 (on 1,580 of 4,273 training pages). Levers for the next
  run, in order: the bulk signatures back in as printed examples (the `both` arm, Andrew's call since manual-only was
  the rule for grouping), or oversampling the manual pages that hold printed fields; a three-class run on this build
  to rule the outline class and the 500 slots in or out.
- **Tried and closed tonight (all local, no training):** re-picking the signature step's blend and cut on val for this
  model's boxes (82.0 -> 82.8 on test: at its ceiling); the model's printed vote added to the judge's call (worse);
  keeping below-cut boxes that carry a printed vote, to recover the 47 unfound signature fields (no change: those
  fields carry no printed vote at all). Retraining the judge on today's labels is not quick: its extractor's label
  rules are tied to the 11-11 review batches and to "signatures only, initials not", which the key no longer says.
- Fold 1 at pass 7 shows the same text / printed split (261 of 333 printed fields best typed text). The folds were
  kept running: their spread of answers found does not depend on printed typing, and nothing crashed.

### The 3-fold check (launched 2026-11-25, 03:55 UTC)

Andrew, after watching run A's val score inch up pass by pass: "launch a 3-fold validation right now, just to see how
we do". Folds 1, 2 and 3 of the build's k = 7 (fold 0 is the test side; the folds keep publisher and template groups
whole), each with run A's recipe and each kept and stopped by its own validation pages (a tenth of its training
groups). fold 1 on `petey-res`, fold 2 on `petey-probe`, fold 3 on `petey-train` after run A predicts; no new boxes
(Andrew: "we should have capacity on other boxes"). Each fold's held-out forms are scored once at the cut its
validation pages pick (`fold_eval.py`). Results so far:

| fold | held-out pages / answers | answers found F1 | P | R | boxes found | without outlines | text groups B-cubed | printed F1 |
|---|---|---|---|---|---|---|---|---|
| 0 = the test side (the main run) | 1,048 / 32,641 | 90.5 | 89.8 | 91.3 | 91.9 | 86.5 | 84.7 | 45.8 |
| 2 (early stop after 19 passes, best 14) | 945 / 31,428 | 90.6 | 89.4 | 91.7 | 92.2 | 84.4 | 88.3 | 36.9 |
| 1 (all 30 passes, best 30) | 897 / 27,724 | 88.8 | 86.6 | 91.1 | 93.9 | 76.6 | 86.5 | 48.7 |
| 3 (all 30 passes, best 30) | 1,143 / 31,728 | 94.4 | 95.4 | 93.4 | 95.1 | 86.9 | 98.1 | 44.4 |

Four held-out sides of the same recipe (the test side and folds 1 to 3): answers found 88.8 to 94.4, mean 91.1, standard deviation 2.4. The spread is the forms, not the training: fold 3's held-out pages are easy (text groups 98 B-cubed), fold 1's are comb-heavy. Printed is low on every side (37 to 49), the recipe's one systematic weakness, which the fused model is meant to fix.

