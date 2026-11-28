# Plan: grouping in the key, the scores and training (2026-11-24)

Decided with Andrew in the 2026-11-24 chat (session 5d09b9ee). Combs are now split into their boxes and grouped, so
a comb's value is only right if its boxes are found **and** grouped. Grouping has to be in the key, in the scores and,
in training (decided 2026-11-24). This plan says in what order. Nothing here is built yet.

## Where things stand (2026-11-24)

- **The labels.** Every comb in the manual library is split into one field per printed box, the boxes one text group,
  in review-page drafts for Andrew's check (scratchpad `comb_count/convert.py` and the passes after it; counts in the
  combs memory note). A comb that was one part of a grouped value took the whole group with it; a new group's kind
  came from Jev (ten kinds: date, phone, currency, ID, ZIP / postal code, state, unit, quantity, text, time; unclear
  is ID). Not covered: chunks of one value that were never grouped (ZIP+4), printed boxes outside the old field, combs
  with no field at all. Linking neighbouring chunks by rule or by Jev was tried and made things worse (Jev's "same
  answer" calls 13 right of 30); Andrew: "we are making this worse with more rules". Those stay as they are.
- **The key** (`petey_dataset/benchmark/key.py`) keeps option groups and the text groups of the counted kinds only
  (`split_types.counted()`: date, phone, ID). A comb's other kinds (currency, postal code, ...) are not in it.
- **The scorer** has grouping scores since 11-20 (`GROUPING_METRICS.md`: B-cubed F1 headline, exact groups, MUC, pairs),
  reported apart from boxes; text groups were left out of them (uneven key coverage), and grouping was left out of
  the headline (Andrew, 11-20: "leave grouping out for now").
- **Training** is boxes and their type (three classes). Grouping on 11-20 was a step after the detector: rules 80.3,
  rules + Jev 89.0 B-cubed on the 430 test pages (choice groups), against Gemini 95.3 and GPT 95.4. The candidate
  pairs (3 nearest within 160 pt) capped a perfect judge at 89.7; the 10 nearest within 400 pt at 99.2.

## The plan, in order

1. **Saves first.** The key is built from the blueprints (and from open working copies, which it reads as they
   stand), so Andrew's spot checks and saves come before any rebuild. Then commit the blueprints and today's code.
2. **Comb groups into the key.** The key builder takes every group whose fields came from a comb split (and the
   counted kinds as now). Other text groups (a name or address written in parts on a line) stay out: their coverage
   is still uneven. Rebuild by side on split v4 (`update-key`); report what changed per side.
3. **Score grouping beside the boxes.**
   - Grouping B-cubed and exact groups for **text groups only** (Andrew, 2026-11-24: choice groups are "a different
     type of logic"; they stay out of grouping).
   - A new **answers found** figure: an answer counts once; a grouped comb is found only when all its boxes are found
     and grouped together, a single field when its box is found. This is the number closest to extraction.
   - Box F1 stays as it is, but the key now has the boxes, so every earlier prediction (ours, FFDNet, Gemini, GPT)
     is rescored against the new key. The comparison restarts here; old numbers are not comparable with new ones.
4. **Grouping alone, before any training: on the key's own boxes.** The key's fields handed in ungrouped, grouped by
   the plainest rule (boxes of one size touching in a row) and by the 11-04 split-value finder; scored by answers
   found. No detector output: the saved detector runs learned the old labels (a comb as one box) and bulk + manual is
   out (Andrew, 2026-11-24: "we shouldn't be running anything that is only detector, and we shouldn't be doing
   anything bulk-manual"). The 11-19 pair model and the 11-20 rules group checkboxes, not text, so they are not a
   text baseline.
5. **Train grouping**, manual-only (bulk pages have no groups). Andrew, 2026-11-24: grouping goes into the next full
   train (manual-only, three classes, `speckle_noise`, kept and stopped by answers found), with the step 4 baseline
   to beat:
   - a **group outline class** in the same detector: the outline of each group drawn as one more box; a box belongs
     to the outline it sits in. Cheapest, no new model; fits combs (their boxes are always together).
   - or a **pair judge** on wider candidates (10 nearest within 400 pt, where the 11-20 ceiling was 99.2), average
     linkage, its cut picked on val.
   - **In parallel, on another box (Andrew, 2026-11-24): a grouping model that sees a page with its fields
     ungrouped and makes the groups.** Start from the 11-19 ResNet-18 pair classifier (trained on train-side key
     groups, level with Jev: 61.5 vs 62.3; `RESULTS_LOCAL_JEV_2026-11-19.md`), retrained on the new key's text groups
     (combs; dates, phones, IDs in boxes; choice groups out), candidates the 10 nearest fields within 400 pt, pairs
     joined by linkage, cut on val. Trained on the key's own fields; scored on the key's fields (grouping alone) and
     on the detector's fields (end to end), beside the detector's own grouping and Jev. Runs remote (Andrew: "so I
     can close the laptop") on a fast GPU box, the quickest run sensible (Andrew: "for training, we can go turbo";
     laptop-class hardware only for the "does it run locally" timing afterwards, e.g. the stopped `petey-laptop-sim`
     T4 of 11-19); data from S3 or another box, never from the Mac; the box stops itself when done. Start with the pair classifier (cheap, ready); a whole-page model (all of a page's fields at once:
     positions plus a crop of each) only if the pair model's misses are big groups or context.
6. **Validation.** Answers found decides which checkpoint is kept and when a run stops (Andrew: a false positive
   matters little as long as every right field is found; recall and precision reported beside it). Cut picked on
   val, reported on test, as now. Answers found, box F1 and text grouping side by side, by domain. Then the official k = 7 k-fold (manual-only, test side as fold 0) on the recipe that wins.

## What this changes elsewhere

- `PLAN_NEXT_TRAIN_2026-11-23.md` lists "dollars and cents one field" under label rules. Superseded: dollars and
  cents are two boxes of a comb, grouped (currency). The table-cell rule stands and was applied today.
- `petey-dataset/docs/DATASET_RULES.md` needs the comb rule written in: a comb is split into its printed boxes, the
  boxes one group; pre-filled boxes count as boxes; a field divided at its labels on the review page is left as cut.
- The key's `counts` flags (`split_types.py`) decide which text groups are scored; step 2 changes what the key takes,
  not the flags of names and addresses.

## Before the key rebuild: dates written in text

Date groups written into a sentence (notary "this ___ day of ___, 20__"; Andrew: "anywhere where the date is
expressed in text") lose their group; each blank stays its own field. Found: 106 groups on 77 forms (a whole word
between the parts that is not a date label or format letter); checked on the sweep page (`dates_1_text`) first.

## Open

- Bulk: publisher comb widgets could give groups mechanically (one widget split by its cell count), but bulk is a
  sweetener for later (Andrew, 11-24); not in this plan.

## Done (2026-11-24 evening, session cef0b907)

- **Step 3, the scores:** the scorer reports **grouped (text)** (B-cubed, exact groups, by group size) over the
  key's text boxes found as boxes, apart from option groups (`petey_dataset/benchmark/score.py`). Answers found is
  the scorer's existing **fields found** now that the key holds every comb group (handoff 11-24).
- **Step 5, the data:** the dataset build takes `--classes 4` (a text group's outline drawn as a fourth COCO class)
  and writes each page's text groups into the label rows (petey-dataset `97ce9f4b`). Built at commit `ec2d9dac` at
  home (9.4 min; key matched page for page; 3,004 outlines on the train side) and on `petey-train` from the same
  commit (the box's own copy; compared by checksum).
- **Step 5, the detector run:** `petey-train` resized to a g6e.2xlarge (L40S; Andrew: "for training, we can go
  turbo"), `AUG=speckle_noise EPOCHS=30 NQ=500 SCORE=1 train_build.sh 1 ours <build> 4`: manual only, 1120 px, the
  box cap raised to 500 slots (the COCO start weights tiled, `train.py tiled_weights`), rfdetr's mAP stopping off,
  each pass's EMA weights scored on the val side with our scorer in the background from pass 6 (`--score-val`,
  patience 5), the best pass kept as `checkpoint_best_ours.pth` and predicted on val + test with its outlines
  (`rfdetr_build_ours4c_s1_all`). Home: `runs/grouping_2026-11-24/watch_detector.sh` pulls and scores
  (`grouping_eval.py`: cut on val, groups from the outlines, test once, with and without the outlines).
- **Step 5, the pair model:** `petey-probe` (A10G) gets the build from `petey-train` over the private network
  (`launch_pairs.sh`), then `pair_box.sh`: crops of every text box against its 10 nearest within 400 pt
  (`pairs_text.py`; label = one key text group; all positives, hard negatives among the 3 nearest, the rest sampled
  at 0.3), the 11-19 ResNet-18 trainer unchanged (8 passes, a tenth of the form groups held out), then pair
  probabilities over the val and test sides on the key's own fields (`group_pairs.py`). Home: `pair_eval.py` joins
  them (union-find or average linkage, cut picked on val by fields found) and scores. End to end (the detector's
  fields) comes after the detector run.
- **Rules:** the comb rule, dates in sentences and text-only grouping written into `DATASET_RULES.md`.
- Cleanup (Andrew): petey-train's old data copies and pulled run outputs removed (118 -> 78 GB used).

## Outcome (2026-11-25)

Step 5 ran as two runs plus two more Andrew asked for overnight; `RESULTS_GROUPING_2026-11-24.md` has every number.
The outline-class detector: test answers found 90.5 (its outlines worth 4 points), four held-out sides 88.8 to 94.4.
The pair model groups better than the outlines (91.6 end to end). The words fed into the detector (the fused model,
built after a literature search, `LIT_TEXT_FUSED_DETECTION_2026-11-25.md`) fixed the one systematic weakness,
signatures (45.8 to 73.3 F1), at no cost elsewhere. **The pipeline to carry forward: fused model + pair model, 91.5
answers found, 73.2 printed, all offline.** Step 6 (validation): the k = 7 round on the winning recipe is Andrew's
call, with the fold stratification of `PLAN_FOLD_STRATIFICATION_2026-11-25.md` beside the box-balanced folds.

