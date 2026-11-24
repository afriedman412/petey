# Plan: the next full train (2026-11-23)

The detector run whose numbers go in the write-up. Decided with Andrew in the 2026-11-23 chat; the results of this run
decide parts of what he writes, so it goes as soon as its inputs are ready. Everything trains from a dataset build of
one commit (`PLAN_DATASET_BUILD_2026-11-22.md`), on `petey-train`, which builds where it trains (PDFs from the bucket
through its role).

## What changes from the 11-23 runs

The 11-23 bulk + manual run (build 89386fa0) trained one class, boxes only. That was a mistake (Andrew: "that was a
mistake anyways"): typing in the detector was the chosen approach (three-class run of 11-14). This run is not meant to
match it.

| | 11-23 bulk + manual | next full train |
|---|---|---|
| classes | 1 (field) | **3: text, choice, printed** |
| bulk signatures | 11-13 pass: publisher boxes retyped only | **plus signature fields publishers drew no box for** (the 11-23 signature pass) |
| bulk painting | FFDNet's leftover boxes painted white | **none** (bulk pages as the PDF shows them) |
| damage | none | **`speckle_noise`**: noise and speckle at the pilots' medium levels, no tilt, no flip |
| passes | 15 | **up to 30**, stopped by our score |
| checkpoint kept | best mAP | **best fields-found F1 on val, our scorer** |
| boxes a page | 300 | **raised** (500 proposed) |
| resolution | 1120 px | 1120, unless the resolution test says otherwise |
| label rules | as of 11-22 | **dollars and cents one field; a table cell's field is the whole cell, caption included** |

## Before the build: the data

1. **The label-rule sweep and a key rebuild** (Andrew: "more like half a day, let's do it tomorrow", 2026-11-24).
   Dollars and cents boxes merged into one field; table-cell fields grown to the whole cell, caption included
   (`petey-dataset/docs/DATASET_RULES.md`, 2026-11-22). Sweep the blueprints, sample sheet for Andrew, save, commit,
   rebuild the key by side (`update-key`). The ambiguous cell cases (several answers in one cell with no rule between
   them, a caption above the cell rather than in it) go to Andrew, not into the sweep.
2. **Key gaps: resolved 2026-11-23** (`TODO.md`, "Key gaps on the test side"): the flagged pages were filled since
   or the model's mistake. Open: je__opm_sf_2809 and wild__wg_10ba6030b6f8 look like one form, both on the test side;
   archive or ignore one if it is the same edition, before the key rebuild. Commit the fixed blueprints with the sweep.
3. **Bulk signatures added** (the 11-23 signature pass, `petey-dataset/runs/training/signature_pass_2026-11-23/`):
   finder = the manual-only detector of build f3b20fb1 (gold labels alone) on unpainted bulk pages, boxes with no
   publisher box; the signature judge scores them; Jev decides from a judge score of 0.005 up. On the check set (86
   validated scraped forms on val / test, 157 printed fields): adds 141, 85% real signatures, finds 120 (76%; about
   85% of actual signatures, 15 of the 157 being initials, which this pass does not look for). **Done 2026-11-24:**
   the bulk run added 7,520 signatures on 4,855 pages (Jev $2.43); Andrew looked the sample over ("looks pretty
   good"); recorded in `petey-dataset/registry/recorded/signatures_bulk_added.json`; the build adds them as printed
   fields (`bulk.added_signatures`, `build_form`; test in `tests/test_bulk.py`). Uncommitted: the code sits in the
   same files as the no-painting change, so they go in together.
4. **No painting**: DONE 2026-11-24, committed with the signature additions (petey-dataset 77c343e1). Matched short
   test (`petey-dataset/runs/training/paint_test_2026-11-23/results.txt`, 6 passes, seed 1): F1 88.5 painted and
   unpainted; unpainted recall +0.6 (signatures 91.0 vs 87.8), precision -0.7. A wash on F1; painting stays out.
5. **Resolution**: the test on `petey-res` (another chat); pick the size from it.
6. **Pin OpenCV** in petey-dataset's `pyproject.toml` (`opencv-python-headless==5.0.0.93`; the key's open-line marking
   needs it, and a fresh build environment fails without it).

Then: commit everything, check nothing feeding the build is uncommitted, build with `--bulk --classes 3` on
`petey-train` (`remote/bulk_chain.sh`).

## Before the run: the training code

1. **Keep and stop by our score** (`TODO.md`, "Pick checkpoints and stop training by our own score"): after each pass,
   score the model on the val key pages with `petey_dataset.benchmark.score` (fields found F1, the cut picked on val)
   and keep that checkpoint and stop on it, either as a hook in `remote/train.py` or by keeping every pass's checkpoint
   and scoring them. Needed most here: a new recipe, and early stopping on mAP stopped the 11-14 three-class run while
   our F1 was still level.
2. **Raise the box cap**: `train.py` loads the COCO weights at 300 query slots and starts the extra ones fresh. A few
   percent slower to train; nothing lost on pages under 300 fields. 6 key pages and 43 training pages have more.
3. **`train_build.sh`** takes the damage setting, the number of passes and the cap (it fixes `--aug none` and 15 passes
   today). `speckle_noise` is in `train.py` already (test added, 2026-11-23).

## The run

The `both` arm (manual train side + bulk pages), three classes, COCO start (RF-DETR medium), the resolution from
step 5, `speckle_noise`, up to 30 passes, kept and stopped by our score, cap raised. One seed (the 11-23 seeds were 0.3
apart). About 70 minutes a pass on the L4 for the bulk set, so up to about 35 hours at 30 passes, less if it stops
early. It predicts the val and test pages and stops the box.

## Scoring

Our scorer on the full test side of the key by side, cut on val: **fields found F1 first** (P, R), then typed right,
signatures F1, checkbox groups as information. Beside the same pages: Gemini (93.3) and FFDNet-L (90.1) from 11-23
(`runs/benchmark/predictions_test1116`), and the 11-23 runs (manual only 88.9; bulk + manual when it is scored). Robustness
on the 11-21 damage test (tilt, noise, speckle, office scan), since the damage setting is new.

## After

- The official k-fold: k = 7, the test side as fold 0, the same recipe, from the same build (the confidence interval for
  the write-up; manual only, `DATASET_RULES.md`).
- A results section (`RESULTS_TRAINING_DATA_2026-11-09.md`) and the whitepaper numbers.
- Later, not this run: initials in the signature judge (`TODO.md`), the missing non-signature fields on bulk pages (the
  signature pass's finder shows publishers leave out many), the light path's front half replaced by the detector in
  ingestion.

## Order

1. Tonight: the bulk signature pass runs (Mac); the 11-23 bulk + manual run finishes on `petey-train`.
2. 2026-11-24: label-rule sweep and key rebuild (Andrew, half a day); key gaps (Andrew); the signature sample sheet
   and recording; the no-painting and resolution results; the training-code changes (keep / stop by our score, cap,
   `train_build.sh` options); commit.
3. Build on `petey-train`, then the run (up to about a day and a half).
4. Score; then the k-fold.
