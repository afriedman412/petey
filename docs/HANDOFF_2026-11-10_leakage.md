# Handoff 2026-11-10: leakage checks, the leakage tool, the split plan

Session 2ed3953d (started in petey-2, worked in petey and petey-dataset), branch `dev` in all three repos, review page
http://localhost:5005. Andrew was apprehensive that the detector's strong results came from data leakage. The session
checked for copies between the split's sides three ways (no model scores used), found the detector had been
fine-tuned from FFDetr against his intent, built a reusable leakage tool, broke the results down by publisher and
domain, and wrote a plan to make the split the backbone of the dataset. This sits beside the training chat's
`petey/docs/HANDOFF_2026-11-10.md`, which it does not replace.

## State of the branch

**Committed and pushed this session (both on origin/dev):**

- petey-dataset `d7ae3250`: the leakage tool (`petey_dataset/leakage.py`, `scripts/leakage.py`,
  `tests/test_leakage.py`); pyproject now requires numpy, scipy, pillow and pot, with torch as the optional `embed`
  extra.
- petey `2e68474`: `docs/RESULTS_LEAKAGE_2026-11-10.md`, the write-up.

**Uncommitted, this session's:**

- petey `docs/PLAN_SPLIT_2026-11-10.md`: the plan (not built).
- petey-dataset `runs/training/by_group.py` + `by_group_2026-11-10.md`: scores by publisher and domain.
- petey-dataset `runs/training/inventory_vs_score.py`: the field-inventory analysis, NOT YET RUN successfully (see
  Open 1).

**Not in git (ignored runs/ folders), this session's:**

- `petey-dataset/runs/inventory/formats/v2/layout_sim_2026-11-10/`: the research scripts and results behind the write-up
  (closeness, field matching, SSCD, LTSim; vectors and per-page results).
- `petey-dataset/runs/leakage/`: the tool's cache (`cache/pages.json`, `sscd.npz`, `sscd_fakes.npz`, 85 MB, current as
  of 2026-11-10 20:00) and the first report (`v2_split_2026-11-10/report.md`).

**Uncommitted, not this session's:** petey `eval/benchmark_light.py`, `tests/test_benchmark_light_paths.py`, two plan
docs (11-07, 11-08); petey-dataset `petey_dataset/blueprints.py`, `runs/training/remote/train.py` (likely the COCO-start
change, chat petey-2-ba), `tests/test_training_scripts.py`, two docs; petey-2 blueprints, `docs/STRUCTURE_ERRORS.md`,
the edit ledger files. Unpushed commits from other sessions: petey `a035111`, petey-dataset `62d83fe9`, petey-2
`6981e80`.

**Tests:** petey-dataset `make test`: 64 passed.

**Installed:** POT in the petey-dataset venv (now a declared dependency) and in `~/.venvs/commonforms`; the SSCD model
at `~/.cache/sscd/sscd_disc_mixup.torchscript.pt`.

**Left running:** nothing of this session's. The EC2 box (i-0b144208da1d3f0fb) is running the COCO-start training for
chat petey-2-ba; leave it alone, that chat stops it. Port 5005 (review page) and 8765 are not this session's.

## What changed, in plain words

**No copies across the split, by three methods.** Wording (TF-IDF cosine), the page image (SSCD, Meta's
copy-detection model; whole page plus five strips) and the fields (LTSim, optimal transport over field boxes), each
calibrated on fake edited copies of real pages. No scored test page copies a training page. The closest strip pairs
Andrew checked by eye: generic pages (a full page of empty fields). Andrew pointed out the first pass leaned on model
scores ("a little circular"), so the verdict rests on the model-free checks. Write-up:
`petey/docs/RESULTS_LEAKAGE_2026-11-10.md`.

**The detector was fine-tuned from FFDetr.** Every run through 11-10 started from jbarrow/FFDetr's weights (the
11-09 plan said so). Andrew: "the idea was to avoid licensing issues by not using FFDetr, and start with something
more basic with a more permissive license." FFDetr as downloaded scores 82.4 on the shared test pages; our fine-tune
reached 95.2 (about +6 for his conventions, +7 for 1120 px). All FFDetr-start numbers are superseded; chat petey-2-ba
is training from the COCO start now.

**The leakage tool.** For any split: pages (fields from the current blueprint, words, ink, the training export's
images), embed (SSCD; runs in `~/.venvs/commonforms` because of torch), check (every val / test page against every
training page, the calibration redone each run, a report with review-page links, exit 1 on a crossing). Andrew: POT is
"a native part of the petey-dataset venv".

**The tool's first run found a real copy.** [je__opm_sf_2809](http://localhost:5005/#review/je__opm_sf_2809) (test)
pages 17-18 are identical to [wild__wg_10ba6030b6f8](http://localhost:5005/#review/wild__wg_10ba6030b6f8) pages 17-18
(train). Cause: the 141 validated forms that came from the scrape are not in split v2, and the training export puts
them in train without a copy check. Neither page is a key page, so no reported score was affected. It also showed
LTSim false-alarming on pages with 1-2 fields (fix proposed, Open 2).

**Scores by publisher and domain** (k-fold, 1,690 pages, 517 publishers; FFDetr start): ours 93.5 (95% interval
92.8-94.1), publisher-weighted 93.4, ahead of FFDNet-L by +2.2 (+1.6 to +2.8) and in all 16 domains; Gemini 95.4,
GPT 94.2. The single split's test side was lopsided (top 10 publishers 53.5% of fields vs 19.4%) and easier for every
method by 1.5-2 points; Andrew: the ranking was robust to the k-fold, so the k-fold number is the one to quote.

**Andrew's reading:** "the difference between two forms that have different structure and composition is bigger than
the similarity between forms with the same format". The aim behind the "average form" was to quantify differences
between forms; next is comparing pages by field inventory alone (Open 1).

**Tried and dropped:** binning scores by closeness to training (circular); hand-built field matching, "in place" (too
strict) and "row diff" (too loose); wording-matched pairs as an answer key (shared USCIS boilerplate, other places on
the page).

## Numbers

| measure | closest val / test page to training | what a copy scores (fakes, lowest 1%) | unrelated forms, top 1% |
|---|---|---|---|
| wording (TF-IDF) | 0.53 (key test pages) | n/a | 0.93 |
| SSCD whole page | 0.75 (key pages) | 0.81-0.96 | 0.86 |
| LTSim, drawing labels | 0.80 | 0.79-0.88 in place; 0.70 shifted | 0.83 |

The tool's full run (all 1,411 val / test pages with fields, LTSim with kind labels): two OPM pages at 1.0 on all
three; otherwise LTSim-only flags on 1-2 field pages. Timings on the M1: pages 40 s, SSCD about 6 pages/s (4,994 pages
in 14 min), check 6 min (LTSim, 5 million pairs).

## Tested and not tested

- Unit-tested (9 tests, synthetic pages): the three measures, the fakes, blank-strip skipping, the bar logic.
- Run end to end on real data: all three steps on split v2 (report in `runs/leakage/v2_split_2026-11-10/`).
- Not exercised: a split other than v2; the update-key skill does not call the tool yet; LTSim's bar with kind labels
  is provisional (0.85 in the code, 0.9 proposed).

## Open, in rough order

1. **Field-inventory analysis** (`runs/training/inventory_vs_score.py`): does a page's inventory (kinds x sizes,
   Bray-Curtis) explain its score better than its look, and does an unusual inventory hurt ours more than FFDNet-L
   (the control)? The first run ran out of memory: loading the saved vectors inside the loop reloads the whole array
   every page. Fix: read `z["vecs"]` once. The fix was blocked by a permission prompt (see Working agreements).
   Rerun when the COCO-start predictions arrive too.
2. **LTSim fix:** score only pages with 5+ fields each, bar 0.9, with a test. Waits on Andrew's go.
3. **The split plan** (`petey/docs/PLAN_SPLIT_2026-11-10.md`): A (split file + module + copy-checked assignment, key by
   side with every page and empties, leakage fixes, update-key steps), B (consumers), C (balance, CommonForms-seen
   refresh, predictions for added pages, robustness, k-fold from COCO). Waits on Andrew's answers to its three
   questions and his go.
4. **COCO-start results** (chat petey-2-ba): rerun `by_group.py` and the inventory analysis on them; that run trained
   on the old export with the OPM twin in train (negligible, note it).
5. **Commit** this session's uncommitted files when Andrew says (shared index: commit by path in one call).
6. **Stretch goal (Andrew):** a copy-detection model trained on form pages ("SSCD for forms").

## Andrew's open calls

- The split plan's questions: empty pages in val too; all 141 scraped forms through the assignment; reserve a
  `holdout` side.
- Go on the LTSim fix.
- How to settle the OPM twin: by the plan's assignment (scraped copy joins its twin's side) or a one-off move now.
- Adding petey-dataset as a working directory for petey-2 chats (stops the approval prompts).

## Working agreements from this session

- No FFDetr starting weights; plain COCO RF-DETR (memory: project-detector-start-weights).
- Every page of a validated form is human-verified; no spot checks of non-key pages (feedback-validated-all-pages).
- Leakage verdicts must not rest on model scores; model-free checks first.
- POT is a required petey-dataset dependency; torch stays optional.
- Commands should not ask for approval: Andrew expects none. This chat's working directories did not include
  petey-dataset, the likely cause of the prompt on a shell edit there.
