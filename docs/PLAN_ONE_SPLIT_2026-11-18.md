# Plan: one train / val / test split for everything (2026-11-18)

Andrew, 2026-11-18: "we updated the training protocol to train everything on the same train/test/val splits, so
'tuning' is no longer relevant ... can you write a plan to standardize this? I'm going to run it in a new chat."

This plan finishes [PLAN_SPLIT_2026-11-10.md](PLAN_SPLIT_2026-11-10.md), which was decided but never built, and
replaces it where they differ. Read that plan's "Decided" list first. Everything below is the state as of
2026-11-18 and what to do about it.

## The goal

Every validated form has one permanent side: train, val or test. Every page of a form goes with it. Every consumer
reads the side from one place. The benchmark key's "two pages a form", the tuning set (`dev_key`) and the page pick
(`picks.json`) retire.

## Where things stand

**The side file.** `petey-dataset/runs/inventory/formats/v2/split.json`, tracked in git (the 11-10 plan says
git-ignored; that is out of date). Keys: `made` (2026-11-06), `seed`, `rule`, `split` {form: side}, `group`
{form: format group}, `look`, `leaky_pages`. 3,827 forms: train 2,666, val 600, test 561. The 297 scraped forms were
added on 2026-11-12 by `runs/training/bulk_screen_2026-11-12/assign_sides.py`, by source host, with no copy check
(backup `split_before_2026-11-12.json`, record `split_additions_2026-11-12.json`).

**Forms with no side.** The `key-inventory` skill (2026-11-18) found 152 forms ready for the key, 36 of them with no
side. Nothing gives a new form a side today.

**The key builder** (`petey-dataset/petey_dataset/benchmark/key.py`, run as `eval/benchmark_key.py`): still per page.
`PER_FORM = 2` key pages a form go to `runs/benchmark/key` (2,747 pages). Pages with `SPARE_MIN = 10` fields or more
go to `runs/benchmark/dev_key`, the tuning set (1,481 pages). The choice is frozen in `runs/benchmark/picks.json`.
Each page carries a `set` (where the form came from: municipal, scraped, library, ...), which is not a side.

**What reads sides today** (each reads the v2 file directly):

- detector training and scoring, `petey-dataset/runs/training/`: `export.py`, `coco_folds.py`, `test_pages.py`,
  `cut_and_score.py`, `score_side.py`, `hybrid.py`, `page_scores.py`, `miss_analysis.py`, `screen.py`, `decide.py`,
  `by_group.py`, `three_class/wild_judge.py`, `three_class/verify.py`, `typing_2026-11-12/prep.py`
- `petey-dataset/scripts/leakage.py`
- `petey/eval/text_match_data.py`

The test and val pages scored so far are the key's pages of test / val forms. `runs/benchmark/key_test430` holds the
430 test pages behind the 2026-11-14 numbers. The small models' train sets were made by hand as filtered symlink
folders: `runs/benchmark/key_train`, `dev_key_train`, `key_fold<k>_train`, `dev_key_fold<k>_train`.

**What still reads the tuning set (`dev_key` / `DEV_KEY`):**

- `petey/eval/type_train.py`, `printed_train.py`, `split_train.py`: the light path's small models (type, printed,
  split) train on it by default.
- `petey/eval/benchmark_light.py`, `petey/eval/light_misses.py`
- `petey-review/petey_review/light_misses.py`: the review page's "misses" / "junk" ticks, shown on tuning-set pages.
- `petey-dataset/petey_dataset/__init__.py` (`DEV_KEY`), `petey_dataset/benchmark/key.py` (`--spare`)

**Docs and skills that describe the tuning set as current:**

- `petey-dataset/README.md`: `runs/benchmark/` holds "the tuning set (`dev_key/`)".
- `petey/docs/OUTLINE_WHITEPAPER_2026-11-13.md`: "plus a tuning set".
- `petey/docs/TODO.md`, "Later": "Tuning set skewed to long forms and a few publishers". Moot once every page of a
  form is on its side.
- The `update-key` skill (`petey-dataset/.claude/skills/update-key`; petey-2 keeps an older copy).
- The `key-inventory` skill (`petey-dataset/.claude/skills/key-inventory`; petey-2 links to it).
- Dated plans and results (PLAN_PRINTED_AND_SPLITS_2026-11-04, PLAN_LABEL_GRID, PLAN_DOTTED_LINES, RESULTS,
  RESULTS_TRAINING_DATA, HANDOFF_2026-11-10, INVENTORY_FORMATS) are history. Leave them, apart from a one-line
  pointer where a doc still reads as current guidance.

## Steps

### A. One side file and a way to assign new forms (petey-dataset)

**Built 2026-11-22, not yet run for real** (uncommitted): `petey_dataset/split.py`, `benchmark/sides.py`, `leakage.copies`,
`scripts/update_key.py`, both skills. The publisher step waits on [PLAN_PUBLISHERS_2026-11-22.md](PLAN_PUBLISHERS_2026-11-22.md).

1. **`petey_dataset/split.py`:** `load()`, `side(form)`, `sides()`, `assign(new_forms, ...)`. It reads one tracked
   file, `runs/benchmark/split.json`, `{form: {side, group, assigned, how}}`. `how` is `v2`, `scraped 2026-11-12`,
   `copy of <form>`, `publisher <host>` or `balance`. A form never changes side once assigned. Import v2 with its
   2026-11-12 additions as they stand (no re-balancing), and keep the v2 file as the dated record. Tests.
2. **Assigning new forms** (the 36 today, any later ones). For a validated form not in the file:
   - **A copy goes with its original.** If any of its pages copies a page of an assigned form (the leakage tool's
     bars: SSCD whole page 0.8 or more, or wording 0.6 or more), it takes that form's side and group.
   - **Else its publisher's side** (the 2026-11-12 host rule), when the publisher already has one.
   - **Else balance:** the side furthest below its 70 / 15 / 15 share of fields, seeded for ties.
   - The run lists every assignment and why, and writes them: no sign-off (Andrew, 2026-11-22: "I'm trusting you for
     sides! it's the whole point of automating it").
3. **The key by side:** the builder writes `runs/benchmark/train`, `val` and `test`, page JSONs in today's shape
   (add `side`; drop `set`, as the sources don't matter for the key, Andrew 2026-11-22). Every page of every
   structure-checked form on that side, its pages with no fields included and marked empty, on every side
   (`petey-dataset/docs/DATASET_RULES.md`, 2026-11-21). Ignored pages and fields work as now. Retire `PER_FORM`, `SPARE_MIN`, `--spare`
   and `picks.json`. Keep today's `key` and `dev_key` as `key_2026-11-18` and `dev_key_2026-11-18`, so old numbers
   stay reproducible. `--pdfs` writes the flat page PDFs per side.
4. **The leakage check** reads sides from `petey_dataset.split` (plus 11-10's LTSim fix: only between pages with 5
   fields or more each, bar 0.9).

### B. The consumers

5. **The small models** (`petey/eval/type_train.py`, `printed_train.py`, `split_train.py`) train on
   `runs/benchmark/train` by default, with `val` for choosing cut-offs. `benchmark_light.py` and `light_misses.py`
   score on `val` / `test`. Drop the hand-made `*_train` symlink folders once nothing reads them.
6. **Detector training and scoring** (`runs/training/*`, list above) read `petey_dataset.split` instead of the v2 file,
   and take test / val pages from the new folders. Keep `key_test430` as the dated test set behind the 2026-11-14
   numbers until the new test side has predictions.
7. **The review page:** retire `petey_review/light_misses.py` and its "misses" / "junk" ticks (Andrew, 2026-11-22:
   "you can drop those, we can bring them back later if they prove useful"). The page has to be rebooted after any
   server change.
8. **`petey/eval/text_match_data.py`** reads `petey_dataset.split`.

### C. Skills and docs

9. **`update-key` skill:** build by side, assign sides to new forms (step 2, automatic), run the leakage check,
   then report pages and fields per side, the new forms and how each got its side, and the leakage result with links.
   A failing check stops at the flagged pairs. Update both copies, or replace petey-2's copy with a link to
   petey-dataset's (as `key-inventory` is).
10. **`key-inventory` skill:** count by side: new forms and pages per side, forms with no side yet, groups and fields
    changed on pages already in, forms waiting for a structure check. Drop the tuning-set section.
11. **Docs:** update `petey-dataset/README.md` and `docs/BENCHMARK_SCORING.md` / `BENCHMARK_JUDGEMENT_QS.md` wherever
    they say "key" for the scored pages, the whitepaper outline, and the TODO (close the tuning-set item, add what
    this plan leaves open). Add a short entry in `petey/docs/DECISIONS.md`: one split, every page, tuning set retired,
    2026-11-18.

### D. Numbers (each needs Andrew's go: they cost money or GPU time)

12. **Balance check** on the new sides: field shares, domain, level, look, publisher concentration (top 10 publishers'
    share of test fields; 53.5% on the old test side). Report; re-balancing moves forms, so it is Andrew's call.
13. **Predictions for the new test and val pages:** detectors, FFDNet-L and the light path locally. Gemini, GPT and
    Claude on the added test / val pages, using the 2026-11-16 prompt (already written, not yet run), so one paid run
    covers both the prompt change and the new pages.
14. **The break:** results from here on are on the new sides. The old key's numbers are a dated baseline, not
    comparable.

## Order

A (one session, local), then B and C (one session, mostly path changes), then D (local predictions in a session; the
paid VLM run and any GPU retraining need Andrew's go). Run the test suites (`make test` in each repo) after every
step. Each step adds or updates tests.

## Working rules for the chat that runs this

- Before each code change, say what it changes and its reach, and wait for Andrew's go. Read-only checks are fine.
- Only Andrew asks for a key rebuild. Side assignment is automatic, by the rule in step 2, with no sign-off (2026-11-22);
  it is permanent, so the rule must be right and every assignment reported.
- Several chats share these repos and their git index. Commit only the files you changed, adding and committing in one
  call. Don't push unless asked. `petey-dataset` usually has uncommitted blueprint edits from review work: never
  commit those.
- Andrew uses the review page, not the command line: report in plain words, with forms and pages as review-page links
  (`petey-dataset/docs/LINKS.md`).
- Out of scope here: the scorer changes discussed on 2026-11-16 (height-free matching on open lines, retiring the
  "inside" / "same line" tests). They are a separate plan. Don't mix them into this break.

## Questions for Andrew, answered

1. Val gets empty pages too? Yes: a structure-checked form's empty pages go on every side (2026-11-21).
2. The 36 new forms (and later ones) through the full copy check, or the publisher rule alone? The full check: it is
   step 2's first rule, and sides are assigned automatically (2026-11-22).
3. Reserve a fourth side, `holdout`? No (Andrew, 2026-11-22): agencies already don't straddle sides, and if leakage is
   controlled properly a held-out agency adds nothing.
4. The review page's misses / junk ticks? Retire them; they can come back if they prove useful (2026-11-22).
5. Keep the source groups (`set`) on each page? No: the sources don't matter for the key (2026-11-22).
6. Forms validated by name with no structure check? They stay out: a structure check is a must, since field finding
   is the goal (2026-11-22).
