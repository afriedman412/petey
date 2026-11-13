# Plan: one split for everything, every page in (2026-11-10)

Today the benchmark divides by page (two key pages a form, the rest of the same form in the tuning set) while the
detector trains on split v2, which divides by form. This plan makes the split the dataset's backbone: every form has
one permanent side (train / val / test), every page of a form goes with it, new forms are checked for copies before
they get a side, and every consumer reads the same file. Nothing here is built yet.

## Decided (Andrew, 2026-11-10)

- Retrain all models on one train / test split (supersedes the 2026-11-05 tuning-set arrangement).
- No FFDetr starting weights (licensing); the COCO-start run is under way in chat petey-2-ba.
- Drop the two-pages-a-form cap: within a form, pages are no leakage risk once the whole form is on one side; the real
  imbalance is publishers, handled in reporting.
- Codify the split, with duplicate checks in the key build.
- Test (and val) take the forms' empty pages too, so false alarms count.
- Report publisher-weighted and per-domain scores beside the pooled one; refresh the CommonForms-seen list; test that
  the scores are robust.
- Paying for Gemini / GPT on the added pages is fine.
- Every page of a validated form is human-verified, so no spot check of the newly added pages.

## Where things stand

- **Split v2:** `petey-dataset/runs/inventory/formats/v2/split.json`, git-ignored, labelled a proposal, built by
  one-off scripts in that folder. Format groups (same publisher, same template, one form inside another, similar
  wording) never straddle; 70 / 15 / 15 by fields; balanced on domain, level and look.
- **The gap:** forms validated after v2 are not in it. The training export puts scraped ones (wild__, safe__, 141 forms)
  in train and leaves the rest out, with no copy check. The leakage tool's first run found one result:
  [je__opm_sf_2809](http://localhost:5005/#review/je__opm_sf_2809) (test) has a scraped twin in train,
  [wild__wg_10ba6030b6f8](http://localhost:5005/#review/wild__wg_10ba6030b6f8). Neither copy's pages are key pages,
  so nothing scored was affected.
- **Update 2026-11-12, the scraped forms (Andrew: "lets give them sides"):** the 297 scraped forms Andrew validated
  (bulk, wild, safe) now have sides in `split.json` itself (`runs/training/bulk_screen_2026-11-12/assign_sides.py`;
  backup `split_before_2026-11-12.json`, record `split_additions_2026-11-12.json`): grouped by the host of their
  source URL (subdomains join their parent), a host whose publisher already has a side takes it (32 forms), the rest
  balanced to 70 / 15 / 15 by fields: train 220, val 35, test 42. No copy check. The OPM twin above went to test with
  its original (`publisher opm.gov already on test`). The key builder gives these forms a set, "scraped", so their val
  / test pages are scored. The tracked split file, the copy check and the per-side key (steps 1-3) are still to do.
- **The key builder** (`petey_dataset/benchmark/key.py`): `PER_FORM = 2` key pages a form (the fullest), the tuning
  set = other pages with `SPARE_MIN = 10` fields or more, picks frozen in `runs/benchmark/picks.json`. Key 1,951 pages,
  tuning 1,212.
- **Single-split concentration:** today's single-split test side (270 shared pages) is concentrated: top 10 publishers
  hold 53.5% of its fields (k-fold over all forms: 19.4%). Its scores sit inside the k-fold's interval, but the
  balance check (step 9) should include publisher concentration.

What all pages would give, from the leakage tool's cache (pages with fields only; empty pages come on top):

| side | now (key pages) | every page with fields | fields |
|---|---|---|---|
| test | 316 | 646 | 17,135 → 28,347 |
| val | 338 | 765 | 17,503 → 32,221 |
| train | 1,297 key + 1,212 tuning | 3,583 | about 144,000 |

No form dominates: median 2 pages with fields a form, at most 12; the biggest form holds at most 2.6% of a side's
fields.

## Steps

### A. The dataset (petey-dataset)

1. **The split as a tracked file:** `runs/benchmark/split.json`, `{form: {side, group, assigned, how}}`, where `how` is
   `v2` (imported), `copy of <form>` or `balance`. A module `petey_dataset/split.py`: `load()`, `side(form)`,
   `assign(new_forms, ...)`. Assignments are permanent, as the picks were: a form never changes side once assigned.
   One-time import: split v2 as it stands, then the 141 scraped forms through `assign` (the OPM twin goes to test).
   Tests.
2. **Assigning new forms:** a validated form not yet in the split is compared with every form in it, and with the
   other new forms, by the leakage tool's measures. If any of its pages copies a page of an assigned form (SSCD whole
   page 0.8 or more, or wording 0.6 or more), it takes that form's side and group. Otherwise it takes the side furthest
   below its 70 / 15 / 15 share of fields, seeded for ties. The report lists every assignment and why.
3. **The key builder by side:** writes `runs/benchmark/test`, `val` and `train`, page JSONs in the same shape as
   today. Every page of every validated form in the split. Test and val also get the form's pages with no fields,
   marked empty. Ignored pages and fields work as now. `PER_FORM`, `SPARE_MIN` and `picks.json` retire. The current
   key and tuning set stay on disk as the dated baseline `key_2026-11-10`, `dev_key_2026-11-10`, so old numbers stay
   reproducible.
4. **Leakage tool fixes:** LTSim only between pages with 5 fields or more each, bar 0.9 (the 1-2 field pages
   false-alarmed); read sides from `petey_dataset.split`.
5. **The update-key skill** (both copies, petey-dataset's and petey-2's): build by side, then assign new forms, then
   the leakage check (pages, embed, check). The report gives pages and fields per side, the new forms and how each was
   assigned, and the leakage result with links. A failing check stops the report at the flagged pairs for Andrew.

### B. The consumers

6. **Detector training** (`runs/training`): `export.py`, `coco_folds.py`, `test_pages.py`, `cut_and_score.py`,
   `score_side.py`, `hybrid.py`, `page_scores.py`, `miss_analysis.py`, `screen.py`, `decide.py` read
   `petey_dataset.split` instead of the v2 file, and test / val pages from the new sets. The next export uses the
   corrected split. The COCO-start run in progress used the old one, with the OPM twin in train (one form of 1,740:
   negligible, but it should be noted with that run's number).
7. **The light path's small models** (`petey/eval/type_train.py`, `printed_train.py`, `split_train.py`,
   `benchmark_light.py`, `light_misses.py`): train on `runs/benchmark/train` instead of `dev_key`. The chat already
   refitting them on train-side forms should switch to the new set once it exists.
8. **The scorer and reports:** empty pages count toward precision only (the scorer already scores a page with no key
   fields that way). A shared report module gives pooled F1, publisher-weighted, form-weighted, per domain, and 95%
   intervals from resampling whole forms, and differences between methods with their intervals.
   `runs/training/by_group.py` is the prototype.

### C. Numbers

9. **Balance check** on the full sets: the shares per side by fields, domain, level, look and publisher
   concentration. Re-balance only if something drifted badly; re-balancing moves forms, so it would be Andrew's call.
10. **CommonForms-seen refresh:** mark every test and val page CommonForms contains, not just the old key's.
11. **Predictions for the added pages:** the detectors, FFDNet-L and the light path locally; Gemini and GPT on the
    added test and val pages (about 760 test + val pages beyond the current key, a few tens of dollars); Claude,
    Textract and Azure only if wanted.
12. **Robustness:** form-resampled intervals on every headline number; re-score on a few alternative balanced splits
    (the assignment with other seeds) to see whether the method ranking moves; the k-fold on the new setup from the
    COCO start (five GPU runs).
13. **The break:** results docs from here on report on the new sets; the old key's numbers are a dated baseline, not
    comparable.

## Order

A first (steps 1-5, local, a session's work), then B (mostly path changes, one session), then C (predictions and
reports locally in a session; the VLM batch and the k-fold need Andrew's go and take hours of wall time).

## Open questions for Andrew

1. Val gets empty pages too? *Recommended:* yes, so a cut chosen on val sees them.
2. The 141 scraped forms all go through the copy rule, or only the ones with a twin? *Recommended:* all through
   `assign`, so the record says how each got its side.
3. A future agency hold-out fits as a fourth side, `holdout`, excluded from everything. Reserve it now? *Recommended:*
   reserve the name only.

## Where the facts come from

- Page counts: the leakage tool's cache (`petey-dataset/runs/leakage/cache/pages.json`) against split v2.
- Publisher and domain numbers: `petey-dataset/runs/training/by_group_2026-11-10.md`.
- Leakage: `petey/docs/RESULTS_LEAKAGE_2026-11-10.md` and `petey-dataset/runs/leakage/v2_split_2026-11-10/report.md`.
