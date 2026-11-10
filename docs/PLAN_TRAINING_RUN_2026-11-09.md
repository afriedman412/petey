# Plan: first training run of our own field detector

2026-11-09. To be run in a new chat. Builds on `docs/PLAN_DETECTOR_TRAINING_2026-11-08.md` (background, the hybrid,
licences); this plan replaces its step 2 with what was decided since and lists what is left before a proper train.
Decisions Andrew needs to make are collected at the end, each with a recommendation.

Standing rules: before any code edit, show Andrew the problem, the fix and its reach and wait for his go; builds go on a
new branch in a separate worktree (not dev); a test with every code change; report per field, structure counts first,
then by domain. Data cleaning is not a train / test exercise: pool every validated form for it (Andrew, 2026-11-09).
The test side of the split is scored once per model, never tuned on.

## Where things stand

- **The model's job is locating fields only**, one class "field" ("typing is downstream of field location"). Types,
  groups, split values, names, tables and blocks stay in our pipeline, applied to its boxes.
- **Scraped forms** (petey-dataset `runs/acquisition/`): `wild_gov/` 9,351 fillable forms from 2,920 .gov sites;
  `wild_private/` 10,008 SafeDocs non-government forms from 7,096 hosts. Fillable, 8+ fields, up to 5 a site, the
  val / test publishers of the proposed split left out at scrape time. Each form's URL, site, type and counts in
  `fetched.jsonl`.
- **Label quality** (Andrew reviewed 111 of them; `runs/inventory/wild_review/review_diff.py`, `per_form.json`):
  about 96.5% of publisher fields right as they come. The one systematic gap: **signatures**. On 1,672 validated
  forms, publishers left out 39% of signature / initials fields. The rest: 2-3% junk or near-empty forms, rare
  checkboxes off their squares, rare one-box-over-several-lines.
- **The signature pass** (`runs/inventory/wild_review/sig_stream_v5.py`): pages that mention signing; candidates
  from the finder's fast vector readers (lattice cells + write-on lines, 0.08 s a page); none where a publisher field
  already is; the light path's printed model decides; optionally a small label model (Andrew's "loose instruction or
  an actual label", `label_lines.py`, weights `label_lines_model_expanded.json`). Finds 58-66% of the missing
  signature fields; about 55% of what it adds lands on a validated field (some of the rest are real signatures the
  validated blueprints lack). No setting gives a confident subset, hence ignore areas, not fields (below).
- **The split**, version 2 (`runs/inventory/formats/v2/split.json`, `forms.csv`): format groups (same publisher,
  same template, one form inside another, similar wording) never straddle; 70 / 15 / 15 by validated fields; balanced
  on domain, level and look (text field style, checkbox style, font, paper, shading). Not adopted yet.
- **Baselines** on the key (`petey-dataset/docs/COMPARISON_SUMMARY_2026-11-08.md`): FFDNet-L 91.1, light path 86.7.
  FFDNet = Ultralytics YOLO (AGPL-3.0); FFDETR = RF-DETR (Apache 2.0), 79-82 out of the box. Both in
  `~/.venvs/commonforms`.

## The work

### Data

1. **Screen the scraped forms.** Drop:
   - junk and near-empty forms: a coverage check (how much of the page's printed answer lines and boxes, from the
     fast vector readers, publisher fields cover; fields over printed text), calibrated on the 6 bad and 105 good
     forms of Andrew's review;
   - near-duplicates across sites (the same state form posted by many towns): page-text fingerprints as in the
     inventory (`runs/inventory/formats/v2/`, rare-word cosine 0.6), one per group;
   - any page matching a val or test page of the split (rehosted copies the publisher filter missed);
   - rotated pages and non-English forms (Andrew ignored one rotated form in review).
   Report what each test drops.
2. **Export the scraped training set.** Per kept page: cut as the benchmark cuts pages (widget appearances baked in,
   widgets gone: `step2flat.pipeline.flatten`), render at the detector's input size, labels = the publisher fields
   (stacked duplicates already removed by the stager's `widget_boxes`; signature widgets included), types kept beside
   for later. Signature ignore areas: the signature pass's candidates plus a modest area around any signing label with
   no candidate (handled per decision 2). Output under petey-dataset `runs/training/` in the detector's format (COCO
   for RF-DETR) with a manifest (form, source, site, sector, page).
3. **Export our validated data the same way.** Train-side forms (all their validated pages: key and spare) for
   training; val-side for tuning thresholds; test-side untouched.
4. **Spot check.** 30 random pages drawn with labels in one colour and ignore areas in another; Andrew looks before
   anything trains.

### Training and scoring

5. **Fine-tune.** RF-DETR starting from FFDETR's weights (the one Petey could ship); FFDNet-S for the ceiling if
   decision 4 says so. Three data arms: our validated data, the scraped set, both. Small models can train on the M1
   (slowly); larger ones want a rented GPU for a few hours (decision 5).
6. **Score.** On the test side of the split with the benchmark scorer (`petey-dataset/eval/benchmark_score.py`):
   fields found (type ignored), also without the CommonForms-seen pages (`runs/benchmark/commonforms_seen.json`).
   Then each detector's boxes through the light path's typing / grouping / split values / printed (the hybrid: step 1
   of the 2026-11-08 plan) for the full structure score. Compare with FFDNet-L, the light path and Gemini.

## Decisions for Andrew

1. **Adopt split version 2?** The export (steps 3, 6) needs a fixed train / val / test. *Recommendation:* yes; test
   is about 15,000 key fields from 220 validated forms and 274 publishers. Alternative: 60 / 20 / 20 for a larger
   test (about 20,000 fields).
2. **Ignore areas: paint out or drop pages?** Neither RF-DETR nor YOLO understands "ignore" out of the box.
   - Paint the areas white in the training image: the model never sees the unlabelled signature line; the page's
     other fields still train. *Recommended.*
   - Drop the pages that have them: simpler; loses those pages' other fields (mostly signature pages, a small share).
3. **Signature pass setting.** As ignore areas, precision does not matter. *Recommendation:* the broadest version (no
   label filter, about 66% of missing signatures covered) plus areas around unmatched signing labels.
4. **Which models.** *Recommendation:* RF-DETR (Apache) as the main line; FFDNet-S once, to know the ceiling, with the
   AGPL question parked until it matters.
5. **Compute.** M1 only, or a few hours of rented GPU for a larger model? *Recommendation:* start with the small
   RF-DETR on the M1 to get a first number; rent only if the small one is promising.
6. **Fix the validated blueprints' missing signatures first?** The junk review found real signature places missing
   from validated forms (more on older library forms; e.g. lib__f990pf p13, fin__pb_205bad0db027 p1,
   mg__pb_1f268c72ad9b p2, nov3__pb_569a26651ebb p7). They are wrong in our training data and in the key.
   *Recommendation:* a short review list from the signature pass's "junk" on recently validated forms, before export.
7. **Optional label fixes now or later?** Checkbox snapping (1 form in 49) and splitting one box over several printed
   lines (about 1 in 10). *Recommendation:* later; the first run will show whether they matter.
8. **Pages with no fields** (instructions, notices; about a fifth of pages): keep some as negatives? *Recommendation:*
   keep a sample (say one in four) so the model sees blank pages without them dominating.
