# Plan: a field detector trained on our data and the scraped forms

2026-11-08. To be run in a new chat. Andrew's direction from the discussion that led here:

- The light path's hand-built finder tops out below FFDNet (fields found 86.7 vs 91.1 on the key; most of the gap is
  junk boxes: precision 85 vs 92), and FFDNet is ten times faster on a new form. "I'm concerned that we are never
  going to get to the levels that FFD does unless we just train a model ourselves."
- "our automatic detection is reasonable, we could just try building our own data set from like 10k forms with fields
  from the web (especially if they have metadata)": scraped 2026-11-08 (below).
- **The model locates fields only.** "typing is downstream of field location": one class, "field". Types (text /
  choice / printed), choice groups, split values, names, tables and blocks stay in our pipeline, applied to its boxes.
- "it is a problem that lots of signature boxes are missing though": the main label gap (below).
- **Prototyping** (2026-11-08): "we can handle re-keying and versioning if we decide to make a permanent change". Put
  things where they work; leave finder versions and cache keys until a change is kept.

Standing rules: before any code edit, show Andrew the problem, the fix and its reach and wait for his go; builds go on
a new branch in a separate worktree (not dev); a test with every code change; tune on the tuning / val side only,
never the key's test side; report per field, structure (S) counts first, then by domain (runs/benchmark/domains.json).

## What exists

- **Scraped forms** (petey-dataset `runs/acquisition/`, fillable PDFs with 8+ fields, up to 5 a site, val / test
  publishers of the proposed split excluded at scrape time):
  - `wild_gov/`: 9,351 forms from 2,920 .gov sites (cities 5,708, counties 1,748, states 788, election offices 485,
    special districts 287, federal 211, tribal 87); 544k publisher fields, 26k pages. `fetched.jsonl` has each form's
    URL, site, type, counts; PDFs under `pdf/<type>/<sha12>.pdf`.
  - `wild_private/`: 10,008 SafeDocs non-government forms from 7,096 hosts; 672k fields, 26k pages; PDFs under
    `pdf/<sector>/<file_name>` (file_name is the corpus file, not the url_id: look it up in `fetched.jsonl`). Same
    2021 crawl CommonForms was built from, so FFDNet / FFDETR have seen many of these files.
  - Scrapers: petey `acquisition/municipal_scrape.py --train`, `safedocs_fetch.py --train`; stager
    `safedocs_stage.py --wild N` (petey's `acquisition/` is not in git).
- **The review sample** (Andrew checked every field, 2026-11-08): 62 .gov forms (section wild) and 49 SafeDocs
  forms (section safe), 3 + 1 ignored. Ground truth = his saved blueprints (runs/wild/blueprints,
  runs/wild_safedocs/blueprints); the original drafts rebuild exactly with
  `petey-dataset/runs/inventory/wild_review/review_diff.py` (run from the petey repo, `PYTHONPATH=.:acquisition`),
  per-form changes in `per_form.json`. Findings: about 96.5% of publisher fields unchanged; location problems:
  - **signatures / initials with no field**: 46 added (33 on 20 of 62 .gov forms, 13 on 6 of 49 SafeDocs forms);
  - **junk forms**: wild__wg_8ff31eae3895 (124 fields removed), safe__wp_326690 (75), safe__wp_3856431 (not a form);
  - **near-empty forms**: wild__wg_97dbd9209a03 (54 added), wild__wg_68bcb8bbf351 (17), safe__wp_4926570 (77);
  - **boxes off the printed spot**: safe__wp_2786057 (21 checkboxes moved), 19 redrawn elsewhere;
  - **one box over a multi-line answer**: 10 split into parts.
  Typing errors (Yes/No text boxes, signatures typed as text: 50+) do not matter for a location-only model.
- **Our validated data**: the proposed split, version 2 (`runs/inventory/formats/v2/split.json`, `forms.csv`): format
  groups (publisher, template, containment, similar wording) never straddle; 70 / 15 / 15 by validated fields,
  balanced on domain, level and look. Train side about 88,000 fields on key + tuning pages. Key pages are cut with
  widget appearances baked in (`petey_dataset.benchmark.key`).
- **Baselines** on the key: `docs/COMPARISON_SUMMARY_2026-11-08.md` in petey-dataset. FFDNet = Ultralytics YOLO
  (**AGPL-3.0**: shipping it means open-sourcing around it or a commercial licence); FFDETR = RF-DETR (**Apache 2.0**)
  trained on CommonForms, best 81.6 at any cut-off (`ffdetr_all`). Both in `~/.venvs/commonforms`.

## Step 1: the hybrid (cheap, first)

FFDNet-L's boxes (`runs/benchmark/predictions/ffdnet_l`, cut at 0.3, every key page; `ffdnet_l_all` keeps every box
with its score but only for 473 pages, so rerun FFDNet with scores if the cut needs tuning: runner
`eval/benchmark_ffd.py` on branch `baselines`, the commonforms venv) through the light path's later stages in place of our finder: `eval/flat_light.py` `build(..., boxes=...)`
takes ready-made boxes but then skips the screen and the line splits; for the hybrid skip only the screen (FFDNet's
score is the screen). Score on the key (and on the val side) into a fresh predictions folder. It answers whether box
finding is the whole gap and whether our typing / groups / splits / printed hold on another detector's boxes. The same
plumbing takes a fine-tuned detector's boxes later.

## Step 2: location fixes for the scraped labels, measured on the review sample first

Each fix is checked against the 111 reviewed forms (rebuild the drafts, apply the fix, compare with Andrew's saved
blueprints) before it touches the 19,359.

1. **Signature fill.** Captions in the page text that name a signature or initials ("signature", "sign", "initials",
   whole words, a common enough word to be allowed by the no-hard-coding rule); for each, the nearest uncovered
   horizontal line right of or under it (finder_addons `underline_rects`, `_claimed` for "already covered"); add a
   field over the band above the line. Where no line is found, mark the area as ignored for training (a mask) rather
   than leaving it as background. Report: of the 46 signature fields Andrew added, how many the rule adds; how many it
   adds that he did not.
2. **Junk / near-empty screen.** A form-level check, e.g. the share of the page's printed answer lines and boxes
   (finder candidates, vector lines) that publisher fields cover, and fields that cover printed text. Calibrate on the
   6 bad forms vs the 105 good ones; report how many of the 19,359 it would drop.
3. **Boxes off the printed spot.** Snap a checkbox widget to the printed square it sits beside (the review page's
   "rightsize checkboxes" quick fix: petey-review `form_tools.rightsize_proposals`); text boxes sitting off their line
   likewise, if the sample shows enough of them.
4. **Multi-line boxes.** Split one box over several printed rules at the rules (the key's convention: split only at
   printed lines; `eval/line_split.py`). Small in the sample (10); optional.
5. **Duplicates and leakage.** Near-duplicate forms across sites (the same state form posted by many towns: the
   scrape only dropped identical first pages): page-text fingerprints as in the inventory
   (`runs/inventory/formats/v2/`, IDF cosine 0.6 on pages); keep one per group. Drop any scraped page that matches a
   val or test page of the split (publishers were excluded at scrape time; this catches rehosted copies).

## Step 3: build the training sets

- **Scraped set**: every kept form after step 2, flattened as the key's pages are (widget appearances baked in,
  widgets gone), each page rendered at the detector's input resolution, labels = field boxes (one class) plus masks,
  the type kept alongside for later. Pages with no fields can stay as negatives. Output somewhere like
  `petey-dataset/runs/training/wild_v1/` (images, labels in the detector's format, a manifest: form, source, site,
  sector, page). Disk: the PDFs are 9 GB; images at detector resolution will be more, check free space (about 48 GB).
- **Our set**: the validated pages of train-side forms (key and tuning pages), same format; val-side pages for tuning.
- Keep the test side untouched: score it once per arm with the benchmark scorer.

## Step 4: fine-tune and compare

- Models: **RF-DETR from FFDETR's weights** (Apache: the one Petey could ship) and **FFDNet-S** (AGPL: the ceiling).
  The small models train on the M1, slowly; a large one wants a rented GPU for a few hours. Ask Andrew before any
  paid compute.
- Three data arms for each: our set only, scraped only, both. Tune thresholds on val.
- Score on the test side: fields found (type ignored), plus the same with the 278 CommonForms-seen pages left out
  (`runs/benchmark/commonforms_seen.json`). Then each detector's boxes through the hybrid (step 1) for the full
  structure score.
- The question it answers: does the scraped set get close to our validated data on its own, and does adding it lift
  the score? If yes, the scrape scales; if no, the label fixes need more work before more volume.

## Watch for

- Masks vs added fields: a wrong added signature box teaches junk; a mask teaches nothing. Prefer masks when unsure.
- The SafeDocs half overlaps CommonForms: fine for training, but say so when comparing with FFDNet.
- Convention gaps between publisher fields and the key: combs (the key keeps the publisher's cut; the scorer accepts
  a comb found whole or as cells), dates in three boxes (one field each in both), multi-line answers.
- Training-data balance: the scraped set is mostly cities and SafeDocs "other"; the style profiler
  (`runs/inventory/formats/v2/style.py`) can weight rare looks (combs, circles, A4, shaded, blank-space answers).
