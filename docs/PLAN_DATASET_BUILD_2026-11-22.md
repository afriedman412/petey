# Plan: one dataset build from git, and a freshness check wherever it is used (2026-11-22)

For the chat that builds this, and for Andrew. Decided in the 2026-11-22 k-fold chat; nothing here is built yet.

## Why

The training data in use today is a set of copies nobody can tie to a commit: the 11-12 export on this Mac
(`petey-dataset/runs/training/v2`, with the test side and newer forms appended on 11-22 for the k-fold), the same on the
GPU box's disk, a 10.3 GB tarball in S3, and an image of the box. Each was built by hand from whatever the blueprints
were that day, and they have drifted apart (the 11-22 k-fold trains on 11-12 labels for older forms and current labels
for newer ones, scored against the current key). Andrew: "having any version of it saved anywhere else involves
tracking changes there too."

## Decided (Andrew, 2026-11-22)

- **Git is the index.** Everything small lives in git; large files that never change live in S3 with their checksums
  in git, so a commit pins the exact bytes. Everything else is built by code at a commit. A dataset version is a
  commit hash.
- **Updating = commit, then build.** Nothing outside git and S3 is edited by hand.
- **A build refuses to run on uncommitted inputs** (Andrew: "refuse sounds fine"). Committing review saves stays
  Andrew's step.
- **Model outputs the data depends on are recorded, never rerun at build time** (FFDNet's paint areas, the bulk
  screen, the signature judge, the publisher readings): a GPU or API rerun is not repeatable.
- **Noise and speckle are training randomness, not data** (applied on the GPU each pass, never saved). A run records
  its settings and seed in `run.json`; that is enough.
- **The one kept copy:** the image of `petey-train` (`ami-0a670ac9656dc1b84`, made 2026-11-22, about $4-10 a month).
  Andrew: "lets just save that one." No other images.
- **A freshness check runs wherever the dataset is used** (Andrew: "the final piece of this is codifying a check for
  dataset freshness whenever we use it").

## Where everything lives

| What | Where | State on 2026-11-22 |
|---|---|---|
| Blueprints | git, `petey-dataset/blueprints/` | 94 modified in the working copy, uncommitted |
| Manual blank PDFs | S3 `petey-source-pdfs-2026/source_pdfs/`, checksums in `registry/sources/<dir>.json` | in place (`scripts/fetch_blanks.sh`) |
| Bulk PDFs | should be the same | `safedocs_*` in S3; `wild_gov` (4.1 GB) and `wild_private` (5.0 GB) are NOT |
| Hand-made grabs (XFA pages) | S3 `source_pdfs/manual_grabs/` | there; completeness unchecked |
| Splits | git; today `runs/inventory/formats/v2/split.json`, planned `runs/benchmark/split.json` (PLAN_PUBLISHERS / one split) | tracked |
| k-fold folds | git, beside the split | 11-10 folds tracked (`runs/training/v1/folds.json`); 11-22 folds (`runs/training/v2/folds.json`, `v2/kfold_pids/`) NOT (folder ignored) |
| Ignore lists | git, `runs/hand_review/ignored_forms.json`, `runs/benchmark/ignored_pages.json` | tracked |
| FFDNet paint areas | git, `runs/training/v1/ffd_ignore.json` (52,977 areas at 0.3) | tracked, history only: no longer a build input (painting dropped 2026-11-24, petey-dataset 77c343e1); raw FFDNet boxes `remote_out/ffd_boxes.jsonl` (48 MB) home, untracked |
| Bulk screen decisions | git, `runs/training/screen/decide.json` | tracked |
| Signature judge typing on bulk pages | git | location to find (step 1) |
| Publisher readings | git, `runs/hand_review/form_about.json` | NOT tracked; leave alone until Andrew's reread finishes |
| Benchmark key | git, `runs/benchmark/key/*.json` (2,748) | tracked; its page PDFs (`key/pages`) built, untracked |
| Rendered pages, labels, painting, key pages, COCO files | built at a commit, never stored | today: hand-built copies (below) |
| Renderer | pinned in the project | NOT pinned (pymupdf matched to 1.28.2 by hand once) |

## Steps

1. **Close the gaps (no build yet).** Push `wild_gov` and `wild_private` to S3 with manifests like the manual blanks
   (9.1 GB, one-off; extend `push_blanks.sh` / `fetch_blanks.sh`). Check that every blueprint's and every bulk page's
   PDF resolves to a checksummed S3 object, `manual_grabs` included; list what does not. Find where the signature
   judge's bulk typing is recorded and track it. Track the 11-22 fold files (force-add, as the 11-10 ones were).
   Track `form_about.json` once Andrew's reread is done. Pin pymupdf and Pillow in `pyproject.toml`.

2. **The build command** (`petey-dataset/scripts/build_dataset.py`, logic in `petey_dataset/build.py`). Takes a commit
   (default HEAD). Refuses if any input path has uncommitted changes, naming them. Fetches the PDFs it needs from S3
   and checks their checksums. Builds, into `runs/builds/<short commit>/`: rendered pages (144 dpi), manual labels
   from the blueprints, bulk labels from the publisher boxes plus the recorded passes, the painting applied from the
   recorded areas (render, paint, save once as JPEG: no double save), key pages, sides from the split file, folds,
   COCO files. Writes `manifest.json`: the commit, the input fingerprint (step 3), tool versions, and a checksum of
   every page image and label row. Today's scripts (`runs/training/export.py`, `coco.py`, `coco_folds.py`,
   `test_pages.py`, `remote/paint.py`) become its parts, not separate hand steps. The bulk half can come second: the
   manual half alone serves the k-fold and the manual-only arm.

3. **The freshness check** (`petey_dataset.build.check(build_dir)`). The input fingerprint is the git tree hash of
   each input path (blueprints, split file, fold files, ignore lists, recorded model outputs, S3 manifests) plus the
   pinned tool versions: a few `git rev-parse` calls, under a second. Three answers: **fresh** (the build matches the
   committed inputs and the working copy is clean), **stale** (committed inputs changed since the build: says what,
   e.g. "31 blueprints, split file"), **dirty** (uncommitted input changes). Where it runs:
   - training (the upload / box setup and `train.py` on the box, from the manifest it was given): refuses stale or
     dirty; the build id goes into `run.json`;
   - prediction: the build id goes beside the predictions;
   - scoring (`cut_and_score.py`, `kfold_v2_eval.py`, `benchmark_score`, any results doc): refuses when the
     predictions' build and the key's build differ; on stale, scores but prints the warning and the build id in the
     result;
   - the `update-key` and `key-inventory` skills: report the key's freshness first.
   Proposed policy, Andrew to confirm: training and official scores refuse, quick dev scoring warns.

4. **A box from a commit.** `remote/setup.sh` grows a data step: clone petey-dataset at the commit, fetch from S3,
   build (or receive the build from one box over the internal network, as the 11-22 k-fold did in 90 seconds), check
   the manifest, train. The base Deep Learning AMI plus setup takes about 10 minutes; no data images.

5. **Prove it reproduces.** Build the same commit on the Mac and on a box: every page checksum must match (this is
   what the renderer pin is for). Compare the build with the 11-12 v2 export: labels should differ only on forms whose
   blueprints changed since, painting only by the single save. Investigate anything else before going on.

6. **Clear out the stray copies**, only after step 5 passes: `s3://petey-source-pdfs-2026/training/v1.tar` (10.3 GB),
   `/data/v1` and `/data/v2` on `petey-train`, this Mac's `runs/training/v1` and `v2` (their tracked files moved to
   tracked homes first: `ffd_ignore.json`, the fold files). Keep the image. Point `remote/REMOTE.md` and the training
   scripts at builds.

7. **Write it into the rules.** A "Storage and builds" section in `petey-dataset/docs/DATASET_RULES.md`: where each
   thing lives, commit-then-build, refuse on dirty, recorded model outputs, the freshness check and where it runs.

Each step comes with tests (`make test`): the refusal on dirty inputs, the fingerprint changing when a blueprint
changes, the stale message naming what changed, a page built twice giving the same checksum.

## Open for Andrew

- **The key's JSON files are both built and tracked.** Recommended: keep them tracked (small, they are the scoring
  answer, and their diffs are how `update-key` reports changes), with the freshness check proving they match what
  the build makes from the same commit.
- **The refuse / warn policy** in step 3.
- **How many builds to keep** in `runs/builds/` (proposed: the latest plus any a reported result names).

## Related, not in this plan

- The detector levers (bulk at 1120 px, painting on or off, resolution): `docs/TODO.md`, "Detector levers". They
  should run on a build from this plan, so all arms share one commit.
- The canonical split file and publisher-based sides: `docs/PLAN_PUBLISHERS_2026-11-22.md`,
  `docs/PLAN_ONE_SPLIT_2026-11-18.md`. This plan reads whichever split file is canonical.
- The 11-22 k-fold (manual only, k = 5, split v2 groups): running on five boxes from the hand-built v2 copy, results
  in `petey-dataset/runs/training/kfold_v2_results.txt`. Its numbers are dated to that copy, not to a build.

## Done

**Before step 1 (2026-11-22):** the key by side built first (split v4; petey-dataset 71db301f), so the first build
pins the new key, not the two-page one.

**Step 1 (2026-11-22, petey-dataset dev, pushed):**
- `registry/pdfs/<area>.json` (`petey_dataset.pdfs`, `scripts/pdf_manifest.py`): every PDF a build reads, with its
  sha256, size and S3 version id (the bucket is versioned, so the id fetches those bytes after an overwrite). Areas:
  `source_pdfs` (5,324 blanks), `wild_gov` (9,351) and `wild_private` (10,008), the bulk ones at
  `s3://petey-source-pdfs-2026/bulk_pdfs/<area>/` with each kept form's file, site and sector (their `fetched.jsonl`
  stays out of git). `pdfs.resolve` finds a blueprint's blank by path or one file of that name, never by folder
  order; `pdfs.fetch` gets the listed version and checks it.
- Pushed: the 423 `source_pdfs/wild_*` blanks, the 5 blanks OCRed on 11-06 (the bucket keeps the old versions), the
  9.1 GB of bulk PDFs. All 2,080 structure-checked forms resolve to a listed blank (the same file as today's lookup);
  all 37,809 kept bulk pages to a listed form.
- `registry/recorded/signatures_bulk.json`: the 11-13 signature pass on bulk pages (16,532 boxes on 11,178 pages) as
  rects in PDF points instead of box positions in the label rows (all positions checked: in range, text boxes).
- Tracked: the 11-22 folds (`runs/training/v2/folds.json`, `v2/kfold_pids/`). Pinned: pymupdf 1.28.2, Pillow 12.3.0;
  boto3 added.
- Left: `source_pdfs/schedule_k_1.pdf` is a link to a missing file (no blueprint uses it). `ffd_ignore.json` and
  `decide.json` stay where they are (tracked) until step 6.

**Decided (Andrew, 2026-11-22):** the freshness fingerprint is per form, not per folder: a build records the files of
the forms it uses (blueprint, verdicts, its blank's list entry) plus the shared inputs (split, ignore lists, recorded
outputs), so a review save on a form outside the build does not make it stale.

**Decided (Andrew, 2026-11-22), the open questions:**
- Refuse / warn: training and official scores refuse a stale or dirty build; quick dev scoring warns ("refuse is good").
- Builds kept: the latest only ("these forms are not going to change and the blueprints are versioned in git"); an
  older build is remade from its commit when needed.
- The key's JSON files stay tracked (committed with the key by side, 71db301f).

**Step 2, manual half (2026-11-22, petey-dataset d09f415e, the other chat):** `scripts/build_dataset.py` /
`petey_dataset/build.py`: a clean worktree of the commit, its blanks linked by checksum, the key by side rebuilt and
compared with the committed one, every key page rendered once at 144 dpi, `labels/ours.jsonl`, `coco/ours`, the
manual-only k-fold (k = 7, fold 0 = the test side), `manifest.json` with every image's and label row's checksum.
Refuses on uncommitted inputs. First real build: `f3b20fb1` (2026-11-23, 9.2 min on the Mac; 2,089 forms, 7,334
pages; the key it made matched the committed key page for page).

**Step 2, bulk half (2026-11-23, petey-dataset 941724ff):** `petey_dataset/bulk.py` and `--bulk`:
- `widget_boxes` (the publishers' boxes) moved here from petey's `acquisition/safedocs_stage.py`, which imports it
  (Andrew: "all the dataset pieces should live in the petey-dataset repo"; that petey edit is on disk only, the
  folder being untracked: TODO "Move `acquisition/`").
- Pages: the bulk screen's kept pages and kept negatives (`decide.json`), less scraped forms with a structure check
  (manual now), ignored forms, and forms whose publisher has a val or test form (`bulk_excluded.json`, from the key
  update). Boxes: stacked copies and text slivers out; signatures typed from `registry/recorded/signatures_bulk.json`;
  FFDNet's areas (`ffd_ignore.json`) painted white on the page before its one save (the old export saved twice).
  SUPERSEDED 2026-11-24: no painting (a matched test found it a wash on F1, recall slightly better without;
  `RESULTS_TRAINING_DATA_2026-11-09.md`, "Painting on or off"); signature fields the publishers drew no box for are
  added as printed instead (petey-dataset 77c343e1).
- A `both` arm: the train side and the bulk pages; valid = the val side.
- Checked on 40 real forms (78 pages) against the 11-12 export: the same box positions, paint and image sizes on
  every page; the only differences are the 11-13 signature typing, which that export predates. Tests in
  `tests/test_bulk.py`.

**Step 4, a box from a commit (2026-11-23):** the box builds where it trains, its PDFs straight from the bucket.
- IAM role and instance profile `petey-train-pdfs-read` (read and list on `petey-source-pdfs-2026` only), attached to
  `petey-train` (i-0b144208da1d3f0fb).
- `runs/training/remote/bulk_chain.sh <commit>`: `aws s3 sync` of the blanks and bulk PDFs into the box's checkout
  (11.6 GB in 2 minutes), `build_dataset.py --bulk` (every PDF checked against its checksum), then
  `train_build.sh <seed> both <build>`, which predicts and stops the box. The box's checkout is the repo's `.git`
  copied over and reset to the commit; its build environment `~/venv_build` has the pins.
- First run: build `89386fa0` in 41 minutes on the box's 4 cores (35,923 bulk pages from 17,298 forms, 987,572 boxes,
  no errors; the `both` arm 40,254 training images, 1.15 M boxes), then the bulk + manual run (results to come).
- Found on the way: petey-dataset's dependencies leave out OpenCV, which the key's open-line marking imports; the
  first box build failed there (TODO "Dataset build follow-ups": pin `opencv-python-headless==5.0.0.93`).
