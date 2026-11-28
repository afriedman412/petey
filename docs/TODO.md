# TODO

Edited in place; the history is `git log --follow -- docs/TODO.md`. Priorities are Andrew's; the ordering is a
proposal. Numbers and context: `docs/RESULTS.md`, `petey/validate/defect_taxonomy.py`; terms: `docs/GLOSSARY.md`.
Done items are removed, not kept (cleaned 2026-11-01, 2026-11-04 and 2026-11-21: everything built, decided or validated
since came out; on 2026-11-21 the grouping plan of 11-14 (grouping left out for now, 11-20), the light path's front-half
calls (the detector replaces the finder and Jev's screen), the three-class detector's typing over Jev typing, and the
tuning-set skew (the tuning set retired 11-18: every model trains on split v2's sides)).

## Flat-structure benchmark: open judgement calls

In `docs/BENCHMARK_JUDGEMENT_QS.md` (2026-10-27): what a block is, what a grid is (grids by geometry), one line
holding several fields, fields with no widget, combs, anchoring, near-duplicates, novelty, the forms that failed the
cut. Scoring: `docs/BENCHMARK_SCORING.md`.

## Prompted structure reviewer (2026-11-04, Andrew deciding)

Replay of Andrew's structure reviews with Opus 5 and a prompt, no fine-tune: 88% of his removals and 93% of his
additions raised, 0.7% of kept boxes flagged, 0.2 cents a field (`docs/RESULTS.md`, last section;
`runs/review_replay/`). Possible next steps: judge the 77 false flags, add reshapes / groups / kinds to the prompt,
confirm on key pages, move the script into `eval/`.

## Structure errors: collect, then one design (2026-10-27, Andrew: "lets start accumulating these errors and fixes and see if we can't do something more cohesive when we have them all")

The cases found while reviewing the benchmark forms (option groups, grids, blocks) go into `docs/STRUCTURE_ERRORS.md`,
logged, not fixed one at a time.

## Tiny pale-edged circles not detectable as fields (2026-10-27, Andrew: "very tiny circles for 'please mail' and 'please fax' need to be detectible as possible fields")

bm__sd_311861 p1 (Kirkwood record request), "Please Mail" / "Please Fax": two printed radio circles, about 8.6 pt
across, drawn as four arcs, dark top-left and pale grey (grey 200-235) bottom-right. The original has no widget there;
Andrew has since added both by hand (`group_p1_2`, checked 2026-11-21), so what is left is the tool:

- **Add / remove's click** (`field_add.enclosed_box`): the fill stops only at ink darker than `INK` = 200, so it leaks
  out through the pale half and proposes nothing. Read-only check: at 230 or 240 both circles close, as
  [381.25, 499.25, 390.5, 508.75] and [471.25, 499.25, 480.5, 508.75]. Proposed fix: when the fill gets out at 200,
  try once more counting grey below ~235 as ink and use that box only if it closes (a click that works now gives the
  same box; shaded cells keep working). Re-run the 450-field corpus check of 071b1e2 (97 / 109 checkboxes, 150 / 341
  text fields) before and after. A test with a pale-edged circle. The key builder's cell check
  (`petey-dataset/petey_dataset/benchmark/cells.py`, 2026-11-20) already counts thin marks under grey 235 as rules
  and thick pale areas as shading, the same idea.

## Check boxes that are just underlines (2026-10-27, Andrew: "there are check boxes that are just underlines that need to be figured out")

bm__sd_5228297 p1 (Cornerstone Wellness release of information). Two kinds, both short underlines doing a checkbox's
job:

- **"___ Coordination of Care  ___ Treatment Planning  ___ Transfer of Care  ___ Litigation  ___ Other: ____"**
  (purposes, y ~284-300): a three-underscore run before each option. No widget on the first four (only Other's
  write-in line is a text widget), so the blueprint has no field for them.

- **"Substance Abuse_____  Mental Health _____  HIV-related info _____"** (specific consent, y ~497): an underline after
  each label; the publisher put small text widgets (22 x 17 pt) there, so the blueprint has them as text.

To figure out: whether the benchmark counts such an underline as a choice (one of a set, ticked or initialled) or a
text field, and so its kind and its partners (the four purposes one group?); then how they are found from the page
(an underscore run or a short rule right before or after an option label, of about a word's width), by the finder,
Add / remove's click (`field_add.enclosed_box` proposes nothing on an open underline) or both. Related: "fields with
no widget" in `docs/BENCHMARK_JUDGEMENT_QS.md`.

## Names, captions and kinds (open since 2026-10-10)

The name checks, text-match model and caption chooser are on `main` (PR #3; RESULTS "Name checks, the text-match model
and the caption chooser").

- **Caption suggestions, then automatic (Andrew).** Andrew uses or skips the chooser's suggestions on the review page;
  if they come back clean, apply them automatically where the model and Jev pick the same caption (93.9% right when
  they agree). Same gate for automatic name fixes later.

- **Money vs `money_whole_dollar` (pinned, Andrew).** `money_retype.keep_reason`'s page rule is wrong both ways: a
  form-wide header does not reach pages that do not repeat it (Schedule H x3 p3-4, il1040 p2, it201 p3-4) and a
  one-line instruction makes a whole page whole-dollar (irs_8962 p1, 90 fields; ga500 p3; va760 p2; ca540 p1 / p5).
  Proposal: a general statement -> whole form; an instruction on a field's line -> that field; '.00' printed after a
  box -> that box. Cents-box mixes (IRS 94x, ACORD) are right.

- **Demote the classifier's 'class contradicts type'** to a hint: 2 flagged of 63 looked at. Its 'caption shares no
  words with the name' half is a good signal (6 flagged of 19).

- **Group names from their members** (Andrew): Schedule H `opinion` / `no_opinion` / `line4b_yes_no`, ACORD 125
  `additional_interest_1` / `_1_2`, CMS-1500's `amended_return_ind` (over Medicare / Medicaid / ...) need descriptive
  names; derive from the members' common part or the question.

- **Shared-prefix trimming** between a field and its rivals (Andrew's idea): judge 'belongs to' on the part of the
  tooltip that differs, so a long shared preamble does not drown 'Hazel' vs 'Green'. Not built.

- **Text-match model weak spots**: insurance paraphrase, rows differing by a number, abbreviations it was never shown
  (faa8710 `tol` = takeoff / landing). Next training data: the review corrections as they come in.

- **Text-match speed**: int8 is 2.3x faster but lost 2 of 15 real errors at the 'does not describe' cutoff, so it is
  opt-in (`PETEY_TEXT_MATCH_INT8=1`). Ideas: re-score at full precision only the pairs near a cutoff; trim shared
  tooltip preambles (above) to shorten inputs.

- **Fresh clones have no `models/text_match/`** (gitignored): copy it or retrain (`eval/text_match_train.py`) before a
  runner batch, or runs there use the rules alone.

- **Housekeeping**: remove the `../petey-2-belongs` worktree (branch `witness-belongs-to`, merged in PR #3) and its
  5006 review page; the training venv is `~/Documents/code/.venvs/petey-train`.

## Checks: ways they could work better (2026-10-07, Andrew)

Ideas, not plans; each wants a measurement on the hand-reviewed fields before it is built.

- **Ruled-line weight as relevance.** Forms mark sections and rows with heavier rules (ACORD 140: 0.96 / 0.72
  section, 0.48 row, 0.24 cell); text across a heavier rule is less likely to be about the box. Uses: the section for
  the item above, and caption candidates. Weights differ by form and within a page, so "heavier than this form's cell
  lines", not a fixed number; first count how many publishers in the launch library use two or more weights.

- **Option captions from the page (`petey/label/captions.py`).** ACORD 140 `1_126` (BOILER [ ] SOLID FUEL [ ] [ ]___)
  lost SOLID FUEL. Two guards are built and switched off (`GUARDS = False`): a box may not borrow a caption a sibling
  reads right of itself; a box followed by a text field is a write-in with no fallback. Measured: the first gained 81
  captions that fit and 77 that do not; the write-in rule lost 42 real column headers in grids. Before switching them
  on: (1) stop right-of readings that are part of a sentence; (2) narrow write-ins to boxes with no column header, or a
  tooltip that says other / specify; (3) bound the header-above fallback by a ruled line.

- **Repeated option blocks under one field name (labeler).** CBP 3461: `PartyType1[0..15]` / `HeaderID1[0..11]` are
  four party blocks repeating the same on-states; the labeler kept only the first block (the rest added by hand
  2026-10-07). Page 3 `BOLType1` / `BOLType2` (4 boxes each) still missing. Fix: when one field name repeats the same
  on-states in separate blocks, one group per block.

## Retire the light path's front half (2026-11-13, Andrew: "add that to the TO DO")

The detector replaces the light path's box finding (finder, Jev's "is it a field" screen, finder line splits) wherever
the pipeline predicts; the back half (type model, printed / signature step, split values, option groups) is what the
detector pipeline runs on (`runs/training/hybrid.py`), so it stays. Retire, not delete: (1) the detector as the box
source wherever the pipeline predicts; (2) rename the back half for what it is ("structure stages"); (3) keep the
finder for the review page's Add / remove suggestions and the sweeps until the detector replaces it there (suggestions
from detector boxes with no field under them). A branch with tests; the change list to Andrew before edits. After the
publication checks (`docs/PLAN_LOCAL_STAGES_2026-11-13.md`). The "light" baseline's saved predictions stay scoreable.
Ingestion too (2026-11-23, Andrew: "we aren't using the models we're training?"): the stagers that draft new forms'
blueprints for review (`acquisition/safedocs_stage.py`, `stage_sample.py`) still run the light path
(`flat_light.build` + `step2flat`'s flattening); drafting with the detector would give better first drafts (light about
87 F1, the detector about 89-91 on the test side).

## Move `acquisition/` out of the ignored folder (2026-11-23, Andrew: "all the dataset pieces should live in the petey-dataset repo"; the stagers are ingestion: "it should live in the app")

`petey/acquisition/` is gitignored and tracked nowhere (`petey-2/acquisition` links to it and it links back). Split:
- **petey-dataset, tracked:** the scrapers and probes (`municipal_scrape.py`: the `wild_gov` set; `publisher_scrape.py`;
  `safedocs_candidates.py`, `safedocs_fetch.py`: the `wild_private` set; `probe_acroform.py`; `corpus_form_demand.py`),
  `README.md` and `FINDINGS 2026-09-28.md`; beside the two scripts already in `runs/acquisition/publishers/`.
- **petey, tracked (the app's ingestion):** the stagers (`safedocs_stage.py`, `stage_sample.py`,
  `add_signature_fields.py`). `safedocs_stage.py` now imports `widget_boxes` from `petey_dataset.bulk` (moved there
  2026-11-23 for the dataset build's bulk half); that edit is on disk only until the move.
- **`readcold/` (130 MB):** filled example documents (bank statements, EOBs, pay stubs, utility bills, patient intake,
  remittance advice) from an early cold-reading test: to S3 with checksums, or deleted if that test is retired.
- Then remove the link loop, and point petey-dataset's old training scripts (`runs/training/export.py`,
  `screen.py`, `decide.py`, which still import `safedocs_stage`) at `petey_dataset.bulk`, or retire them (the build
  replaces them).

## The next full train (2026-11-23; plan: `docs/PLAN_NEXT_TRAIN_2026-11-23.md`)

Three classes, bulk + manual, from a build: bulk signature fields added (the 11-23 signature pass), no painting (the
"Model training mechanics" chat's test), `speckle_noise` damage, up to 30 passes kept and stopped by our score, the box
cap raised, the resolution from the `petey-res` test, the label-rule sweep first (dollars and cents one field, a table
cell's field the whole cell; half a day, Andrew, 2026-11-24). Then the official k = 7 k-fold. Results decide parts of
the write-up.

## Key gaps on the test side: resolved (2026-11-23)

The test pages where the manual-only model (build f3b20fb1) found 8 or more fields the key lacked were empty pages in
that key that have fields now (bulk__wp_6118033 p3 / p6 / p8 / p10, safe__wp_3568830 p4, bm__sd_5180441 p3 / p4 / p6,
bulk__wg_d7e1537e0bcb p2: filled since, Andrew), the model's mistake (je__opm_sf_2809 p6 / p7 / p9 and
wild__wg_10ba6030b6f8 p6 / p7 / p9: cells holding printed answers), or fine on a look (bm__sd_4594707 p1,
wild__wg_0d7869c81894 p5, Andrew). The pages with key fields and 8-21 extra model boxes are mostly the model boxing
empty space. Open: je__opm_sf_2809 and wild__wg_10ba6030b6f8 look like the same form (Andrew), both on the test side,
so counted twice: archive or ignore one if it is the same edition. The next key gap check should draw from every side
(the k-fold's out-of-fold predictions), not the test side alone.

## Retrain the signature judge with initials (2026-11-23, Andrew: "add re-training the signature detector with intials to the TO DO") - 2026-11-25: the fused model types signatures at 73 F1 on its own (judge + Jev on its boxes untested; on the no-words model's boxes 82), so the judge may become optional; see RESULTS_GROUPING

The signature judge (`runs/signature_judge_2026-11-11/`, a logistic regression on the printed words around a box) was
trained on signatures only (initials labelled "not", Andrew 2026-11-11), but since 11-21 printed means signatures and
initials (257 initials marked on 92 manual forms, `initials_check`). On the bulk signature pass's check set (86
validated scraped forms on val / test), 15 of the 41 printed fields it missed are initials. Refit it with initials as
printed (the labels: the 11-21 initials marks plus the signatures it already uses), cut on val as before; then the bulk
pass can type initials too, and Jev's question widened to "signature or initials" to match.

## Pick checkpoints and stop training by our own score (2026-11-23, Andrew: "add it to the TODO") - DONE 2026-11-24 (`train.py --score-val`: each pass's EMA weights scored on val with our scorer in the background, kept and stopped by answers found; used by every run since)

RF-DETR keeps the checkpoint with the best mAP (`checkpoint_best_total.pth`) and stops early on mAP; its logged val F1
is its own (box for box at IoU 0.5 against the training labels, at the best of 101 cuts found on the same pages). We
report our scorer (answers, not boxes: split values whole, open lines height-free, the key's ignored fields out, the cut
picked on val). They disagree enough to matter: the 11-14 three-class run stopped on a mAP peak while our F1 was still
level. Fix: after each pass, score the model on the val pages with `petey_dataset.benchmark.score` (954 pages, about a
minute) and keep and stop by that, either as a hook in `remote/train.py` or by saving every pass's checkpoint and
scoring them at home. Before the next run (the official k = 7 k-fold). The loss itself stays RF-DETR's (F1 has no
gradient); matching the labels to the scorer (no height penalty on open lines) is a separate, bigger change, worth it
only if open lines stay a large miss bucket.

## Dataset build follow-ups (2026-11-23)

- **Pin OpenCV in petey-dataset's `pyproject.toml`** (`opencv-python-headless==5.0.0.93`, this Mac's): the key's
  open-line marking (`petey_dataset/benchmark/cells.py`) imports `cv2`, which the dependencies leave out, so a fresh
  build environment fails there (the box's first bulk build, 2026-11-23); pinned, since it decides which fields are
  open lines.
- **Remove the one-off permission rules** in `petey-2/.claude/settings.local.json` (the IAM role `petey-train-pdfs-read`
  is made and attached to `petey-train`; the rules were only for making it).

## Publisher labels: the duplicates left in place (2026-11-25, Andrew: "we validated our t/t split with our own leakage metrics, so I'm ok with leaving the problematic duplicate publishers where they are for now. put a note in TO DO for when we cross our ts and dot our is")

The same-words merge (petey-dataset `petey_dataset/publisher.py` `same_words`, re-applied with
`scripts/publishers.py remerge`; 22 forms' publishers changed, sides untouched) left these alone. Settle them when
the split is next tidied:

- **One publisher on two sides, merge skipped:** "georgia superior court"
  ([bm__sd_7024938](http://localhost:5005/#review/bm__sd_7024938), test) and "georgia superior courts"
  ([bulk__wg_2d3632911b56](http://localhost:5005/#review/bulk__wg_2d3632911b56), train). The merge rule skips any merge
  that would straddle sides; settling it means moving one form.
- **The federal courts are probably one publisher** (the Administrative Office of the U.S. Courts, uscourts.gov), read
  under four names, all on the test side: "bankruptcy courts" 17 forms, "administrative office of the us courts" 6
  ([lib__ao040a](http://localhost:5005/#review/lib__ao040a)), "district court" 6
  ([lib__ao035](http://localhost:5005/#review/lib__ao035)), "courts" 3
  ([je__uscourts_b_106g](http://localhost:5005/#review/je__uscourts_b_106g)). Safe for the split; matters for the
  publisher cap in scoring (32 forms counted as four publishers). "tax court" (2, test) is a separate court.
- **Same publisher, different issuer kind or place recorded**, so the rules keep them apart: "maryland national capital
  park and planning commission" ([bm__sd_3107495](http://localhost:5005/#review/bm__sd_3107495)) and the same with
  "maryland" at the end ([bm__sd_3102370](http://localhost:5005/#review/bm__sd_3102370)), both val; "north carolina
  university of north carolina" ([bm__sd_3709252](http://localhost:5005/#review/bm__sd_3709252)); outside the key,
  "canada nav canada", "florida st lucie county" / "st lucie county florida", "arizona university of arizona" and a few
  more.
- **Rejected, for the record:** merging an organization into a longer name that starts with it joined separate
  companies (the Blue Cross Blue Shield plans, the Delta Dental companies, Indiana University and Indiana University of
  Pennsylvania); not built.

## Leakage: LTSim the gold standard, not SSCD (2026-11-24, Andrew: "add to the TO DO to make LTSim the gold standard for leakage, not SSCD")

The split's leakage check (`petey-dataset/scripts/leakage.py`, run by `update_key.py`) reads three measures: wording,
SSCD (page image) and LTSim (field layout). Make LTSim the deciding one. To settle first: balanced or unbalanced
LTSim (the 11-23 experiment, `runs/leakage/ltsim_experiment_2026-11-23/report.md`: unbalanced catches added / removed
sections, both blind to shifted / shrunk layouts, neither sees publisher), its bar on known copies, and where it runs
(every val / test page against every training page takes long on the Mac; 2.7 min on a c7a.16xlarge on 11-23).
LTSim reads the field boxes, so it is re-run after a relabel even with no new forms (the 2026-11-24 combs: 0 over a bar).

## The detector's 300-box cap (2026-11-14, Andrew: "this places a limitation on the functionality"; "put this on the TO DO") - training side DONE 2026-11-24 (500 slots, `train.py --num-queries`, the start weights tiled); the prediction-time split of crowded pages still open

RF-DETR returns at most 300 boxes a page (`num_queries` / `num_select`), so a page with more fields is never read in
full, and silently: 6 of 2,747 key pages have over 300 fields (`lib__acord_90_ny` p1 394, `bulk__wg_798542896967` p2
426), 43 of 41,076 training pages; on the 3 held-out ones recall is ~81 at precision 99.9 (v2 and three-class), pages
under 300 lose nothing. Fix (prediction only, no retrain, runs on the M1): a page whose boxes above a low score fill the
cap is predicted again as two passes, the whole page each time with the other half painted white (fields keep their
trained size), joined (a box crossing the middle kept by the half holding its centre, overlap merged), split again if a
half still fills it. Trigger on boxes above a low score, not raw entries (the three-class model lists a box once per
type, so 145 pages fill 300 entries). Check on the 6 crowded key pages before / after. Separately, raise the cap at the
next retrain: the COCO weights load only at 300 slots, so train.py would load the rest and start the extra slots fresh.

## Detector levers: bulk, painting, resolution (2026-11-22, Andrew: "we have some levers we can try if we need to improve the model ... put em in TO DO")

To try if the detector needs improving, as matched arms that differ only in the one thing (same recipe, same data
commit once the dataset build exists, scored on the same test pages):
- **Bulk forms.** At 576 px bulk + manual beat manual only by 1.8 on the same 270 test pages (88.5 -> 90.3, all
  recall; 2026-11-10). Never measured cleanly at 1120 px: manual only 95.2 vs bulk + manual 94.1 had 15 passes
  against 3 and the FFDetr start; v2's +2.0 over the earlier COCO-start model mixes bulk with that week's label
  cleanup. Open: does the +1.8 hold at 1120? First read (2026-11-23, 405 test pages in both keys, scored against the
  by-side key): v2 bulk + manual 91.4 vs manual only from build f3b20fb1 90.0 / 89.4 (two seeds) and the 11-22 k-fold
  90.4, all of the gap recall (91.4 vs ~87.7). Bulk looks worth about 1.5-2 at 1120 too; not yet a matched pair (v2
  trained on 11-12 labels). DONE 2026-11-24, matched (same recipe, by-side test, 1,067 pages;
  `petey-dataset/runs/training/build_both_results.txt`): bulk + manual (build 89386fa0, painted, seed 1) 89.4 (P 88.9
  R 89.9) vs manual only (build f3b20fb1) 89.1 / 88.8: bulk is worth about +0.5 on test (+2 on val), recall up 2-3,
  precision down 1-2; recall by kind text 88.6 vs 86.3 / 84.6, choice 93.2 vs 92.2 / 91.3, printed 88.1 vs 88.1 / 86.7.
- **Painting.** DONE 2026-11-24: dropped (Andrew, 2026-11-23: "ambiguity in the training data is normal, painting is
  adding to the problem"; build change in petey-dataset 77c343e1). FFDNet's boxes with no publisher box under them
  had been painted white on the bulk pages (`runs/training/v1/ffd_ignore.json`, 52,977 areas at score 0.3, 4.9% of
  bulk fields). Matched short test (`petey-dataset/runs/training/paint_test_2026-11-23/`: manual train pages + the
  same 8,003 bulk pages painted or not, 6 passes, seed 1, by-side test): F1 88.5 both; unpainted P 88.6 vs 89.3, R
  88.3 vs 87.7; recall by kind text 86.6 vs 86.1, choice 92.4 vs 91.6, printed 91.0 vs 87.8 (622 fields). A wash on
  F1, recall up for every kind.
- **Resolution.** 576 -> 1120 px was the biggest single gain (ours 88.5 -> 95.2, 2026-11-10); 1344 px is untried
  (open since the 11-14 handoff). DONE 2026-11-24 (manual only, build f3b20fb1, two seeds each, by-side test; `petey-dataset/runs/training/res_results.txt`):
  1120 89.1 / 88.8, 1344 88.8 / 89.0, 1568 89.1 / 89.6 (val means 87.0 / 87.5 / 88.0). 1568 is maybe +0.5, within rerun
  noise, at twice the training time; 1344 is level. 1568 is about the 144 dpi pages' full height. Box `petey-res` stopped.

## Is bulk worth the effort: a series by amount of bulk (2026-11-24, Andrew: "series of runs with different amounts of bulk forms + manual, see if we can decide whether bulk is worth the effort")

Not now. The one matched pair so far: all ~17,300 bulk forms (~36,000 pages, ~990k fields) add about +0.5 on test over
the 1,445 manual train forms (4,332 pages, 163k fields): about 0.003 points per 100 bulk forms on average, one seed,
inside rerun noise (seeds 0.3-1.3 apart). One pair can't show the shape: whether a quarter of bulk gets most of the
gain, or the gain is still climbing.

- **Arms:** the manual train side plus nested slices of bulk forms (each slice inside the next), e.g. 0, ~2,000,
  ~4,000, ~8,500, all; same recipe, data commit and val cut, scored on the full by-side test; two seeds per arm.
  Report per bulk form and per bulk field (a bulk form has ~57 fields, a manual form ~113).
- **Cost:** training time scales with pages (manual only ~2 h, all bulk ~17 h at 15 passes), so the full-recipe series
  is ~40-50 box-hours. Cheaper: the paint test's 6-pass recipe, which already has the manual + 3,832 bulk forms arm
  (unpainted, `petey-dataset/runs/training/paint_test_2026-11-23/`); add manual only (~1 h), ~8,500 and all at 6 passes.
- **The yardstick:** the same curve for manual forms (manual only on nested 180 / 360 / 720 of the 1,445 train forms,
  two seeds each, ~6 runs of ~2 h, ~$10-15) says what a manual form is worth, so the bulk number has something to be
  compared against.
- **The effort side:** bulk's 17 h trains, the bulk build on the box, the signature pass, and carrying each label rule
  (combs, cells) over to bulk. "Worth it" = gain per bulk form against that, and against the manual yardstick.

## Grouping: back in (2026-11-24; plan `docs/PLAN_GROUPING_2026-11-24.md`; results `RESULTS_GROUPING_2026-11-24.md`: fused model + pair model 91.5 answers found, combs whole 80% vs Gemini 93%). Was: left out for now (2026-11-20, Andrew: "let's just leave grouping out for now")

**2026-11-24:** text groups (combs, dates / phones / IDs in boxes) go into the key, the scores and the next train;
choice groups stay out of grouping. The notes below are the 11-20 state, about checkbox groups.

Grouping is not counted as a capability for now; groups stay in the key and every score report still shows them.
Scored since 11-20 by B-cubed (headline), joins (MUC) and exact groups (`petey-dataset/docs/GROUPING_METRICS.md`). On
the 430 test pages with the production detector: rules alone 80.3, rules + Jev 89.0, Gemini / GPT about 95. Jev already
sits at the ceiling of the pairs the rules ask about (a perfect judge of them: 89.7); asking each box against its 10
nearest within 400 pt raises that ceiling to 99.2. If it comes back: a trained pair judge on those wider candidates
(the 11-19 pair model is the start, trained on the narrow ones), average linkage against union-find for the merging,
cut on val. The 11-14 ideas (a "choice in a group" detector class, attaching loners) target boxes left alone, which the
wider candidates cover.

## A fully local pipeline and the publication checks (2026-11-13)

`docs/PLAN_LOCAL_STAGES_2026-11-13.md`: grouping and the signature step without Jev, the CommonForms test pages as an
outside benchmark, intervals / publisher weighting / a k-fold on the v2 detector, the hard-field levers.

## Detector speed on an average Windows laptop (2026-11-23, Andrew: "lets put that on the TO DO")

Not urgent (Andrew: "speed isn't a huge concern -- the structure of the system means it only needs to build the
blueprint one time. so even if it's a couple seconds per page, that's tolerable"). Measured so far: RF-DETR on the M1
Pro, unoptimised float32, 0.79 s a page on the CPU (8 threads), 0.25 s on its GPU. Never measured on a Windows-class
machine (office laptop: Core i5 / i7 or Ryzen 5 / 7, 8-16 GB, no NVIDIA GPU); estimate 1.5-2 s a page as is, under
1 s through ONNX Runtime or OpenVINO. To do: time the offline pipeline per page on a 4-core CPU-only box (or the M1
held to 4 threads, GPU off), detector and the small models separately.

## Take the Haiku title / author reading out of ingestion for production (2026-11-22, Andrew: "let's make a note to take this out of the ingestion process when this goes to production -- haiku breaks our offline rule")

`petey_dataset.publisher.record` reads each new form's title and author with Haiku (a hosted model) and is wired into
ingestion: the end of a staging run (`petey/acquisition/safedocs_stage.py`, both write sites) and every key update
(petey-dataset `scripts/update_key.py`, step 3). Fine for building the dataset (bookkeeping, not the product); a
production ingestion path must not call it. Before production: drop the two hooks from anything the product runs, or
swap the reading for a local one. Plan: `docs/PLAN_PUBLISHERS_2026-11-22.md`.

## Local stand-ins for Jev, and text-only decisions (2026-11-19, Andrew: "lets table this for now, put it in the TO DO list")

Results: `docs/RESULTS_LOCAL_JEV_2026-11-19.md`; decisions waiting there under "What needs your call" (the pair model
in place of Jev's joins, the join cut 0.6, zoomed d1-2B / h2o-lightning for the signature step).

Text-only route (small local text decision models such as Laya / Jeff), measured with the caption labeller
(petey-review `petey_review/caption_labeller.py`, port 5006; labels in petey-dataset
`runs/caption_labels/labels.sqlite`, not in git):
- Labelled so far: the test queue complete (600), the train queue ~150 of 600.
- Reader v0.4 on the test queue: label right on 64% of text fields and 54% of checkboxes; content right on 56% / 39%.
- A learned picker over its readings adds 0-3 points (`runs/caption_labels/picker.py`): the right text is often never
  offered (35-45% of checkboxes, 22% of text fields).
- Next, when picked up: teach the reader wrapped captions, the heading over a stacked option list ("COMPANY TYPE?"),
  and column headings centred over a wider column. Develop on train-side labels only, then score the test queue once.
- Open question: keep list numbers in option labels ("25 Rural Health Clinic")? Proposed: keep them, scoring ignores
  them.
- After that: the grouping eval text-only (Laya / Jeff on the readings), against Jev 62.3 and the pair model 61.5.
- "Is this a field" with a local vision model (zoomed d1-2B / h2o) as a second opinion on the detector's boxes:
  possible, untested.

## The small models' trainers (2026-11-04, updated 2026-11-21)

`eval/type_train.py`, `printed_train.py`, `split_train.py` still read the retired tuning set by default; moving them
to split v2's sides is in `docs/PLAN_ONE_SPLIT_2026-11-18.md`. One caveat for that work: `type_train.py` reads the
light results' kinds as the finder's, but `--derive` now writes the type model's own kinds there, so a retrain would
learn from its own answers; read the finder's kinds from the saved blueprints (`light_bp`) instead.

Domain tags for the newer forms (per-domain results read them): on 2026-11-04, 7,506 tuning-set key fields were
untagged; recount by split side.

## Make petey-review self-contained (2026-11-20, Andrew: "add the detangling to the TO DO")

The 11-05 split moved the review page's web layer into petey-review, but the logic behind it stayed in petey's
`petey/validate`: about 20 modules petey-review imports (`block_types`, `grid_check`, `grid_naming`, `field_add`,
`draft`, `group_review`, `page_check`, `printed_fields`, `witness`, `form_chat`, `flag_agent`, `retype`, ...). Some are
shared with petey's own scripts (`field_add` is used by `eval/mechanical_pass.py`, `claude_pass_apply.py`,
`claude_pass_dump.py`, `naming_library_apply.py` and by `draft` / `group_review` / `field_ids` / `cheap_names`), so
moving them means sorting review-only code from shared code first. Related: the click-to-add cell finder
(`field_add.enclosed_box`) has a near twin in `petey-dataset/petey_dataset/benchmark/cells.py` (the key builder's
open-line marks, which may not import petey); one copy could live in petey-dataset and be imported by both.

## Versioned blueprints with a change log (2026-11-21, Andrew: "in the final product, blueprints should be versioned with changes tracked and dates recorded. for the time being, this will work though")

Today a working copy's save (`petey/validate/draft.py` `save`) copies the copy over the blueprint and deletes it: no
history, no date. What stands in for now, all in `runs/hand_review/`: `seen.json` (when the review page last opened
and saved each form, since 2026-11-20), `to_edit.json` (forms marked to look at again), the review record's
`structure` stamp (whose date does not move when page edits carry it forward), and file dates. The product needs each
blueprint versioned: every save a new version with what changed, when and by whom, the version an extraction used
recorded with it (the audit trail, see the 2026-10-26 positioning: "just the blueprint version"; extract's `_meta`
records the blank's hash, not the blueprint revision). The working copy's change log (`draft.log`) already lists each
save's changes and is thrown away on save; it is the natural first entry.

## Build the extractor; remodel the web app for consumers (2026-11-22, Andrew: "we actually need to build the extractor, and generally remodel the web app for consumer use")

Today's web app is the review page, a tool for validating blueprints. The product needs the extractor itself (a
filled copy in, values out, read from the page at the blueprint's boxes) and a web app built around that for
customers, not reviewers.

- **Straighten crooked pages** (2026-11-22, Andrew: "extractor automatically straightens crooked documents ...
  something we should consider"). Before reading at the boxes, line the filled page up with the blank (find the tilt
  and offset, rotate and shift to match) so a slightly turned or shifted page still reads at the right places. Note:
  crooked pages mostly come from scans and phone photos, which are out of scope today (clean digital PDFs only), so
  this would widen the scope; a digital PDF can still arrive rotated 90 / 180 degrees or with a different page size.

## Later (parked by Andrew)

- **Publisher box geometry is inconsistent** (2026-11-21, Andrew: "the inconsistency of the publisher fields is
  notable"; "it might just be something we put in the paper as a consideration"). A few pixels here and there, not
  at a scale that moves scores; the biggest gap is probably underline box heights, which the scorer already allows
  for. Andrew has been making the blueprints more uniform by hand. If it is ever measured: his ~156 validated scraped
  forms hold both the publisher boxes and his corrected ones (height, offset from the line, size between neighbours,
  by kind). A note for the paper's data section. Related (2026-11-04): score the publisher widgets themselves as a
  method on the benchmark (how wrong widgets are; a floor, since the key started from them).

- **Labeling speed** (2026-10-26: "speed is not a huge issue right now, it can wait until later"). Per field
  (measured 2026-10-26): labeling 2.8 s with pages one after another, 0.85-1.1 s with pages at once; a call's
  time is the model's thinking. Ideas, neither run: (1) try `reasoning_effort` low / medium on GSE 1084, CASC 100,
  Form 8300 and compare names and time per field; (2) bulk "no answer": list the structure ids the answer must cover,
  so the follow-up call is not needed.

- **More text-field detection data, if needed** (2026-11-01, Andrew: "if we need more data for the text field
  detection, we can go back and split fields the light path put together on its own into their constituent blocks,
  but I am not going to do that now"). The source: fields the light path joined into one by itself; split each back
  into its pieces. Not now.

- **Tables as block types** (2026-10-22: "lets park these ideas and see how SIA does in production"). A table is a
  block type whose blocks are its rows. Missing: a table made a block type in one step; position wordings seeded from
  the printed column headers and block prefixes from the row labels; tables repeating across (a column per year) as a
  type whose blocks are columns. Then the Grids tab could go.

- **Printed labels in assign and drawing** (2026-10-22): assign's `fit` pairing boxes by their printed captions
  (`block_types._alike`) instead of field names; drawing recognising a near copy whose labels match as an existing
  type. Tolerant captions in SIA were tried and dropped (+61 right of ~2,700 fields, 6 new real errors).

- **Option names standardized across a block type's copies** (2026-10-24: "we can probably let this slide for now").
  je__uscourts_b_106d_check's "who owes the debt" (1_18, 1_35, 2_75, 2_74, 2_59) has four option sets across claims
  1-5; "nature of lien" (2_73, 2_77, 2_79) carries field names as option keys. Idea: each copy's options take the
  reference block's names by place. Check first whether a key is still the PDF's on-state anywhere (the harness fills
  by it): there, standardize the caption, not the key.

- **Suggested block types from the block-group finder** (2026-10-21: "park that and we can integrate it later"). On
  the Blocks tab, each group `block_groups.find` finds proposed as a block type, dashed, accepted or dismissed. Also
  open: `block_groups.find` is still the labeler's structure finder (`petey/label/structure.py`), kept until Andrew
  says otherwise; 17 converted types hold one block and want "assign to type".

- **IRS 941-X page 2 as a grid** (2026-10-21: "leave it for now, come back to it"). (1) Each cell carries a line
  number (6-17) and a column number (1-4); the labelled-rows reading wants a run to start at 1, so the numbered reading
  takes the column as the iteration. Fix: a run on `line_` / `item_` may start anywhere. (2) Dollars / cents named two
  ways (`col_1_amt` + `col_1_cents_txt` vs `col_1_amt_dollars` + `col_1_amt_cents`); rename the first to the second.
  The page's three grids were set aside on 2026-10-21.

- **Gemini for the remaining model slots** (2026-10-06: costs some money, not quality). On Gemini: the labeler and the
  round-0 page check. Never tested on Gemini: the page classifier, the reader / judge, the adjudicator, the reviewer.
  Test each against its existing fixture before switching.

- Non-blueprint documents with standard content and bespoke layouts (medical intake, bank statements).

- Registry lifecycle states and the review list (STRATEGY_v1 §5 step 5).

## Parked: the generate-and-judge loop

Open items from the synthetic-case loop (cases from the bank or a blind generator, the reader as judge, the LLM
reviewer). The work moved to validating blueprints by hand on 2026-10-22 ("no generation", see the validation
strategy), so none of this is active; details in RESULTS under the named sections and in git history of this file.

- **Synthetic data steps left**: step 4 second half (class flags against reader flags on set 3; code in place,
  `eval/flags_overlap.py`, runs not done); step 5, blind-generator default (W-9 under-fill on the rect prompt first);
  step 6, regenerate the library's working set as a bank set, retiring the 134 imported non-blind cases (needs
  Andrew's go); step 7, relabel and judge against the new sets. Also 3-5 cases per set rather than 3.

- **Finder classes not built**: caption-anchored whitespace (10-10EZ p5 "FROM:" / "TO:" with no box); a
  `swapped_rects_same_family` taxonomy class (526EZ separation pay dollars / cents carry each other's rects).

- **Classifier**: re-run agreement per box before the class check gates anything; the closed vocabulary plus a
  free-text `reading` beside the class (Andrew decides); untyped fields taking the page class as their semantic type;
  a repeated-identifier check from its `entity` slugs.

- **Reader / judge**: text mode marks empty text boxes as it marks option boxes, so a row with an empty first cell
  reads unambiguously; per-field reader cache entries, and key the cache on the text sent, not the PDF bytes; bug:
  text mode reads a form with no option boxes in stored order (OCC 1003), fix with the cache key; filter the judge's
  flags by cause (layout shift, implausible case value) before the reviewer.

- **Reviewer**: run it on the `page_class` and `option_group` flags (I-765, 526EZ); an apply-side operation that
  splits or merges `widgets` maps; refuse removing publisher descriptions; a cheap check that stops style-only
  renames; rename opaque `control` names from the page; swaps to the rebind, not to descriptions (ND 1TP); compare it
  across vendors.

- **Emitter**: stop typing every `_nm` field `person_name` (89 reviewer deletions over 65 forms); emit the retype
  pass's semantic types directly; route its declared unknowns (uncaptioned option, ungroupable run) to an `unresolved`
  detector with per-option evidence; 12 uncaptioned options left in the library.

- **Flat forms through the loop** (built 2026-10-05): finder recall on the weak twins (six at or below 0.23);
  duplicate finder squares (an option box inside another is one box); the judge sliding repeated rows; option captions
  that repeat (W-3X); flat `category` groups never `multi_category`.

- **Other**: a reader-mode guard on text-layer coverage (a missing ground-truth string sends the page to image mode);
  the corpus probe excluding XFA-only pages; Form 5500's sub-point borders; the class-stage caption pass (7006: 27
  fields); the migration path for unchanged forms has never run on a real form; registry per-form option-group fact;
  naming without Claude and LLM as the loop's repair tier; the finished meaning-arm run and the local-generator
  fixes; `implausible_case_value` rows in `runs/judge_eval/implausible_case_values.csv` (decide later).

## Open taxonomy gaps (no in-place fix yet)

- `repeated_section_ambiguity`, `nonnumeric_in_numeric_field`, `short_shape_on_wide_box`.

- `yn_column`: radio groups keyed by export code that a text-mode reader cannot see; image mode or rendering checked
  states into the page text.

## Low

- Text-layer refusal (OCR / VLM fallback).

- Filled values missing from the text layer on 21-526EZ, MA Form 1, VA 760: image mode handles it; parked.

- `id_part` semantic type defaults to `^\d{1,5}$`; the emitter's `part_by_maxlen` only narrows when the widget carries
  MaxLen, the retype pass also used box length.

- The DeepSeek thinking switch (would need reasoning off or capped before those models can be compared fairly).
