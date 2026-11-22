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

## The detector's 300-box cap (2026-11-14, Andrew: "this places a limitation on the functionality"; "put this on the TO DO")

RF-DETR returns at most 300 boxes a page (`num_queries` / `num_select`), so a page with more fields is never read in
full, and silently: 6 of 2,747 key pages have over 300 fields (`lib__acord_90_ny` p1 394, `bulk__wg_798542896967` p2
426), 43 of 41,076 training pages; on the 3 held-out ones recall is ~81 at precision 99.9 (v2 and three-class), pages
under 300 lose nothing. Fix (prediction only, no retrain, runs on the M1): a page whose boxes above a low score fill the
cap is predicted again as two passes, the whole page each time with the other half painted white (fields keep their
trained size), joined (a box crossing the middle kept by the half holding its centre, overlap merged), split again if a
half still fills it. Trigger on boxes above a low score, not raw entries (the three-class model lists a box once per
type, so 145 pages fill 300 entries). Check on the 6 crowded key pages before / after. Separately, raise the cap at the
next retrain: the COCO weights load only at 300 slots, so train.py would load the rest and start the extra slots fresh.

## Grouping: left out for now (2026-11-20, Andrew: "let's just leave grouping out for now")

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
