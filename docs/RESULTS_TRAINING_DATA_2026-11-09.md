# Training data for the field detector: the 2026-11-09 build and the runs since (to 2026-11-14)

The sections below are dated and run oldest first after the summaries; the summaries run newest first. The current
model and its numbers are in the first summary; how each training set was built is in its own section.

## Where it stands, 2026-11-14: the three-class detector, fully offline

- **The current model** is the three-class detector at pass 16 (`rfdetr_3c_both_e30`): RF-DETR medium from COCO
  weights at 1120 px, trained on training set v2 with each box labelled text / choice / hand-written (set `v2_3c`).
  It finds and types its own fields, so with the local signature judge after it nothing calls an API.
- **On the 430 test pages:** fields found **93.4**, boxes found 93.9, typed right 98.1%, signatures 82.2, checkboxes
  94.7. The online pipeline (v2 boxes + type model + judge + Jev) is 93.9 / 87.9 on signatures; Gemini 96.4, GPT 95.2,
  FFDNet-L 93.0, Claude Opus 5 90.0 (all on the 11-06 prompt).
- **The gap to the frontier models is boxes we miss, not joining:** at box level our scores rise 0.5-1 and theirs fall
  3. Of the offline model's 1,549 missed key boxes, 980 have nothing of ours touching them. The bulk data is not the
  cause: it lowers misses on your forms and on the scraped ones.
- **Off our own data (CommonForms, 797 pages not in our training):** three-class 89.4, v2 89.7, FFDNet-L 91.7 (trained
  on CommonForms). The bulk data is worth +4.5 there against +2.0 on our test.
- **More passes on the same data are spent:** 15 to 16 passes gave +0.6 fields and +3 signatures, then flat. What is
  next is in "Next" at the end.

## Update, 2026-11-13: training set v2 (your forms + the bulk data), COCO start

- **The headline:** the COCO-start detector trained on v2 (your validated forms with the 11-12 labels, plus 37,041
  scraped pages) scores **93.6** on the 430 test pages, against **91.6** for the COCO-start model trained on your
  forms alone (same pages, cut picked on val). The gain holds on your original test forms (93.5 vs 91.8), not only on
  the scraped ones (94.1 vs 90.3).
- **Against the others,** on the 269 test pages every method predicted: v2 **94.5**, FFDNet-L 93.9, GPT 95.9, Gemini
  97.4, light 87.5. The COCO start with the bulk data now clears FFDNet-L without FFDetr's weights.
- **Where we still lose:** the hardest fields. On the hardest 10% (by how sure FFDetr and FFDNet-S were) we find 66%,
  GPT 93%, Gemini 91%. Split values (42.6 vs 97-99), captioned parts of a line (70 vs 87-91), narrow fields (81 vs
  92). Details in "Training set v2" below.
- **Typing:** the signature judge + Jev after the typing step takes signatures from 76.5 to 88.6 F1 (details below).

## Overnight summary (for Andrew, morning of 2026-11-10)

- **The headline: resolution.** The ours arm rerun at 1120 px instead of 576 (28 minutes, your 3,670 pages, nothing
  scraped) scores **95.2** on the 270 test pages every method predicted: above FFDNet-L (93.5), under Gemini (96.9).
  Checkbox recall 98.8, boxes under 10 pt 89.6, signatures 93.8. At 576 px a 10 pt checkbox is 5 pixels; the model
  could not see what it was asked to find. Through our structure stages it rebuilds 856 of 1,162 option groups
  exactly, the most of any arm, and types 98% right.
- **At 576 px, both arms:** both 90.3, ours 88.5, light path 87.3. The scraped data helped there (+1.8, all recall),
  but resolution dwarfs it. The next run to settle is both at 1120 px (whether volume still adds on top): about
  12-15 hours on the L40S, your call; a cheaper first look is both at 1120 for 3 epochs, since the 1120 ours run
  peaked at epoch 2.
- **The hybrid works.** Detector boxes through our typing / printed / grouping / split stages: typing stays at 98%,
  grouping and splits follow field recall. FFDNet-L's boxes through our stages give the best structure numbers
  measured so far (fields 93.9, grouped pairs 73.4, splits P 79 / R 64), a ceiling since FFDNet is AGPL.
- **K-fold (added 2026-11-10 evening):** five folds by format group, detector and supplementary models both
  refit per fold: fields found 93.1 mean, sd 0.7; hybrid typed right 97.7. Gemini 95.4 / GPT 94.2 on the same
  pages. The result is not an artefact of the split. Bulk pages at 1120 px for three epochs add nothing (94.1 = 94.1).
- **Costs:** the box ran about 9 hours of L40S (~$17) plus the FFDNet pass; Jev joins for the three hybrids about
  12M tokens. The instance is stopped when the 1120 run's predictions are home; terminating it is your call.
- **Levers, in the order I'd pull them:** more epochs for both; resolution; repaint at 0.1 (signature recall fell
  92 -> 85 from ours to both, the one kind that got worse); FFDNet's uncovered boxes as labels after your sample
  check. Details in the sections below.

Steps 1-4 of `docs/PLAN_TRAINING_RUN_2026-11-09.md`, run on the plan's recommendations (Andrew: "lets do this";
training itself on a remote GPU, not the M1: Andrew, 2026-11-09). Scripts in petey-dataset `runs/training/` (not in
git, like the inventory's): `screen.py` -> `decide.py` -> `export.py` -> `coco.py` -> `spot_check.py`;
`test_pages.py` renders the key's val / test pages; `remote/` holds the GPU box's `train.py`, `predict.py` and the
runbook `REMOTE.md`; `cut_and_score.py` picks the cut on the val side and scores the test side once.
Run from the petey repo with `PYTHONPATH=.:acquisition venv/bin/python <petey-dataset>/runs/training/<script>`.

## Decisions taken (the plan's recommendations unless noted)

1. Split version 2 adopted (70 / 15 / 15 by validated fields; format groups never straddle). Validated scraped forms
   not in the split (141, sections wild / safe) count as train: their publishers were scraped as train.
2. Ignore areas painted white in the training image, not pages dropped.
3. SUPERSEDED the same evening (Andrew's spot check): the signature pass + "bands" around signing labels painted
   beside the line, not on it, and missed typed-underscore lines; a second try, every empty place the fast vector
   readers see, painted slivers along table rules and missed the underscores too. Neither is used. The painting now
   comes from FFDNet-L run over the exported scraped images on the GPU box (remote/ffd_pass.py): its boxes with no
   publisher box under them are painted white there and recorded as ignore areas tagged ffd (remote/paint.py).
   Nothing of FFDNet ships. Validated pages carry no painting at all.
4. Models: RF-DETR medium (the size FFDETR is) from FFDETR's weights, two arms (Andrew, 2026-11-09): ours (the
   control: validated pages only) and both (validated + scraped). No scraped-only arm. FFDNet-S later if wanted.
5. Compute: remote GPU (Andrew). Nothing paid is started without him.
6. Missing signatures on validated forms: a review list, not a fix: `runs/training/signature_review_list.json`
   (536 places on 318 recently validated forms where the pass finds a signature line and no field; 44 forms with 3+).
   The pass's own precision is poor (above), so treat the list as leads.
7. Checkbox snapping: measured on 84 reviewed forms (2,111 option boxes) and SKIPPED: the resizer moves 212 boxes,
   193 of them away from Andrew's saved box (nudges of a point or two), and lands on 15 of his 37 own moves.
   Multi-line splitting: later.
10. The fields the key ignores (unruled stacks, 1,076 on 29 pages) are labels in training (Andrew: that exclusion
    was for programmatic signals; "we are training a model, there's no reason to exclude them now"). The key still
    leaves them out.
8. Pages with no fields: 1 in 4 kept as negatives.
9. Thin boxes (the junk review's 124 two-point boxes on one form): a text box under 4 pt on its smaller side and
   over three times as long is left out of the labels. Not "any box under 4 pt": the validated set has 28 real
   checkboxes that small and the scrape about 440 (Andrew, 2026-11-09: "there are lots of small checkboxes").

## The validated set (ours)

| side  | forms | pages with fields | negatives | boxes   | ignored areas |
|-------|-------|-------------------|-----------|---------|---------------|
| train | 1,181 | 3,446             | 224       | 138,876 | 978           |
| val   | 262   | 734               | 74        | 30,988  |               |

Every page with a field of a validated form (not only key and tuning pages); 66 pages ignored on the review page
left out; 246 test-side forms untouched. A box is one widget (an option group's boxes count one each). 1.0 GB of
JPEGs at 144 dpi.

## The scraped set (wild): the screen

All 19,359 scraped forms read (9 unreadable): 52,338 pages. What each test drops, pages counted once, in the order
the tests run:

| test                  | pages dropped | how it was set                                                        |
|-----------------------|---------------|-----------------------------------------------------------------------|
| near-empty page       | 4,825         | under 30% of the page's empty answer places covered, 8+ uncovered, uncovered at least 40% of the page's boxes |
| leaks val / test      | 1,413         | page matches a val / test page of the split by text (cosine 0.6) or field layout (cosine 0.9) |
| rotated               | 490           | /Rotate set, or most text lines not left to right                     |
| non-English           | 841           | under 8% common English words (40+ words); also catches pages of numbers and broken text layers |
| no fields, left out   | 6,960         | 3 in 4 of the pages with no publisher box                             |
| no fields, kept       | 2,327         | the 1 in 4 kept as negatives                                          |
| **kept with fields**  | **35,482**    | on 18,050 forms, 1,040,290 publisher boxes                            |

Thin text boxes left out of the labels (decision 9): 207 on 51 forms.

**How the near-empty test was set** (Andrew's 2026-11-08 review, 248 reviewed pages): of the 8 pages he added 8 or
more fields to, the test flags 3 (he added 36, 8 and 8 there); it misses pages where the fast readers see few
answer places (a page he added 42 fields to shows 3). Among busy pages he added under 3 fields to, it flags 9%. Weak
but cheap; the first training run will say whether it matters. There is no junk-form test: the one junk form's
removals were all slivers, and text boxes with printed words through them turned out to be mostly captions printed
inside the box (half the good forms have some).

**Duplicates are counted, not dropped** (Andrew: "lets not stress duplicates, or not beyond a cursory look"):
2,452 forms have an earlier copy among the scraped forms (same form posted by several sites: pages matching by
text or layout, half of both forms' pages, similar length). The field-layout match (Andrew: "pages with identical
structure, all boxes in the same place") is what makes the leakage check bite: of the leaky pages, 2,619 matches came
by layout alone against 368 by text alone.

## The scraped set (wild): the export

| what                          | count     |
|-------------------------------|-----------|
| forms                         | 18,018 (one unreadable: a cycle in its page tree) |
| pages with fields             | 35,199    |
| negatives (no fields)         | 2,302     |
| publisher boxes               | 1,031,784 |
| pages with painted areas      | 8,768     |
| signature candidates painted  | 9,884     |
| signing-label bands painted   | 9,597     |

7.6 GB of JPEGs. A box is one widget; the kind (text / checkbox / radio) rides along for later.

## The FFDNet pass (the box, 2026-11-09 late)

FFDNet-L over all 37,506 scraped pages at imgsz 1600 with test-time augment (as the benchmark ran it), about 10
pages a second on the L40S, one hour:

| what                                              | count   |
|---------------------------------------------------|---------|
| FFDNet boxes at score 0.3 or more                 | 984,420 |
| of them with no publisher box under them          | 52,977 (5.4%) |
| pages painted                                     | 12,226 of 37,506 |

5.4% sits between the two earlier measurements of what publishers leave out (3.3% from Andrew's review, about 7%
from the finder run), so the pass is finding the gap it was meant to find. Those 52,977 areas are painted white on the
box's training images and recorded in the labels as ignore areas tagged ffd. They are not labels (FFDNet's precision
is about 92%); making them labels after a sample check is a later call.

## The two arms (`runs/training/v1/coco/<arm>`)

| arm  | trains on                                   | train pages | boxes     | negatives |
|------|---------------------------------------------|-------------|-----------|-----------|
| ours | validated train-side pages (the control)    | 3,670       | 138,876   | 224       |
| both | validated train-side + screened scraped     | 41,171      | 1,170,660 | 2,526     |

Both arms' valid split is the same 808 val-side pages (30,988 boxes); test is the key's 316 test-side pages
(17,188 fields), scored once per model by `cut_and_score.py` after the cut is picked on val. The whole of
`runs/training/v1` is 9.6 GB (images 8.6, key_pages 0.15, the rest symlinks and JSON): the upload.

## Spot check (`runs/training/v1/spot_check/index.html`, 30 pages: 15 scraped, 15 ours)

Checked two by eye before handing over: boxes land on the fields, painted areas on the signature lines (scraped) and
on the key's ignored fields (ours). One finding the plan did not list, on a Hilliard permit page (wild__wg_3b59e196fea0
p2): its office-use block, four printed checkboxes and two blank lines have no publisher widget at all, so they
would train as background. Measured:

- on the kept scraped pages the fast readers see 904,227 empty answer places, 272,866 of them (30%) with no
  publisher box; 68% of pages have at least one, 40% have five or more;
- on Andrew's 248 reviewed pages, 10% of such uncovered places became a field (265 fields added on 7,912 boxes:
  3.3%, 46 of them signatures). So the scrape's labels miss about 3% of the fields on a page, a third of them
  signatures, which the painting covers; painting out every uncovered place would blank nine places to hide one
  missing field, a poor trade. Left as is for the first run; an office-use band (the signature treatment for
  "For Office Use Only" blocks: 11% of kept pages carry that wording) is the next candidate if the run shows the gap.

## Caveats to keep in mind when troubleshooting the training (Andrew, 2026-11-09)

- The val side picks each arm's checkpoint and its cut, and is also the tuning set the light path was fitted on:
  light-path val numbers are not a fair comparison; test numbers are.
- The near-empty page test is weak (3 of 8 heavy-add pages caught); near-empty pages still in the set teach
  unlabelled fields as background.
- Duplicates were not dropped: 2,452 scraped forms have an earlier copy; common templates weigh more.
- Half the scraped pages (SafeDocs) are from the crawl CommonForms was built on: FFDETR's starting weights have seen
  many of them. `cut_and_score.py` also reports the test score without the CommonForms-seen pages.
- The signature painting covers about 60% of the missing signature fields; the rest train as background.
- Thin text boxes (decision 9) are left out: 207 boxes on 51 forms; 9 such boxes exist on validated pages.

## First result: the ours arm (2026-11-10, 00:15 ET)

RF-DETR medium from FFDETR's weights on the 3,670 validated train-side pages: 24 minutes on the L40S, early stopping
took epoch 6 (RF-DETR's own val F1 0.873, mAP50 0.882). Scored with the benchmark scorer, fields found only, the cut
(0.4) picked on the val side, the test side scored once. The published baselines lack prediction files on 34-46 of
the 316 test pages, so the fair table is the 270 pages every method predicted (14,358 key fields):

| method                     | F1       | P     | R     | without the CommonForms-seen pages |
|----------------------------|----------|-------|-------|------------------------------------|
| Gemini                     | 96.9     | 96.9  | 96.9  | 97.3                               |
| FFDNet-L                   | 93.5     | 93.4  | 93.6  | 93.6                               |
| **RF-DETR, ours arm**      | **88.5** | 92.2  | 85.0  | 88.5                               |
| light path                 | 87.3     | 84.3  | 90.7  | 87.4                               |

On all 316 test pages the ours arm scores 88.1 (P 90.9, R 85.4). So: a first fine-tune on 3,670 of Andrew's pages
already edges the hand-built light path, with better precision and worse recall; it is five points under FFDNet-L,
all of it recall (85 vs 94). The both arm (41,171 pages) is the test of whether the scraped data closes that gap.
Predictions: runs/benchmark/predictions/rfdetr_ours (cut 0.4, test pages) and rfdetr_ours_all (val + test, every
box with its score).

## The both arm (2026-11-10, 03:50 ET)

41,171 pages (validated train side + screened scraped pages, FFDNet painting at 0.3): 4.2 hours on the L40S with GPU
augmentation, 15 epochs, no early stop; RF-DETR's own val F1 rose from 0.866 to 0.906 and was still rising at the end
(best mAP50:95 0.642 at epoch 12, against 0.591 for ours). Benchmark score, cut 0.35 picked on val, test scored once:

| 270 shared test pages      | F1       | P     | R     |
|----------------------------|----------|-------|-------|
| Gemini                     | 96.9     | 96.9  | 96.9  |
| FFDNet-L                   | 93.5     | 93.4  | 93.6  |
| **RF-DETR, both arm**      | **90.3** | 91.6  | 89.0  |
| RF-DETR, ours arm          | 88.5     | 92.2  | 85.0  |
| light path                 | 87.3     | 84.3  | 90.7  |

On all 316 test pages: 89.7 (P 90.3, R 89.0); without the CommonForms-seen pages 89.5. **The answer to the plan's
question: the scraped data helps.** Adding it lifts the ours arm by 1.8 points, all of it recall (85.0 -> 89.0), at
a small cost in precision (92.2 -> 91.6). The scraped labels, gaps and all, are worth their volume. The both arm is
3.2 points under FFDNet-L, and its val curve had not flattened at 15 epochs, so more epochs is the cheapest next
lever, resolution the next (below).

### Where the ours arm's recall goes (`runs/training/miss_analysis.py`, the 270 shared test pages)

| key units                   | count  | ours arm | FFDNet-L | light |
|-----------------------------|--------|----------|----------|-------|
| text                        | 10,022 | 85.6     | 93.0     | 90.3  |
| choice                      | 4,126  | 83.2     | 95.6     | 91.6  |
| printed                     | 210    | 92.4     | 82.4     | 90.5  |
| small squares (checkboxes)  | 3,474  | 83.4     | 97.4     | 94.4  |
| under 10 pt tall            | 413    | 65.9     | 86.2     | 77.2  |
| narrow (under 40 pt)        | 1,398  | 79.8     | 86.1     | 82.5  |
| split values (dates etc.)   | 99     | 30.3     | 38.4     | 61.6  |

False positives: ours 1,028 of 13,230 found, FFDNet-L 945 of 14,386, light 2,433 of 15,451. By domain the ours arm
trails FFDNet-L everywhere but real estate and "other"; government contracting is hard for all three (56-58).

With the both arm beside them (same 270 pages): checkboxes 83.4 -> 90.6, under 10 pt tall 65.9 -> 73.4, text
85.6 -> 88.7, narrow 79.8 -> 82.0; printed (signatures) fell 92.4 -> 85.2, the one kind the scraped labels
under-label and the painting at 0.3 only partly covers (lever 1, the repaint at 0.1, and the validated set's own
missing signatures bear on exactly this).

Reading: the gap is small things. Checkboxes and boxes under 10 pt tall are where the ours arm loses most, and RF-DETR
medium sees the page at 576 px square, where a 10 pt checkbox on a letter page is about 5 px; FFDNet looks at 1600 px.
Resolution is the first lever to try, before more data: RF-DETR takes a `resolution` argument (multiples of the patch
grid), at four times the compute for 1120 px. Printed fields (signatures) are the one kind where the ours arm beats
FFDNet, which fits: Andrew's labels have them, CommonForms under-labels them.

### The hybrid: the ours arm's boxes through the light path (`runs/training/hybrid.py`, 00:45 ET)

The detector's boxes typed by the type model, then `flat_light.build(boxes=...)` for printed-by-caption, split
values and option groups (code rules + Jev's joins: 3.8M tokens over the 316 test pages), scored with the full
benchmark report (`runs/training/score_side.py`) on the 270 shared test pages:

| 270 test pages               | **ours 1120 hybrid** | both hybrid | ours hybrid | light path | FFDNet-L hybrid |
|------------------------------|----------------------|-------------|-------------|------------|-----------------|
| fields found F1              | **95.6**             | 90.6        | 88.8        | 87.3       | 93.9            |
| typed right (of those found) | 98.0                 | 97.8        | 97.9        | 98.2       | 98.5            |
| choice F1                    | 95.1                 | 90.1        | 86.1        | 87.6       | 93.3            |
| printed F1                   | 80.7                 | 73.6        | 79.3        | 72.2       | 75.1            |
| grouped pairs F1             | 68.8 (856 of 1,162 exact) | 69.7 (746) | 65.2 (655) | 69.1 (766) | 73.4 (802) |
| splits combined P / R        | 66 / 66              | 67 / 54     | 71 / 54     | 56 / 62    | 79 / 64         |

**Fully local (Jev's joins off, `hybrid.py --no-jev`, 2026-11-10 morning):** the 1120 arm's hybrid with option
groups from the layout rules alone, all 316 test pages: fields found, typing and splits unchanged (94.6 / 97.6 /
69-56); grouped pairs F1 54.9 against 70.2 with Jev's joins (recall 39 vs 57, precision 91 either way; 778 vs 996
of 1,370 groups rebuilt exactly). So the whole pipeline runs with no API call, and Jev's joins buy 15 points of
grouping on top. Finding and typing fields never needed it.

The 1120 px arm through our stages (4.2M Jev tokens): the most groups rebuilt exactly of any arm (856), the best
printed and choice numbers of the RF-DETR arms, splits recall up to 66. Grouped-pair F1 sits at 69 for every arm
including the light path: the grouping stage, not the boxes, is now the limit there.

The both hybrid (4.1M Jev tokens) is level with the light path on grouping and ahead on fields, choice and splits
precision; printed is where it gives ground, as above.

And FFDNet-L's boxes through the same stages (`ffdnet_l_hybrid`, 3.9M Jev tokens), the best structure numbers of
anything measured so far:

| 270 test pages               | FFDNet-L hybrid | light path |
|------------------------------|-----------------|------------|
| fields found F1              | 93.9            | 87.3       |
| typed right                  | 98.5            | 98.2       |
| printed F1                   | 75.1 (from 5.6 raw: our caption typing supplies what CommonForms lacks) | 72.2 |
| grouped pairs F1             | 73.4 (802 of 1,162 groups exact) | 69.1 (766) |
| splits combined P / R        | 79 / 64         | 56 / 62    |

So the plumbing holds: our typing, printed, grouping and split-value stages work on another detector's boxes with no
loss of typing accuracy, and the better the boxes, the better every structure line. (FFDNet-L is AGPL: this hybrid
measures the ceiling, it is not the one Petey ships; the RF-DETR arms are.) Grouping recall follows field recall (a missing checkbox breaks its pair), which is the
same recall gap as above. The hybrid is the shape of the product: a detector for location, our stages for structure.

## The 1120 px run (2026-11-10, 04:25 ET)

The ours arm again, resolution 1120 (RF-DETR medium's grid is 32 px; 576 was the default), batch 4 x accumulation 4,
GPU augmentation. 28 minutes; RF-DETR val mAP50:95 0.666 after epoch 0, best 0.675 at epoch 2, early stop at 7.
Cut 0.4 on val, test once:

| 270 shared test pages      | F1       | P     | R     |
|----------------------------|----------|-------|-------|
| Gemini                     | 96.9     | 96.9  | 96.9  |
| **RF-DETR ours, 1120 px**  | **95.2** | 94.9  | 95.5  |
| FFDNet-L                   | 93.5     | 93.4  | 93.6  |
| RF-DETR both, 576 px       | 90.3     | 91.6  | 89.0  |
| RF-DETR ours, 576 px       | 88.5     | 92.2  | 85.0  |
| light path                 | 87.3     | 84.3  | 90.7  |

All 316 test pages: 94.1 (P 93.0, R 95.3), the same without the CommonForms-seen pages. Recall by size against the
576 px arms: checkboxes 98.8 (both 90.6, ours 83.4), under 10 pt tall 89.6 (73.4, 65.9), narrow 88.0 (82.0, 79.8),
printed 93.8 (85.2, 92.4), split values 41 (32, 30). Weights: runs/training/remote_out/ours_1120/
checkpoint_best_total.pth (the 576 arms' beside it); predictions rfdetr_ours_1120 (cut 0.4) and _all.

**Are the inputs flat?** (Andrew, 2026-11-10: "no publisher data sneaking in?") No metadata reaches the model,
only pixels. But the pages are flattened the benchmark's way: a fillable blank's widget appearances (borders, fills,
the yellow boxes on CA-5) are baked into the image before the widgets are removed, which is what a printed or
flattened PDF looks like. A truly flat blank (no widgets ever) has none of that. Split by the source blank
(`runs/training/page_scores.py`), all 316 test pages:

| source blank          | pages | key fields | ours 1120 F1 | FFDNet-L F1 |
|-----------------------|-------|------------|--------------|-------------|
| flat (no widgets)     | 181   | 9,683      | 92.6         | 93.1 (145 pages) |
| acroform (baked)      | 129   | 6,626      | 96.2         | 94.9        |
| xfa                   | 6     | 396        | 94.7         | 79.6        |

So the baked appearances are worth about 3.6 points to our model, and on truly flat pages FFDNet-L still edges it
(93.1 vs 92.6). The honest number for the hard case, a form with no drawn boxes, is 92.6: still well above the light
path, level with FFDNet-L, under the frontier models. Per page: median F1 0.976, 81% of pages at 0.9 or better, 3%
under 0.7 (FFDNet-L: 0.963, 77%, 6%).

Speed on this M1 (2026-11-10 morning, measured on key pages): 0.79 s a page on the CPU (8 threads), 0.25 s on the
M1's GPU, unoptimised float32; 1120 px square is about 100 dpi for a letter page, so a 150 dpi scan already supplies
more pixels than the model uses.

What it means: a detector Petey can ship (RF-DETR, Apache 2.0), trained in half an hour on the validated pages
alone, now finds fields better than FFDNet-L on our own test. The hybrid's structure numbers for it are below.

## The k-fold (2026-11-10, run on the box while Andrew was away; `runs/training/kfold_eval.py`, results in
`runs/training/kfold_results.txt`)

Five folds over all 1,740 local forms (train, val and test sides together), format groups never straddling a fold
(`coco_folds.py`), the detector trained at 1120 px on four folds and scored on the fifth's key pages (cut 0.4), and
the three supplementary models (type, printed, split) refit per fold on the fold's training forms only and injected
into the hybrid for that fold. So nothing a held-out page is scored with has seen its form or its format group.

| fold | held-out pages | key fields | fields found F1 | P    | R    | hybrid F1 | typed right | grouped F1 | splits R |
|------|----------------|------------|-----------------|------|------|-----------|-------------|------------|----------|
| 0    | 430            | 21,394     | 93.6            | 93.5 | 93.6 | 93.9      | 98.0        | 63.7       | 49.8     |
| 1    | 346            | 18,148     | 91.8            | 92.3 | 91.3 | 92.3      | 97.9        | 86.7       | 57.3     |
| 2    | 414            | 22,376     | 93.9            | 93.3 | 94.4 | 94.3      | 97.4        | 65.5       | 52.0     |
| 3    | 365            | 20,031     | 92.7            | 91.4 | 94.0 | 93.1      | 98.1        | 67.7       | 44.2     |
| 4    | 396            | 20,249     | 93.5            | 92.4 | 94.5 | 93.9      | 97.2        | 71.3       | 39.0     |

Fields found across folds: mean 93.1, sd 0.7, range 91.8 to 93.9; pooled 93.1 over 102,198 key fields. The single
split's test-side number (94.1 on 316 pages) sits at the top of that range, within a point of the mean: no sign that
the split flattered the model. Beside the zero-shot baselines on the held-out pages every method predicted (89,310
key fields pooled over folds):

| method        | fields F1 | typed right | grouped F1 | splits R |
|---------------|-----------|-------------|------------|----------|
| Gemini        | 95.4      | 97.3        | 83.8       | 90.5     |
| GPT           | 94.2      | 96.4        | 84.0       | 90.1     |
| **fold hybrid** | **93.8** | **97.7**   | 71.6       | 48.3     |
| FFDNet-L      | 91.3      | 97.3        | none       | 23.3     |
| light path    | 86.9      | 97.5        | 70.7       | 45.3     |

Reading: finding and typing hold up under the k-fold, GPT-level finding and the best typing in the table, on pages
whose forms and formats were never trained on. Grouping and split values are where the frontier models are far ahead
(84 vs 72 on pairs, 90 vs 48 on splits recall), and that gap is the same with or without the k-fold: it is the stage,
not leakage. Printed (signatures) typed F1 75 pooled, the weakest type.

**Both at 1120 px, three epochs** (the cheap look at volume on top of resolution): val F1 flat at 0.908 / 0.907 /
0.903 across the three epochs; test side 94.1 (P 94.3, R 94.0), the same as the local-only 1120 arm's 94.1. Through
the hybrid 94.5, typed 97.4, grouped 70.0, splits 70 / 49. At 1120 px the bulk pages add nothing measurable in three
epochs; the local pages carry the result.

### The supplementary models refit on the correct data (2026-11-10, 20:48 ET; `runs/training/kfold_results_v2.txt`)

The fold refits above had a leak of their own: the type / printed / split models fit on the tuning-set pages of the
fold's training forms, with the light path's boxes, and the tuning set is other pages of key forms. Andrew's fix is
one population of validated pages for every model, so the refit was rerun on the key pages of each fold's training
forms with the detector's own out-of-fold boxes (`runs/benchmark/det_predictions`; constants in
`runs/training/kfold_models_v2`, hybrids `rfdetr_fold<k>_hybrid_v2`). That is about three times the data a fold:
77,988 boxes over 916 forms against 25,899 over 279. The detector and its boxes are the same as above; only the three
small models changed.

| fold | hybrid F1 | typed right | grouped F1 | splits R |
|------|-----------|-------------|------------|----------|
| 0    | 93.9      | 97.5        | 63.7       | 50.7     |
| 1    | 92.4      | 97.8        | 86.9       | 61.8     |
| 2    | 94.2      | 97.4        | 65.3       | 45.0     |
| 3    | 93.0      | 98.0        | 67.5       | 40.6     |
| 4    | 94.0      | 96.2        | 70.4       | 44.6     |

Pooled on the 89,310 shared fields: 93.8 fields / 97.4 typed / 71.6 grouped / 48.1 splits recall, against the first
refit's 93.8 / 97.7 / 71.6 / 48.3. Typing gave up 0.3, all of it in fold 4 (96.2 against 97.2; the other four folds
moved by 0.2 or less either way). Printed typed F1 74.4 against 75.4, with the balance shifted toward recall (P 69.6,
R 80.0 against 74.2 / 76.6). Grouping and splits unchanged within noise. Reading: the tuning-set leak was worth about
a third of a point on typing and nothing elsewhere; the fold-clean typing still edges Gemini (97.3) and GPT (96.4).
The one-population plan costs nothing on these stages, and the first run's zeros were a write-path failure (the
trainers save to a runs/benchmark folder in the petey repo that the split removed), not a result.

## Training set v2 and the COCO-start run with the bulk data (2026-11-12 / 13)

Andrew, 2026-11-12: "go for it with the full (bulk + validated) data set ... boot up the box and train COCO". The set
is chosen with `TRAINING_SET=v2` (export.py, coco.py, test_pages.py; v1 stays the default and unchanged).

**Your forms** (`v2/labels/ours.jsonl`, a fresh export of the blueprints as of 11-12): train 4,036 pages, val 956.
The scraped forms you validated (bulk, wild, safe: 297 forms) were given sides by the split's rule for new forms
(`runs/training/bulk_screen_2026-11-12/assign_sides.py`): grouped by the host of their source URL, so a site never
straddles; 32 joined the side their publisher already had, the rest went to whichever side was furthest below
70 / 15 / 15 by fields. Train 220, val 35, test 42 forms. Written into `split.json` (backup and a record of each
assignment beside it). The key builder now has a "scraped" set for them: the key went to 2,747 pages.

**The scraped pages** (`bulk_screen_2026-11-12/wild_v2.py`): v1's 37,506 scraped pages, publisher labels, FFDNet's
ignore areas painted at 0.3 (unchanged), minus 67 pages from a publisher that has a val or test form (11 sites,
`publisher_check.py`), 276 pages of scraped forms you validated (your labels come in through your export instead) and
122 pages from sites now on val or test. 37,041 kept. No copy check (Andrew: "it's bulk").

**Are the publisher labels good enough?** On the 156 bulk forms you validated, the publishers' boxes against your
saved versions (`label_quality.py`): 97.4% of their boxes are real fields, 93.8% of real fields have a box (F1 95.6),
79 of 156 forms exactly right. The 6% missing are mostly checkboxes, text fields and signature lines publishers made
no widget for; a few forms carry most of the disagreement (`bulk__wg_86d2b60b89cd`: the whole form offset). Tagging
the gaps with FFDNet-L's boxes was measured and barely helps (`ffd_tagging.py`): F1 95.5-95.8 at any cut, about half
the added boxes at the middle cuts are junk; so the run keeps v1's painting.

Repeated 2026-11-23 on every structure-checked form with publisher widgets, the boxes read from the PDFs
(`RESULTS_PUBLISHER_WIDGETS_2026-11-23.md`): bulk now 96.1% / 90.5% on 192 forms, 87 exactly right; all 1,851 forms
95.8% / 91.8%, a third exactly right; 13% of saved fields needed a box moved, reshaped or added.

**The run:** both arm, 41,076 images and 1.17 M boxes, COCO RF-DETR medium at 1120 px, coco_1120's settings (L4:
batch 2 x accum 8, kornia), 15 epochs, 65 min an epoch, 16.5 h on a g6.xlarge (no g6e capacity), about $15.
`runs/training/remote/v2_both.sh`. Val F1 0.867 after epoch 0, best 0.910 at epoch 13, flat after.

| test (cut 0.4, picked on val) | pages | v2 (with bulk) | COCO start, your forms only |
|---|---|---|---|
| all | 430 | **93.6** (P 93.3 R 93.8) | 91.6 (P 91.7 R 91.5) |
| your original test forms | 368 | **93.5** | 91.8 |
| the scraped forms you validated | 62 | **94.1** | 90.3 |

On the 269 test pages every method predicted (fields found): v2 94.5, FFDNet-L 93.9, previous COCO start 92.6, GPT
95.9, Gemini 97.4, light 87.5. (FFDetr-start ours@1120 was 95.2 on the old key; labels have changed since.)

### Hard fields on the v2 model (`runs/hard_fields_2026-11-13`, recall only, the 269 shared test pages)

| recall % | fields | v2 | previous COCO | FFDNet-L | GPT | Gemini |
|---|---|---|---|---|---|---|
| all | 14,288 | 94.6 | 92.3 | 94.2 | 96.4 | 97.6 |
| easiest half | 7,144 | 99.5 | 98.7 | 99.7 | 97.0 | 99.2 |
| hardest 10% | 1,428 | 65.9 | 61.3 | 69.1 | 92.8 | 91.3 |
| neither outside detector saw it | 329 | 28.9 | 28.9 | 34.3 | 80.5 | 79.6 |
| split values | 101 | 42.6 | 37.6 | 39.6 | 97.0 | 99.0 |
| captioned parts of a line | 67 | 70.1 | 29.9 | 55.2 | 91.0 | 86.6 |
| narrow (under 40 pt) | 1,376 | 80.9 | 81.5 | 87.1 | 92.5 | 91.1 |

The hardest fields are mostly original fields (865 of the hardest 1,428), not the ones added in sweeps (office-use
fields: 97% found). The pattern: we draw one box where the key has several pieces, and miss small narrow boxes; the
frontier models read the captions and cut where a person would. The bulk data helped the middle bands (about +5) and
the captioned parts (30 to 70) but not the fields neither detector saw. Not comparable with the 11-10 analysis (the
k-fold's pages then, 269 test pages now; difficulty is relative to the set). These are recall only; Gemini and GPT
also have the higher precision on these pages, so their lead is not bought with extra boxes.

### Typing with cleaner labels, and the signature judge (`runs/training/typing_2026-11-12`)

The typing models (type, printed, split) refit on the train side's key pages with the old labels and with the 11-12
labels (same recipe, same detector boxes, the COCO-start model's): within noise of each other (signatures 75.9 vs
76.5). The signature judge + Jev as a step after typing (`runs/signature_judge_2026-11-11/sig_step.py`): signatures
76.5 to **88.6** F1 (P 73 to 90, R 80 to 87), typed right 97.6 to 98.0, Jev on 352 boxes for $0.05 over 315 pages. On
the 269 shared pages: ours + the step 90.2, FFDNet-L with our typing 74.9, Gemini 68.2, GPT 57.6; but Gemini and GPT
were sent the 11-02 prompt, which counted printed names as hand-written, so their signature numbers are not a fair
comparison until they are rerun on the 11-06 prompt.

### Next, as of 2026-11-13 (current list at the end)

1. Cut detector boxes along their captions (the light path's line-split and part rules on the detector's boxes), judged
   on F1: aimed at split values and captioned parts.
2. A 1344 px run for the narrow and small boxes.
3. The signature step into the typing code for real (a branch, tests).

## The three-class run, the box-level score, CommonForms (2026-11-14)

### The three-class training set (`v2_3c`, 2026-11-13)

Andrew, 11-13: "retrain the whole model with typing included in the data." Same pages and boxes as v2; each box now
carries one of three classes: text, choice, hand-written (signatures). Your forms bring their own types. The scraped
forms needed signatures added, since publishers almost never mark a signature line as one:

- the signature judge (`runs/signature_judge_2026-11-11`) scored all 740,354 scraped text boxes locally, and Jev
  checked the 26,044 it was unsure of, on the box ($3.65; `three_class/jev_box.py`): **16,532 scraped signatures**,
  merged into the labels by `three_class/merge_3c.py`;

- checked before training (Andrew asked; `three_class/verify.txt`): on your validated bulk forms 126 signatures marked,
  120 right (95.2% precise), 120 of 136 found (88.2%), where all 136 would have been labelled text before; on a sheet
  of 150 unseen scraped pages (`three_class/sheet/`) you judged its 72 signature calls 97% right.

The run (`remote/three_class_run.sh`): COCO RF-DETR medium, 1120 px, batch 2 x accum 8, 15 passes, about 17 h on the
L4 (~$17). Val F1 still rising at pass 15, hence the follow-on below.

**Bug: class numbers.** The detector numbers its classes 0, 1, 2; the prediction script assumed 1, 2, 3, so the first
three-class predictions (`rfdetr_3c_both`, `rfdetr_3c_both_cf`) have the wrong types (the boxes are right). Fixed in
`remote/predict.py`; the 15-pass checkpoint was predicted again as `rfdetr_3c_e15` (+ `_cf`), which is what the tables
below use. Lesson: check class numbers against a page's known answers.

At 15 passes, beside the online pipeline: typed right 97.9% vs 98.0%, checkboxes 93.8 vs 93.2; signatures 61.3 from
the detector alone, 79.1 with the local judge after it (the judge overrides), 77.7 if either says signature.

### The three-class detector carried past 15 passes

Andrew, 11-13: "go beyond 15 passes if the score keeps going up". `remote/three_class_more.sh` resumed the run to 30
passes; RF-DETR's early stopping watches mAP, not F1, so it stopped after pass 21 (mAP best at pass 16, five passes
without a gain; val F1 0.847 at 16, 0.848 at 21, flat). The kept model is pass 16's (`rfdetr_3c_both_e30`, files in
`runs/training/remote_out/3c_e30/`). About 8 h more on the L4. Test side, 430 pages, cut 0.4 picked on val:

| 430 test pages | fields found | boxes found | typed right | signatures F1 | checkboxes F1 |
|---|---|---|---|---|---|
| three-class, pass 16, + local signature judge (fully offline) | **93.4** | 93.9 | 98.1% | **82.2** | 94.7 |
| three-class, 15 passes, + local signature judge | 92.8 | - | 98.3% | 79.1 | 93.8 |
| v2 boxes + type model + judge + Jev (online) | 93.9 | 94.5 | 98.0% | 87.9 | - |
| Gemini (11-06 prompt) | 96.4 | 93.0 | 98.9% | 89.8 | - |
| GPT (11-06 prompt) | 95.2 | 92.2 | 98.3% | 88.3 | - |
| FFDNet-L | 93.0 | 94.0 | 97.2% | 4.2 | - |
| Claude Opus 5 (11-06 prompt) | 90.0 | 87.0 | 98.4% | 73.2 | - |

The extra passes gave +0.6 on fields and +3 on signatures; more passes on the same data will not close the gap.

### The box-level score (now in the scorer: "boxes found")

Andrew, 11-14: "let's encode this as part of the regular scoring". Every field scored on its own, groups ignored on both
sides (`BENCHMARK_SCORING.md`). It was meant to show how much of our gap is split values we find but do not join. Very
little: our scores rise only 0.5-1 at box level. The frontier models fall 3 points instead, because they cut single
key boxes into joined pieces (Gemini 222 boxes into 1,583 pieces, GPT 187), which fields found joins back. At box level
Gemini finds 97.0% of the key's boxes at 89.3% precision; v2 93.5% at 95.4%. **The gap is boxes we miss, not joining.**

### Where the misses are (`runs/training/miss_kinds.py`, box level, 430 test pages)

| | key boxes missed | of them: nothing of ours touches it | near miss (wrong size / place) | extra boxes |
|---|---|---|---|---|
| three-class offline | 1,549 (7.0%) | 980 | 569 | 1,108 (526 touch nothing) |
| v2 boxes alone | 1,429 (6.5%) | 973 | 456 | 991 (550 touch nothing) |
| your forms only (COCO start, no bulk) | 1,862 (8.4%) | 1,261 | 601 | 1,248 (743 touch nothing) |

- Fields missed entirely are 37% of all the offline model's errors (misses plus extra boxes) and 63% of its misses;
  mostly text (734), then checkboxes (219), signatures (27).
- **The bulk data is not the problem** (Andrew: "I wonder if the bulk fields are the problem"): v2 misses fewer boxes
  than the model trained on your forms alone, on your forms (1,287 vs 1,588) and on the scraped ones (142 vs 274).
  Box by box on your forms, v2 misses 399 the forms-only model finds, and finds 700 it misses; 888 both miss. The
  scraped test pages are no worse than yours (6.0% missed vs 6.5%).
- The earlier origins check (269 pages, `runs/hard_fields_2026-11-13/origins.txt`) found the hard fields mostly
  original, not sweep-added.

### CommonForms (`runs/training/cf_score.py`; plan C1)

The 1,000 English CommonForms test pages, each detector at the cut picked on our val side, FFDNet-L as published.
**203 of the 1,000 CommonForms test files are among v2's scraped training forms** (the same SafeDocs crawl), so the
fair numbers are on the other 797:

| CommonForms | 797 unseen | all 1,000 | signatures F1 (797) |
|---|---|---|---|
| FFDNet-L (trained on CommonForms) | **91.7** | 92.6 | 6.9 |
| v2 (with bulk) | 89.7 | 90.6 | - |
| three-class, pass 16 | 89.4 | 90.5 | 46.6 |
| three-class, 15 passes | 88.7 | 89.8 | 46.3 |
| COCO start, your forms only | 85.2 | 86.4 | - |

The overlap barely flatters us: the 203 are easier for every model, the forms-only model too (90.6 on them), and the gap
to FFDNet-L is about the same on both (2.0 unseen, 1.7 seen). The bulk data is worth +4.5 outside our benchmark (+2.0
inside). FFDNet-L leads by 2 on its home data; we lead it by 0.6 on ours.

## Levers held back for later (Andrew, 2026-11-09: "lets just see how it performs as is")

1. Paint at FFDNet score 0.1 instead of 0.3: 93,584 painted areas instead of 52,977; catches the signature lines and
   cells the 0.3 cut leaves (Greene County's signature lines at 0.28 / 0.24, CA-5's cell 26 at 0.12, its date cell at
   0.22). One wide underscore line (wild__wp_7190733 p3) is absent at any score. Repaint is ten minutes on the box
   (remote/paint.py --cut 0.1 reruns in place).
2. FFDNet's uncovered boxes as labels, not paint, after Andrew checks a sample of about 100 at 0.3 or above.
3. The near-empty page test (weak: 3 of 8 heavy-add pages) and the pages it still lets through.
4. Duplicates (2,452 forms with an earlier copy): drop or down-weight.
5. Checkbox resizer (measured, skipped: see decision 7).
6. Office-use blocks and glyph radios where even FFDNet is silent: a separate pass or hand review.
7. The validated set's own missing signatures (decision 6 list). Done 11-11 / 12: the signature labels were cleaned
   across the library from your review sheets (354 added, 106 removed on split-v2 forms); v2 carries them.

## Next, as of 2026-11-09 (all done)

1. Training started 2026-11-09 ~23:20 ET on the box: ours first, both right after (W&B project petey-detector).
2. The GPU box (`runs/training/remote/REMOTE.md`): the runs above; predict on key_pages; bring predictions home; `cut_and_score.py`.
3. The hybrid (step 1 of the 2026-11-08 plan): each detector's boxes through the light path's typing / grouping /
   splits / printed for the full structure score.

## Next, as of 2026-11-14

1. **Grouping without Jev**, now the biggest gap (checkbox groups 59.7 online against Gemini / GPT 92-93): a "part of
   a group" class on the detector, then attaching the boxes the rules leave alone (`TODO.md`, 11-14 entry;
   `PLAN_LOCAL_STAGES` B). The three-class model has not yet been through the grouping and split stages.

2. **The fields we miss entirely** (980 of the offline model's 1,549 misses): a 1344 px run for the narrow and small
   boxes; cutting detector boxes along their captions for split values and captioned parts.

3. **The 300-box cap:** RF-DETR returns at most 300 boxes a page; 6 key pages have more (recall ~81 on the 3 held-out
   ones). Fix at prediction time, no retrain (`TODO.md`, 11-14 entry).

4. **For the whitepaper:** a k-fold on v2, intervals, publisher weighting (`PLAN_LOCAL_STAGES` C2 / C3); the group
   class and a raised box cap can ride on that retrain.

5. **Andrew's calls:** whether the published pipeline is offline only (judge alone) or offers Jev as an option; when to
   retrain with new labels.

## The manual-only k-fold, the misses, and the first runs from a dataset build (2026-11-22 / 23)

All scores are fields found F1 with the current scorer (open lines height-free since 11-20), cut picked on val.

### The k-fold, k = 5, manual only (`runs/training/kfold_v2_eval.py`, results in `kfold_v2_results.txt`)

Decided first (Andrew, 2026-11-22; `DATASET_RULES.md`, Splits): the k-fold trains on manual forms only (the same recipe
as the main model, only the data differs); the official one is k = 7 with the test side as fold 0, so that fold lines
up page for page with the main model; more data means repeating with a new seed, not more folds. This first look was
k = 5 over every manual form (the test side included, exported for it), format groups of split v2 kept whole, the
11-21 "none" pilot recipe (COCO start, 1120 px, 15 passes, no damage), five L4 boxes side by side (about 2.1 h each).
Labels: the 11-12 export for older forms, current blueprints for newer ones; scored against the old two-page key.

| fold | 0 | 1 | 2 | 3 | 4 | mean (sd) | pooled | 95% interval (format groups resampled) |
|---|---|---|---|---|---|---|---|---|
| F1 | 85.5 | 90.7 | 87.5 | 88.2 | 89.7 | 88.3 (2.0) | 88.3 | 87.0 - 89.4 |

Held-out forms by side: train 88.4, val 86.9, test 89.3: the test side is not unusually easy or hard. The spread (sd 2.0
against 0.7 on 11-10) holds the scorer change, more forms, and run noise (the two "none" pilot seeds were 1.3 apart).

### Where the misses are (2,731 held-out pages, the scorer's own matching)

- 39% of misses are boxes the model drew but scored under the cut; a separate cut for line-shaped boxes did not help
  (pooled 88.3 either way): near the cut, as many boxes are wrong as right.
- About 40% are the key and the model drawing the same field differently: checkbox boxes the publisher's widget size
  rather than the printed box (both ways: the California courts' 9 pt widgets in 18 x 9 pt boxes, oversized squares
  round printed circles); values in parts both ways (NJ-1040's digit cells and IRS cents boxes split in the key, an
  SSN in one key box drawn in three parts by the model); captions inside table cells.
- 17% are real misses: fields with no printed line or box, checkboxes under 8 pt, and 901 misses on seven pages over
  the 300-box cap.
- Decided from it (Andrew, `DATASET_RULES.md`): a checkbox is its printed box; dollars and cents are one field; dates
  and SSNs stay in parts, joined by text grouping; a table-cell field is the whole cell, caption included.

### The checkbox fix

The review page's "rightsize checkboxes" (`petey_review/form_tools.py`) accepted printed outlines up to 1.4 : 1, so it
never snapped the courts' wide boxes; now 2.2 : 1 (the table-cell guard keeps cells out; a test added). Run over the
library: 13,043 boxes on 928 forms (3,429 on 316 forms in the key); samples checked by Andrew; 912 working copies saved,
committed with the key rebuilt by side (petey-dataset f44fe993, f3b20fb1). An earlier sweep of mine was taken back: it
moved drop-shadow checkboxes 1 pt onto their shadows (bm__sd_1516712).

### Manual only, from build f3b20fb1 (`runs/training/build_eval.py`, `build_results.txt`)

The first run from a dataset build: the `ours` arm (4,332 train-side images, 163,309 boxes), the k-fold recipe, two
seeds on two boxes (2.0 h each). Scored on the full test side of the key by side (1,067 pages, every page of each
test form, 33,282 fields):

| method | F1 | P | R |
|---|---|---|---|
| Gemini (gemini-4-argon, the 11-16 prompt; $25.37 batch) | 93.3 | 92.9 | 93.7 |
| FFDNet-L (cut 0.3) | 90.1 | 89.8 | 90.5 |
| ours, manual only, seed 1 (cut 0.50) | 89.1 | 90.2 | 88.0 |
| ours, manual only, seed 2 (cut 0.55) | 88.8 | 91.2 | 86.5 |

Seeds 0.3 apart. On the 405 test pages in both the old and the new key, scored against the new key: these two 90.0 /
89.4, the 11-22 k-fold models 90.4, v2 (bulk + manual, 11-13) 91.4: the cleaner checkboxes did not move the
manual-only score; bulk is worth about 1.7, all of it recall (91.4 against about 87.7). Of the new model's misses on the
pages v2 also predicted, v2 found 42%, two thirds of them boxes the new model had drawn under its cut: bulk mostly
makes the model surer of boxes it half sees.

Misses of the new model (full test side): 45% under the cut; 32 test pages with 8 or more found boxes where the key has
nothing (593 boxes; on the pages looked at, mostly fields the key lacks: bulk__wp_6118033's checkbox list,
bm__sd_5180441's lines; je__opm_sf_2809's printed-answer cells are the model's mistake); adjacent fields on one line
merged (City / State / ZIP); dense grids of light grey boxes; "Yes" / "No" printed as words to circle. Checkbox size
problems among the misses fell (model box bigger than the key's: 13% to 10% of misses, checkboxes' share 54% to 32%).

### Bulk + manual, from build 89386fa0

The build's bulk half, built on the box (`PLAN_DATASET_BUILD_2026-11-22.md`, step 4): the `both` arm, 40,254 images and
1.15 M boxes, bulk pages painted (FFDNet's leftover boxes), one class, the same recipe and val side as the manual-only
run (15 passes, no damage). Full test side, 1,067 pages:

| method | test F1 | P | R | val F1 |
|---|---|---|---|---|
| bulk + manual (cut 0.45) | 89.4 | 88.9 | 89.9 | 89.2 |
| manual only, seed 1 | 89.1 | 90.2 | 88.0 | 87.2 |
| manual only, seed 2 | 88.8 | 91.2 | 86.5 | 86.7 |

Bulk adds about 2 on val but only 0.3-0.6 on test: recall up 2-3, precision down 1-2. Still under FFDNet-L (90.1) and
Gemini (93.3) on the same pages. This run is single-class and painted; the next full train (three classes, no
painting, signature fields added, damage; `PLAN_NEXT_TRAIN_2026-11-23.md`) is the one for the write-up.

### Painting on or off (2026-11-24)

Andrew, 2026-11-23: "ambiguity in the training data is normal, painting is adding to the problem"; tested "in a way
that doesn't involve the 17-hour training run". FFDNet's boxes with no publisher box under them had been painted white
on bulk pages (52,434 areas on 12,053 of 37,041 pages, 4.9% of bulk fields). Two arms differing only in the bulk
image: the 4,332 manual train pages plus the same 3,832 bulk forms (8,003 pages; 2,600 of them painted, 10,979 areas),
the unpainted pages rendered by the same build code and checked box for box against the painted rows. 89386fa0's
recipe cut to 6 passes, seed 1, one class, on petey-probe (A10G, about 2.3 h an arm). Full test side, cut on val (0.45
both); `petey-dataset/runs/training/paint_test_2026-11-23/`:

| arm | test F1 | P | R | text R | choice R | printed R (622) |
|---|---|---|---|---|---|---|
| painted | 88.5 | 89.3 | 87.7 | 86.1 | 91.6 | 87.8 |
| unpainted | 88.5 | 88.6 | 88.3 | 86.6 | 92.4 | 91.0 |

A wash on F1 (seeds differ by about 0.3-0.6); unpainted trades 0.7 of precision for 0.6 of recall, recall up for
every kind, signatures most (+3.2, about 20 fields, one seed). The fear behind painting (unboxed fields training as
background and costing recall) did not show. Painting is out of the build (petey-dataset 77c343e1).

### Resolution: 1344 and 1568 px (2026-11-23 / 24)

Andrew, 2026-11-23: "a manual-only experiment to evaluate training at an even higher resolution than we are currently
using". The manual-only runs above repeated with only the resolution changed: build f3b20fb1, the `ours` arm, the same
recipe (COCO start, 15 passes, no damage, batch 2 x 8), one class, seeds 1 and 2, each model predicting at its own
resolution, on a box launched for it (`petey-res`, L4; the build copied from petey-train and checked against the home
copy). Full test side, 1,067 pages, cut on val; `petey-dataset/runs/training/res_results.txt`:

| resolution | test F1, s1 / s2 | mean | P (mean) | R (mean) | val F1 (mean) | training |
|---|---|---|---|---|---|---|
| 1120 (the recipe) | 89.1 / 88.8 | 89.0 | 90.7 | 87.2 | 87.0 | 2.0 h |
| 1344 | 88.8 / 89.0 | 88.9 | 90.3 | 87.6 | 87.5 | 2.8 h |
| 1568 | 89.1 / 89.6 | 89.4 | 90.3 | 88.4 | 88.0 | 4.0 h |

1344 is level. 1568 is perhaps half a point up on test and one on val, nearly all recall; both of its seeds beat both
1120 seeds on val, but on test only one does, and rerun noise has been as large as 1.3, so the gain is not proven. It
costs twice the training time and slower prediction. Nothing like 576 -> 1120 (88.5 -> 95.2 on the old key). The pages
are 144 dpi (1224 x 1584 for letter), so 1568 is about their full height: going past it means a build rendered at a
higher dpi. Four runs, about $10.

## Next, as of 2026-11-23

1. ~~Score the bulk + manual run against the manual-only seeds and FFDNet-L~~ DONE 2026-11-24 (above: +0.5 on test).
2. The key gaps the model points at: a list of pages with many found boxes the key lacks, drawn from every side with
   the k-fold's out-of-fold predictions (not the test side alone, which would favour the model).
3. The official k-fold: k = 7, the test side as fold 0, from a build.
4. The levers (`TODO.md`): painting on / off (DONE 2026-11-24, dropped), resolution (DONE 2026-11-24, 1568 maybe +0.5); the 300-box cap at prediction time; a re-check of boxes near
   the cut.
