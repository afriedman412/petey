# Publisher widgets against the saved blueprints (2026-11-23)

Andrew, 2026-11-23: "can we repeat the publisher widget research? and, are you able to see how much I had to manually
correct the fields in the manual forms?" Repeats the 2026-11-12 check (`RESULTS_TRAINING_DATA_2026-11-09.md`, "Are the
publisher labels good enough?") on every structure-checked form, and breaks the differences down into the kinds of
correction and how they are spread.

Scripts and outputs: `/Users/user/Documents/code/petey-dataset/runs/training/label_quality_2026-11-23/`
(`label_quality.py` -> `label_quality.txt`, `per_form.csv`; `distribution.py` -> `distribution.txt`). Numbers below are
from the run of 2026-11-24 (blueprints as saved then).

## Method

- **Publisher boxes** are read straight from each form's PDF as published (`petey_dataset.bulk.widget_boxes`: push
  buttons, specks and stacked duplicates out). The 11-12 run read them from the 11-09 training export, so it saw only
  the 156 bulk forms in it. The scraped forms' `source_pdfs` copies had their widgets taken off, so the originals are
  read from `runs/acquisition/` (wild by checksum list; municipal, publisher and SafeDocs scrapes by tier and file).
- **Saved boxes**: every widget of every field in the structure-checked blueprint.
- **Pages**: those with at least one saved field. Pages a blueprint leaves empty are a form's extra copies (W-2,
  1099-R: one copy modelled), 1,340 publisher boxes, not counted.
- **Matching**, per page, one to one, greedy by IoU: IoU >= 0.9 "kept as published", 0.5-0.9 "moved / resized" (the
  11-12 rule stops here). A second pass pairs what is left at IoU >= 0.2 or a saved box centred inside a publisher
  box: "reshaped" (a checkbox put on its printed square, a line's height changed), so a redrawn box is not counted as
  one deleted and one added. What is still unpaired is "added" (saved, no publisher box) or "deleted" (publisher box,
  no field).
- **Forms**: 2,136 structure-checked; 1,851 have publisher widgets (192 bulk, 1,659 other sections). 285 are flat
  (26,465 fields: 256 bm, 23 fin, 3 fl, 2 mg, 1 lib) and have nothing to compare.

## The repeat (the 11-12 rule: IoU 0.5)

| | forms | publisher boxes that are fields | fields with a publisher box | F1 | forms exactly right |
|---|---|---|---|---|---|
| bulk, 2026-11-12 | 156 | 97.4% | 93.8% | 95.6 | 79 (51%) |
| bulk, now | 192 | 96.1% | 90.5% | 93.2 | 87 (45%) |
| other sections, now | 1,659 | 95.8% | 91.9% | 93.8 | 539 (32%) |
| all, now | 1,851 | 95.8% | 91.8% | 93.8 | 626 (34%) |

Bulk recall is about 3 points lower than on 11-12: more forms, and the fields added since (fresh look, initials).
Publisher boxes miss about 8% of fields; about a third of forms are exactly right.

## What changed, per saved field (all 1,851 forms, 216,404 fields)

| | fields | share |
|---|---|---|
| kept as published (IoU >= 0.9) | 188,417 | 87.1% |
| moved / resized (IoU 0.5-0.9) | 10,318 | 4.8% |
| reshaped (IoU 0.2-0.5, or inside) | 5,445 | 2.5% |
| added (no publisher box) | 12,224 | 5.6% |
| publisher boxes deleted | 3,243 | 1.6% of publisher boxes |
| kind changed (text <-> choice) | 887 | 0.4% of matched |

About 13% of fields were corrected: 7.3% geometry, 5.6% added. Bulk and the other sections are alike, except bulk has
more geometry (10.5% vs 7.1%).

- **Added, by kind**: text 9,461 (77%), signatures / initials 1,416 (12%), choice 1,347 (11%).
- **Added, by how they got in**: Add / remove 8,370 (3.9% of fields); the sweeps Andrew accepted 2,683 (1.2%: line
  1,242, office-use 713, light split 223, parts 209, missing 171, signatures 96, dates 29); 1,171 publisher boxes
  moved past the reshape pass (their old box counts as deleted).
- **Deleted, by kind**: text 2,880 (89%), checkbox 342, radio 21.

What this can't say: who moved a box. Hand moves and the automatic ones (the 2026-11-22 pass that put checkboxes on
their printed squares) look the same. The 285 flat forms started from the finder, and their first drafts were not
kept (git history of the blueprints starts 2026-11-22; review records hold verdicts on names, not box edits), so the
corrections on them cannot be measured.

## How the corrections are spread

A correction here is a saved field moved, reshaped or added (27,987 in all).

| share of a form's fields corrected | forms | share of forms | corrections |
|---|---|---|---|
| none | 554 | 30% | 0 |
| up to 1% | 68 | 4% | 104 |
| 1-5% | 336 | 18% | 1,189 |
| 5-10% | 201 | 11% | 1,705 |
| 10-25% | 321 | 17% | 6,101 |
| 25-50% | 249 | 13% | 10,850 |
| over 50% | 122 | 7% | 8,038 |

Per form: median 4.5%, 75th percentile 20%, 90th 40%. Added fields alone: 45% of forms none, 6% of forms more than a
quarter of their fields.

Not a handful of bad forms: the worst form ([lib__cms855a](http://localhost:5005/#review/lib__cms855a), 346) is 1% of
all corrections, the worst 10 forms 10%, the worst 19 (1%) 16%, the worst 93 (5%) 41%, the worst 185 (10%) 59%, the
worst 370 (20%) 78%. A skew across several hundred forms: a third clean, a middle with a few percent, a broad group at
10-50%.

### By domain (`runs/benchmark/domains.json`)

| domain | forms | fields | moved / reshaped | added | deleted (of publisher boxes) |
|---|---|---|---|---|---|
| no domain tag | 701 | 77,910 | 7.1% | 5.4% | 1.5% |
| tax | 245 | 31,281 | 4.3% | 5.2% | 3.1% |
| permits and licensing | 132 | 14,116 | 8.0% | 7.3% | 1.4% |
| finance | 115 | 12,637 | 10.3% | 6.8% | 1.2% |
| immigration and travel | 47 | 10,694 | 2.3% | 14.4% | 3.3% |
| transport and vehicles | 89 | 9,648 | 5.7% | 5.5% | 0.3% |
| insurance | 52 | 9,267 | 10.8% | 3.2% | 0.5% |
| health | 54 | 7,875 | 14.5% | 1.4% | 0.9% |
| courts and legal | 56 | 7,337 | 15.5% | 4.0% | 1.6% |
| employment | 54 | 6,120 | 4.6% | 2.9% | 0.4% |
| benefits and social services | 48 | 5,867 | 5.0% | 3.3% | 1.6% |
| real estate and mortgage | 53 | 5,631 | 5.2% | 5.5% | 0.8% |
| other | 47 | 5,098 | 8.9% | 6.3% | 0.6% |
| civic and records | 48 | 4,110 | 8.1% | 8.2% | 0.8% |
| energy and environment | 48 | 4,069 | 7.1% | 5.8% | 0.7% |
| education | 46 | 3,025 | 12.7% | 3.6% | 1.3% |
| government contracting | 16 | 1,719 | 2.7% | 3.0% | 1.0% |

Immigration publishers place boxes well but leave fields out (14% added); courts, health and insurance the reverse
(few missing, many boxes off).

### By section

| section | forms | fields | moved / reshaped | added | deleted |
|---|---|---|---|---|---|
| bm | 734 | 81,488 | 8.1% | 6.1% | 0.8% |
| lib | 284 | 47,077 | 4.1% | 5.6% | 2.9% |
| je | 200 | 28,790 | 7.1% | 6.7% | 2.1% |
| nov3 | 140 | 23,503 | 5.6% | 3.7% | 1.2% |
| bulk | 192 | 11,986 | 10.5% | 6.4% | 0.6% |
| fin | 58 | 5,929 | 13.7% | 3.4% | 1.5% |
| wild | 92 | 5,616 | 5.5% | 4.3% | 2.4% |
| mg | 37 | 4,912 | 18.7% | 2.2% | 0.8% |
| safe | 49 | 4,216 | 4.8% | 6.6% | 2.2% |
| fl | 64 | 2,736 | 13.2% | 7.2% | 0.5% |

### The forms with the most changes (moved, reshaped, added, deleted)

- [lib__cms855a](http://localhost:5005/#review/lib__cms855a): 69, 277, 0, 1
- [nov3__pb_fd18e713c47a](http://localhost:5005/#review/nov3__pb_fd18e713c47a): 129, 27, 165, 0
- [bm__sd_2560846](http://localhost:5005/#review/bm__sd_2560846): 0, 21, 284, 9
- [bm__pb_474afba05c55](http://localhost:5005/#review/bm__pb_474afba05c55): 1, 34, 270, 0
- [je__uscourts_b_107](http://localhost:5005/#review/je__uscourts_b_107): 131, 149, 19, 4
- [bm__sd_231704](http://localhost:5005/#review/bm__sd_231704): 16, 23, 257, 0
- [bm__mu_37a8b1076271](http://localhost:5005/#review/bm__mu_37a8b1076271): 50, 11, 108, 107
- [mg__pb_2c1e1c1cad37](http://localhost:5005/#review/mg__pb_2c1e1c1cad37): 11, 251, 14, 0
- [lib__f720](http://localhost:5005/#review/lib__f720): 0, 0, 16, 243
- [mg__pb_632058dfbb1f](http://localhost:5005/#review/mg__pb_632058dfbb1f): 0, 210, 17, 16

## What it means

- The whitepaper outline's "about 6% of fields missing, half of forms not exactly right" is now about 8% missing and
  two thirds of forms not exactly right (on 1,851 forms rather than 156). The outline is not updated yet.
- Publisher labels stay usable for training (precision 96%) and never for testing, as `DATASET_RULES.md` says; its
  figures are the 11-12 ones.
