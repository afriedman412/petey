# Data leakage in the Petey dataset: summary (2026-11-12)

Details: `docs/RESULTS_LEAKAGE_2026-11-10.md` (the checks), `docs/PLAN_SPLIT_2026-11-10.md` (the split plan),
`petey-dataset/runs/training/by_group_2026-11-10.md` and `inventory_vs_score_2026-11-10.md` (the breakdowns).

## The question

Our form-field detector scored strongly against established baselines. We checked whether that came from test pages
that copy training pages, rather than from skill.

## How the split prevents it

Forms are assigned to train, val or test as whole forms, never page by page. Forms from the same publisher or template
("format groups") always land on the same side, as DocLayNet does, and as the FUNSD and SROIE re-splits did after
template overlap was found in them.

## How we measure it

Every val and test page is compared with every training page by three published measures. Each was calibrated on
fake edited copies of real pages (shifted, shrunk, re-headed, re-compressed) to learn what a copy scores, against what
unrelated forms score:

- **The page image, by SSCD** (Meta's copy-detection model): the main test, at a bar of 0.8. The photo-world bar of
  0.95 misses edited form copies.
- **Wording, by TF-IDF cosine**, at a bar of 0.6: this matters for the small models that read printed words.
- **The field layout, by LTSim** (fields matched by position and kind): catches in-place edits, but is blind to
  shifted copies, which SSCD covers.

A fourth measure, formatting (fonts, rules, colours, margins), is reported for information only: it identifies house
style rather than copies.

The checks use no model's scores. An early approach that judged leakage by whether models scored better on pages close
to training was dropped as circular. The checks are built into a tool (`petey-dataset/scripts/leakage.py`) that runs on
any split and fails if a page crosses a bar.

## What we found

- No scored test page copies a training page. The closest pairs, checked by eye, were generic pages full of empty
  fields.
- One real copy across the split, on pages that aren't scored: a test form also existed as a hand-validated scraped
  copy in training. The cause was a gap in how newly validated scraped forms get a side.
- A k-fold over all forms (517 publishers) confirmed the result is not a lucky split: ours 93.5, ahead of FFDNet-L by
  2.2 (95% interval +1.6 to +2.8), in every domain.
- The detector had been fine-tuned from FFDetr's published weights. Not leakage of our forms, but against our intent
  for licensing reasons; it is being retrained from a plain COCO start.

## What we decided matters

- **Copies across sides matter; resemblance in look or format does not.** Scores did not rise for pages that look like
  training pages.
- **Composition matters more than format.** A page's mix of field types relates to difficulty more than its look does,
  and our lead narrows slightly on pages with unusual field mixes.
- **Publisher concentration matters for reporting.** A test side dominated by a few publishers moved every method's
  score by 1.5 to 2 points. We report publisher-weighted and per-domain scores, and quote the k-fold number.

## Next

- Codify the split as the dataset's backbone: every page of a form on its side, new forms assigned by a copy check.
- Rerun everything on the COCO-start detector.
- Stretch goal: a copy-detection model trained on forms.
