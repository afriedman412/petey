# Data leakage in the Petey dataset: summary (2026-11-13)

Replaces `docs/SUMMARY_LEAKAGE_2026-11-12.md`. New since then: the scraped forms given sides, the bulk scraped pages
added to training, the detector retrained from a COCO start, and what that leaves unchecked.

Details: `docs/RESULTS_LEAKAGE_2026-11-10.md` (the checks), `docs/PLAN_SPLIT_2026-11-10.md` (the split plan),
`docs/RESULTS_TRAINING_DATA_2026-11-09.md` (training set v2, the 2026-11-13 update at the top),
`petey-dataset/runs/training/by_group_2026-11-10.md` and `inventory_vs_score_2026-11-10.md` (the breakdowns).

## The question

Our form-field detector scored strongly against established baselines. We checked whether that came from test pages
that copy training pages, rather than from skill.

## How the split prevents it

Forms are assigned to train, val or test as whole forms, never page by page. Forms from the same publisher or template
("format groups") always land on the same side, as DocLayNet does, and as the FUNSD and SROIE re-splits did after
template overlap was found in them.

A page split was considered and rejected: it adds no data, since every page is already on one side, and it would
measure "a new page of a known form" rather than unseen forms.

The small models that read printed words (typing, signatures, split values) also follow the split. They used to fit on
other pages of test forms; refit on training forms only, they lost about 0.3 points on typing and nothing elsewhere.

**New forms (2026-11-12).** The 297 scraped forms validated by hand were given sides in the split file, grouped by
the website they came from so a site never straddles. 32 joined the side their publisher already had; the rest were
balanced to 70 / 15 / 15 by fields (train 220, val 35, test 42). This closed the one gap the first check found (below).
These forms were placed by publisher and site only, without the copy check.

**Bulk scraped pages (training set v2).** 37,041 scraped pages, labelled by their publishers' own fields, now train
the detector. They never enter val or test. Before they went in, pages were dropped if they matched a val or test page
by wording (cosine 0.6) or field layout (cosine 0.9): 1,413 pages, most caught by layout. Also dropped: 67 pages from
publishers with a val or test form, and 122 from sites now on val or test. This screen uses the cheaper measures, not
the full check below.

## How we measure it

Every val and test page is compared with every training page by three published measures. Each was calibrated on
fake edited copies of real pages (shifted, shrunk, re-headed, re-compressed) to learn what a copy scores, against what
unrelated forms score:

- **The page image, by SSCD** (Meta's copy-detection model): the main test, at a bar of 0.8. The photo-world bar of
  0.95 misses edited form copies; 0.8 catches about 99% of every kind of fake.

- **Wording, by TF-IDF cosine**, at a bar of 0.6: this matters for the small models that read printed words.

- **The field layout, by LTSim** (fields matched by position and kind): catches in-place edits, but is blind to
  shifted copies, which SSCD covers.

A fourth measure, formatting (fonts, rules, colours, margins), is reported for information only: it identifies house
style rather than copies.

The checks use no model's scores. An early approach that judged leakage by whether models scored better on pages close
to training was dropped as circular. The checks are built into a tool (`petey-dataset/scripts/leakage.py`) that runs on
any split and fails if a page crosses a bar.

## What we found

- **No scored test page copies a training page** (runs of 2026-11-10 and 11-11, on the validated forms). Highest
  whole-page SSCD score 0.75, under the 0.8 bar. The closest pairs, checked by eye, were generic pages full of empty
  fields.

- **One real copy across the split, on pages that aren't scored:** a test form,
  [je__opm_sf_2809](http://localhost:5005/#review/je__opm_sf_2809), also existed in training as a hand-validated
  scraped copy, [wild__wg_10ba6030b6f8](http://localhost:5005/#review/wild__wg_10ba6030b6f8). Fixed on 2026-11-12:
  the copy now sits on test with its original.

- **The FFDetr-start result was not a lucky split.** A k-fold over all forms (517 publishers) gave 93.5, ahead of
  FFDNet-L by 2.2 (95% interval +1.6 to +2.8), and ahead in every domain.

- **CommonForms overlap made no difference.** FFDetr's weights were trained on CommonForms, which contains some of our
  pages. The test score was the same with and without those pages.

- **The detector is now retrained from a plain COCO start** (no FFDetr weights, for licensing). On your forms alone it
  scored 91.6 on 430 test pages; with the bulk pages added (training set v2), 93.6. On the 269 test pages every method
  predicted: v2 94.5, FFDNet-L 93.9, GPT 95.9, Gemini 97.4. The lead over FFDNet-L is now 0.6 points on a single
  split, with no interval or k-fold yet.

## What we decided matters

- **Copies across sides matter; resemblance in look or format does not.** Scores did not rise for pages that look like
  training pages.

- **Composition matters more than format.** A page's mix of field types relates to difficulty more than its look does,
  and our lead narrows slightly on pages with unusual field mixes.

- **Publisher concentration matters for reporting.** A test side dominated by a few publishers moved every method's
  score by 1.5 to 2 points. We report publisher-weighted and per-domain scores, and quote the k-fold number.

## Not yet checked

- **The full check has not been run on training set v2.** The last run (2026-11-11) came before the 297 scraped forms
  got sides and before the 37,041 bulk pages joined training. Both were screened by publisher, site, wording and
  layout, but not by SSCD. Copies are common in the bulk pool: 2,452 scraped forms are copies of an earlier one. So the
  93.6 / 94.5 numbers have not passed the same check as the earlier results.

- **No interval or k-fold for the COCO-start detector.** The k-fold above was for the FFDetr-start detector.

- **No outside test set.** A hold-out of a few agencies absent from all training would be stronger evidence than any
  similarity check. The CommonForms test pages are planned as an outside benchmark.

## Next

- Run the leakage tool on training set v2 (the validated forms on the current split plus the bulk pages). Read-only;
  most of the time goes to embedding the new pages.

- Codify the split as the dataset's backbone: a tracked split file, every page of a form on its side, new forms
  assigned by a copy check, key pages built per side (steps 1-3 of the split plan; not built).

- Intervals, publisher weighting and, if the lead over FFDNet-L sits inside its interval, a k-fold on the v2 recipe
  (`docs/PLAN_LOCAL_STAGES_2026-11-13.md`).

- Stretch goal: a copy-detection model trained on forms.
