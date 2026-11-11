# Leakage check: are any test pages copies of training pages? (2026-11-10)

**Answer: no.** Three independent methods find no val or test page that copies a page the detector trained on: one
reads the wording, one looks at the page image, one compares the fields. Each was calibrated on fake revisions, so
we know what a copy scores. None of the three uses any detector's scores. The pairs that came closest were checked by
eye (Andrew) and are generic pages, not copies.

Scripts and outputs: `petey-dataset/runs/inventory/formats/v2/layout_sim_2026-11-10/` (not in git).

## The question

The 1120 px detector scored 95.2 fields-found F1 on the 270 test pages every method predicted. It beat FFDNet-L (93.5),
which raised a fair worry: did it score well because some test pages are near-copies of pages it trained on?

The split it was scored on is split v2 (`runs/inventory/formats/v2/split.json`). Publishers and templates ("format
groups") never cross sides, which is the practice in the document-AI literature (DocLayNet splits on document
boundaries; the FUNSD and SROIE re-splits keep each template on one side). The check below tests whether that worked
page by page.

- **Training pages:** the 3,670 pages the detector trained on (`runs/training/v1/coco/ours/train`).
- **Checked pages:** the 316 test-side key pages and the 808 val-side pages.

## Method 1: wording (TF-IDF cosine)

Each page becomes its set of printed words, rare words weighted up. Two pages score from 0 (no shared words) to 1
(same words). This is the measure the inventory and the scraped-page screen already used, at a bar of 0.6, which was
set by eye.

- **Closest test page to any training page: 0.53**, under the bar.
- 218 of 270 test pages share almost no wording with any training page (under 0.2).

Wording matters for the small models that read printed words (typing, signatures, split values). It is only a proxy
for the detector, which sees pixels.

## Method 2: the page image (SSCD)

SSCD (Pizzi et al., CVPR 2022) is a model built to tell whether one image is a copy of another after crops, shifts
and re-compression. It is the standard tool for removing test-set copies from image training data (FineVision used it
at a cosine bar of 0.95). This mirrors the best-known document leakage audit, Larson et al. 2023 on RVL-CDIP: embed
every page, take each test page's closest training page, and have a person sort the closest pairs into duplicate /
same template / different. That audit found about a third of RVL-CDIP's test set had a duplicate or same-template
page in training.

We ran SSCD on the detector's own JPEGs, for whole pages and for five overlapping horizontal strips. The strips are
there so that a page identical except for a different logo or header still matches; strips with under 0.5% ink are
skipped, since blank strips match each other perfectly.

**Calibration: what a copy scores.** Each test page was altered four ways and scored against its original:

| Fake revision | Whole page, typical | Whole page, lowest 1% | Strips, typical |
|---|---|---|---|
| Re-compressed (JPEG 30) | 0.997 | 0.96 | 0.99 |
| Different header block | 0.95 | 0.86 | 1.00 |
| Shrunk to 92% | 0.91 | 0.85 | 0.90 |
| Shifted down 4% | 0.91 | 0.82 | 0.90 |

Unrelated forms typically score 0.50 against their nearest neighbour; the closest 1% reach 0.86. The photo
literature's 0.95 bar would miss most altered form copies. On forms the line falls around **0.8**: almost every
fake clears it and few unrelated pages do.

**Result.**

- **Whole page:** the closest test page to any training page is **0.72**, the closest val page **0.75**. None
  reaches 0.8.
- **Strips:** five pairs scored 0.82 to 0.94. All five score low as whole pages (0.65 to 0.73), meaning part of the
  page matches and the rest doesn't. Andrew checked each: all are **generic pages**, a full page of empty text fields
  in a grid or in paragraphs, plus one half-blank page against one big unstructured text field. None is a copy.

| Val / test page | Closest training page | Strips | Whole |
|---|---|---|---|
| [bm__mu_17ff98c6ef26 p3](http://localhost:5005/#review/bm__mu_17ff98c6ef26/p3) (val) | [wild__wg_10cdcf37d700 p6](http://localhost:5005/#review/wild__wg_10cdcf37d700/p6) | 0.94 | 0.73 |
| [bm__pb_441bd235b26a p4](http://localhost:5005/#review/bm__pb_441bd235b26a/p4) (test) | [bm__sd_4986171 p2](http://localhost:5005/#review/bm__sd_4986171/p2) | 0.93 | 0.70 |
| [lib__va_21_10210 p2](http://localhost:5005/#review/lib__va_21_10210/p2) (val) | [je__pre_participation_medical_packet p3](http://localhost:5005/#review/je__pre_participation_medical_packet/p3) | 0.93 | 0.68 |
| [nov3__pb_fd18e713c47a p14](http://localhost:5005/#review/nov3__pb_fd18e713c47a/p14) (test) | [bm__pb_18b66bea5f54 p5](http://localhost:5005/#review/bm__pb_18b66bea5f54/p5) | 0.90 | 0.69 |
| [fin__pb_8991ff49ea9d p2](http://localhost:5005/#review/fin__pb_8991ff49ea9d/p2) (test) | [bm__pb_18b66bea5f54 p5](http://localhost:5005/#review/bm__pb_18b66bea5f54/p5) | 0.82 | 0.65 |

So strips false-alarm on generic pages (up to 0.94); whole page at 0.8 is the reliable test.

## Method 3: the fields (LTSim)

LTSim (Otani et al. 2024) is the current recommended measure of how alike two layouts are. Each page is a set of
elements; here, our validated fields, each a box plus a label (kind and drawing: underline, drawn box, table cell,
font-glyph checkbox and so on, from the style pass). Fields are matched by optimal transport on position (generalised
IoU) and label, as published; the score runs from about 0.37 (nothing alike) to 1.0 (identical). Every val and test
page was compared with every training page (3.2 million comparisons, 4 minutes on the M1), after a shortlist proved to
miss matches.

**Calibration.**

| Fake revision | Typical | Lowest 1% |
|---|---|---|
| Header fields removed | 1.00 | 0.88 |
| Row inserted mid-page | 0.87 | 0.83 |
| 30% of fields redrawn | 0.86 | 0.79 |
| Shrunk to 92% | 0.78 | 0.69 |
| Shifted down 4% | 0.76 | 0.70 |

Unrelated forms typically score 0.64 against their nearest neighbour; the closest 1% reach 0.83. LTSim catches
in-place edits but is **blind to shifted or rescaled copies**, which fall into the unrelated range. SSCD covers exactly
that gap (shifted fakes score 0.82 or more there).

**Result:** the closest test page to any training page is **0.80**, the closest val page **0.80**. No in-place copy
exists (those would score 0.83 or more), and the closest pairs are again different publishers' similar-looking pages.

## Method 4, information only: formatting (added 2026-11-11)

Andrew asked to quantify page similarity by formatting. Each page's house style is read from the blank page alone (no
fields, no widget metadata, no model): typography (share of characters by font family, size to half a point, bold or
italic), rules (share of drawn rule length by width, direction, dashed), palette (text and stroke colour, shaded
fills) and geometry (paper, the four text margins, text and rule density); formatting = 0.45 typography + 0.25 rules
+ 0.10 palette + 0.20 geometry, 0 to 1. It is reported by the leakage tool beside the three measures with no bar: it
is a style measure, not a copy test, and how the four measures combine is still open.

What pairs score (percentiles 10 / 50 / 90, all 4,994 pages): sibling pages of one form 0.57 / 0.93 / 0.99; other
forms of the same format group 0.30 / 0.84 / 0.99; unrelated forms 0.23 / 0.33 / 0.51. Typography does nearly all
the separating (unrelated pairs 0.00 at the median); palette and geometry are near-uninformative.

What it shows (the exploration, `petey-dataset/runs/leakage/formatting_2026-11-11/report.md`):

- A distinct axis: rank correlation of a val / test page's closest-training-page score by formatting with the same by
  wording, SSCD and LTSim is 0.02, 0.14 and 0.00.
- It identifies the publisher about as well as the page image: within training, a page's closest other-form page shares
  the publisher 48% of the time by formatting, 44% by SSCD, 57% by wording, 3% by chance; the authoring tool 67% vs 24%.
- Formatting crosses the split freely: the median val / test page has a training page at 0.89 (own side 0.91, train vs
  train 0.94), and 70% of val / test pages have a training page as alike as a same-template page. The format groups
  hold some formatting together, but house style is not publisher-specific. The closest cross-side pairs after the
  OPM twin are office-authored Arial forms from unrelated publishers (typography 1.00, SSCD about 0.5, wording about
  0.15): same formatting, different form.
- Weakness: a page set in one font and size scores typography 1.0 against every other such page.

## Supporting evidence

- **The k-fold** (run 2026-11-10, `runs/training/kfold_results.txt`): five folds over all 1,740 forms, format groups
  never crossing folds, all models refit per fold. Fields found 93.1 on average (91.8 to 93.9). The single split's
  94.1 on all 316 test pages sits at the top of that range, not outside it.
- **CommonForms overlap:** the starting weights (below) were trained on CommonForms, which includes some of our pages.
  The test score is the same (94.1) with or without the pages CommonForms is known to contain
  (`runs/benchmark/commonforms_seen.json`).

## Limits

- **Starting weights.** The detector was fine-tuned from FFDetr (jbarrow, trained on CommonForms), not trained from our
  pages alone. FFDetr as downloaded scores 82.4 on the 270 test pages; our fine-tune adds about 6 points for our
  conventions (88.5 at 576 px) and about 7 for resolution (95.2 at 1120 px). Andrew has since decided against the
  FFDetr start for licensing caution; every number here should be redone from a plain COCO-pretrained start. That run
  also shows how much our pages teach on their own.
- **Coverage.** LTSim covers only pages in the 2026-11-08 style pass: 3,067 of 3,670 training pages, 721 of 808 val,
  314 of 316 test. SSCD covers all of them.
- **Partial copies.** A page sharing only a section with a training page (half the page) scores low as a whole page.
  Strips catch that, but also flag generic pages; the five strip hits were checked by hand.
- **Bars.** The SSCD (0.8) and LTSim bars come from the fake revisions; the wording bar (0.6) was set by eye.
- **Sample size.** 270 to 316 test pages; the val side (808) agrees.

## Earlier attempts (dropped)

- **Scores by closeness.** The first pass binned test pages by closeness to training and compared each method's score
  across bins: our detector did no better on close pages than FFDNet or Gemini did. That leans on model scores to judge
  leakage, which is circular, so the checks above stand without it.
- **Hand-built field matching** ("in place" and "row diff"). In place was too strict and row diff too loose, and
  wording-matched pairs turned out to be a poor answer key (shared USCIS boilerplate, other places on the page).
  Replaced by LTSim, the published version.

## Next

- **Retrain from the COCO start** (Andrew's licensing decision), then redo the scores and the k-fold.
- **Proposed pass/fail test** for every new split: fail if any val or test page scores 0.8 or more against a training
  page on SSCD whole page, or 0.6 on wording; list strip matches over 0.95 for information; fail if a split page has no
  vector yet. Not built (awaiting go).
- **How the measures combine** (wording, SSCD, LTSim, formatting) is open; formatting stays information-only until then.
- **Stretch goal:** a copy-detection model trained on form pages ("SSCD for forms"), so generic pages stop
  false-alarming.

## References

- Pizzi et al., *A Self-Supervised Descriptor for Image Copy Detection* (CVPR 2022), https://arxiv.org/abs/2202.10261
- Otani et al., *LTSim: Layout Transportation-based Similarity Measure* (2024), https://arxiv.org/abs/2407.12356
- Larson et al., *On Evaluation of Document Classification using RVL-CDIP* (EACL 2023), https://arxiv.org/abs/2306.12550
- Laatiri et al., *Information Redundancy and Biases in Public Document IE Benchmarks* (2023), https://arxiv.org/abs/2304.14936
- Pfitzmann et al., *DocLayNet* (2022), https://arxiv.org/abs/2206.01062
- FineVision (2025), https://arxiv.org/abs/2510.17269
