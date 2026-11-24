# Whitepaper outline: a free, offline form-field detector (2026-11-13)

Audience: document-AI engineers and prospective users. Numbers as of 2026-11-13; items marked *(to do)* or *(running)*
are open (see "Before writing" at the end and `docs/PLAN_LOCAL_STAGES_2026-11-13.md`).

**Working titles**

- *Finding every field: a free, offline form-field detector within two points of GPT and Gemini*
- *Petey: form structure extraction that never leaves your machine*

## 1. Abstract

- **Claim:** a field detector trained from plain COCO weights finds 94.5% of fields (F1) on held-out forms, ahead of
  FFDNet-L (93.9), the best open model, within ~1.5 points of GPT and ~3 of Gemini; it runs locally at about 0.25 s a
  page at no marginal cost.
- **Why it matters:** forms carry SSNs, medical and financial data; sending them to a third-party API is often not an
  option.
- **Also released:** the benchmark, the split and leakage method, the structure stages (typing, signatures, grouping).

## 2. Introduction

- **The problem:** turn a blank form into a machine-readable structure: every place someone writes, ticks or signs,
  what kind of answer goes there, and which boxes belong together.
- **Why existing options fall short:** publisher widgets are incomplete (on 1,851 checked forms about 8% of fields missing, two
  thirds of forms not exactly right; `docs/RESULTS_PUBLISHER_WIDGETS_2026-11-23.md`); open detectors trail; frontier models are accurate but cost money, are slow and send the data away.
- **Contributions:** a human-validated benchmark; a leakage-checked split; a detector that beats the open baseline; a
  fully local pipeline; an analysis of which fields stay hard.

## 3. Related work

- Form field detection: FFDNet / CommonForms, FFDetr.
- Layout detection: DocLayNet, RF-DETR.
- Frontier VLMs on documents.
- Form datasets and their re-splits after template leakage: FUNSD, SROIE, VAREX.
- Copy and layout similarity: SSCD, LTSim.

## 4. Task and scoring

- **What counts as a field:** anything that could hold information, including signatures, office-use boxes and lines
  with no widget.
- **Types:** text, choice, hand-written (signatures and initials).
- **Structure:** option groups (one question, several boxes) and split values (one answer, several boxes).
- **Scoring:** fields found (F1 at an IoU cut), typed right, grouped pairs, splits.
  - **Unit level vs box level:** the unit score merges split values, so an ungrouped detector box set is charged twice
    (a missed unit plus false boxes). Report both. *(Box-level score to build.)*

## 5. The dataset

- **The library:** about 3,900 forms across government, legal, insurance, financial, medical and municipal publishers;
  sections and provenance.
- **How labels were made:** the review page, human validation of every page, targeted sweeps (office-use fields,
  signatures, missing fields), each measured before it was accepted.
- **The benchmark:** 2,747 key pages from 1,689 forms (122k+ fields), plus a tuning set.
- **The scraped bulk data:** about 37,000 pages with publisher labels. Against human labels (192 validated bulk forms, 2026-11-23): 96.1%
  precision, 90.5% recall; unlabelled gaps painted as ignore areas; signatures relabelled by the judge + Jev (95% precise, 88% found
  on the validated bulk forms; 97% right on 150 unseen pages).

## 6. The split and leakage

- **Whole forms, never pages;** format groups (publisher, template, nested forms) never straddle sides.
- **Three calibrated checks, no model scores:** SSCD at 0.8 (calibrated on synthetic edited copies), wording at 0.6,
  LTSim; formatting similarity reported for information.
- **Result:** no scored test page copies a training page; the one twin found was moved to test with its original.
- **Composition matters more than format;** publisher concentration shows in reporting (`SUMMARY_LEAKAGE_2026-11-12.md`).

## 7. Method

- **Detector:** RF-DETR medium from COCO weights, 1120 px, trained on the validated forms plus the bulk data.
  - Ablations: 576 vs 1120 px; with and without bulk.
  - The three-class version (text / choice / hand-written): fully offline 93.4 fields, signatures 82.2 with the
    local judge (RESULTS_TRAINING_DATA, 2026-11-14).
- **Structure stages:** type model, signature judge, split values, option groups.
- **Local vs API:** which stages call Jev today, and the local replacements (`PLAN_LOCAL_STAGES_2026-11-13.md`).

## 8. Results

- **Fields found:** ours vs FFDNet-L / GPT / Gemini on the 430 test pages, with boxes found beside it (joining
  explains ~0.5-1 of our gap; the rest is boxes missed).
  - With 95% intervals and publisher-weighted scores. *(To do.)*
  - The k-fold. *(Done on the old model; to repeat on v2.)*
- **An outside benchmark:** the CommonForms test pages, 797 not in our training data: FFDNet-L 91.7, v2 89.7,
  three-class 89.4 (203 of the 1,000 are v2 training forms; reported apart).
- **Ablations:** resolution (the biggest lever), bulk data (+2.0), cleaner typing labels (about 0).
- **Typing and signatures:** typed right 98%; signatures 88.6 F1 with the signature step; a fair frontier comparison
  needs their rerun on the corrected prompt.
- **Grouping:** about 70 with Jev, about 55 local. *(Target: the local model.)*
- **Speed and cost:** per page, per 1,000 pages, against API prices.

## 9. Analysis: what is still hard

- Easy fields are solved (99.5% recall on the easiest half).
- The hardest 10% (66% vs about 92% for the frontier): split values, captioned parts of a line, narrow boxes, implied
  fields; mostly original fields, not sweep-added ones.
- How much of that is the scoring (pre-grouping) and how much the model.

## 10. Limitations

- Clean digital PDFs only: no scans, no handwriting.
- English-language and mostly US publishers.
- Our own labels (an outside benchmark is included).
- Some structure stages still use an API until the local versions land.

## 11. Release

- What ships: model weights, the benchmark pages and labels, the split file, the leakage tool, the scoring code.
- Licences: COCO-start weights, so no FFDetr dependency; FFDNet used only to paint ignore areas in the training data
  (confirm that is fine).
- How to reproduce.

## 12. Conclusion

## Appendices

Annotation guidelines and judgement calls (`BENCHMARK_JUDGEMENT_QS.md`), the scoring definition
(`BENCHMARK_SCORING.md`), the leakage calibration, a cost table.

## Before writing

From the publication checklist: intervals and publisher weighting; ideally the local grouping model. Done 2026-11-14:
CommonForms scored, the box-level score, the frontier models rerun on the corrected prompt, the three-class results.
