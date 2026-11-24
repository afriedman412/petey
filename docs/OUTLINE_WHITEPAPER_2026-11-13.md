# Whitepaper outline: a free, offline form-field detector (2026-11-13, numbers updated 2026-11-14)

Audience: document-AI engineers and prospective users. Numbers as of 2026-11-14, on split v2's 430 test pages with the
current key and the frontier models on the 11-06 prompt, unless noted; items marked *(to do)* are open (see "Before
writing" at the end, `docs/PLAN_LOCAL_STAGES_2026-11-13.md` and `docs/RESULTS_TRAINING_DATA_2026-11-09.md`).

**Working titles**

- *Finding every field: a free, offline form-field detector within two points of GPT* (Gemini is three points off on
  fields found; level or ahead at box level)
- *Petey: form structure extraction that never leaves your machine*

## 1. Abstract

- **Claim:** a three-class field detector (text / choice / hand-written) trained from plain COCO weights, with a small
  local signature judge after it, finds 93.4% of fields (F1) on held-out forms and types 98.1% of them right, fully
  offline. That is ahead of FFDNet-L (93.0), the best open model, about 2 points under GPT (95.2) and 3 under Gemini
  (96.4); it runs locally at about 0.25 s a page at no marginal cost.
- **Why it matters:** forms carry SSNs, medical and financial data; sending them to a third-party API is often not an
  option.
- **Also released:** the benchmark, the split and leakage method, the structure stages (typing, signatures, grouping).

## 2. Introduction

- **The problem:** turn a blank form into a machine-readable structure: every place someone writes, ticks or signs,
  what kind of answer goes there, and which boxes belong together.
- **Why existing options fall short:** publisher widgets are incomplete (on 1,851 checked forms about 8% of fields missing, two
  thirds of forms not exactly right; `docs/RESULTS_PUBLISHER_WIDGETS_2026-11-23.md`); open detectors trail and do not type signatures (FFDNet-L signatures F1 4.2); frontier models are
  accurate but cost money, are slow and send the data away.
- **Contributions:** a human-validated benchmark; a leakage-checked split; a detector that beats the open baseline and
  types its own fields; a fully local pipeline; an analysis of which fields stay hard.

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
- **Scoring:** fields found (F1 at an IoU cut), boxes found, typed right, grouped pairs, splits (`BENCHMARK_SCORING.md`).
  - **Unit level vs box level:** the unit score merges split values, so an ungrouped detector is charged twice for
    one (a missed unit plus false boxes); the box level scores every field on its own, groups ignored on both sides.
    Both are in the scorer and both are reported.

## 5. The dataset

- **The library:** about 3,900 forms across government, legal, insurance, financial, medical and municipal publishers;
  sections and provenance.
- **How labels were made:** the review page, human validation of every page, targeted sweeps (office-use fields,
  signatures, missing fields), each measured before it was accepted; signature labels cleaned across the library from
  review sheets (2026-11-11 / 12).
- **The benchmark:** 2,747 key pages from 1,689 forms (122k+ fields), plus a tuning set; 430 test pages.
- **The scraped bulk data:** about 37,000 pages with publisher labels. Against human labels (192 validated bulk forms, 2026-11-23): 96.1%
  precision, 90.5% recall; unlabelled gaps left as they are (no painting: a matched test, 2026-11-24, found painting
  them out a wash on F1 and slightly worse on recall); 16,532 signatures added by the judge + Jev (95% precise, 88% found
  on the validated bulk forms; 97% right on 150 unseen pages).

## 6. The split and leakage

- **Whole forms, never pages;** format groups (publisher, template, nested forms) never straddle sides; the scraped
  forms that were validated take sides by source site.
- **Three calibrated checks, no model scores:** SSCD at 0.8 (calibrated on synthetic edited copies), wording at 0.6,
  LTSim; formatting similarity reported for information.
- **Result:** no scored test page copies a training page; the one twin found was moved to test with its original.
- **Composition matters more than format;** publisher concentration shows in reporting (`SUMMARY_LEAKAGE_2026-11-12.md`).

## 7. Method

- **Detector:** RF-DETR medium from COCO weights, 1120 px, trained on the validated forms plus the bulk data, three
  classes (text / choice / hand-written), 16 passes (`rfdetr_3c_both_e30`).
  - Ablations: 576 vs 1120 px; with and without bulk; one class + a separate type model vs three classes; 15 vs 16+
    passes.
- **Structure stages:** signature judge (local; overrides the detector's hand-written class), split values, option
  groups. With the three-class detector the type model is no longer needed.
- **Local vs API:** the offline pipeline calls nothing; the online variant adds Jev on the signature judge's uncertain
  ~3% and on option-group joins (`PLAN_LOCAL_STAGES_2026-11-13.md` for the local replacements).

## 8. Results

- **Fields found (430 test pages):**

  | | fields found | boxes found | typed right | signatures F1 |
  |---|---|---|---|---|
  | Gemini | 96.4 | 93.0 | 98.9% | 89.8 |
  | GPT | 95.2 | 92.2 | 98.3% | 88.3 |
  | ours online (v2 boxes + type model + judge + Jev) | 93.9 | 94.5 | 98.0% | 87.9 |
  | **ours offline (three-class + local judge)** | **93.4** | 93.9 | 98.1% | 82.2 |
  | FFDNet-L | 93.0 | 94.0 | 97.2% | 4.2 |
  | Claude Opus 5 | 90.0 | 87.0 | 98.4% | 73.2 |

  - Box level: our scores rise 0.5-1, the frontier models fall about 3 (they cut single key boxes into pieces that
    the unit score joins back). Gemini finds 97.0% of key boxes at 89.3% precision; ours (v2) 93.5% at 95.4%. Our gap
    is boxes missed, not joining.
  - With 95% intervals and publisher-weighted scores. *(To do.)*
  - The k-fold: five folds by format group, fields found 93.1 mean, sd 0.7. *(Done on the 11-10 model; to repeat on
    v2.)*
- **An outside benchmark:** the CommonForms test pages, 797 not in our training data: FFDNet-L 91.7 (trained on
  CommonForms), v2 89.7, three-class 89.4; signatures 46.6 vs FFDNet-L 6.9 (203 of the 1,000 are v2 training forms;
  reported apart, and they flatter every model alike).
- **Ablations:** resolution (the biggest lever: 576 to 1120 px took 88.5 to 95.2, FFDetr start, old key), bulk data (+2.0 on our test, +4.5 on
  CommonForms), cleaner typing labels (about 0), passes past 15 (+0.6 fields, +3 signatures, then flat), three classes
  vs a type model (typing level, 98.1 vs 98.0).
- **Typing and signatures:** typed right 98.1% offline, between GPT (98.3) and FFDNet-L (97.2), under Gemini (98.9).
  Signatures 82.2 offline, 87.9 with Jev on ~3% of boxes, against Gemini 89.8 / GPT 88.3; the detector alone 61.3
  (at 15 passes), so the judge carries the signature number.
- **Grouping:** checkbox groups F1 59.7 (online) against GPT 92.7 / Gemini 91.6 / Claude 86.2; split values found
  54.3% against 90.8-95.7. The rules are precise and timid: of the key's pairs the detector found, 39% grouped
  right, 55% missed because a box was left alone, 6% split across two groups. *(Target: a "part of a group" class on the detector + attaching loners; the three-class model not yet
  through these stages.)*
- **Speed and cost:** per page, per 1,000 pages, against API prices (the competitor rerun on 430 pages cost $40).

## 9. Analysis: what is still hard

- Easy fields are solved (99.5% recall on the easiest half).
- The hardest 10% (66% vs about 92% for the frontier, 269 shared pages): split values, captioned parts of a line,
  narrow boxes, implied fields; mostly original fields, not sweep-added ones.
- Scoring vs model: answered by the box-level score, little of the gap is scoring (0.5-1 point). Of the offline
  model's 1,549 missed key boxes (7.0%), 980 have nothing of ours touching them (mostly text, then checkboxes), 569 are
  near misses.
- The bulk data is not the cause: v2 misses fewer boxes than the model trained on our forms alone, on our forms (1,287
  vs 1,588) and on the scraped ones (142 vs 274).

## 10. Limitations

- Clean digital PDFs only: no scans, no handwriting.
- English-language and mostly US publishers.
- Our own labels (an outside benchmark is included).
- RF-DETR returns at most 300 boxes a page: 6 key pages have more and lose recall (~81 on the 3 held out). *(Fix at
  prediction time, to do.)*
- Grouping and split values trail the frontier models by 30+ points until the local versions land.

## 11. Release

- What ships: model weights, the benchmark pages and labels, the split file, the leakage tool, the scoring code.
- Offline only (judge alone), or Jev offered as an option? *(Andrew's call.)*
- Licences: COCO-start weights, so no FFDetr dependency; FFDNet no longer touches the training data (its paint areas
  were dropped 2026-11-24; the 2026-11-23 signature pass used our own manual-only detector as its finder). It remains a
  comparison baseline only.
- How to reproduce.

## 12. Conclusion

## Appendices

Annotation guidelines and judgement calls (`BENCHMARK_JUDGEMENT_QS.md`), the scoring definition
(`BENCHMARK_SCORING.md`), the leakage calibration, a cost table.

## Before writing

From the publication checklist: intervals and publisher weighting; the k-fold on v2; ideally the local grouping model
and the three-class model through the structure stages; the 300-box fix. Done 2026-11-14: CommonForms scored, the
box-level score, the frontier models rerun on the corrected prompt, the three-class results (pass 16).
