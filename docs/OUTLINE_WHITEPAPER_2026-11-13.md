# Whitepaper outline: a free, offline form-field model (2026-11-13, numbers updated 2026-11-25)

Audience: document-AI engineers and prospective users. Headline numbers as of 2026-11-25, on the test side of the
key by side (split v4, build `ec2d9dac`: 1,048 test pages, 32,641 answers, 561 text groups), with the frontier
predictions of 2026-11-23 rescored on that key. Ablations come from three keys and say which one; numbers compare
only within a key. Items marked *(to do)* are open (see "Before writing" at the end, `docs/RESULTS_GROUPING_2026-11-24.md`,
`docs/RESULTS_TRAINING_DATA_2026-11-09.md`, `docs/BRIEF_MODELS_2026-11-25.md`).

**Working titles**

- *Finding every field: a free, offline form-field model within two points of Gemini* (91.6 vs 93.5 answers found;
  ahead of FFDNet-L, the best open model, at 90.3)
- *Petey: form structure extraction that never leaves your machine*

## 1. Abstract

- **Claim:** one main model (RF-DETR medium from plain COCO weights) finds, types and outlines the fields of a blank
  form; a small pair model groups multi-box answers (comb cells, dates in three boxes); a small local judge types
  signatures. Trained on human-validated forms only, it finds 91.6% of answers (F1) on held-out forms and types about
  98% of them right, fully offline. That is ahead of FFDNet-L (90.3) and 1.9 points under Gemini (93.5); it runs
  locally at about 1.25 s a page on an M1 GPU, at no marginal cost.
- **Why it matters:** forms carry SSNs, medical and financial data; sending them to a third-party API is often not an
  option.
- **Also released:** the benchmark, the split and leakage method, the structure stages (typing, signatures, grouping).

## 2. Introduction

- **The problem:** turn a blank form into a machine-readable structure: every place someone writes, ticks or signs,
  what kind of answer goes there, and which boxes belong together.
- **Why existing options fall short:** publisher widgets are incomplete (on 1,851 checked forms about 8% of fields
  missing, two thirds of forms not exactly right; `docs/RESULTS_PUBLISHER_WIDGETS_2026-11-23.md`); open detectors
  trail, never group (FFDNet-L draws one box over a comb) and do not type signatures (FFDNet-L signatures F1 4.2, old
  key); frontier models are accurate but cost money, are slow and send the data away.
- **Contributions:** a human-validated benchmark; a leakage-checked split by publisher and template; a main model
  that finds, types and groups, ahead of the open baseline; a fully local pipeline; an analysis of which fields stay
  hard.

## 3. Related work

- Form field detection: FFDNet / CommonForms, FFDetr.
- Layout detection: DocLayNet, RF-DETR.
- Text and layout fusion in document models: LayoutLMv3, VGT, M2Doc (`docs/LIT_TEXT_FUSED_DETECTION_2026-11-25.md`:
  nobody has published it for form fields).
- Frontier VLMs on documents.
- Form datasets and their re-splits after template leakage: FUNSD, SROIE, VAREX.
- Copy and layout similarity: SSCD, LTSim.

## 4. Task and scoring

- **What counts as a field:** anything that could hold information, including signatures, office-use boxes and lines
  with no widget.
- **Types:** text, choice, hand-written (signatures and initials).
- **Structure:** text groups (one answer in several boxes: comb cells, a date in three boxes), option groups (one
  question, several boxes).
- **Scoring:** answers found (F1 at an IoU cut, open lines scored height-free), boxes found, typed right, grouped
  (text) as B-cubed and exact groups, option groups (`BENCHMARK_SCORING.md`).
  - **Answers vs boxes:** a key text group is one answer, found when its boxes are found and grouped together, or
    when one box covers the whole comb; boxes found scores every box on its own, groups ignored on both sides. Both
    are in the scorer and both are reported.
  - **Combs are cells** (2026-11-24): every comb in the key is split into its cells and grouped (4,685 comb fields
    became 28,977 boxes in 3,719 groups), so a model has to find the cells and join them.

## 5. The dataset

- **The library:** about 3,900 forms across government, legal, insurance, financial, medical and municipal publishers;
  sections and provenance.
- **How labels were made:** the review page, human validation of every page, targeted sweeps (office-use fields,
  signatures, initials, missing fields, split lines), each measured before it was accepted.
- **The benchmark:** the key by side, built reproducibly from a dataset commit (build `ec2d9dac`): train 4,273 pages,
  val 954, test 1,048.
- **The scraped bulk data:** about 37,000 pages with publisher labels. Against human labels (192 validated bulk forms,
  2026-11-23): 96.1% precision, 90.5% recall; unlabelled gaps left as they are (no painting: a matched test,
  2026-11-24, found painting them out a wash on F1 and slightly worse on recall); 7,520 signatures added on 4,855 bulk
  pages by our own finder + judge + Jev (2026-11-23). The current main model trains on validated forms only; bulk is
  an ablation and the likely fix for signatures (section 8).

## 6. The split and leakage

- **Whole forms, never pages;** each form has a publisher; publisher and template groups never straddle sides
  (split v4); new forms take sides by rule.
- **Three calibrated checks, no model scores:** SSCD at 0.8 (calibrated on synthetic edited copies), wording at 0.6,
  LTSim; formatting similarity reported for information. Split v4 passes.
- **Result:** no scored test page copies a training page.
- **Composition matters more than format;** publisher concentration shows in reporting (`SUMMARY_LEAKAGE_2026-11-12.md`).
- **Text-based models and overfitting:** val and test are held out by publisher and template, so a model that learned
  particular forms' wording, not "a blank beside the word Signature", shows it there first.

## 7. Method

- **Main model:** RF-DETR medium from COCO weights, 1120 px, four classes (text / choice / hand-written / text-group
  outline), 500 box slots (the 300-slot start weights tiled), speckle and noise augmentation, up to 30 passes; the
  pass is kept and the run stopped by our own val answers-found score, not mAP. A box's types are merged (the higher
  wins). Trained on the validated forms only.
- **Grouping:** the pair model (ResNet-18 from ImageNet weights): every text field against its 10 nearest within
  400 pt, a crop of the two, same answer or not; union-find at a cut picked on val. The main model's outline class
  (a field joins the outline holding 80% of its area) is the simpler alternative.
- **Signatures:** the local signature judge overrides the main model's hand-written class.
- **Local vs API:** the offline pipeline calls nothing; the online variant adds Jev on the judge's uncertain boxes
  (834 on the test side, $0.10).
- **In progress:** the fused model, the main model with the page's words painted onto its feature grid, so it can
  read the caption beside an empty line (section 8). If it holds, signatures come out of the main model typed and the
  judge becomes optional.

## 8. Results

- **Answers found (1,048 test pages):**

  | | answers found | boxes found | typed right | text groups B-cubed | exact groups |
  |---|---|---|---|---|---|
  | Gemini | 93.5 | 93.4 | 99.3% | 95.4 | 82.5 |
  | **ours: main model + pair model** | **91.6** | 91.9 | 98.1% (with judge) | 93.3 | 75.0 |
  | ours: main model, outline groups | 90.5 | 91.9 | 98.1% (with judge) | 84.7 | 66.9 |
  | FFDNet-L | 90.3 | 87.4 | 96.7% | never groups | - |

  - GPT covers only 264 of the test pages: there 92.5, Gemini 95.4, FFDNet-L 92.0. Claude not yet rerun on this key.
    Frontier calls wait until our numbers settle *(to do)*.
  - Multi-box answers found whole: ours 78.1%, FFDNet-L 62.9%, Gemini 93.2%.
  - The k-fold (k = 7, fold 0 = the test side, outline grouping): 90.5 / 88.8 / 90.6 / 94.4 on the test side and
    folds 1-3, mean 91.1, spread 5.6; fold 1 is heavy on combs, fold 3 light. *(Folds 4-6, and with the pair model,
    to do.)*
  - With 95% intervals and publisher-weighted scores. *(To do.)*
- **Signatures:** the main model alone 45.8 F1 (it finds 614 of 623 signature fields but splits its vote between text
  and hand-written); with the local judge 76.3; with Jev 82.0. Cause: data. Manual-only training holds 2,880
  hand-written boxes against about 20,000 when the bulk signatures were in (the old three-class model typed them at
  63). Levers: the bulk signatures back in, or the words (the text branch reaches 64 on the main model's boxes; the
  fused model 63 vs 42 on val at pass 11) *(fused model test result to do)*.
- **An outside benchmark (old model, 2026-11-14):** the CommonForms test pages, 797 not in our training data:
  FFDNet-L 91.7 (trained on CommonForms), ours 89.7 (bulk + manual), three-class 89.4; signatures 46.6 vs FFDNet-L 6.9.
  *(Rerun on the current model to do.)*
- **Ablations:**

  | lever | effect | key |
  |---|---|---|
  | grouping: outline class / pair model | 86.5 -> 90.5 / 91.6 answers found | comb key |
  | start weights: FFDetr vs COCO | FFDetr +3, mostly recall; COCO kept for licensing and provenance | old key |
  | resolution: 576 -> 1120 px | +6.7 (FFDetr start) | old key |
  | resolution: 1120 -> 1344 / 1568 px | 0 / +0.5, within rerun noise, 2x training time | 11-23 key |
  | bulk data | +1.8 to +2.0 (old key); +0.4 test, +2 val (11-23 key); all recall | both |
  | painting bulk gaps white | a wash (88.5 vs 88.5); dropped | 11-23 key |
  | augmentation | speckle + noise hold up on damaged pages; tilt hurts; reruns differ by up to 1.3 | 11-23 key |
  | three classes vs a separate type model | typing level (98.1 vs 98.0) | old key |
  | words in a separate text branch | typing signatures 64 vs 46; grouping 86 vs the pair model's 93 | comb key |

- **Option groups:** not yet through the current pipeline (the main model draws no choice outlines; the pair model
  joins text only). On the old key the rules + Jev scored 59.7 against GPT 92.7 / Gemini 91.6. *(To do.)*
- **Speed and cost:** main model 0.25 s a page on an M1 GPU (0.79 s CPU), pair model about 1 s a page; per 1,000
  pages against API prices (Gemini on the 1,067 test pages: $25 batch).

## 9. Analysis: what is still hard

- **What the main model uses (2026-11-23):** words and fonts barely matter (swapping fonts or scrambling words costs
  under a point); removing the text costs about 9 points, mostly precision on open lines; swapping page halves costs
  about a point, so it uses little absolute position. A probe of its features sees most of its misses (AUC 0.98), so
  the misses look like a scoring or cut problem rather than sight.
- **Combs:** most of the gap to Gemini is grouping, not finding (boxes found 91.9 vs answers found 91.6 with the pair
  model; per-comb outcome sheets in `runs/grouping_2026-11-24/comb_errors/`).
- **Signatures:** open signature lines typed text are most of the remaining errors (82 after judge + Jev, 47 not found).
- **From the old key (2026-11-14), to redo:** easy fields solved (99.5% recall on the easiest half); the hardest 10%
  (split values, captioned parts of a line, narrow boxes, implied fields); about 63% of misses have nothing of ours
  touching them; the bulk data is not the cause of misses. *(Miss breakdown on the comb key, by domain, to do.)*

## 10. Limitations

- Clean digital PDFs only: no scans, no handwriting.
- English-language and mostly US publishers.
- Our own labels (an outside benchmark is included).
- One seed per recipe; reruns differ by up to 1.3 and folds by up to 5.6.
- Signatures and option groups trail the frontier models until the fused model or the bulk signatures land, and
  option groups are wired in.

## 11. Release

- What ships: model weights (main model, pair model, judge), the benchmark pages and labels, the split file, the
  leakage tool, the scoring code.
- Which training set: manual only (the current recipe) or bulk + manual (better signatures and recall)? *(Andrew's
  call, after the signature lever.)*
- Offline only (judge alone), or Jev offered as an option? *(Andrew's call.)*
- Licences: COCO-start weights, so no FFDetr dependency; FFDNet no longer touches the training data (its paint areas
  were dropped 2026-11-24; the 2026-11-23 signature pass used our own manual-only model as its finder). It remains a
  comparison baseline only.
- How to reproduce: every number traces to a dataset build at a commit.

## 12. Conclusion

## Appendices

Annotation guidelines and judgement calls (`BENCHMARK_JUDGEMENT_QS.md`), the scoring definition
(`BENCHMARK_SCORING.md`), the leakage calibration, a cost table.

## Before writing

The fused model's test result; the recipe decided (outline class or not, bulk signatures or not); the k = 7 k-fold on
that recipe (folds 1-3 done on the current one); option groups through the pipeline; intervals and publisher
weighting; results by domain; the miss breakdown on the comb key; CommonForms on the current model; the frontier
models rerun on the full test side once our numbers settle. Done since 2026-11-14: the comb key and grouping
(outline class, pair model), the 300-box cap (500 slots), painting dropped, resolution settled at 1120, the
signature regression explained.
