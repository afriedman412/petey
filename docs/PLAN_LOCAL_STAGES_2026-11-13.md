# Plan: a fully local pipeline, and the checks before publishing (2026-11-13)

Andrew, 2026-11-13: "do you think these numbers are good enough to publish, given the trade-off of offline and free?"
then "could we take grouping and signature local?" Today the detector and typing run locally, but two later stages call
Jev (a paid API): grouping (Jev's joins) and the signature step. This plan takes both local and lists the checks the
detector's numbers need before they are published. Background: `RESULTS_TRAINING_DATA_2026-11-09.md` ("Training set
v2"), `SUMMARY_LEAKAGE_2026-11-12.md`.

## Where things stand (test pages, current key)

| stage | with Jev | local only | best frontier |
|---|---|---|---|
| fields found (detector v2, 269 shared pages) | n/a (local) | 94.5 | Gemini 97.4, GPT 95.9 |
| typed right | n/a (local) | 98.0 | Gemini 97.3 (k-fold) |
| signatures (typing step, 315 pages) | 88.6 F1 | not measured (judge alone on blueprint fields: 0.909 vs 0.959 with Jev) | see note |
| grouped pairs | ~70 F1 | ~55 F1 (layout rules) | Gemini ~84 |

Note: Gemini and GPT were sent the 2026-11-02 prompt (printed names counted as hand-written), so their signature
numbers are not comparable until rerun on the 11-06 prompt (~$13 on the 269 shared test pages).

## A. Signatures local

1. **The judge alone in the typing step.** Run `runs/signature_judge_2026-11-11/sig_step.py` on
   `rfdetr_coco_1120_typing_new` with Jev off (judge score >= its val cut), score with `score_side.py` beside the Jev
   version (88.6) and the typing models alone (76.5). Minutes, free. Needs a `--no-jev` flag in sig_step.py.
2. **Signature as a detector class.** The detector is one class today. Train it with three classes (text, choice,
   signature) so it decides signatures from the page itself, which is what Jev adds. The export rows already carry each
   box's kind; coco.py writes `category_id` 1 for all (make it per kind); predict.py must keep the class; the hybrid
   must keep a detector-given "printed". ~4,600 checked signature examples after the 11-11 / 12 cleanup. Rides on the
   next box run (no extra cost if that run happens anyway).
3. Keep the judge as the fallback / second opinion; drop Jev from the published local pipeline.

## B. Grouping local (which choice boxes answer one question)

1. **A learned pair model**, the signature judge's pattern: for every pair of choice boxes on a page, "same question?"
   from layout (alignment, gaps, same row / column, boxes between), the captions on each side (direction-tagged words),
   the question text above / left, and whether the rules already join them. Labels: the option groups in the
   validated blueprints (thousands, Andrew-checked), split v2's train side; cut on val; test once.
2. Groups from pairs: connected components with a check that a group's boxes share a line or column (or the rules'
   grouping as the skeleton, the model adding / removing joins).
3. Scored with `score_side.py` (grouped pairs F1) on the same test pages: target over the rules' ~55, at or above Jev's
   ~70. Local CPU, minutes a fit.
4. Jev's cached join answers can be a second label source for the cases the rules miss (check them against the key
   first; no circularity in scoring, the key stays the answer).

## C. Before publishing the detector's numbers

1. **An outside benchmark:** the v2 detector on the CommonForms test pages (`runs/benchmark/cf_key`, 1,000 English
   pages; light 82.2, FFDNet 92.6 there). One prediction run on the box, then `cut_and_score.py`-style scoring with the
   cut chosen on our val side (not on CommonForms).
2. **Intervals and weighting:** 95% intervals by resampling whole forms, publisher-weighted and per-domain scores
   (`runs/training/by_group.py` is the prototype), for v2 and FFDNet-L on the same pages. The 0.6-point lead over
   FFDNet-L on 269 pages needs this before it is claimed.
3. **A k-fold on the v2 recipe** if the single split's lead is within its interval (five runs at ~16 h each on the L4:
   ~$65; a g6e or a bigger GPU if capacity allows).
4. **State the weak spots:** split values (43% vs 97-99%), captioned parts (70% vs ~90%), narrow fields (81% vs 92%).
   Better: fix first (D).

## D. The hard-field levers (from the 11-13 hard-field rerun)

1. Cut detector boxes along their captions (the light path's line-split and part rules applied to detector boxes),
   judged on F1 not recall (cutting can create wrong pieces).
2. A 1344 px run for narrow and small boxes (can share the box run with A2).

## Order

1. A1 (minutes) and C1 (one short box run): what the local signature number is, and whether the lead holds outside our
   benchmark.
2. B (a day of local work): the biggest local gap.
3. One box run carrying A2 (three classes) and D2 (1344 px), then C2 / C3 on it.
4. D1 alongside.

Nothing paid starts without Andrew; the box (i-0b144208da1d3f0fb, g6.xlarge L4) stops itself after each scripted run.
