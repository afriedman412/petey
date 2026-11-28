# Brief: model runs so far (as of 2026-11-25, 9:30 am ET)

All times Eastern. Scores are test-side F1 for "fields found" (called "answers found" since 11-24) unless noted.
Scores compare only within a section: the answer key and the scoring rule changed twice (11-20 and 11-24).

## Section 1: first runs, old key (11-09 to 11-14)

**1. Manual only, low resolution.** 11-09, 11:20 pm
- **Backbone:** RF-DETR medium, starting from FFDetr's weights; one class.
- **Data:** manual.
- **Why:** can our validated forms alone train a model?
- **Changed:** first run.
- **Result:** 88.5. FFDNet-L 93.5, Gemini 96.9.
- **Read:** it works, and the gap is recall.

**2. Bulk + manual, low resolution.** 11-09, 11:37 pm to 11-10, 3:50 am
- **Backbone:** same as run 1.
- **Data:** bulk (painted) + manual.
- **Why:** do the scraped publisher labels help?
- **Changed:** added bulk.
- **Result:** 90.3.
- **Read:** bulk is worth about +1.8, all of it recall.

**3. Manual only, 1120 px.** 11-10, 4:25 am
- **Backbone:** same as run 1.
- **Data:** manual.
- **Why:** the misses were small boxes, so try a higher resolution.
- **Changed:** resolution, from 576 to 1120 px.
- **Result:** 95.2, above FFDNet-L.
- **Read:** resolution was the lever. This run was later set aside because of the FFDetr start (run 5).

**4. Five-fold check.** 11-10, 7 pm
- **Backbone:** same as run 1.
- **Data:** manual.
- **Why:** was 95.2 a lucky split?
- **Changed:** five folds by format group.
- **Result:** mean 93.1, spread 0.7.
- **Read:** the number holds up; it wasn't a split artefact.

**5. Plain COCO start.** 11-10, 10 pm
- **Backbone:** RF-DETR medium from COCO weights.
- **Data:** manual.
- **Why:** licensing caution about FFDetr, and to see what our pages alone teach.
- **Changed:** the starting weights.
- **Result:** 92.3, against 95.2 from the FFDetr start.
- **Read:** FFDetr's pretraining was worth about 3 points. COCO has been the start for every run since.

**6. Bulk + manual from COCO (training set v2).** 11-12 to 11-13, 10 am
- **Backbone:** COCO start.
- **Data:** bulk + manual, with the validated scraped forms given sides.
- **Why:** does bulk make up for losing FFDetr?
- **Changed:** added bulk; fresh export with current labels.
- **Result:** 93.6, against 91.6 for the manual-only COCO run. Gemini 96.4, GPT 95.2, FFDNet-L 93.0.
- **Read:** bulk is worth about +2.

**7. Three classes (text / choice / signature).** 11-13 to 11-14
- **Backbone:** COCO start.
- **Data:** bulk + manual, with Jev labelling about 16,500 signatures on bulk pages.
- **Why:** let the model type fields itself instead of a separate typing step.
- **Changed:** three classes instead of one.
- **Result:** 93.4. Signatures 61 from the model alone, 82 with the offline judge (87.9 with the online step, which
  uses Jev). CommonForms 89.4 (FFDNet-L 91.7).
- **Read:** finding is as good as before, but signatures are the weak class.

## Section 2: scoring rule changed 11-20, new by-side key, 1,067 test pages

**8. Augmentation pilots.** 11-21 to 11-22, 12:40 am
- **Backbone:** COCO start.
- **Data:** manual, short runs.
- **Why:** pick a robustness setting.
- **Changed:** no augmentation vs light vs medium; also measured noise between identical reruns.
- **Result:** reruns differ by up to 1.3. Speckle + noise helps on damaged pages; tilt hurts.
- **Read:** use speckle + noise, no tilt, no mirroring. Treat differences under about 1.3 as noise.

**9. First run from a dataset build, two seeds.** 11-23, 2:25 am
- **Backbone:** COCO start.
- **Data:** manual.
- **Why:** a reproducible baseline built at a known commit.
- **Changed:** training data now comes from the dataset build.
- **Result:** 89.1 and 88.8. FFDNet-L 90.1, Gemini 93.3.
- **Read:** the new baseline.

**10. Resolution test (1344 and 1568 px).** 11-23 to 11-24, 9:40 am
- **Backbone:** COCO start.
- **Data:** manual.
- **Why:** does even higher resolution help?
- **Changed:** resolution.
- **Result:** 1344 no change; 1568 maybe +0.5, at twice the training time.
- **Read:** within noise. Stay at 1120.

**11. Bulk + manual on the build.** 11-23, 11:34 pm
- **Backbone:** COCO start.
- **Data:** bulk (painted) + manual.
- **Why:** does bulk still help on the new key?
- **Changed:** added bulk.
- **Result:** 89.4, against 89.1. Recall up about 2 to 3, precision down about 1 to 2.
- **Read:** a modest but consistent gain.

**12. Paint test.** 11-24
- **Backbone:** COCO start, 6 passes.
- **Data:** a subset of bulk (3,832 forms) + manual.
- **Why:** is painting over unlabelled boxes on bulk pages hurting?
- **Changed:** painting on vs off.
- **Result:** 88.5 vs 88.5. Off: recall +0.6, signatures +3.2.
- **Read:** painting dropped.

## Section 3: comb key (combs split into cells and grouped), 1,048 test pages

**13. Main model with grouping built in.** 11-24, 9:51 pm to 11-25, 12:07 am
- **Backbone:** COCO start; 4 classes (a text group's outline added); 500 slots; speckle; kept and stopped by our
  own val score.
- **Data:** manual.
- **Why:** teach the main model to group comb cells and multi-box dates.
- **Changed:** outline class, more slots, our own stopping rule.
- **Result:** 90.5 answers found (FFDNet-L 90.3, Gemini 93.5). 86.5 without the outlines. Signatures 46.
- **Read:** grouping is worth about 4 points. The low signature score comes from data: 2,880 signature boxes against
  about 20,000 when bulk was included.

**14. Three folds of run 13's recipe.** 11-25, overnight
- **Backbone and data:** same as run 13.
- **Why:** how much does the score swing between splits?
- **Changed:** held-out forms.
- **Result:** folds 1 / 2 / 3 scored 88.8 / 90.6 / 94.4, against 90.5 on the test side.
- **Read:** a wide spread, about 6 points. Fold 1 is heavy on combs; fold 3 is easy.

**15. Fused model (words added to the image model).** Launched 11-25, about 2:20 am; still running
- **Backbone:** run 13's model with the page's words painted onto its feature grid.
- **Data:** manual.
- **Why:** read the caption next to an empty line so signatures get typed right.
- **Changed:** text input.
- **Result so far (val, pass 11):** signatures 63 vs 42 for run 13; answers found 86.7 vs 87.9 so far.
- **Read:** the words clearly help with signatures. The test side will decide.

## Side models

**Pair grouping model.** 11-19 and 11-24
- **Backbone:** ResNet-18 from ImageNet weights.
- **Data:** manual.
- **Why:** replace Jev's grouping offline.
- **Changed:** on 11-24, retrained on comb groups.
- **Result:** on 11-19 it matched Jev (61.5 vs 62.3). On 11-25, on run 13's boxes: 91.6 answers found and grouping
  93.3, above the outline class (84.7).
- **Read:** the best grouper we have.

**Text branch.** 11-25, 2 to 3 am
- **Backbone:** a small 4-layer transformer trained from scratch on boxes plus nearby words.
- **Data:** manual.
- **Why:** type and group fields from text in one step.
- **Changed:** new model.
- **Result:** signatures 73 on correct boxes, 64 on the main model's boxes. Grouping 86, behind the pair model's 93.
- **Read:** text helps typing, but combs are visual. That result motivated run 15.

**Local Jev stand-ins.** 11-19, rescored 11-23
- **Backbone:** small open vision models (d1-2B, h2o-lightning-4b), no training.
- **Data:** none.
- **Why:** remove the last API call.
- **Changed:** zoomed-in questions.
- **Result:** signatures 85.2 vs judge alone 82.2 vs Jev 87.4.
- **Read:** they recover about 60% of what Jev adds.

## Where it stands

About 90.5 to 91.6 answers found against Gemini's 93.5. Signatures and the spread between splits are the open
problems, and run 15 is the next result due.
