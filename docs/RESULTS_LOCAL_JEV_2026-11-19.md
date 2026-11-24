# Local stand-ins for Jev, 2026-11-19 (overnight run)

You asked whether local decision models (Laya, Jeff, OpenJev, or others) can reproduce the results we get with Jev,
on laptop-class hardware. This page answers that. Everything lives in
`/Users/user/Documents/code/petey-dataset/runs/local_jev_2026-11-19/`.

## Short answer

- **Grouping (Jev's joins): yes.** A small image model trained on the answer key's own groups matches Jev. On the
  test pages it scores 61.5, against Jev's 62.3, with each one's cut picked on the validation pages. It runs fully
  offline in about 6 ms a question on a laptop-class GPU, or 0.14 s on CPU alone.
- **Signatures (the signature step): about 60% of the way.** No local model fully reproduces Jev here.
  - On the production path's signature step: the judge alone 82.2, Jev 87.4. The best local stand-ins reach 85.4 and
    85.2, both through llama.cpp and both asked a zoomed version of each question:
    - h2o-lightning-4b: Apache license, 4.5 GB at Q8, 0.43 s a question.
    - Liquid d1-2B: LFM 1.0 license, 1.9 GB at Q8, 0.17 s a question.
  - "Zoomed" means each question gets the region around its box, with that box outlined in blue, instead of the whole
    page with ~60 numbered boxes.
  - On the blueprint-field version of the test, d1-2B zoomed nearly matches Jev: 0.951, against 0.909 for the judge
    alone and 0.959 with Jev.
  - Mixing it with h2o or with our trained crop model did not improve on validation, so the single model is the pick.
  - About 3.6 ms per field of the page, all told (453 questions on the 430 test pages).
- **Off-the-shelf local decision models fall short when asked Jev's whole-page questions as they are.**
  - h2o-lightning-4b, Liquid d1-2B / d1-3B, OneJev1.6-4B, Valen-Decision 0.8B / 2B and vllm-d3-edge all move the
    signature score by a point or less, and some lower it. They only help once the question is zoomed.
  - The text-only ones (Laya, Jeff, JevK5) cannot answer these questions at all: every Jev question here is a
    question about the page picture.
- **Hosted references** (your keys, not offline):
  - Liquid's hosted d1 comes closest to Jev on signatures: 86.6 against 87.4.
  - OpenAI Decisions (gpt-6-luna) gets 84.9.
  - Both trail Jev and the trained local model on grouping.
- **Liquid publishes d1 open weights, but they are not the hosted model.** Run locally through Liquid's own code, the
  open d1-3B gives mushy answers (0.7 to 0.9 on nearly every box). It agrees with the hosted d1 on only 77% of the
  questions; the hosted d1 agrees with Jev on 95%.

## What Jev does in the pipeline, and what was tested

Jev answers three questions in the current pipeline. Each eval below records the exact requests Jev was sent: the page
image with every box outlined and numbered, plus the questions. Each stand-in answers the same requests, and the rest
of the pipeline runs unchanged. Replaying Jev's own recorded answers reproduces Jev's scores exactly on all four evals,
so the harness adds nothing.

| eval | what Jev decides | where | requests / questions | without Jev | with Jev |
|---|---|---|---|---|---|
| 1. signatures on blueprint fields | is this field where a person signs? (the fields the judge is unsure of) | val + test sides of split v2, the blueprints' own fields | 924 / 1,891 | test F1 0.909 | 0.959 |
| 2c. signature step, production path | the same question, on the three-class detector's boxes | the 430 test pages | 202 / 453 | signatures F1 82.2 | 87.4 |
| 2. signature step, older online path | the same, on the v2 detector + typing models | the 430 test pages | 200 / 460 | 81.7 | 87.9 |
| 3. grouping joins | do these two checkboxes answer the same printed question? | the hybrid on the 430 test pages (v2 boxes, typing models of 11-12) | 652 / 9,254 | grouped pairs F1 45.5 | 59.7 (cut 0.7) |

Eval 2c is new tonight: no one had run Jev on the production path's signature step before. It cost $0.06 of Jev calls.
Jev is worth 5.2 points there.

The first pass is the one in production now.
- The signature judge is the same model everywhere (model.json, 11-11).
- Eval 2c uses the production detector (3c, pass 16).
- Evals 2 and 3 use the v2 detector with the typing models refit on 11-12. That is the exact setup behind the
  "online pipeline" numbers in the 11-14 handoff (87.9 / 59.7), checked by reproducing them to the token.
- An earlier version of eval 3 used the older built-in typing weights and was redone before any stand-in was scored.

### Keeping the comparison fair

- **Signatures: blend per stand-in.**
  - The signature step blends the judge with Jev (0.4 / 0.6 weights, cut 0.45); those numbers were picked for Jev on
    eval 1's validation side.
  - Each stand-in gets its own blend, picked the same way. The evals 2 and 2c columns use that blend.
  - A model screened only on eval 2c used Jev's blend, and is marked. For models whose answers are mushy this matters
    a lot: Liquid d1-3B scores 78.5 with Jev's blend and 82.7 with the hosted d1's.
- **Grouping: cut per stand-in.**
  - Joins are kept above a cut, 0.7, picked for Jev on 10-15 data.
  - Each stand-in's cut was picked on the 444 validation pages, using the key's own boxes to stand in for the detector
    (the detector has no predictions there), then scored once on test.
  - Jev's own best validation cut is 0.6, which gives 62.3 on test, against 59.7 at 0.7. **So lowering the
    production cut to 0.6 is worth 2.6 points of grouping with Jev as it is.**
- **Laptop-class hardware.**
  - The local models ran on a g4dn.xlarge: one T4 GPU, 4 CPUs, 16 GB of memory. For this work it is roughly a
    mid-range gaming laptop (RTX 4060 class), somewhat faster than your M1 Pro.
  - Each model had to fit about 8 GB of GPU memory (Valen is the exception, see below). Times are per question,
    measured there.
- **Noise.** The signature evals rest on 327 signatures in the key, so differences under about a point are noise.

## Results

### Signatures

F1 on the signatures (the printed type). Evals 2c / 2: the whole test side through the pipeline. Eval 1: test F1 with
the judge.

| stand-in | kind | eval 1 | **eval 2c** | eval 2 | s / question (T4) |
|---|---|---|---|---|---|
| none: the judge alone | | 0.909 | 82.2 | 81.7 | |
| **Jev** (hosted, the reference) | decision API | **0.959** | **87.4** | **87.9** | |
| Liquid d1, hosted | decision API | 0.952 | 86.6 | 86.3 | 0.17 (API) |
| OpenAI Decisions, gpt-6-luna | decision API | 0.948 | 84.9 | 85.9 | 0.21 (API) |
| **h2o-lightning-4b, zoomed questions** | open decision model, local | 0.941 | **85.4** | 83.4 | 0.43 |
| h2o-lightning-4b zoomed + crop model mix (0.5 / 0.5, picked on eval 1 val) | local | **0.952** | 84.8 | | 0.45 |
| **Liquid d1-2B, zoomed questions** | open decision model, local | 0.951 | **85.2** | 84.2 | 0.17 |
| vllm-d3-edge, zoomed questions | open decision model, local | | 83.3 * | | 0.14 |
| Liquid d1-3B, zoomed questions | open decision model, local | | 77.4 * | | 0.26 |
| **crop model mix (local + wide window)** | trained here, local | 0.942 | 83.6 | 83.8 | 0.02 |
| crop model, local window (v1) | trained here, local | 0.924 | 83.5 | 83.3 | 0.02 |
| crop model, local window (v2, more data) | trained here, local | 0.931 | 83.4 | 82.4 | 0.01 |
| crop model, wide window | trained here, local | 0.928 | 83.0 | 83.3 | 0.02 |
| h2o-lightning-4b (Q8, llama.cpp), whole page | open decision model | 0.932 | 83.6 | | 1.2 |
| OneJev1.6-4B (Q8, llama.cpp), whole page | open decision model | | 82.5 * | | 1.6 |
| Liquid d1-2B (Q8, llama.cpp), whole page | open decision model | 0.921 | 82.9 | | 0.5 |
| Liquid d1-3B (Q8, llama.cpp), whole page | open decision model | | 78.5 * (82.7 with hosted d1's blend) | | 0.8 |
| Valen-Decision-1.5-0.8B (ONNX fp16), whole page | open decision model | | 81.9 * | | 1.2 |
| Valen-Decision-1.5-2B (ONNX fp16), whole page | open decision model | | 81.6 * | | 2.8 |
| vllm-d3-edge (Q8, llama.cpp), whole page | open decision model | | 78.6 * | | 0.7 |
| Intern-Decision-2B (PyTorch fp16) | open decision model | | stopped: 35 s a question | | 35 |

`*` screened with Jev's blend (no eval 1 run, so no blend of its own). Whole-page runs were not taken further: zooming
beat the whole page for every model tried.

**Why zooming matters.** Jev reads a 1,568-pixel page with every box numbered and finds the one asked about. The small
models do not.
- They shrink the page to their own image budget: d1 uses about 2,100 tokens for the whole prompt, picture included.
- At that size the small print and the tiny red number tags blur.
- Cutting the region around the asked box (300 px either side, 150 px above and below, at full resolution) and
  outlining the box in blue lets them read the caption. Jev's question is reworded to point at the blue box.
- That turned h2o-lightning from 83.6 into 85.4, d1-2B from 82.9 into 85.2 and vllm-d3-edge from 78.6 into 83.3. It is
  also 2 to 3 times faster: one small picture per question instead of the whole page.
- A larger window (500 px either side, 200 above and below) did not help d1-2B: 0.897 against 0.902 on eval 1's
  validation side, and 85.4 against 85.2 on eval 2c, within noise.
- The open d1-3B stays mushy either way.

### Grouping (eval 3)

Grouped pairs F1 on the 430 test pages.

| stand-in | cut picked on validation | **test F1** | test F1 at its best test cut (an upper bound) | s / question |
|---|---|---|---|---|
| none: layout rules alone | | 45.5 | | |
| **Jev** | 0.6 (val 76.3) | **62.3** | 62.8 (cut 0.5) | |
| **pair model** (trained here, local) | 0.6 (val 77.5) | **61.5** | 61.6 (cut 0.5) | 0.006 (T4), 0.14 (4 CPU threads) |
| Liquid d1, hosted | not run on validation | | 55.6 (cut 0.6) | 0.07 (API) |
| OpenAI Decisions | not run on validation | | 52.0 (cut 0.5) | 0.04 (API) |
| Liquid d1-2B, zoomed (local) | 0.8 (val 65.5) | 45.5 | 45.7 (cut 0.7) | 0.13 |
| h2o-lightning-4b, zoomed (local) | 0.9 (val 65.4) | 45.5 | 49.8 (cut 0.6) | 0.34 |

- **Stable across cuts.** The pair model scores 61.1 to 61.6 at every cut from 0.5 to 0.95; it needs no tuning. Jev
  swings from 49 to 63.
- **How it errs.** Its joins are less precise than Jev's (82% against 93% at cut 0.6) and reach more groups.
- **Hosted models.** Both lose precision badly on this question (63% and 77%).
- **Off-the-shelf local models on grouping, zoomed: no help.**
  - d1-2B and h2o-lightning-4b, each zoomed on the two boxes, reach about 65 on validation (Jev 76, the pair model 77).
  - On test their joins add nothing over the rules: 45.5 at their validation cuts, at most 49.8 at any test cut.
  - d1-2B calls only 6% of pairs above 0.8 (Jev 25%, the pair model 46%).
  - Whole-page grouping was not run on the local models: the whole page did worse than zoomed on every signature
    test, and it costs 1.5 to 4 hours per model.

## The two trained models

Both are an ImageNet ResNet-18, fine-tuned for a few minutes on the T4. Each looks at a crop of the same page picture
Jev gets, with the asked box (or pair) outlined in blue. **Both learn from your validated labels only (split v2's
train side), never from Jev's answers**, so neither depends on Jev at any stage.

- **Signatures (crop model).**
  - Training data: every signature field on the train side's blueprints (3,163), every field with a signing word near
    it (3,060), and other fields from the same pages and from ordinary pages: 30,534 crops in all.
  - Two windows:
    - "Local": 150 px either side of the box, 60 px above and below.
    - "Wide": the page's full width in a band around the box.
  - Each window catches cases the other misses. For example, the local window cuts off a long caption on its left
    ("Signature of Fire Marshal or Designee:"); the wide window reads it.
  - The mix weight between the two (0.5) was picked on eval 1's validation side.
- **Grouping (pair model).**
  - Training data: every pair of checkboxes the grouping step would ask Jev about on the 1,873 train-side key pages
    (41,106 pairs, 47% in one group).
  - A positive label means the two boxes are in one key group.
  - The crop is the two boxes plus 80 px around them.
  - On held-out train-side forms it calls pairs at F1 0.91.

Weights are in `runs/local_jev_2026-11-19/models/`, about 45 MB each.

## Notes on each off-the-shelf candidate

- **Text-only, ruled out**: Laya (Convai), Jeff (Qwen3.5 fine-tunes), JevK5, Julia, kev, NanoJev, Verdict. They
  cannot read the page picture. Jev's questions here are all about where a box sits and whose caption it is.
- **OpenJev (razorback16, DiffusionGemma 26B-A4B)** needs about 16 GB just to load. Its GGUF is 19 GB at Q4. Too big
  for a laptop, and its weights are non-commercial.
- **Qwen3.5-based models are slow on laptop-class GPUs.**
  - Most open decision models are built on Qwen3.5: Intern-Decision, Valen, OneJev, vev, StartLux, imajev.
  - Qwen3.5's fast attention kernels need a newer GPU than a T4 (or an RTX 20-series). Through plain PyTorch they fall
    back to a slow path: Intern-Decision-2B took 35 s a question, and a 4-bit Qwen3.5-4B took 26 s.
  - llama.cpp and ONNX builds avoid that. Every model scored above ran through one of the two.
- **Valen-Decision-1.5** (Apache) runs through its ONNX build. Its memory pools grow and never shrink: the 2B peaked
  at 12–15 GB of GPU memory and needed requests split in halves when it ran out. It does not fit an 8 GB laptop GPU
  as packaged.
- **StandardOne-3B**: llama.cpp could not attach the image to its prompt ("media markers do not match"). Its authors
  list images as unvalidated. Not scored.
- **Non-commercial weights, not run**: vev-4b-v2, StartLux-Decision, laya-vision. A product cannot use them as they
  are.

## What needs your call

1. **Wire the pair model in place of Jev's joins?** It matches Jev on grouping, fully offline, with no tuning, and
   removes the larger of Jev's two jobs (9,254 of the 9,707 questions on the test side). This would be a code change
   to the grouping step (flat_light / cheap_groups) plus a test. Not done; it needs your go.
2. **Lower the join cut to 0.6 while Jev is still in use?** That is 2.6 points of grouping on today's pipeline, picked
   on validation.
3. **Signatures: replace Jev's signature questions with d1-2B or h2o-lightning-4b on zoomed questions?**
   - Either gets about 60% of Jev's gain on the production path (85.2 / 85.4 against 82.2 and 87.4), fully offline.
   - Either runs on llama.cpp, which runs on your Mac through Metal; there are no M1 timings yet, see 5.
   - The license is the deciding difference:
     - h2o-lightning-4b is Apache.
     - d1-2B is half the size and 2.5× faster, but under Liquid's own LFM 1.0 license. As I understand it, that allows
       commercial use below a revenue threshold; check the terms before shipping it.
   - Wiring either in means a llama.cpp server or library in the pipeline, the zoom crop and its question, and the
     blend picked on eval 1 val (d1-2B: weight on the judge 0.4, cut 0.6; h2o: 0.5, 0.55). It is a code change and
     needs your go.
   - To close the rest of the gap:
     - Fine-tune d1-2B (or h2o) on the train side's signature questions, the same labels the crop model used, about a
       day on a GPU box. The jump from whole page to zoomed suggests the models have room once they can read the
       caption.
     - More signature examples would feed both that and the crop model; your offer to review more bulk forms would
       supply them.
4. **The three-class detector's training labels** still carry Jev's answers: 16,532 scraped signatures, checked by
   Jev on the 26,044 boxes the judge was unsure of. The crop model or a fine-tuned model could relabel them without
   Jev, but that means retraining the detector.
5. **Blocked tonight, needs your OK:**
   - **Installing third-party packages on your Mac** (OneJev's qev from GitHub) was refused by the permission check,
     so there are no M1 timings. Only the box was used.
   - **Valen's free hosted API** (no account) was refused as an unsanctioned service. It would show whether Valen's 4B
     does better than the local 2B. The zoomed question was never tried on Valen (ONNX) or OneJev (qev), only on the
     llama.cpp models.
   - **M1 timings** for the recommended pieces need either llama.cpp's newer build (yours is from brew, build 11146)
     with d1-2B / h2o downloaded (2–5 GB), or torch for the two trained models. Both are installs on your Mac; say
     the word.
   - **No M1 test through Ollama.** Your Ollama models (including Liquid's LFM2.5-VL 1.6B / 3B) went in tonight's disk
     cleanup with another chat, and I did not download them again.
   - **Disk.** Tonight's run uses about 1.5 GB on the Mac: the run folder 0.8 GB, new prediction folders 0.75 GB. Free
     space was 6 GB during the night, while Time Machine's local snapshots held the cleanup's files. It reads 146 GB
     this morning.

## Costs

- **Hosted calls**: OpenAI Decisions $0.87, Liquid d1 $0.24, Jev $0.10 (the production-path reference, the
  grouping-step rerun and the validation-side grouping questions). Total about $1.20.
- **Laptop-class box** (g4dn.xlarge, $0.53 an hour): 7.25 hours (05:09 to 12:24 UTC), about $3.80. Its 200 GB disk costs about $16 a month while it exists.

## Where things are

- **Run folder** `petey-dataset/runs/local_jev_2026-11-19/` (git-ignored, like the rest of `runs/`):
  - `hook/sitecustomize.py`: record / capture / replay of Jev's one request function.
  - `rec/`: the recorded requests and page images per eval.
  - `ans/`: every stand-in's answers.
  - `scores/`: score text per stand-in and the cut sweeps.
  - `score.sh <stand-in>`: replays and scores one stand-in on every eval.
  - `summary.py`: the table above.
  - `backends.py`: one class per stand-in.
  - `crops.py`, `pairs.py`, `train_crops.py`: the two trained models.
  - `models/`: their weights.
- **Training crops** live on the box only, under `~/lj/crops_*` and `~/lj/pairs_train`. The Mac copies were removed to
  save disk; the label files were kept, and `crops.py` / `pairs.py` rebuild the images.
- **Predictions added** to `runs/benchmark/predictions`:
  - `rfdetr_3c_both_e30__jev_sig`: Jev on the production path, new.
  - `rfdetr_v2_both_typing_sigl`: no Jev, eval 2.
  - `rfdetr_v2_both_e3_jev`, `rfdetr_v2_both_e3b_*`: the grouping reruns.
  - `keyboxes_val`: the key's boxes on the validation pages.
  - One `..._<stand-in>_sig` / `_e3_<stand-in>` folder per scored stand-in, plus symlinks named `<prediction>__<stand-in>`.
- **The box**: EC2 i-0f7ccbc672fc3dc8d (g4dn.xlarge, us-east-2, tag petey-laptop-sim), **stopped** 12:24 UTC.
  - Its disk holds the training crops, all candidate weights (`~/models`), llama.cpp built for the T4, the uv
    environments for Valen, Intern-Decision and qev, and `~/lj` (the queue, answers and logs).
  - Restart it to keep going, or terminate it when done (your call). It reuses the training box's key and security
    group.

## Addendum 2026-11-23: Illuin's IVE-4B and Ivonnet-0.8B

Two open decision models released 2026-11-23 (Apache 2.0, Qwen3.5 base, their own `decision_model` package), asked
the same zoomed signature question as d1-2B and h2o, on the same laptop-class box (T4). Backend `ive_zoom` in
`backends.py`.

**Rescored on today's key.** The key was rebuilt on split v4 (2026-11-22), so every reference moved: Jev 85.2 on
eval 2c (was 87.4), the judge alone 80.3 (was 82.2), and eval 1 now replays 1,470 of the 1,891 recorded answers (552
requests changed with the blueprints). d1-2B, h2o and Jev were rescored the same way; the 11-19 score files are kept
in `scores_before_2026-11-23/`.

| stand-in (zoomed) | eval 1 test F1 | **eval 2c** | s / question (T4) | GPU memory |
|---|---|---|---|---|
| none: the judge alone | 0.909 | 80.3 | | |
| Jev (hosted) | 0.949 | **85.2** | | |
| Liquid d1-2B | 0.945 | **82.9** | 0.17 | ~2 GB (Q8) |
| IVE-4B | 0.938 | 82.4 | 0.69 | 9.5 GB (fp16) |
| Ivonnet-0.8B | 0.931 | 81.8 | 0.27 | 2 GB (fp16) |
| h2o-lightning-4b | 0.933 | 81.6 | 0.43 | ~4.5 GB (Q8) |

- Neither beats d1-2B; the 4B is level with it within noise (about a point here). Quantizing the 4B was not tried:
  it cannot gain.
- Ivonnet's answers are mushy (55% between 0.3 and 0.7; d1-2B 20%, the 4B 15%, Jev 8%).
- Running them on a T4: float16 (the package assumes bf16, which a T4 lacks), and a shorter warm-up (its 16k-token
  warm-up row runs out of memory). Their flash-linear-attention kernels do run on the T4, unlike the Qwen3.5 models of
  11-19 through plain PyTorch. Those kernels are NVIDIA-only, so on a Mac 3 of 4 layers would take the slow path.
- Box time about 1.5 hours (~$0.80); no hosted calls.
