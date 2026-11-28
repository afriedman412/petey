# Literature: form-field detection with the page's words fed in (2026-11-25)

Andrew (2026-11-25, 2:30 am): "can you do a quick literature search to see if anyone's done this approach already?"
The approach: one model that takes the page image and the page's words (with positions) and finds the field
boxes, types them and groups them. A research agent's web search, lightly edited; links are to arXiv where found.

## Short answer

No published single model does this for form fields. The closest is AcroMELD (Aug 2026), which fuses PDF primitives
(words, rules, rectangles) into a query-based detector and has a learned "same field" pair head, but it reports no
image-only ablation, is single-author and not peer reviewed. The published form-field detectors (FFDNet / CommonForms,
FFDetr, Mind the Gaps, AutoFormBench) are all image only. Text-fused detection is well established in document layout
analysis (VGT, M2Doc, UniHDSA, DLAFormer, Detect-Order-Construct), and relation heads on decoder queries are a known,
working pattern for grouping.

## Image + words detection for documents

- **VGT, Vision Grid Transformer** (ICCV 2023, https://arxiv.org/abs/2308.14978). Two streams: a ViT on pixels and a
  grid transformer over a 2D grid where every pixel inside a word box carries the word's token embedding (empty
  pixels a [PAD] embedding); the two feature pyramids are summed. Over DiT-B (image only): PubLayNet 94.5 to 96.2,
  DocBank 79.6 to 84.1, D4LA 67.7 to 68.8; the gains sit in the text-semantic classes (title, caption, date). Text-free
  regions get [PAD], which cuts false positives. The design leaves deformable attention untouched and represents
  empty fields (blank grid, box drawn in pixels).
- **LayoutLMv3 as a detector backbone** (2022, https://arxiv.org/abs/2204.08387): 95.1 vs DiT-B 94.5 on PubLayNet.
  VGT notes that without the text fed at detection time it is worse than DiT: the text has to be an input.
- **M2Doc** (AAAI 2024, https://github.com/johnning2333/M2Doc): a pluggable early fusion (text embeddings aligned onto
  the image feature map) plus late fusion (text pooled per query), plugged into DINO (a DETR) and Cascade Mask R-CNN;
  DINO-R50 89.3 mAP on DocLayNet. The one published recipe for adding text to a DETR at both pixel and query level.
- **DocTr** (ICCV 2023, Amazon, https://arxiv.org/abs/2307.07929): deformable-DETR vision encoder, BERT language
  encoder with 2D layout embeddings, two cross-attentions per decoder layer (deformable over image features, plain
  over language tokens). Removing the language conditioning drops CORD F1 94.4 to 90.7. The cleanest template for a
  second, non-grid token stream in a deformable DETR.
- **Grounding DINO** (2023, https://arxiv.org/abs/2303.05499): image-to-text and text-to-image cross-attention in a
  feature enhancer, decoder attends to both. The standard answer to "deformable attention only samples a grid".
- **DLAFormer** (2024, https://arxiv.org/abs/2405.11757), **UniHDSA** (2025, https://arxiv.org/abs/2503.15893),
  **Detect-Order-Construct** (2024, https://arxiv.org/abs/2401.11874): deformable-DETR based, OCR lines encoded by
  BERT and late-fused; D-O-C reports +4.66 mAP from the text modality, mostly on semantic classes.
- **DoPTA** (2024, https://arxiv.org/html/2412.12902v2): text only in pretraining, OCR-free at inference; +0.4 to
  +2.7 over DiT-B. An alternative if fusion proves fragile.
- Counterpoint: **DocLayout-YOLO** (https://arxiv.org/abs/2410.12628) and PARL argue vision-only now matches VGT and
  LayoutLMv3 on layout analysis at far lower latency. None of these detect empty fields.

## Form fields

- **CommonForms / FFDNet** (WACV 2026, https://arxiv.org/abs/2509.16506): YOLO11 from scratch at 1216 px, image
  only; FFDNet-L 81.0 mAP50-95 (text 71.4, choice 78.1, signature 93.5); about 20 points between 640 and 1536 px.
  Says signature detection "requires a weak form of OCR" for indicator words; grouping listed as future work.
  FFDetr (https://huggingface.co/jbarrow/FFDetr) is RF-DETR medium on CommonForms, image only, no paper.
- **Mind the Gaps / mini-CommonForms** (Sept 2026, https://arxiv.org/abs/2609.23679): 65k-page curated subset; eight
  image-only detectors; attribution analysis shows detectors lean on adjacent label text rather than field interiors,
  fields are "defined by layout structure and whitespace"; cleaning labels gave over 5 mAP.
- **AcroMELD** (Aug 2026, https://arxiv.org/abs/2608.22338): page image plus up to 512 PDF primitive tokens, 896
  queries (visual, primitive-seeded, learned), a link head whose pairs are positive when both boxes overlap one ground
  truth field (a duplicate merger, not an answer grouper). Internal F1 0.934, external 0.848, zero external signature
  recall. Closest prior art.
- AutoFormBench (2026, https://arxiv.org/abs/2603.29832) and FormGym (2025, https://arxiv.org/abs/2506.14079):
  image only. No Adobe, Microsoft or Google paper on detecting fillable fields on blank forms was found. No paper was
  found that groups comb cells or date boxes into one answer.

## Grouping inside a detector

- Relation heads on decoder queries: DLAFormer, UniHDSA and Detect-Order-Construct score pairs of queries with a
  bilinear product of two projections (plus a box-delta MLP), softmax or BCE over candidates; DocTr's affinity matrix
  does the same. Proven for line-to-region grouping and reading order in document DETRs.
- A parent "group" box as its own class: TATR / PubTables-1M (CVPR 2022, https://arxiv.org/abs/2110.00061) detects
  table, row, column and spanning cell as classes and derives cells by intersection; TSRFormer recovers spanning
  cells with an adjacent-cell relation network. Our outline class is this precedent.

## What it suggests for us

- Fusion with the best evidence for an RF-DETR: **early fusion on the feature grid** (VGT / M2Doc): render the word
  embeddings into a grid at backbone resolution and add it into the pyramid before the encoder; empty regions carry
  an explicit "no word" embedding; deformable attention untouched. Second choice: a separate word-token stream with
  a second cross-attention in the decoder (DocTr / Grounding DINO). Cheapest and clearest ablations: the first.
- Expected gain is modest and class-specific: +1 to +5 mAP in layout work, where text semantics matter. For us:
  signatures and typing first, raw box recall less.
- Pitfalls: detectors already over-rely on neighbouring label text (Mind the Gaps), so words may deepen that bias on
  empty boxes; handle the no-word case explicitly; structure-seeded queries overfit a corpus (AcroMELD's external
  collapse); resolution dominates (FFDNet's 20 points), so fusion must not force a downscale; cap the token count.
- Grouping: a bilinear pair head on decoder queries beside the outline class, both proven in document DETRs,
  neither published for form fields.
