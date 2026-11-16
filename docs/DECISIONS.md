# Decision log
- Froze the cold-build reader before any blind run; tuned variants run only as ablations afterward.
- Retired v7 (10 features tuned on 4 seen forms): no consistent blind gain across six batches, sometimes harmful.
- v8 box guard: single diagnosed cause (OCR word boxes erase fused checkboxes). Safe, modest; kept as a candidate.
- Chose grid-first: recover the lattice and infer fields from it; underlines are the outliers.
- Rejected parameterising everything: knobs only for genuine conventions (fill/colour, ink threshold).
- Rejected issuer as an input: too few forms per issuer; rules must hold per field, per form, computed from the page.
- Tried a learned (gradient-boosted) confidence model: learned dev-set quirks ("gray = blocked", "both readers agree")
  and under-trusted correct fields on unseen forms. Replaced with programmatic tiers + named adjustments.
- Harness: bake appearances when flattening; exclude push buttons; shaded-cell exclusion with a recorded threshold.
- 2026-10-17: Indra OCR is not a threat (no fields or types) and matching it is not a goal; stopped the page-reader
  prototype after OmniParseBench (`page-reader-prototype` branch, RESULTS "Indra OCR, and a code-only page reader").
  Possible later use: a broken-text-layer gate with Indra's OCR as the fallback.
- 2026-11-05: the repo splits into three: the dataset with its runner (the key builder and scorer, which judge any
  method's predictions and so never import petey), the web app (the review page), and the petey package, which the
  app imports wholesale and which replaces petey on PyPI. First step: `petey_dataset` (the dataset reader, lifted out
  of `hand_review`) and the edit helpers moved into the package (`validate/edits.py`); no behaviour change (the key
  and the tuning set rebuild byte-for-byte the same). The two standalone Groups / Add servers (ports 5006 / 5007,
  superseded by the review page) are gone.

- 2026-11-16: building a blueprint needs a blank form. A filled copy is an input to extraction only, never to
  construction. Measured on 26 filled copies of 14 val / test forms (RESULTS "Building from a filled form"): the
  offline detector loses a fifth of the fields that have a value written in them (fields found F1 89.7 blank -> 83.3
  filled, all of it recall), because it learned that a field is an empty box. Andrew: "this doesn't work".
