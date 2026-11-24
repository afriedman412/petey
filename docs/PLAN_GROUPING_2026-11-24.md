# Plan: grouping in the key, the scores and training (2026-11-24)

Decided with Andrew in the 2026-11-24 chat (session 5d09b9ee). Combs are now split into their boxes and grouped, so
a comb's value is only right if its boxes are found **and** grouped. Grouping has to be in the key, in the scores and,
if the numbers say so, in training. This plan says in what order. Nothing here is built yet.

## Where things stand (2026-11-24)

- **The labels.** Every comb in the manual library is split into one field per printed box, the boxes one text group,
  in review-page drafts for Andrew's check (scratchpad `comb_count/convert.py` and the passes after it; counts in the
  combs memory note). A comb that was one part of a grouped value took the whole group with it; a new group's kind
  came from Jev (ten kinds: date, phone, currency, ID, ZIP / postal code, state, unit, quantity, text, time; unclear
  is ID). Not covered: chunks of one value that were never grouped (ZIP+4), printed boxes outside the old field, combs
  with no field at all. Linking neighbouring chunks by rule or by Jev was tried and made things worse (Jev's "same
  answer" calls 13 right of 30); Andrew: "we are making this worse with more rules". Those stay as they are.
- **The key** (`petey_dataset/benchmark/key.py`) keeps option groups and the text groups of the counted kinds only
  (`split_types.counted()`: date, phone, ID). A comb's other kinds (currency, postal code, ...) are not in it.
- **The scorer** has grouping scores since 11-20 (`GROUPING_METRICS.md`: B-cubed F1 headline, exact groups, MUC, pairs),
  reported apart from boxes; text groups were left out of them (uneven key coverage), and grouping was left out of
  the headline (Andrew, 11-20: "leave grouping out for now").
- **Training** is boxes and their type (three classes). Grouping on 11-20 was a step after the detector: rules 80.3,
  rules + Jev 89.0 B-cubed on the 430 test pages (choice groups), against Gemini 95.3 and GPT 95.4. The candidate
  pairs (3 nearest within 160 pt) capped a perfect judge at 89.7; the 10 nearest within 400 pt at 99.2.

## The plan, in order

1. **Saves first.** The key is built from the blueprints (and from open working copies, which it reads as they
   stand), so Andrew's spot checks and saves come before any rebuild. Then commit the blueprints and today's code.
2. **Comb groups into the key.** The key builder takes every group whose fields came from a comb split (and the
   counted kinds as now). Other text groups (a name or address written in parts on a line) stay out: their coverage
   is still uneven. Rebuild by side on split v4 (`update-key`); report what changed per side.
3. **Score grouping beside the boxes.**
   - Grouping B-cubed and exact groups, reported for choice groups and text groups apart.
   - A new **answers found** figure: an answer counts once; a grouped comb is found only when all its boxes are found
     and grouped together, a single field when its box is found. This is the number closest to extraction.
   - Box F1 stays as it is, but the key now has the boxes, so every earlier prediction (ours, FFDNet, Gemini, GPT)
     is rescored against the new key. The comparison restarts here; old numbers are not comparable with new ones.
4. **Measure what we have before training anything** (reuse before rebuilding). On the current detector's output
   (manual-only build f3b20fb1 and the bulk + manual run), with the new key: grouping by the 11-20 rules, rules + Jev,
   and the 11-19 pair model. Comb boxes are neighbours of one size, so this may already be high for text groups.
   That is the baseline, by kind and by group size.
5. **Train grouping only if the baseline falls short**, manual-only (bulk pages have no groups), one change at a time:
   - a **group outline class** in the same detector: the outline of each group drawn as one more box; a box belongs
     to the outline it sits in. Cheapest, no new model; fits combs (their boxes are always together).
   - or a **pair judge** on wider candidates (10 nearest within 400 pt, where the 11-20 ceiling was 99.2), average
     linkage, its cut picked on val.
6. **Validation.** Cut picked on val, reported on test, as now. Box F1, grouping (choice, text) and answers found side
   by side, by domain. Then the official k = 7 k-fold (manual-only, test side as fold 0) on the recipe that wins.

## What this changes elsewhere

- `PLAN_NEXT_TRAIN_2026-11-23.md` lists "dollars and cents one field" under label rules. Superseded: dollars and
  cents are two boxes of a comb, grouped (currency). The table-cell rule stands and was applied today.
- `petey-dataset/docs/DATASET_RULES.md` needs the comb rule written in: a comb is split into its printed boxes, the
  boxes one group; pre-filled boxes count as boxes; a field divided at its labels on the review page is left as cut.
- The key's `counts` flags (`split_types.py`) decide which text groups are scored; step 2 changes what the key takes,
  not the flags of names and addresses.

## Open

- Whether "answers found" becomes the headline in place of box F1 (Andrew's call once both exist).
- Bulk: publisher comb widgets could give groups mechanically (one widget split by its cell count), but bulk is a
  sweetener for later (Andrew, 11-24); not in this plan.
