# Handoff 2026-11-24: combs split and grouped, cells filled, the key rebuilt; next the two grouping runs

Session 5d09b9ee, 2026-11-24, working across petey-dataset, petey and petey-review (all on `dev`); review page at
http://localhost:5005. Started from `HANDOFF_2026-11-24.md` (session dd753dd4), whose "label-rule sweep" became a relabel
of the manual library: every comb split into its printed boxes and grouped, text fields stretched to their cells, dates
written in sentences ungrouped, and the key rebuilt by side with the comb groups in. Andrew's reason (2026-11-24): every
system (ours, FFDNet, the frontier models) draws combs and comb-like fields differently and the line between a comb and a
standalone field is unclear, "so the most parsimonious solution is to just try to construct logical groups as part of
the FFD process". The plan for what follows is `docs/PLAN_GROUPING_2026-11-24.md`. Supersedes the RESUME HERE notes of
this session.

## State

**Everything is committed and pushed** (`dev` in all three repos). This session's commits, oldest first:

- petey-review `8877681` item sweeps on the sweep page, the Groups menu's comb kinds, a text group's copyable ID,
  pages sent no-store, the parsed-blueprint cache pruned at start (also pushed `7aa5952`, the 11-23 rightsize fix)
- petey-dataset `e8bfec4c` comb group kinds in the taxonomy (`split_types.py`); cache pruning (`prune_parsed`,
  `drop_parsed`)
- petey `c8a5acb` the grouping plan, the morning's handoff, a draft's parsed copy dropped on save / discard
- petey-dataset `bf3cced0` **the library**: 1,419 blueprints, the relabel, spot-checked by Andrew and saved
- petey-dataset `3f733c2d` review records, the sweeps and their answers, the review queues
- petey `93aa71a`, `6c5122f` the plan with Andrew's later calls; step 4 rewritten (no detector baselines)
- petey-review `7b9732a`, `9eeb788` a second review list (`focus2.json`) and its test fix
- petey-dataset `c7f982a0` the key takes every comb group whatever its kind (`split_values`), with a test
- petey-dataset `7de08a4c` **the key by side rebuilt**

**Uncommitted:** petey `docs/TODO.md` (this session's LTSim item and grouping note, mixed with another chat's edit, so
left); petey-dataset `.claude/skills/update-key/SKILL.md` (the publishers chat, 11-22: matches the committed
`update_key.py`, safe to commit), `runs/hand_review/seen.json` (the review page); petey-review the caption labeller
deletion (Andrew's call, open since 11-19). The scripts behind the relabel are in this session's scratchpad
(`comb_count/`), not in a repo (Andrew didn't ask; the plan doc and the commit messages are the record).

**Tests:** petey-dataset `make test` 157 passed; petey and petey-review full suites pass; the React page 81 passed.

**Running:** the review server on 5005 (restarted today). Nothing else of this session's (a server on 5006 is not
this session's).

## What changed

**Combs split into their boxes and grouped.** A field over printed boxes (a comb), or over dollars | cents, became one
field per box (`<name>_<i>`, noted `x_petey_added` source `comb_split`), the boxes one text group (`x_petey_entity`,
source `comb_split`). A comb already in a group took the whole group with it (one group of all its parts' boxes, the
group's kind kept). A new group's kind came from Jev, picking from ten kinds that grew through Andrew's samples: date,
phone, currency (stored as `money`), ID, ZIP / postal code, state, unit (apartment / suite / flat), quantity, text, time;
under 0.6 confidence it is ID ("anything that's unclear can just be dumped in the ID category"). Then the comb boxes were
snapped onto the printed boxes under them, pieces over gaps dropped (only pieces wider than a box: box + gap, e.g. the
TFN on bm__sd_7477445); and the dollars | cents splits Jev didn't call money undone (on the money sweep every one Jev
called something else was wrong, 6 of 6). Linking neighbouring chunks of one value that were never grouped (ZIP+4,
3-3-3) was tried, by rule and by Jev, and made things worse (Jev's "same answer" calls 13 right of 30; first name +
middle initial merged); Andrew: "I think we are making this worse with more rules". Those stay as they are.

**Text fields stretched to their cells** ("cover the logical area where the answer might be"): a field alone in a
closed printed cell, covering a quarter or more of it, became the cell; then cells open at one side (the review page's
open-side reader, e.g. mg__pb_da11ce7735b1). A pass sending fields on a printed answer box out to the outer cell was
written and **undone**: it stretched fields off the publishers' inner answer boxes (nov3__pb_1147d7c86bb0 p6); the rule
now is a field on a printed answer box keeps the box. Label splits made on the review page are never touched.

**Fields crossing a printed rule** (Andrew's answers on that sweep): one part holding 80% or more of the field: trimmed
to it; otherwise split at the rules, one field per part.

**Dates written in a sentence ungrouped** (notary "this ___ day of ___, 20___"; Andrew: "anywhere where the date is
expressed in text"): 103 groups, the fields kept. Rule: a whole word between the parts that is not a date label or
format letter. The 3 kept are bm__pb_d985db100931's dates (right groups, junk names, fields ~1 pt off).

**The key** now takes every comb group (names and addresses in parts still out). With that, the scorer's **fields
found** is the "answers found" the plan wanted: a key text group is one answer, its fields taken whole, so one box over
a comb and every cell grouped both score, and cells found but not grouped don't.

**Review page:** a sweep sheet for single fields (red: now, green: proposed, the call in the header); the Groups menu
offers the ten kinds; a selected text group shows a copyable ID; a second review list ("review list 2",
`runs/hand_review/focus2.json`); pages sent no-store (a stale page cost a round of confusion).

**Bugs found and fixed:** the Groups tab's own record still named fields the split had replaced, so it showed every
such comb group in two and could have written that back (545 stale text units dropped); crossings were hidden once a
field was stretched (now read on the saved blueprint); the parsed-blueprint cache had grown to 18,434 copies, 734 MB
(now pruned at server start and on draft save / discard: 5,356, 207 MB).

## Numbers

| | count |
|---|---|
| comb groups written | 3,719 on 243 forms (542 already grouped, 3,177 new) |
| fields split into boxes | 4,685 -> 28,977 boxes |
| comb groups snapped onto printed boxes | 316 on 50 forms (1,812 boxes moved, 18 gap pieces dropped) |
| dollars / cents splits undone | 34 |
| cells filled | 36,595 closed + 2,976 open at one side + 3 by Andrew's call |
| fields crossing a rule | 61 trimmed, 206 split into 618 |
| text dates ungrouped | 103 on 76 forms |
| forms saved | 1,375 |
| Jev cost (kinds, samples, pairs) | about $0.35 in all |

Samples Andrew answered: comb batches 3-5, 177 items: 92% all right, 5% split / grouping wrong, 3% kind wrong.

The key by side (split v4, no new forms, leakage pass: 0 pages over a bar, LTSim 379 s on the Mac):

| side | forms | pages with fields | empty pages | fields | text groups |
|---|---|---|---|---|---|
| train | 1,445 -> 1,441 | 4,092 -> 4,039 | 977 | 162,685 -> 174,022 | 3,004 |
| val | 318 | 871 | 304 | 35,907 -> 44,283 | 1,871 |
| test | 325 -> 323 | 784 -> 782 | 266 | 34,389 -> 35,644 | 561 |

## Tested and not tested

Tested: every pass dry-run first and checked on sample pages (drawn at each page's own size; a 612-pt assumption in a
throwaway overlay once made aligned fields look drifted); Andrew's sweeps on the review page; his spot checks of the
drafts; the saves through the review page's own save; unit tests for the taxonomy, cache pruning, the key's comb groups,
the item sweeps, the second list. Not tested: nothing has been scored on the new key yet (a scoring of the old detector
runs was started and stopped, see working agreements); the plan's grouping class and pair model are not built.

## Open, in rough order

1. **The detector run with grouping** (PLAN_GROUPING step 5): the dataset build draws each text group's outline as a
   fourth class (beside text, choice, printed); after prediction a field joins the outline it sits in. Plus the
   11-23 training changes: keep / stop by **answers found** on val, the box cap raised (comb boxes add many fields a
   page), `train_build.sh` options. Manual only, three classes + outline, `speckle_noise`, up to 30 passes, on a fast
   box (Andrew: "for training, we can go turbo"). Build the dataset at the current commit first (manual half).
2. **The grouping model, concurrently on another fast box:** the 11-19 ResNet-18 pair classifier
   (`petey-dataset/runs/local_jev_2026-11-19/pairs.py`, `train_crops.py`; it was trained on CHECKBOX pairs) retrained on
   text pairs from the train side's key fields: each with its 10 nearest within 400 pt, labelled by the key's text
   groups; pairs joined, cut on val; scored by answers found on the key's own fields, then on the detector's.
3. Optional, before training: grouping alone on the key's own fields (plain touching rule, the 11-04 split-value
   finder), as a reference number. Andrew didn't ask for it.
4. `petey-dataset/docs/DATASET_RULES.md`: write in the comb rule (a comb is its printed boxes, one group; pre-filled
   boxes are boxes; label splits left as cut; dates in sentences not grouped). `PLAN_NEXT_TRAIN_2026-11-23.md` still
   says "dollars and cents one field": superseded.
5. Commit the update-key skill edit (above) when convenient.

## Andrew's open calls

- The six forms left out of the key (structure checks out of date after the relabel; "a drop in the bucket we can pick
  up later"): [bm__mu_0397a8e6c787](http://localhost:5005/#review/bm__mu_0397a8e6c787),
  [lib__cms855b](http://localhost:5005/#review/lib__cms855b), [lib__f720](http://localhost:5005/#review/lib__f720),
  [mg__pb_c25405503942](http://localhost:5005/#review/mg__pb_c25405503942) (train);
  [bm__pb_d985db100931](http://localhost:5005/#review/bm__pb_d985db100931),
  [mg__pb_785733f4e741](http://localhost:5005/#review/mg__pb_785733f4e741) (test). "Accept structure" on each brings it
  back at the next rebuild.
- Review list 2 (18 forms with scattered or off-box text groups, notes in the queue's description): his to go through.
- The caption labeller's files in petey-review (since 11-19).
- LTSim as the deciding leakage measure (TODO): balanced or unbalanced, its bar, where it runs.

## Working agreements from this session

- The spot checks are the sample that confirms the work; the rest is saved on that basis, not left for him to click.
- Grouping is text groups only (combs; dates, phones, IDs in boxes); choice groups are "a different type of logic".
- "Answers found" decides which checkpoint is kept and when a run stops; a false positive matters little as long as
  every right field is found.
- Manual data only; bulk is a sweetener for later. The new key and the comb boxes are one change; `speckle_noise` was
  tested and stays (out only to debug a run gone badly wrong).
- No detector-only or bulk + manual runs as baselines for grouping (those runs learned the old labels).
- Laptop-class boxes only for "does it run locally" timing; training goes on fast boxes, remote, so he can close the
  laptop.
- No more rules where a rule makes things worse; Jev picks kinds from a general prompt, no separator or caption hints.
- Pre-filled boxes stay as boxes; the boxes on the page set the cells, context decides grouping.
