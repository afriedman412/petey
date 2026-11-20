# How the flat-structure benchmark is scored

A summary of the scoring rules as of 2026-11-01: what is built, what is agreed but not built yet, and what is still
open. The decisions behind each rule, with Andrew's words and dates, are in `docs/BENCHMARK_JUDGEMENT_QS.md`. The code
is `eval/benchmark_key.py` (the answer key) and `eval/benchmark_score.py` (the scorer).

## The task

A system gets one page of a form as a flat PDF: a text layer, no widgets, no metadata. It hands back the page's fields
(a box and a type for each) and which fields belong together. Nothing else is scored: not names, not what a field
means, not what kind of group a group is, not grids or blocks.

## The answer key

- **Pages.** Forms validated on the review page (in full, or "structure validated"), from the benchmark's sets. At
  most two pages a form, the two with the most fields. Pages marked "ignore page" are left out.

- **Fields.** Every field in the validated blueprint, with its box. A field is anywhere information goes on the page.

- **Three types.**

  - **Text:** anything written in.
  - **Choice:** a box to tick, checkbox or radio alike.
  - **Printed:** anything expected to be handwritten: signatures, initials, printed names.

- **Types follow the page, not the publisher's widgets.** Anything that looks like a checkbox is choice:

  - a small square box (5 to 16 pt a side), including Y / N boxes the publisher made text boxes;
  - every box of a checkbox group, however it was drawn.

  Exceptions: the cells of a comb (three or more alike boxes side by side) and the boxes of a text group stay text.
  Printed fields stay printed.

- **Groups.** Fields that belong together.

  - **Choice groups:** boxes that answer the same question.
  - **Text groups:** text fields that together make one value of a specific type (a date, a phone number, an ID
    number), like a date written across three boxes.

- **The key is kept as the publisher cut it.** A comb drawn as one box stays one field, and a date in three boxes
  stays three fields in one text group.

## How a system's answer is matched to the key

- **The unit is the answer, not the box.** A choice box counts on its own. A text answer is a text group taken whole
  (the box around all its fields) or a single text field.

- **So these are all the same answer:** a date drawn as one box, the same date in three boxes grouped together, and a
  comb found as one box or as its cells grouped.

- **A match needs overlap; on an open line, the same stretch of the line** (2026-11-20, agreed 2026-11-16). A found
  answer matches a key answer when their boxes overlap by at least half of the area the two cover together. A key text
  field the page draws no box of its own around (on an underline, in open space, or sharing its box with another
  field; the key builder marks it `open`, reading the page's ruled lines, `petey_dataset/benchmark/cells.py`) also
  matches a single found box that shares at least 80% of the wider one's width and overlaps it by at least half the
  shorter one's height: nothing on the page sets such a field's height. A text group (a date in three boxes) matches
  by overlap alone, so one part of a date, or two answers joined, is not the value. Each key answer matches at most
  one found answer, best overlaps first. Type is ignored for matching; it is scored separately. The plain overlap
  score is reported alongside.
- **Retired 2026-11-20:** the 11-02 looser tests (question 15: one box mostly inside the other; any two boxes sharing
  a line). Measured 11-16 on the 430 test pages, they added about 3 points for every method; the height-free rule on
  open lines keeps what they were for. On 2026-11-20 the key marked 42% of the test pages' text fields open (49% over
  the whole key).
- **Effect, 430 test pages, fields found F1, old rule -> new:** ours (three-class detector + offline signature step)
  93.4 -> 90.6; FFDNet-L 93.0 -> 90.6; Gemini 96.4 -> 92.1; GPT 95.2 -> 91.1; Claude Opus 5 90.0 -> 76.7. Boxes
  found: ours 91.1, FFDNet-L 91.4, Gemini 88.3, GPT 87.7.

## The scores

1. **Fields found:** precision, recall and F1 over answers.

   - Every key answer nobody found costs recall.
   - Every found answer that matches nothing costs precision: junk boxes, a second box on an answer already found, a
     box badly off in size or place.
   - **Boxes found**, reported beside it (2026-11-14, Andrew: "let's encode this as part of the regular scoring"): the
     same matching with every field on its own, groups ignored on both sides. Joining boxes into one answer neither
     earns nor costs anything there: a date's three boxes found loose all count, and one key box handed in as several
     joined pieces costs the extra pieces. Fields found stays the headline (extraction reads the same value either
     way); the gap between the two shows how much of a difference is joining rather than seeing. On the 430 test
     pages: Gemini 96.4 fields / 93.0 boxes, GPT 95.2 / 92.2, our v2 detector 93.6 / 94.5, FFDNet-L 93.0 / 94.0.
     The frontier models drop because they cut single key boxes into joined pieces (Gemini: 222 boxes into 1,583).

2. **Typed right:** of the answers found, the share with the right type, and precision and recall for each of the
   three types. A text group counts as printed only when all its fields are printed.

3. **Choice groups** (2026-11-20; definitions, pros and cons in `petey-dataset/docs/GROUPING_METRICS.md`):

   - **B-cubed F1, the headline.** Per box: how much of its key group ended up in its found group (recall), and how
     much of its found group belongs to its key group (precision). Every box counts once, so a group counts in step
     with its size, and a wrongly merged question costs heavily.
   - **Joins (MUC F1), as review effort.** A group of n boxes needs n - 1 joins; recall is the joins made, precision
     the joins that are right. Each missing join is one merge on the review page, each wrong one a split.
   - **Exact groups.** Key groups rebuilt exactly (recall) and found groups that are exactly a key group (precision).
   - Each over the boxes found as checkboxes (the joining alone) and **with finding** (a missed box counts as left
     alone, a grouped junk box costs precision: what a user gets).
   - **Breakdowns:** by group size; the key's joins by the gap between the two boxes (in box heights); and the boxes
     whose nearest checkbox answers another question, where proximity misleads.
   - **Pairs**, kept for continuity with older numbers: two boxes grouped together by both the key and the system
     count as right. It grows with the square of group size, so the 87 groups of ten or more boxes held 64% of all
     pairs.

4. **Text groups combined:**

   - **Recall:** the share of the key's text groups found whole, either combined from their parts or as one box over
     the whole.
   - **Precision:** the share of the system's text groups that match a key answer.

   A wrong combination (two separate answers joined) matches nothing, so it costs in fields found as well.

## Agreed, not built yet

From question 18 (2026-10-30 and 10-31); the choice-group points were settled and built on 2026-11-20 (above).

- **Text groups stay out of the grouping score** (2026-11-20): the key has them only where the Groups tab was used,
  and one value can be drawn several right ways. "Splits combined" stays as information.

## Open

- **How a found text group is matched to a key one.** By area for now: one wide part (a long street line) can stand in
  for the whole value. The other option is to count the key fields it takes in.
- **Text group coverage.** Text groups are in the key only where they were tagged on the Groups tab, so the key's
  text-group count depends on how far tagging has gone. Where a form is untagged, a system's correct text groups count
  as wrong.

## First baseline (2026-10-30, before the latest key changes)

The light path, on the 1,077 pages the key had then: fields found F1 75.3% (precision 73.3%, recall 77.5%), typed
right 98.8%, choice group pairs precision 92.0% and recall 42.3%, 61% of choice groups rebuilt exactly. With the
page-only text group detector added: 40.4% of the key's text groups found whole, 33.5% of its combinations right
(undercounted by the coverage problem above). The key has changed since (types follow the page, printed fields, Andrew's
re-validation), so these numbers need a rerun.
