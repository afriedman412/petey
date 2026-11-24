# Leakage experiment: balanced vs unbalanced LTSim, publishers, text (2026-11-23)

Follows `docs/RESULTS_LEAKAGE_2026-11-10.md` (the checks) and `docs/SUMMARY_LEAKAGE_2026-11-13.md` (the story so far).
Scripts, full tables and links: `petey-dataset/runs/leakage/ltsim_experiment_2026-11-23/` (`report.md`,
`bar_unbalanced.json`; not in git, `runs/` is ignored).

## The question

How do the leakage scores look, within and across publishers, when layout is compared two ways (balanced and
unbalanced LTSim), with text similarity beside them? This was meant as a look at the scores, not an exhaustive study.

## Setup

- **Pages:** every page with fields on the key's sides, split v4: 5,909 pages, 2,132 forms, 1,200 publishers. Every
  page against every page (17.4M pairs). The LTSim part ran on a 64-core rented box in 2.7 minutes. The box is
  terminated.

- **Layout, balanced LTSim:** as published (Otani et al. 2024), and as the leakage check already uses it. Each page's
  fields share its weight equally, and all of it must be matched to the other page's fields.

- **Layout, unbalanced LTSim (new):** the same field-to-field cost, but a field with no good partner can stay unmatched
  at a fixed penalty (0.2), so it pairs only with a field costing under 0.4. A copy with a section added or removed is
  no longer forced to match its extra fields onto unrelated ones. The total is divided by the pages' mean field count,
  so two unrelated pages always score about 0.67.

- **Text:** TF-IDF on the page's words (the leakage check's measure, each word once a page, common words weighted
  down), plus shared runs of 5 words in reading order (new, stricter about order).

- **Also shown:** the image copy check (SSCD, whole page) and formatting (house style, information only).

- **Pairs grouped as:** same form; same template group; same publisher; other publisher on the same side; other
  publisher across sides (train against val/test).

- **Fake copies:** 300 pages edited eight ways (the leakage check's five: shifted, shrunk, row inserted, 30% relabelled,
  header removed; and three new: top half only, a section removed, a section added).

LTSim is only used between pages with 5 or more fields, as in the leakage check.

**A scoring fix during the run.** The unbalanced score was first divided by the larger page's field count. That let a
small page score high against any much larger one: a 26-field page against an unrelated 400-field page scored 0.81,
near the copy range. Dividing by the mean count fixed it; the scores were rescaled from the saved results, no rerun.

## An unbalanced LTSim bar

Set the way the balanced bar was set: from fake copies against each page's closest page on another form. 97.7% of
pages have their closest other-form page below the balanced bar (0.9). The score with the same 97.7% below it on
unbalanced LTSim is **0.915**.

Share of fake copies caught at each bar:

| fake copy | balanced (0.9) | unbalanced (0.915) |
|---|---|---|
| header removed | 97% | 100% |
| row inserted | 21% | 15% |
| 30% relabelled | 14% | 15% |
| shifted 4% | 1% | 1% |
| shrunk to 92% | 0% | 0% |
| section removed | 16% | 100% |
| section added | 41% | 100% |
| top half only | 12% | 27% |

Unbalanced catches copies with a section added or removed, where balanced mostly misses. Both miss shifted or shrunk
copies; the image check (SSCD) covers those.

## Results

### Closest page on another form

For each page, its best-scoring page on another form. Percentiles 50 / 90 / 99, and the share of pages at or over the
bar.

| closest page | balanced | over 0.9 | unbalanced | over 0.915 |
|---|---|---|---|---|
| val/test page -> training | 0.71 / 0.76 / 0.81 | 0% | 0.75 / 0.78 / 0.83 | 0% |
| training -> same publisher | 0.68 / 0.80 / 0.99 | 3.4% | 0.73 / 0.83 / 0.99 | 3.6% |
| training -> other publisher | 0.71 / 0.76 / 0.88 | 0.9% | 0.75 / 0.79 / 0.89 | 0.9% |

"Same publisher" counts only training pages whose publisher has two or more forms (2,485 pages); the other rows are
1,640 val/test and 4,035 training pages.

The same view for the other measures (share over the leakage check's bar):

| closest page | words (TF-IDF, bar 0.6) | image (SSCD, bar 0.8) |
|---|---|---|
| val/test page -> training | 0.16 / 0.25 / 0.42, 0% | 0.54 / 0.61 / 0.68, 0% |
| training -> same publisher | 0.28 / 0.81 / 1.00, 20.1% | 0.56 / 0.82 / 0.99, 11.8% |
| training -> other publisher | 0.16 / 0.33 / 0.98, 3.6% | 0.55 / 0.63 / 0.82, 1.2% |

### Can a measure tell same-publisher pairs from other-publisher ones?

AUC, 0.5 = no signal.

| measure | same form vs other publisher | same publisher (other form) vs other publisher |
|---|---|---|
| LTSim balanced | 0.56 | 0.55 |
| LTSim unbalanced | 0.60 | 0.58 |
| words (TF-IDF) | 0.97 | 0.86 |
| shared 5-word runs | 0.88 | 0.69 |
| image (SSCD) | 0.86 | 0.74 |
| formatting | 0.95 | 0.85 |

### Closest pairs across the split

The closest val/test page to training on both LTSims is
[wild__wg_c06fa0893006 p2](http://localhost:5005/#review/wild__wg_c06fa0893006/p2) against
[bm__pb_91b3b4861fbf p6](http://localhost:5005/#review/bm__pb_91b3b4861fbf/p6): 0.88 balanced, 0.89 unbalanced, both
under their bars. The pages share almost no words (0.04) and score 0.71 on the image check, so it reads as a generic
layout, not a copy (not checked by eye). [lib__irs_1065_x p4](http://localhost:5005/#review/lib__irs_1065_x/p4) is the
closest training page for 5 of the top 10 val/test pages on balanced LTSim: a page that resembles many others.

## What it shows

- **Leakage is controlled.** No val/test page crosses any bar on any measure. Val/test pages sit as far from training as
  training pages sit from other publishers' training pages.

- **Publishers matter, and the split handles it.** Pages are much closer to their own publisher's other forms in the
  top tail: about 3.5% have a same-publisher page over the LTSim bar, against 0.9% for other publishers (words 20% vs
  3.6%, image 12% vs 1.2%). Keeping a publisher on one side keeps those pairs out of the test.

- **The publisher rule alone is not enough.** 0.9-3.6% of training pages (depending on the measure) have a page over
  the bar from a different publisher: the same form re-hosted under another name, as far as the measures say (not
  checked by eye; the words bar was set by eye and may count shared standard text). The copy check catches those.

- **LTSim can't tell publishers apart.** A typical page's closest same-publisher form is no closer in layout than its
  closest other-publisher form; only near-copies stand out. Words and formatting carry the publisher signal. LTSim is
  a copy test, not a same-source test.

- **Unbalanced LTSim is the better copy test for edited copies.** It catches added or removed sections that balanced
  misses, with the same false-alarm rate. Neither sees shifted or shrunk copies.

- **Field containment does not work.** I also tried the share of a page's fields found on the other page. Small pages
  fit inside any dense page (random pairs score 1.0), so it was dropped.

- **25 template groups straddle the sides** since the 2026-11-22 publisher move (v4 fixed only Monmouth County), 845
  page pairs. Those pairs look unrelated on every measure (image max 0.72, words max 0.55, formatting median 0.36 vs
  0.86 for same-group pairs on one side), so they are not leaks, but the rule that groups never straddle is broken on
  paper. Nothing was moved.

## Andrew's reads (2026-11-23)

- Leakage is adequately controlled; it isn't perfect numerically (the cross-publisher copies above), and LTSim can't
  identify publishers.

- Common labels are not leakage: learning that "Signature" marks a signature is like learning that a bare line marks a
  text field. TF-IDF already weights such words down.

- Domain skew (tax, government and other forms that are easy to get) is a bias problem, not leakage. Accepted for now:
  so many fields generalize across domains.

- Open on his side: whether changing the font (the ink shape of the text) changes the model's performance. If it does,
  a re-typeset copy is a weaker leak and the image check matters most; if not, the font-blind checks (words, LTSim) do.
  None of the fake copies changes the font yet.

## Not done

- Unbalanced LTSim and the 0.915 bar are not in the leakage check (`petey-dataset/scripts/leakage.py`); adding them is
  a code change.

- No text bar from fake copies (the words bar is still by eye), and no meaning-based text measure (sentence
  embeddings).

- The pairs over the bar within training were not looked at by eye.
