# Plan: a recorded publisher for every form (2026-11-22)

Andrew, 2026-11-22: "copies matter but we have a rule about publisher sides, so we need a reliable way to observe
that" ... "getting the publishers is not that difficult. can we just make a plan for doing that? then I will run in
another chat."

The rule (`petey-dataset/docs/DATASET_RULES.md`, Splits): forms of one publisher never straddle sides. Today nothing
records a form's publisher in one place, so the rule can't be checked. This plan records one for every form and
checks it on every key build. It is the missing piece of step A of
[PLAN_ONE_SPLIT_2026-11-18.md](PLAN_ONE_SPLIT_2026-11-18.md); the first real by-side build waits for it.

## Done, 2026-11-22 (petey-dataset 81b31860, petey-review 056dfc1)

- Andrew's calls: Haiku reads each form's title and issuer; `tldextract` installed; the je__ forms stay in; the
  publisher is the form's issuer; an agency's divisions count as the agency; bulk forms from a val or test publisher
  leave training (they can come back later); straddles settled by the minimal move; splits are versioned.
- `petey_dataset/publisher.py`: prompt 4 reads page 1's picture and every page's text, and reports the issuer in parts
  (kind, place, government, body); the key is built in code; spelling variants on one site and agency divisions are
  merged (same kind and place only). Record: `runs/hand_review/form_about.json` (3,903 forms: 3,849 issuer, 53 site,
  1 unknown). Bulk pool readings: `runs/publishers/bulk.json` (local).
- Wired into ingestion: the end of both staging runs (`acquisition/safedocs_stage.py`, git-ignored) and every key
  update. Not for production (TODO).
- Split version 3 (`runs/benchmark/split.json`; version 2 frozen in `runs/benchmark/splits/v2.json`): the 71
  publishers on two sides moved whole to the side holding most of their fields, 104 forms; train 70.1 / val 15.9 /
  test 13.9% of fields. The assigner matches the recorded publisher exactly; a key update stops on any straddle.
- Bulk forms left out of training on version 3: 490 forms, 1,154 pages, 32,456 fields (`runs/benchmark/bulk_excluded.json`).
- The review page's home table shows every form's title.
- Still to do: retrain the detector on version 3 (37 forms moved off train), rescore every method on the new test
  side, the training export (one-split step B) reading version 3 and the bulk exclusions, the k-fold on version 3,
  and the full leakage check.

## Where things stand

**Step A of the one-split plan is built, not yet run for real** (petey-dataset, uncommitted, tests pass):
`petey_dataset/split.py` (the side file `runs/benchmark/split.json`, not yet written; seeded from split v2 on first
run), `petey_dataset/benchmark/sides.py` (the key by side), `petey_dataset/leakage.py` `copies()` (the copy check),
`scripts/update_key.py` (one command: cache, sides, leakage check, build, report; `--preview` writes nothing), the
`update-key` and `key-inventory` skills rewritten to run it. A preview on 2026-11-22: 2,079 forms; train 1,439 /
val 321 / test 319 forms; 36 new forms, none a copy.

**The publisher step in `split.assign` is wrong:** it takes the bare host of the blank's download address
(`update_key.hosts`, `split._same_site`), the 2026-11-12 rule. On shared hosting that joins unrelated publishers: the
preview matched [bulk__wp_7724267](http://localhost:5005/#review/bulk__wp_7724267) (a church's file on
`lifegatechurch.s3.amazonaws.com`) to another Amazon-hosted form.

**What we have to read publishers from:**

- **Split v2's 3,530 forms** each have a recorded publisher: the `org` column of
  `petey-dataset/runs/inventory/formats/v2/forms.csv`, made by `who()` in `runs/inventory/formats/v2/build.py`. None
  of those publishers straddles sides today. `who()`: the registrable domain of the download address (a hand list of
  country endings, `MULTI`); on a shared host (a hand list of ~40 services, `CDN`: Revize, Squarespace, Amazon, Wix,
  ...) the domain of the page the link was found on, Revize by the town in the path, else the form is its own
  publisher (`cdn:<host>/<form>`); a few hand tables (`MANUAL`, `ISSUER`, `noprov_agency.json`) for forms with no
  address.
- **The 297 scraped forms given sides on 2026-11-12, and the 36 new ones** (333, all validated): no recorded
  publisher. Their blueprints' `x_petey_source` has `url`, `domain` and, for the live .gov scrape, `found_on`. On
  2026-11-22: 318 are on the organization's own site; 11 on a shared host with a `found_on` page; 4 on a shared host
  with nothing else, 3 of which name the customer in the address (ca-hemet.civicplus.com, cdn-yoloboulder-media...,
  lifegatechurch.s3...) and 1 truly unknown ([bulk__wp_418659](http://localhost:5005/#review/bulk__wp_418659), a
  random WP Engine address).
- **The unvalidated bulk pool** (training only): `runs/training/v2/labels/wild.jsonl`, a row a page with `form`,
  `src` and `site`; the full records (url, found_on) are in `runs/acquisition/wild_gov/fetched.jsonl` and
  `wild_private/fetched.jsonl`.

## First check, 2026-11-22: the download site is often not the author

Andrew's concerns: the "found on" page is untested (files get pulled from collections of PDFs), and an unknown
publisher counted as its own is risky. Run (read-only) on the 333 forms above: v2's rule for each, then checked against
the form's own text layer (first-page and whole-form text from the blank). Script and rows:
`petey-dataset/runs/publishers_2026-11-22/publishers.py` and `publishers.json` (a row a form: url, found_on,
publisher, how, check, first 160 characters of text).

| check | forms |
|---|---|
| the publisher's web address printed on the form | 111 |
| its name on the form (domain name found in the squashed text) | 57 |
| its name partly on the form (a distinctive header word inside the domain name) | 45 |
| not found | 120 |

Read by eye, the 120 "not found" split about evenly three ways:

- **Right, but the check missed it** (~45): "West Virginia State Treasurer" on wvtreasury.gov, "Native Village of
  Barrow" on nvb-nsn.gov, "Douglas County, KS" on dgcoks.gov, "University of Florida" on ufl.edu.
- **The site is not the author** (~35-40), a local or private site re-hosting someone else's form:
  - Michigan Department of Treasury forms on at least six township sites (beavertontownshipmi.gov,
    miltontownshipmi.gov, shermantwpmasonmi.gov, berlintwpstclairmi.gov, Revize "vienna", ...)
  - state voter and election forms on county sites (Mississippi, New York, Wisconsin EL-131, Minnesota SOS,
    New Mexico, Missouri, North Carolina)
  - Alabama Dept of Revenue on houstoncountyal.gov; Connecticut DCF on a school site; Illinois DHS on a township;
    FCC Form 479 on ncsu.edu; Arizona DOR on freeartsaz.org; Irish Revenue LPT4 on a tax firm's site; Kentucky
    Attorney General on a library; Kansas district-court form on a county site
  - vendor forms on customer sites: Wolters Kluwer (bank), DIRECTV, Chubb, Bureau Veritas
- **Can't tell from the text** (~35): no text layer, or a header with no organization (a generic deed, a sign-up
  sheet, a patient form with no name).

Also: the Revize path rule takes the wrong path segment on some addresses ("Document_center", a file name), and the
"customer in address" reading works (lifegatechurch, Hemet, yoloboulder).

**What this changes:** for the publisher rule, the publisher is the form's **author** (the issuing organization: who
wrote the form, as printed on it), not the site that hosts the file. About one in nine of these forms is re-hosted,
and they cluster: the Michigan Treasury forms on six township sites are one publisher that the address rule splits six
ways, so the address rule can put one author on two sides without anyone seeing it. Split v2's recorded publishers
came from the same address rule (with its template links on top), so they likely have the same gap, worst in the
municipal scrape, where county and town sites re-host state forms.

## The conflict this exposes (decide first)

The rules say bulk forms are all training data, minus pages that copy a val or test page. With publishers recorded,
a bulk form from a publisher that has forms on val or test puts that publisher on two sides. Options:

1. **Drop those bulk forms from training** (the export leaves out any bulk form whose publisher has a val or test
   form). *Recommended:* it keeps the rule whole; count what it costs (forms, pages, fields) before deciding.
2. **Exempt bulk forms** from the publisher rule (the copy check still drops copied pages). Change the rules doc's
   line if so.

## Steps

1. **Read the author from the form** (`petey_dataset/publisher.py`, `author(text) -> name | None`): the issuing
   organization as printed on the blank, from its text layer: the first page's header and footer, the form-number line
   ("Michigan Department of Treasury 5278 (Rev. 05-17)"), a copyright or vendor line ("Wolters Kluwer"). Try a plain
   reader first (lines near the top and bottom that name an organization); if it is too weak, a model call on the
   first page's text (one call a form, cached; dataset bookkeeping, not the product, so a hosted model is fine if
   Andrew agrees), returning the author and how sure. None when the form names no one.
2. **Read the host from the address** (`host_publisher(source) -> name | None`): v2's `who()` lifted as it is: the
   registrable domain of `url`; on a shared host, the customer named in the address, else `found_on`'s domain, else
   None. Fix the Revize path segment (the town, not "Document_center" or a file name). The shared-host list as a small
   data file (`petey_dataset/data/shared_hosts.txt`) Andrew can read and extend; country endings from `tldextract`'s
   bundled Public Suffix List if Andrew approves the install, else v2's `MULTI` list.
3. **Decide the publisher:** the author when the form names one; else the host publisher; else unknown. Normalize
   names so one author has one key (case, "Dept" / "Department", "State of X" / "X"; a short alias table only if
   Andrew agrees). Record both (`publisher`, `host`) and how it was decided.
4. **Verify on the 333 first** (the rows in `runs/publishers_2026-11-22/publishers.json`): Andrew spot-checks a
   sample sheet of form headers beside the chosen publisher, the re-hosted ones above included. Report the share
   where author and host disagree, and the clusters (one author on several hosts).
5. **Then every form with a side** (3,827, plus new ones): the same reading. For v2 forms, report where the author
   disagrees with v2's recorded `org` (expected: the municipal scrape's re-hosted state forms); v2's `org` is not
   kept where the form names a different author.
6. **Record it in the side file:** a `publisher` field (and `host`) on every form in `runs/benchmark/split.json`.
   Unknown is None: that form counts as its own publisher and is listed in every report.
7. **Use it in the assigner** (`split.assign`): the publisher step matches on the recorded publisher, exact, in place
   of the host matching (`_same_site`, `update_key.hosts` go).
8. **Check the rule on every build** (`scripts/update_key.py`): any publisher with forms on two sides, with links,
   stops the build as the leakage check does. Sides never move on their own: settling a straddle is Andrew's call.
   Expect straddles from forms already on sides (the Michigan Treasury forms, state election forms): report them
   with their sides and field counts, so Andrew can decide how to settle them.
9. **The bulk pool** (as decided above): with option 1, the same author reading over the bulk training forms (their
   text from the export's PDFs or the acquisition records), and a list of those whose publisher has val or test forms
   (`runs/benchmark/bulk_excluded.json`), which the training export reads in step B of the one-split plan. Report how
   many forms, pages and fields it drops.
10. **Docs and skills:** the rules doc's Splits section (a publisher is the form's author; the bulk decision),
    `update-key` and `key-inventory` (report publisher straddles and unknown publishers). Tests for each step; `make
    test`.

Then run the first real build (the `update-key` skill), which writes the side file and the three side folders.

## Open items for Andrew

1. The bulk pool: drop bulk forms from val / test publishers, or exempt bulk (above).
2. Reading the author: a model call on each form's first-page text if a plain reader is too weak (step 1)?
3. `tldextract` for country endings (needs his OK to install), else v2's hand list.
4. A short alias table for author names (step 3), if normalizing case and wording is not enough.
5. The je__ forms, below.

## The je__ forms, from 2026-11-22

- **The je__ forms** (193, the old judge_eval section; plus 3 fl__, 1 rl__): structure-checked, already on sides in
  split v2 (136 train / 30 val / 31 test), but never in the old key, whose source sets left the section out. No
  duplicates of other forms. Under the rules they go in; the preview includes them. Confirm with Andrew.

## Not for production

The Haiku reading (title and author) is wired into ingestion for the dataset: the staging script and every key update
call `petey_dataset.publisher.record`. It breaks the offline rule, so it comes out of any ingestion path the product
runs (Andrew, 2026-11-22; on the TODO).

## Working rules for the chat that runs this

- Before each code change, say what it changes and its reach, and wait for Andrew's go. Read-only checks are fine.
- Sides are assigned automatically, no sign-off (2026-11-22); a key rebuild is Andrew's to ask for.
- Several chats share these repos and their git index. Commit only when asked, only your files, adding and
  committing in one call. Never commit blueprint edits.
- Report in plain words, with forms as review-page links (`petey-dataset/docs/LINKS.md`); no command lines.
