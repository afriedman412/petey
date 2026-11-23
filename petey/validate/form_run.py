"""One form from its blank through the current code, kept as one JSON per run; the `.bpt` is written when it is stable.

Andrew, 2026-10-06: keep the JSON before every loop round; when the form is stable, turn it into a bpt. The run
record (`runs/judge_eval/form_runs/<form>.json`) holds

    round 0     the fresh label in full (every field's definition and the blueprint's top level) with the page
                check's verdict on every field (FIRST_MODEL, Gemini);
    round k     the state after loop round k, i.e. before round k+1: only the fields that round added, changed
                (a definition hash differs), renamed (same widget, new name) or removed, with the loop's record
                for the round (detections, rule fixes, rebinds, reviewer edits, edits restored), and the loop's
                check (LOOP_MODEL, Opus): the changed fields and their neighbours, judged with the whole page as
                context, plus a code check for name collisions. A changed field's verdict stands; on an unchanged
                field the check can add a flag (a knock-on effect) but never clears one. Every verdict carries its
                model, every call its time, fields and tokens, so the record shows where the round-0 model
                missed what the loop found, and the time and cost per field. The new flags reach the next
                round's reviewer; a name / type flag on a field the reviewer already judged reopens it;
    final       anything left unchecked (normally nothing), and the result: status, why the loop stopped,
                review rounds, stable or not.

Any round's blueprint can be rebuilt from the record (`state`). The loop works on a scratch copy
(`runs/judge_eval/work/<form>.bpt`, the validate runs need a file); the blueprint is written to
`runs/judge_eval/blueprints/<form>.bpt` once, when the loop stops. Stable = the loop stopped on its own (nothing
detected, every flagged field reviewed as it stands, nothing left to change); a form that hits the review cap or
the round limit still gets its `.bpt`, stamped `stable: false` with the reason, so it shows in the review page.
The blueprint's `x_petey_page_check` stamp points at the run record, so the witness and the loop's reviewer read
the verdicts from it (`page_check.verdicts`). The library blueprint of the same name is page-checked for
comparison (record only; the library is never written). A previous run record is kept as `<form>__<when>.json`.

    PYTHONPATH=. venv/bin/python -m petey.validate.form_run --form 5021 --blank source_pdfs/workers_comp/5021.pdf
    PYTHONPATH=. venv/bin/python -m petey.validate.form_run --form 5021 --blank ... --reloop   # from the last run's round 0
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import yaml

from petey.models import model_for, overrides
from petey.paths import BLUEPRINTS, RUNS
from petey.validate import field_ids, page_check

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

E = RUNS / "judge_eval"
WORK, RECORDS = E / "work", E / "form_runs"
OUT = BLUEPRINTS                     # a run is je__<form>.bpt in the one blueprint folder (2026-11-22)
UNSTABLE = ("review cap", "max iterations")
FIRST_MODEL = model_for("page_check_first")   # round 0: every field (Andrew, 2026-10-06: Gemini for the first run ...
LOOP_MODEL = model_for("page_check_loop")     # ... Opus for the loop: the changed fields and their neighbours)
NEAR_X, NEAR_Y = 60.0, 24.0          # points around a changed box that count as its neighbourhood
RUN_KEYS = ("model", "prompt", "pages", "usage", "cost_usd", "when", "per_page")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _dump(bp: dict, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    field_ids.assign(bp)                    # a field the loop adds gets the next free id on its page
    p.write_text(yaml.safe_dump(bp, sort_keys=False, allow_unicode=True, default_flow_style=False), encoding="utf-8")


def _rel(p: Path) -> str:
    return str(p.resolve().relative_to(RUNS.parent.resolve()))


def _widget_key(w: dict) -> Optional[str]:
    """A widget's identity: its AcroForm path, else (a flat blueprint) its page and rect."""
    if w.get("path"):
        return w["path"]
    return f"rect:{w.get('page')}:{w.get('rect')}" if w.get("rect") else None


def _wkey(spec: dict) -> Optional[str]:
    if spec.get("widgets"):
        return "group:" + "|".join(sorted(str(_widget_key(w)) for w in spec["widgets"].values()))
    return _widget_key(spec.get("widget") or {})


# ------------------------------------------------------------------ record

class Record:
    def __init__(self, form: str, blank: Path, library: Optional[Path]) -> None:
        self.path = RECORDS / f"{form}.json"
        self.data = {"form": form, "blank": str(blank), "library_blueprint": str(library) if library else None,
                     "started": _now(), "rounds": []}
        self.fields: dict[str, dict] = {}            # the state the last round left

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False, default=str))

    def archive_previous(self) -> Optional[dict]:
        if not self.path.exists():
            return None
        prev = json.loads(self.path.read_text())
        stamp = (prev.get("started") or _now()).replace(" ", "_").replace(":", "")
        self.path.rename(self.path.with_name(f"{self.path.stem}__{stamp}.json"))
        return prev

    def round0(self, bp: dict, verdicts: dict, check: dict, stage: str) -> None:
        self.fields = {n: s for n, s in (bp.get("fields") or {}).items() if isinstance(s, dict)}
        self.data["rounds"] = [{"round": 0, "stage": stage, "when": _now(),
                                "top": {k: v for k, v in bp.items() if k != "fields"},
                                "fields": self.fields, "page_check": verdicts, "page_check_run": check}]
        self.save()

    def add_round(self, bp: dict, loop_rec: Optional[dict] = None, **extra) -> dict:
        now = {n: s for n, s in (bp.get("fields") or {}).items() if isinstance(s, dict)}
        h = page_check.spec_hash
        changed = {n: s for n, s in now.items() if n not in self.fields or h(s) != h(self.fields[n])}
        removed = [n for n in self.fields if n not in now]
        by_key = {_wkey(self.fields[n]): n for n in removed}
        renamed = {n: by_key[_wkey(s)] for n, s in changed.items() if n not in self.fields and _wkey(s) in by_key}
        r = {"round": len(self.data["rounds"]), "stage": "loop" if loop_rec is not None else extra.pop("stage", "?"),
             "when": _now(), "changed": changed, "removed": removed, "renamed": renamed, **extra}
        if loop_rec is not None:
            r["loop"] = loop_rec
        self.data["rounds"].append(r)
        self.fields = now
        self.save()
        return r


def state(rec: dict, upto: Optional[int] = None) -> dict:
    """The blueprint as it stood after round `upto` (default: the last), rebuilt from a run record."""
    rounds = rec["rounds"] if upto is None else rec["rounds"][:upto + 1]
    bp = dict(rounds[0]["top"])
    fields = dict(rounds[0]["fields"])
    for r in rounds[1:]:
        for n in r.get("removed") or []:
            fields.pop(n, None)
        fields.update(r.get("changed") or {})
    bp["fields"] = fields
    return bp


# --------------------------------------------------------------------- run

def _boxes(spec: dict) -> list[tuple[int, list[float]]]:
    ws = list((spec.get("widgets") or {}).values()) or [spec.get("widget") or {}]
    return [(w["page"], w["rect"]) for w in ws if w.get("page") and w.get("rect")]


def neighbours(fields: dict[str, dict], names: set[str]) -> set[str]:
    """Fields with a box near a box of one of `names` (same page, within NEAR_X / NEAR_Y points): where a change's
    knock-on effects land (a slide, two fields on one caption, a row or column off by one)."""
    zones = [(pg, (r[0] - NEAR_X, r[1] - NEAR_Y, r[2] + NEAR_X, r[3] + NEAR_Y))
             for n in names if n in fields for pg, r in _boxes(fields[n])]
    out = set()
    for n, spec in fields.items():
        if n in names or not isinstance(spec, dict):
            continue
        for pg, r in _boxes(spec):
            if any(pg == zp and r[0] <= z[2] and r[2] >= z[0] and r[1] <= z[3] and r[3] >= z[1] for zp, z in zones):
                out.add(n)
                break
    return out


def collisions(fields: dict[str, dict], names: set[str], before: Optional[dict] = None) -> dict[str, str]:
    """{renamed field: the field it now duplicates}: a field this round renamed (its name is new) to `X_<n>` while `X`
    exists on another box, or to `X` while `X_<n>` exists: two boxes now claiming one meaning. A code check, no
    model. Series are never collisions: names that both carry a number (`ssn_part1` / `ssn_part3`, `line1` / `line2`,
    `digit_1` .. `digit_4`) are how split and repeated fields are named (2026-10-06: the first rule flagged those,
    11 false flags on VA 21-0966 and B-410S1)."""
    before = before or {}
    out = {}
    for n in names:
        if n not in fields or n in before:            # only names this round introduced
            continue
        m = re.fullmatch(r"(.+)_\d+", n)
        base = m.group(1) if m else None
        for o in fields:
            if o == n or _boxes(fields[o]) == _boxes(fields[n]):
                continue
            if (base and o == base) or re.fullmatch(re.escape(n) + r"_\d+", o):
                out[n] = o
                break
    return out


def round_check(bp: dict, bp_path: Path, rec: Record, model: str, log) -> tuple[dict, Optional[dict]]:
    """The loop's check after a round (Andrew, 2026-10-06): the fields whose definition no verdict covers yet (what
    the round changed), and their neighbours, judged on their pages with the rest of each page as context; plus a
    code check for name collisions. Verdict rule: a changed field's verdict stands; on an unchanged field the check
    may ADD a flag (a knock-on effect) but never clears one, since another look at the same definition is a second
    opinion, not a fix. Returns the new verdicts and the check's record (time, fields, tokens per call)."""
    table = page_check.verdict_table(rec.data)
    fields = {n: s for n, s in (bp.get("fields") or {}).items() if isinstance(s, dict)}
    changed = {n for n, s in fields.items() if (n, page_check.spec_hash(s)) not in table}
    if not changed:
        return {}, None
    near = neighbours(fields, changed)
    res = page_check.check(bp_path, model=model, log=log, only_names=changed | near)
    new = {}
    for n, v in res["fields"].items():
        if n in changed:
            new[n] = v
            continue
        old = table.get((n, v.get("spec")))
        if v.get("verdict") == "flag" and (old is None or old.get("verdict") != "flag"):
            new[n] = {**v, "knock_on": True}
    for n, other in collisions(fields, changed, rec.fields).items():
        if new.get(n, {}).get("verdict") != "flag":
            new[n] = {"verdict": "flag", "problem": "wrong_name", "spec": page_check.spec_hash(fields[n]),
                      "model": "code", "reason": f"name collides with `{other}` (same name but for a copy number), "
                      "on another box", "box_holds": "", "proposed_name": None, "proposed_type": None}
    info = {k: res.get(k) for k in RUN_KEYS}
    info.update(changed=len(changed), neighbours=len(near))
    return new, info


def pipeline_config(first_model: str, loop_model: str) -> dict:
    """Every model and setting a run depends on, so results from differently configured runs can be told apart
    (sets 1-5 of the old library, the first 13 T1 forms and the GCP runs all differ, 2026-10-06)."""
    from petey.label import auto_label
    from petey.validate import adjudicate, provenance, review, validate
    return {
        "labeler": auto_label.MODEL,
        "page_check": {"round0_model": first_model, "loop_model": loop_model, "prompt": page_check.PROMPT_VERSION,
                       "strips_for_openai_compatible": page_check.STRIPS,
                       "reasoning_effort_openai_compatible": page_check.REASONING_EFFORT,
                       "loop_scope": "changed fields + neighbours", "near_pt": [NEAR_X, NEAR_Y]},
        "classifier": {"model": provenance.CLASSIFIER_MODEL, "prompt": provenance.CLASSIFIER_PROMPT},
        "case_basis": provenance.case_basis(),
        "reader": validate.DEFAULT_MODEL,
        "reviewer": {"model": review.DEFAULT_MODEL, "effort": "medium"},
        "adjudicator": adjudicate.MODEL,
        "loop": {"max_iter": 8, "review_rounds_cap": 4, "case_set": 1, "methods": "native,judge:pymupdf",
                 "apply_correct": True},
        "model_overrides": overrides(),        # steps swapped by PETEY_MODEL_<STEP> (petey/models.py)
    }


def _stamp_record(bp: dict, rec_path: Path, model: str) -> None:
    bp["x_petey_page_check"] = {"record": _rel(rec_path), "model": model, "prompt": page_check.PROMPT_VERSION,
                                "when": _now()}


def run(form: str, blank: Path, *, reloop: bool = False, library: bool = True, structure: Optional[str] = None, names: Optional[str] = None, first_model: str = FIRST_MODEL,
        loop_model: str = LOOP_MODEL, rebuild_set: bool = False, log=print) -> dict:
    lib = BLUEPRINTS / f"lib__{form}.bpt"
    rec = Record(form, blank, lib if lib.exists() else None)
    prev = rec.archive_previous()
    from petey.validate.provenance import code_version
    rec.data["code"] = code_version()
    rec.data["config"] = pipeline_config(first_model, loop_model)
    work = WORK / f"{form}.bpt"

    # round 0: the fresh label (or, re-running the loop, the last run's round 0) and its page check
    if reloop:
        if not prev:
            raise SystemExit(f"{form}: no previous run record to re-loop from")
        bp0 = state(prev, 0)
        verdicts0, check0, stage = prev["rounds"][0]["page_check"], prev["rounds"][0].get("page_check_run"), "label (reloop)"
        log(f"[run] {form}: re-loop from round 0 of the run started {prev.get('started')}")
    else:
        work.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-u", "-m", "petey.label.auto_label", "--blank", str(blank), "--output",
                            str(work), "--name", form, "--no-register", "--no-retrieval"]
                           + (["--structure", structure] if structure else []) + (["--names", names] if names else []))
        if r.returncode or not work.exists():
            raise SystemExit(f"{form}: label failed (exit {r.returncode})")
        bp0 = yaml.load(work.read_text(encoding="utf-8"), Loader=_LOADER) or {}
        res = page_check.check(work, model=first_model, log=log)
        verdicts0 = res["fields"]
        check0 = {k: res.get(k) for k in RUN_KEYS}
        stage = "label"
    bp0.pop("x_petey_page_check", None)
    rec.round0(bp0, verdicts0, check0, stage)
    _stamp_record(bp0, rec.path, f"{first_model} (round 0), {loop_model} (loop)")
    _dump(bp0, work)
    log(f"[run] {form}: round 0, {len(rec.fields)} fields, "
        f"{sum(1 for v in verdicts0.values() if v.get('verdict') == 'flag')} flagged")

    # no separate validate: the loop's first round validates this same blueprint and builds case set 1 (2026-10-06:
    # a validate here duplicated that round, about three minutes a form)

    # the loop, recorded round by round
    from petey.validate.iterate import iterate

    def on_round(loop_rec: dict, bp_path: Path) -> set:
        """Record the round, then check what it changed and the neighbours (`round_check`); the new verdicts go into
        the round, where the next round's reviewer finds them; a new name / type flag on a field the reviewer
        already judged reopens it."""
        bpr = yaml.load(bp_path.read_text(encoding="utf-8"), Loader=_LOADER) or {}
        spot, info = round_check(bpr, bp_path, rec, loop_model, log)
        r = rec.add_round(bpr, loop_rec, page_check=spot, page_check_run=info)
        flagged = {n for n, v in spot.items() if v.get("verdict") == "flag"}
        log(f"[run] {form}: round {r['round']} recorded: {len(r['changed'])} changed, {len(r['removed'])} removed, "
            f"{len(r['renamed'])} renamed; check: {len(spot)} new verdicts, {len(flagged)} of them flags")
        return {n for n in flagged if spot[n].get("problem") in ("wrong_name", "wrong_type")}

    result = iterate(form, blank, gen_model="bank", methods="native,judge:pymupdf", n_flat=0, gen_cache_only=False,
                     label_model=None, gen_key=None, max_iter=8, describe=True, apply_correct=True,
                     review="flagged", allow_dirty=True, case_set=1, bpt=work, on_round=on_round,
                     rebuild_set=rebuild_set)

    # final: anything the last round left unchecked (normally nothing)
    bp = yaml.load(work.read_text(encoding="utf-8"), Loader=_LOADER) or {}
    final, run_info = round_check(bp, work, rec, loop_model, log)
    stop = result.get("stop") or ""
    stable = not result["status"].startswith("blocked") and not stop.startswith(UNSTABLE)
    rec.add_round(bp, None, stage="final", page_check=final, page_check_run=run_info)
    current = page_check.verdicts(bp)
    rec.data["result"] = {"status": result["status"], "stop": stop, "stable": stable,
                          "review_rounds": result.get("review_rounds"), "residue": result.get("residue"),
                          "finished": _now(), "bpt": _rel(OUT / f"je__{form}.bpt")}
    rec.save()

    # the blueprint, once
    bp["x_petey_page_check"] = {**(bp.get("x_petey_page_check") or {}), "when": _now(),
                                "fields": len(bp.get("fields") or {}), "checked": len(current),
                                "flagged": sum(1 for v in current.values() if v.get("verdict") == "flag")}
    bp["x_petey_run"] = {"record": _rel(rec.path), "status": result["status"], "stop": stop, "stable": stable,
                         "rounds": len(rec.data["rounds"]) - 1, "review_rounds": result.get("review_rounds"),
                         "when": _now()}
    out = OUT / f"je__{form}.bpt"
    if out.exists() and "x_petey_run" not in (yaml.load(out.read_text(encoding="utf-8"), Loader=_LOADER) or {}):
        # a side copy made before form_run (an earlier batch): kept beside the work copy, out of the review page
        out.replace(WORK / f"{form}.before_form_run.bpt")
    _dump(bp, out)
    log(f"[run] {form}: {result['status']} ({stop}); {'stable' if stable else 'NOT stable'}; "
        f"{bp['x_petey_page_check']['flagged']} page-check flags; wrote {out}")

    if library and lib.exists():
        res = page_check.check(lib, model=first_model, log=log)
        page_check.save(res, lib, stamp=False)
        log(f"[run] {form}: library blueprint {sum(1 for v in res['fields'].values() if v.get('verdict') == 'flag')} "
            f"page-check flags")
    return rec.data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--form", required=True)
    ap.add_argument("--blank", required=True, type=Path)
    ap.add_argument("--reloop", action="store_true", help="re-run the loop from the last run's round 0 (no label)")
    ap.add_argument("--no-library", action="store_true", help="skip the library blueprint's comparison check")
    ap.add_argument("--names", choices=["standard", "simple"], default=None, help="simple (the default) or standard (suffixed names); docs/PLAN_SIMPLE_NAMES.md")
    ap.add_argument("--structure", nargs="?", const="guide", choices=["guide", "bulk"], default=None,
                    help="tables and repeated blocks found first: guide the labeler, or name columns once (bulk) (2026-10-19)")
    ap.add_argument("--first-model", default=FIRST_MODEL, help=f"round-0 page check of every field (default {FIRST_MODEL})")
    ap.add_argument("--loop-model", default=LOOP_MODEL, help=f"the loop's checks of changed fields (default {LOOP_MODEL})")
    ap.add_argument("--page-check-model", default=None, help="one model for both (overrides the two above)")
    # the case set drawn again under the current basis (2026-10-26: nine forms' sets were built on 10-06/07 under
    # another pymupdf / tesseract, whose boxes differ: +71 on DV-130, 432 pt moves on VA 21-8940)
    ap.add_argument("--rebuild-set", action="store_true", help="draw the case set again under the current basis")
    args = ap.parse_args(argv)
    first = args.page_check_model or args.first_model
    loop = args.page_check_model or args.loop_model
    run(args.form, args.blank, reloop=args.reloop, library=not args.no_library, structure=args.structure, names=args.names,
        first_model=first, loop_model=loop, rebuild_set=args.rebuild_set)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
