"""The bulk section (2026-11-11, Andrew: "can you add some of the bulk fields into the review app under their own
section?"): only scraped forms the training run takes whole are picked: every page with publisher fields kept by the
training screen, no duplicate group."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "acquisition"))

import petey_dataset  # noqa: E402
import safedocs_stage as S  # noqa: E402


def _page(n, n_pub):
    return {"page": n, "n_pub": n_pub}


def test_bulk_eligible_takes_forms_whose_field_pages_all_passed(tmp_path, monkeypatch):
    scr = tmp_path / "training" / "screen"
    scr.mkdir(parents=True)
    forms = {"whole": [_page(1, 5), _page(2, 0)],           # a page without fields is not a failure
             "part": [_page(1, 5), _page(2, 7)],            # page 2 dropped (near-empty, leak, ...)
             "dup": [_page(1, 5)],                           # in a duplicate group
             "empty": [_page(1, 0)]}                         # no page with fields
    kept = [["wild_gov", "whole", 1], ["wild_gov", "part", 1], ["wild_gov", "dup", 1]]
    (scr / "decide.json").write_text(json.dumps({
        "kept": kept, "forms": {"whole": {}, "part": {}, "dup": {"dup_group": "dup"}, "empty": {}}}))
    (scr / "pages.jsonl").write_text("".join(json.dumps({"url_id": u, "pages": p}) + "\n" for u, p in forms.items()))
    monkeypatch.setattr(petey_dataset, "RUNS", tmp_path)
    assert S.bulk_eligible() == {"whole"}


def test_bulk_is_a_review_section():
    from petey_dataset import blueprints as DB
    assert "bulk" in DB.SECTIONS
