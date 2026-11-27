"""The dense section (2026-11-26, Andrew: "can you ingest them all into the library and put them in a new review
section?"): the 2026-11-25 sweep's shortlist, every row but tier "other", as dense__dw_<sha12>; fillable forms drafted
from their own fields, flat ones by the light path; an existing blueprint is never replaced."""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "acquisition"))

import petey_dataset  # noqa: E402
import safedocs_stage as S  # noqa: E402


def _sweep(tmp_path):
    sweep = tmp_path / "runs" / "acquisition" / "dense_sweep_2026-11-25"
    (sweep / "web" / "insurance").mkdir(parents=True)
    (sweep / "web" / "safedocs").mkdir(parents=True)
    rows = []
    for name, sha, tier, fillable, source in (
            ("a.pdf", "a" * 40, "dense", True, "web:insurance"),
            ("b.pdf", "b" * 40, "flat-dense", False, "web:insurance"),
            ("c.pdf", "c" * 40, "other", True, "web:insurance"),
            ("0001234.pdf", "d" * 40, "style", True, "safedocs")):
        folder = "safedocs" if source == "safedocs" else "insurance"
        (sweep / "web" / folder / name).write_bytes(b"%PDF-1.4 " + name.encode())
        rows.append({"source": source, "org": "Org", "title": "T", "country": "US", "url": f"https://x.org/{name}",
                     "file": f"web/{folder}/{name}", "sha1": sha, "fillable": fillable, "tier": tier})
    (sweep / "shortlist.json").write_text(json.dumps(rows))
    (sweep / "sd_screen.jsonl").write_text(json.dumps({"file_name": "0001234.pdf", "url_id": "987"}) + "\n")
    return sweep


def _patch(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(petey_dataset, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(petey_dataset, "BLUEPRINTS", tmp_path / "blueprints")
    monkeypatch.setattr(petey_dataset, "SOURCE_PDFS", tmp_path / "source_pdfs")
    monkeypatch.setattr(S, "flatten", lambda src, dst: Path(dst).write_bytes(Path(src).read_bytes()))
    monkeypatch.setattr(S, "widget_boxes", lambda orig, stacked: ([{"page": 1}], []))

    def build(flat, fid, workers=1, boxes=None, preset_groups=None):
        calls.append((fid, boxes is not None))
        return {"name": fid, "fields": {"f1": {}}}, {"groups": 0, "tokens": 0}
    monkeypatch.setattr(S.FL, "build", build)
    from petey_dataset import publisher
    monkeypatch.setattr(publisher, "record_written", lambda written, **kw: {})


def test_stages_every_shortlisted_form_but_other(tmp_path, monkeypatch):
    _sweep(tmp_path)
    calls = []
    _patch(tmp_path, monkeypatch, calls)
    assert S.stage_dense(workers=1) == 0
    ids = sorted(p.stem for p in (tmp_path / "blueprints").glob("*.bpt"))
    assert ids == ["dense__dw_aaaaaaaaaaaa", "dense__dw_bbbbbbbbbbbb", "dense__dw_dddddddddddd"]
    # fillable forms get their own fields as boxes; the flat one goes to the light path
    assert dict(calls) == {"dw_aaaaaaaaaaaa": True, "dw_bbbbbbbbbbbb": False, "dw_dddddddddddd": True}
    bp = yaml.load((tmp_path / "blueprints" / "dense__dw_dddddddddddd.bpt").read_text(), Loader=yaml.CSafeLoader)
    assert bp["source_pdf"] == "dense_sweep/dw_dddddddddddd.pdf"
    assert bp["x_petey_source"]["url_id"] == "987" and bp["x_petey_source"]["kind"] == "fillable"
    assert (tmp_path / "source_pdfs" / "dense_sweep" / "dw_bbbbbbbbbbbb.pdf").exists()


def test_never_replaces_a_blueprint(tmp_path, monkeypatch):
    _sweep(tmp_path)
    calls = []
    _patch(tmp_path, monkeypatch, calls)
    (tmp_path / "blueprints").mkdir()
    keep = tmp_path / "blueprints" / "dense__dw_aaaaaaaaaaaa.bpt"
    keep.write_text("name: reviewed\n")
    S.stage_dense(workers=1)
    assert keep.read_text() == "name: reviewed\n"
    assert "dw_aaaaaaaaaaaa" not in dict(calls)


def test_dense_is_a_review_section():
    from petey_dataset import blueprints as DB
    assert "dense" in DB.SECTIONS
