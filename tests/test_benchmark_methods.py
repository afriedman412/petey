"""The methods against the flat-structure benchmark (eval/benchmark_key.py, eval/benchmark_score.py; 2026-10-30): fields
found, typed right, grouped, splits combined."""
from petey_dataset.benchmark import key as K
from petey_dataset.benchmark import score as S
from petey_dataset import blueprints as DB

class TestLightPrediction:
    def test_light_path_blueprint_becomes_a_prediction_with_its_splits(self):
        import benchmark_light as L
        bp = {"fields": {
            "p1_o1": {"x_petey_id": "1", "type": "category", "widgets": {
                "opt1": {"page": 1, "rect": [10, 10, 18, 18], "widget_type": "checkbox"},
                "opt2": {"page": 1, "rect": [30, 10, 38, 18], "widget_type": "checkbox"}}},
            "p1_f1": {"x_petey_id": "2", "type": "string", "widget": {"page": 1, "rect": [10, 40, 30, 50],
                                                                      "widget_type": "text"}},
            "p1_f2": {"x_petey_id": "3", "type": "string", "widget": {"page": 1, "rect": [32, 40, 52, 50],
                                                                      "widget_type": "text"}},
            "p1_f3": {"x_petey_id": "4", "type": "boolean", "widget": {"page": 1, "rect": [60, 40, 68, 48],
                                                                       "widget_type": "checkbox"}}}}
        p = L.to_prediction(bp, [{"fields": ["2", "3"]}])
        assert {f["id"]: f["kind"] for f in p["fields"]} == {"p1_o1.opt1": "choice", "p1_o1.opt2": "choice",
                                                             "p1_f1": "text", "p1_f2": "text", "p1_f3": "choice"}
        assert p["groups"] == [["p1_o1.opt1", "p1_o1.opt2"], ["p1_f1", "p1_f2"]]
        assert L.to_prediction(bp, [])["groups"] == [["p1_o1.opt1", "p1_o1.opt2"]]

    def test_split_field_tags_on_the_blueprint_are_its_splits(self):
        """The light path tags its split values as Split Fields (2026-11-04); the prediction takes them from there."""
        import benchmark_light as L
        from petey.validate.group_review import ENTITY_KEY
        tag = lambda k: {ENTITY_KEY: {"name": "split_1", "entity_type": "date", "n": k}}   # noqa: E731
        bp = {"fields": {
            "m": {"x_petey_id": "1", "type": "string", "widget": {"page": 1, "rect": [10, 40, 30, 50], "widget_type": "text"}, **tag(0)},
            "d": {"x_petey_id": "2", "type": "string", "widget": {"page": 1, "rect": [32, 40, 52, 50], "widget_type": "text"}, **tag(1)},
            "o": {"x_petey_id": "3", "type": "string", "widget": {"page": 1, "rect": [80, 40, 120, 50], "widget_type": "text"}}}}
        assert L.to_prediction(bp)["groups"] == [["m", "d"]]

    def test_a_field_tagged_printed_is_kind_printed(self):
        import benchmark_light as L
        bp = {"fields": {"sig": {"x_petey_id": "1", "type": "string", "x_petey_printed": {"source": "light_caption"},
                                 "widget": {"page": 1, "rect": [10, 40, 90, 50], "widget_type": "text"}}}}
        assert [f["kind"] for f in L.to_prediction(bp)["fields"]] == ["printed"]

class TestPrintedOnTheBlueprint:
    """Printed is stored on the field (Andrew, 2026-10-31: "printed types should move to blueprints, they are fields")."""

    def _setup(self, tmp_path, monkeypatch):
        import json

        import yaml

        from petey.validate import draft, field_ids
        bp = {"fields": {
            "sig": {"x_petey_id": "1_1", "type": "string", "widget": {"page": 1, "rect": [0, 0, 100, 12], "widget_type": "text"}},
            "nm": {"x_petey_id": "1_2", "type": "string", "widget": {"page": 1, "rect": [0, 20, 100, 32], "widget_type": "text"}},
            "yes": {"x_petey_id": "1_3", "type": "boolean", "widget": {"page": 1, "rect": [0, 40, 8, 48], "widget_type": "checkbox"}},
            "p2": {"x_petey_id": "2_1", "type": "string", "widget": {"page": 2, "rect": [0, 0, 100, 12], "widget_type": "text"}}}}
        real = tmp_path / "x.bpt"
        real.write_text(yaml.safe_dump(bp, sort_keys=False))
        key = {"form": "bm__x", "page": 1, "fields": [{"id": "1_1", "kind": "text"}, {"id": "1_2", "kind": "text"},
                                                      {"id": "1_3", "kind": "choice"}]}
        (tmp_path / "bm__x__p1.json").write_text(json.dumps(key))
        monkeypatch.setattr(DB, "DRAFTS", tmp_path / "drafts")
        moved = []
        monkeypatch.setattr(field_ids, "_rehash", lambda bid, old, new: moved.append((bid, old != new)) or [])
        return real, moved

    def test_the_sheet_writes_the_blueprint_and_its_records_follow(self, tmp_path, monkeypatch):
        import pytest
        import yaml

        from petey.validate import printed_fields as pf
        real, moved = self._setup(tmp_path, monkeypatch)
        rec = tmp_path / "field_types.json"
        out = pf.confirm("bm__x__p1", ["1_1"], record=rec, key_dir=tmp_path, real=real)
        assert out["printed"] == ["1_1"] and moved == [("bm__x", True)]
        f = yaml.load(real.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["fields"]
        assert f["sig"]["x_petey_printed"]["source"] == "printed_sheet" and "x_petey_printed" not in f["nm"]
        assert list(pf.load(rec)) == ["bm__x__p1"]
        out = pf.confirm("bm__x__p1", [], record=rec, key_dir=tmp_path, real=real)          # unmarked: taken off
        assert out["printed"] == [] and "x_petey_printed" not in yaml.load(real.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["fields"]["sig"]
        with pytest.raises(ValueError):
            pf.confirm("bm__x__p1", ["1_3"], record=rec, key_dir=tmp_path, real=real)    # a checkbox is never printed

    def test_the_review_tab_works_in_the_working_copy(self, tmp_path, monkeypatch):
        import pytest
        import yaml

        from petey.validate import draft
        from petey.validate import printed_fields as pf
        real, moved = self._setup(tmp_path, monkeypatch)
        before = real.read_text()
        assert pf.set_field("bm__x", "nm", True, real) == ["nm: printed (hand-written)"]
        assert real.read_text() == before                       # the blueprint waits for Save
        copy = draft.working("bm__x", real)
        assert copy != real and yaml.load(copy.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["fields"]["nm"]["x_petey_printed"]["source"] == "review"
        assert pf.set_field("bm__x", "nm", True, real) == []    # already printed: nothing
        with pytest.raises(ValueError):
            pf.set_field("bm__x", "yes", True, real)
        # with the copy open, the sheet writes into it too
        pf.confirm("bm__x__p1", ["1_1"], record=tmp_path / "r.json", key_dir=tmp_path, real=real)
        assert real.read_text() == before and moved == []
        assert pf.printed_on("bm__x", 1, real) == ["1_1"]

class TestTuningSet:
    """`benchmark_key.py --spare` (2026-11-03): the tuning set is the same forms' other pages, never the key's."""
    def test_light_runner_reads_and_writes_where_it_is_told(self, tmp_path, monkeypatch):
        import benchmark_light as BL
        import flat_light as FL
        key, out = tmp_path / "dev_key", tmp_path / "dev_pred"
        (key / "pages").mkdir(parents=True)
        (key / "pages" / "a__p1.pdf").write_bytes(b"")
        seen = {}
        bp = {"fields": {"p1_f1": {"type": "string", "x_petey_id": "1",
                                   "widget": {"page": 1, "rect": [1, 2, 30, 12], "widget_type": "text"},
                                   "x_petey_geometry": {"source": "finder", "jev_is_field": 0.9}}}}
        monkeypatch.setattr(FL, "build", lambda pdf, pid, workers: (seen.setdefault("pdf", pdf), (bp, {"tokens": 5,
                            "finder_boxes": 1, "kept": 1, "split_values": 0}))[1])
        r = BL.run_page("a__p1", key, out, keep=True)
        assert seen["pdf"] == key / "pages" / "a__p1.pdf" and r["tokens"] == 5 and r["splits"] == 0
        assert (out / "light" / "a__p1.json").exists()                  # one arm (2026-11-04)
        kept = __import__("json").loads((out / "light_bp" / "a__p1.json").read_text())
        assert kept["fields"]["p1_f1"]["x_petey_geometry"]["jev_is_field"] == 0.9
