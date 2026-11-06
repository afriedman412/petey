"""The light path's misses and junk, page by page (eval/light_misses.py, 2026-11-04): each missed key field's cause.
The review page's reader of the result lives with the page (petey-review)."""
import light_misses as LM

KEY = [{"id": "a", "rect": [100, 100, 300, 112], "kind": "text"},      # found
       {"id": "b", "rect": [100, 200, 300, 212], "kind": "text"},      # no finder box
       {"id": "c", "rect": [100, 300, 300, 312], "kind": "text"},      # finder box, Jev under the line
       {"id": "d", "rect": [100, 400, 200, 412], "kind": "text"},      # d and e under one kept box
       {"id": "e", "rect": [210, 400, 300, 412], "kind": "text"}]
FINDER = [{"id": "1", "rect": [100, 100, 300, 112]}, {"id": "2", "rect": [100, 300, 300, 312]},
          {"id": "3", "rect": [100, 400, 300, 412]}]
SCORE = {"1": 0.9, "2": 0.3, "3": 0.8}
PRED = [{"id": "p1_f1", "rect": [100, 100, 300, 112]}, {"id": "p1_f2", "rect": [100, 400, 300, 412]},
        {"id": "p1_f3", "rect": [400, 600, 500, 612]}]


def test_each_miss_gets_its_cause():
    got = {m["code"]: m["cause"] for m in LM.classify(KEY, FINDER, SCORE, PRED, 0.6)}
    assert got["b"] == "no box" and got["c"] == "jev" and "a" not in got
    assert {got.get("d"), got.get("e")} <= {"one box", None} and "one box" in got.values()

def test_junk_is_a_kept_box_on_no_key_field_with_its_jev_score():
    got = LM.junk(KEY, PRED, {"p1_f3": 0.71})
    assert got == [{"rect": [400, 600, 500, 612], "jev": 0.71}]

def test_jev_of_reads_group_and_single_scores():
    bp = {"fields": {"p1_f1": {"x_petey_geometry": {"jev_is_field": 0.8}},
                     "p1_o1": {"widgets": {"opt1": {}, "opt2": {}}, "x_petey_geometry": {"jev_is_field": [0.9, 0.4]}}}}
    assert LM.jev_of(bp) == {"p1_f1": 0.8, "p1_o1.opt1": 0.9, "p1_o1.opt2": 0.4}
