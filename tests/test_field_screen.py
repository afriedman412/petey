"""The learned is-field screen's features and cut (eval/field_screen.py, 2026-11-04); the training itself needs
scikit-learn and is not run here."""
import pymupdf

import field_screen as FS


def _page():
    """A captioned underline, a box holding printed text, and a drawn cell with an empty box inside it."""
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 110), "Name:", fontsize=10)
    p.draw_line((110, 112), (400, 112))
    p.insert_text((72, 200), "12", fontsize=10)
    p.draw_rect(pymupdf.Rect(300, 300, 500, 340))
    return p


def _feats(p, r, others):
    words = [w[:5] for w in p.get_text("words")]
    return FS.features(r, "text", 0.7, words, FS.segs(p), others, (p.rect.width, p.rect.height))


class TestFeatures:
    def test_underline_with_caption_on_its_left(self):
        p = _page()
        r = [110, 100, 400, 112]
        f = _feats(p, r, [r])
        assert f["rule_bottom"] > 0.9 and f["rule_top"] == 0
        assert f["left_gap"] < 15 and f["left_colon"] == 1 and f["left_len"] == 5
        assert f["in_chars"] == 0 and f["jev"] == 0.7

    def test_printed_digits_inside(self):
        p = _page()
        r = [68, 190, 90, 204]
        f = _feats(p, r, [r])
        assert f["in_chars"] == 2 and f["in_digit"] == 1.0 and f["in_alpha"] == 0

    def test_box_in_a_cell_and_among_its_neighbours(self):
        p = _page()
        a, b = [302, 302, 398, 338], [402, 302, 498, 338]
        f = _feats(p, a, [a, b])
        assert f["cell_w_ratio"] > 2 and 1 < f["cell_h_ratio"] < 1.2
        assert f["same_row"] == 1 and f["same_size"] == 1 and f["max_iou"] == 0 and f["page_boxes"] == 2

    def test_missing_jev_score(self):
        p = _page()
        r = [110, 100, 400, 112]
        words = [w[:5] for w in p.get_text("words")]
        assert FS.features(r, "choice", None, words, FS.segs(p), [r], (612, 792))["jev"] == -1


class TestCut:
    def test_cut_drops_low_junk(self):
        p = [0.9, 0.8, 0.7, 0.2, 0.1]
        real = [1, 1, 1, 0, 0]
        c = FS.best_cut(p, real, 3)
        assert 0.2 < c <= 0.7

    def test_cut_keeps_everything_when_all_real(self):
        assert FS.best_cut([0.9, 0.5, 0.1], [1, 1, 1], 3) == 0.0


class TestJevScores:
    def test_group_and_single_ids(self):
        bp = {"fields": {"p1_f1": {"x_petey_geometry": {"jev_is_field": 0.8}},
                         "p1_o1": {"widgets": {"opt1": {}, "opt2": {}},
                                   "x_petey_geometry": {"jev_is_field": [0.9, 0.4]}}}}
        assert FS.jev_scores(bp) == {"p1_f1": 0.8, "p1_o1.opt1": 0.9, "p1_o1.opt2": 0.4}

    def test_domain_of(self):
        assert FS.domain_of("a", {"a": {"domain": "tax"}}) == "tax"
        assert FS.domain_of("b", {"a": {"domain": "tax"}}) == "untagged"
