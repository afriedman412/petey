"""Add / remove's Option-click on any printed line (field_add.page_line_band; Andrew, 2026-11-18: "option-click is
supposed to make a box on any line"): the line read off the page image when the underline finder has none there."""
import inspect

import pymupdf

from petey.validate import field_add
from petey.validate.field_add import page_line_band


def _page(tmp_path):
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.draw_rect(pymupdf.Rect(100, 100, 300, 130), color=(0, 0, 0), width=0.8)      # a table row of two cells: a box
    pg.draw_line((200, 100), (200, 130), color=(0, 0, 0), width=0.8)                # edge the finder reads as no line
    pg.insert_text((102, 212), "Name", fontsize=9)                                  # a word sitting on a line
    pg.draw_line((100, 214), (400, 214), color=(0, 0, 0), width=0.8)
    pg.draw_line((100, 300), (400, 300), color=(0, 0, 0), width=0.8)                # rules 5 pt apart (a ruling)
    pg.draw_line((100, 305), (400, 305), color=(0, 0, 0), width=0.8)
    pg.insert_text((100, 400), "Underlined heading text", fontsize=12)              # underlined text, no write line
    pg.draw_line((100, 402), (240, 402), color=(0, 0, 0), width=0.8)
    p = tmp_path / "lines.pdf"
    doc.save(p)
    return p


def test_a_box_edge_gives_the_band_above_it_inside_its_cell(tmp_path):
    r = page_line_band(_page(tmp_path), 1, 250, 127)
    assert r is not None and 129 <= r[3] <= 131 and r[3] - r[1] <= 14.5
    assert 199 < r[0] < 202 and 298 < r[2] < 301                   # cut at the cell wall at x 200


def test_a_word_on_the_line_cuts_it(tmp_path):
    r = page_line_band(_page(tmp_path), 1, 300, 211)
    assert r is not None and r[0] > 120 and 399 <= r[2] <= 401 and 213 <= r[3] <= 215


def test_closely_stacked_rules_give_the_thin_band_between_them(tmp_path):
    r = page_line_band(_page(tmp_path), 1, 250, 304)
    assert r is not None and 304 <= r[3] <= 306 and r[1] >= 300


def test_underlined_text_is_no_line_to_write_on(tmp_path):
    assert page_line_band(_page(tmp_path), 1, 150, 398) is None


def test_no_line_under_the_click(tmp_path):
    assert page_line_band(_page(tmp_path), 1, 500, 600) is None


def test_option_click_reads_the_page_when_the_finder_has_no_line():
    src = inspect.getsource(field_add.propose)
    assert "box = page_line_band(ctx.blank, page, x, y)" in src and src.index("page_line_band") < src.index("enclosed_box(")


def test_a_slightly_slanted_line_is_taken_whole(tmp_path):
    # bm__mu_4956234a6466 p4 under 4_1: 3 pt off level over 378 pt; one pixel row held only ~49 pt of it a click
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).draw_line((139, 216), (517, 213), color=(0, 0, 0), width=0.25)
    p = tmp_path / "slant.pdf"
    doc.save(p)
    for x in (160, 330, 500):
        r = page_line_band(p, 1, x, 211)
        assert r is not None and r[0] < 141 and r[2] > 515 and 212.5 <= r[3] <= 213.6     # on its highest point


def test_a_steep_line_is_no_line_to_write_on(tmp_path):
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).draw_line((100, 260), (300, 200), color=(0, 0, 0), width=0.8)
    p = tmp_path / "steep.pdf"
    doc.save(p)
    assert page_line_band(p, 1, 200, 228) is None


def test_a_click_off_the_page_finds_no_line(tmp_path):
    """2026-11-26: a field whose middle sat below the page's bottom (the align-fields trial) crashed the reader with an
    empty image; off the page there is simply no line."""
    p = _page(tmp_path)
    assert page_line_band(p, 1, 250, 820) is None and page_line_band(p, 1, 250, -40) is None
