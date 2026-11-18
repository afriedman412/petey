"""Add / remove: a click inside a printed box that neither the form layer nor the finder has proposes that box
(field_add.enclosed_box; Andrew, 2026-10-27: "click inside a small box and it automatically selects that box as a field
to add")."""
import pymupdf

from petey.validate.field_add import enclosed_box


def _page(tmp_path):
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.draw_rect(pymupdf.Rect(100, 100, 300, 120), color=(0, 0, 0), width=0.8)       # a boxed text field
    pg.insert_text((104, 113), "Name", fontsize=8)                                    # a caption inside it
    for a, b in (((400, 300), (410, 300)), ((410, 300), (410, 310)), ((410, 310), (400, 310)), ((400, 310), (400, 300))):
        pg.draw_line(a, b, color=(0, 0, 0), width=0.8)                                # a checkbox of four lines
    pg.draw_line((100, 500), (300, 500), color=(0, 0, 0), width=0.8)                  # an open blank on a line
    p = tmp_path / "f.pdf"
    doc.save(p)
    return p


def _near(r, want, tol=1.5):
    return all(abs(a - b) <= tol for a, b in zip(r, want))


def test_a_caption_left_of_the_click_is_left_out(tmp_path):
    r = enclosed_box(_page(tmp_path), 1, 200, 110)          # "Name" is printed at the cell's left
    assert r is not None and r[0] > 120 and _near([r[1], r[2], r[3]], [100, 300, 120])


def test_a_click_on_the_caption_itself_gives_the_whole_cell(tmp_path):
    r = enclosed_box(_page(tmp_path), 1, 110, 111)          # the caption is not left of the click: nothing trimmed
    assert r is not None and _near(r, [100, 100, 300, 120])


def test_a_checkbox_drawn_as_four_lines(tmp_path):
    r = enclosed_box(_page(tmp_path), 1, 405, 305)
    assert r is not None and _near(r, [400, 300, 410, 310])


def test_an_open_underline_is_not_a_box(tmp_path):
    assert enclosed_box(_page(tmp_path), 1, 200, 495) is None


def _open_cells(tmp_path):
    """Cells printed on three sides (lib__irs_1040_sch_eic 1_38): rules above and below, a line on the left, none on the
    right; a cell open at the bottom; and one whose rules stop at different places."""
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    for a, b in (((100, 100), (300, 100)), ((100, 160), (300, 160)), ((100, 100), (100, 160))):
        pg.draw_line(a, b, color=(0, 0, 0), width=0.8)                                # open on the right
    pg.insert_text((104, 110), "Name", fontsize=8)                                    # a caption in the cell
    for a, b in (((100, 300), (300, 300)), ((100, 300), (100, 360)), ((300, 300), (300, 360))):
        pg.draw_line(a, b, color=(0, 0, 0), width=0.8)                                # open at the bottom
    for a, b in (((100, 500), (300, 500)), ((100, 560), (220, 560)), ((100, 500), (100, 560))):
        pg.draw_line(a, b, color=(0, 0, 0), width=0.8)                                # rules stop apart
    p = tmp_path / "open.pdf"
    doc.save(p)
    return p


def test_a_cell_open_on_one_side_is_closed_where_its_rules_stop(tmp_path):
    p = _open_cells(tmp_path)
    assert enclosed_box(p, 1, 200, 140) is None                          # off by default (rightsize checkboxes)
    r = enclosed_box(p, 1, 200, 140, open_side=True)
    assert r is not None and _near([r[0], r[2], r[3]], [100, 300, 160]) and r[1] > 100   # the caption above is left out


def test_a_cell_open_at_the_bottom_is_closed_where_its_sides_stop(tmp_path):
    r = enclosed_box(_open_cells(tmp_path), 1, 200, 330, open_side=True)
    assert r is not None and _near(r, [100, 300, 300, 360])


def test_rules_stopping_apart_or_an_open_underline_stay_open(tmp_path):
    assert enclosed_box(_open_cells(tmp_path), 1, 160, 530, open_side=True) is None
    assert enclosed_box(_page(tmp_path), 1, 200, 495, open_side=True) is None


def test_the_add_click_reads_open_cells():
    import inspect
    from petey.validate import field_add
    assert "enclosed_box(ctx.blank, page, x, y, open_side=True)" in inspect.getsource(field_add.propose)
