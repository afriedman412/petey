"""Add / remove, Option-click (Andrew, 2026-11-16: "creates a field over any line of a height determined by the
surrounding context ... guess at choice or text based on context, click again to change to the other"): the click is
read off the page alone, whatever finder box or suggestion is there: the band above the line, else the printed box
around it; a small square a choice, a caption asking for a signature or initials printed."""
import pymupdf
import yaml

from petey.validate import field_add


def _ctx(tmp_path, monkeypatch, fields=None):
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 200), "Owner Signature:", fontsize=9)
    pg.draw_line((150, 200), (350, 200), color=(0, 0, 0), width=0.8)             # a signature line
    pg.insert_text((72, 300), "Street address:", fontsize=9)
    pg.draw_line((150, 300), (350, 300), color=(0, 0, 0), width=0.8)             # a text line
    pg.draw_line((72, 400), (300, 400), color=(0, 0, 0), width=0.8)              # a line the blueprint has
    pg.draw_rect(pymupdf.Rect(100, 500, 110, 510), color=(0, 0, 0), width=0.8)   # a printed checkbox
    blank = tmp_path / "f.pdf"
    doc.save(blank)
    bpt = tmp_path / "f.bpt"
    bpt.write_text(yaml.safe_dump({"source_pdf": "f.pdf", "fields": fields or {}}))
    monkeypatch.setattr(field_add, "resolve_blank", lambda bp: blank)
    return field_add.Context("t__f", bpt)


HAVE = {"p1_f1": {"type": "string", "widget": {"page": 1, "rect": [72, 388, 300, 400], "widget_type": "text",
                                               "path": None}}}


def _click(x, y):
    return [x - 1, y - 1, x + 1, y + 1]


def test_option_click_takes_the_line_under_a_finder_box(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    ctx.boxes = [{"id": 1, "sid": "b1", "page": 1, "rect": [140, 270, 360, 305], "kind": "text", "claimed_by": None}]
    (plain,) = field_add.propose(ctx, 1, rect=_click(250, 296))["proposals"]
    assert plain["geometry"] == "finder"                              # a plain click takes the finder's box
    r = field_add.propose(ctx, 1, rect=_click(250, 296), from_page=True)
    (p,) = r["proposals"]
    assert r["notes"] == ["the band above the underline at the click"]
    assert p["geometry"] == "underline" and abs(p["rect"][3] - 300) < 1.5 and p["rect"][1] > 270
    assert p["kind"] == "text" and not p.get("printed")


def test_option_click_on_a_signature_line_is_printed(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    (p,) = field_add.propose(ctx, 1, rect=_click(250, 199), from_page=True)["proposals"]
    assert p["geometry"] == "underline" and p["caption"] == "Owner Signature" and p["printed"] is True


def test_option_click_in_a_small_printed_square_is_a_choice(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    (p,) = field_add.propose(ctx, 1, rect=_click(105, 505), from_page=True)["proposals"]
    assert p["kind"] != "text" and 99 <= p["rect"][0] < 101 and 109 < p["rect"][2] <= 111


def test_option_click_on_a_line_already_a_field_says_so(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch, HAVE)
    r = field_add.propose(ctx, 1, rect=_click(200, 396), from_page=True)
    assert r == {"proposals": [], "notes": ["the underline here is already field p1_f1"]}


def test_option_click_on_nothing_proposes_nothing(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    r = field_add.propose(ctx, 1, rect=_click(450, 650), from_page=True)
    assert r["proposals"] == []
