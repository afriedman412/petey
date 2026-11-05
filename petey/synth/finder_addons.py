"""Additive finder rules: boxes the finder (step2flat) misses, added on top of its output without changing it, so a
minor finder version (`boxes.FINDER_MINOR`) adds boxes without re-keying every cached finder run and class map
(Andrew, 2026-10-15: "can we do like a minor update ... so we don't demand a full rerun?").

A rule here only ever adds: a box that overlaps one the finder already has is left out, and added boxes are numbered
after the finder's, so every id the finder gave (case boxes, class maps, Add / remove dismissals `b<id>`) still points
at the same box. Rules that would change or remove the finder's boxes belong in step2flat with a full version bump.

  circles (minor 1)  radio circles drawn as Bezier curves (CMS-855A / 855I, OSHA 301): a stroked path of 4-8 curves,
                     checkbox-sized and nearly square; not a filled outline (DS-11's reversed-out letter O) and not a
                     ring with a dark dot inside (CA 540's printed markers). On 132 validated forms: 372 of 375 on a
                     real field, 362 of the 678 option boxes the finder missed recovered.

Minor 2 (2026-10-27; Andrew: "we aren't even detecting them and ruling them out", "we are just missing a lot of
[checkboxes]"). Read off the PDF's own drawings and characters, not the 150 dpi raster. On 47 benchmark forms (6 a
sector, pages <= 2, the originals' widgets as truth): text fields 84% -> 91%, option boxes 89% -> 94%; 703 boxes
added, 274 on a widget (the rest mostly section and table rulings, some signature lines with no widget). Candidates
for the screens that follow, not verdicts.
  glyphs             a character that prints a hollow square, judged by rendering it, whatever its code point
                     (Wingdings 'r', ZapfDingbats U+274F were outside step2flat's glyph list)
  squares            square rect paths 3.5-16 pt: the raster reader's 5 pt floor on the white inside drops ~5.5 pt
                     boxes; a dark fill with no stroke is a bullet
  underlines         horizontal strokes and typed underscore runs: the raster reader drops a line that "separates two
                     regions" (one end touching a rule or a printed '/'), and a run fused to its label (`Name:____`)
                     scores as printed text; the box is the open band above the line

Minor 3 (2026-10-27; Andrew: "update the finder to detect the circle fields on bm__sd_394533 p1", "missed a number of
fields (square this time) here as well: bm__sd_395088 p7"). Both draw options in a beveled style at 17 pt.
  size               circles and squares up to MARK_MAX (20 pt), was 16
  same box           a circle or square is the finder's already only when an option box (checkbox / radio) of about
                     its size sits on it (SAME_BOX_RATIO), or a comb box over it (a comb's cells, not checkboxes); a
                     box on its middle (a ring's white inside read as text, a stray small square) or one text strip
                     over the whole row no longer keeps it out
  printed default    a ring with a dot is kept when an empty ring of its size sits in line with it (an answer printed
                     already marked); a dotted ring on its own is still a printed marker (CA 540)
  nested squares     a square inside another counts once, as the outer one (a beveled box draws its inner edge)
  comb cells         three or more squares of one size side by side with almost no room between them are a comb's
                     cells, not checkboxes (the 20 pt limit lets in cells taller than 16 pt, e.g. 15 x 16.7)
On the 427 benchmark forms (their pages, the originals' widgets as truth), against minor 2: option fields found
12,666 -> 13,031 of 14,315, as a checkbox / radio 11,621 -> 12,156; no field lost on any form; added circles and
squares on no field 223 -> 310 (51 of the new ones real circles bm__sd_394533's answer key leaves out).

Minor 4 was a letter-O rule, scrapped; its cached files are left under `.minor4`. Minor 5 (2026-11-05; Andrew, on the
light path's "no box" misses: nov3__pb_225ba4d2b260 p1 / p4 "these are dotted lines", lib__f990ez p3 "clearly drawn
squares"):
  typed templates    "_ _ /_ _/_ _ _ _": underscores chained along the line by position, not within one text span
                     (that page prints each underscore as its own span), on through spaces, / and -; the template's
                     own characters do not split its band, and on any other line they still do
  gap cells          the white cell between two tinted cells of one column (IRS Yes / No columns drawn as shaded
                     rows, with no rule down the table's right edge to close the last column's cells)
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pymupdf

CLAIM = 0.5                    # an added box overlapping a finder box this much is the finder's already
SAME_BOX_RATIO = 3.0           # an option box within this factor of a mark's area, either way, is the same box
                               # (eval/finder_vs_widgets.py's SIZE_RATIO)
MARK_MAX = 20.0                # pt: the largest circle or square taken as a checkbox / radio
COMB_GAP = 0.2                 # of a width: squares this close side by side, COMB_RUN or more in a row, are a comb's
COMB_RUN = 3                   # cells (on the 427 benchmark forms 2 of 954 added squares on a real checkbox were this
                               # close, a touching pair; 491 of 600 on no field)
SYMBOL_FONTS = ("ding", "wingding", "webding", "symbol")
LINE_BAND = 14.0               # pt: the tallest band above an underline taken as its field
LINE_MIN_W = 18.0              # pt: a shorter stroke is not a line to write on
LINE_MIN_H = 6.0               # pt: a band squeezed shorter than this sits between stacked rules (a table's ruling)
RUN_SEPARATORS = " /-‐‑–"   # minor 5: what a typed underscore template has between its underscores
PIECE_BREAKS = "/-‐‑–"      # minor 5: a slash or dash between underscores ends one piece of a template
PIECE_MIN_W = 8.0              # pt: the narrowest typed line kept (LINE_MIN_W is for drawn strokes)
UNDERSCORE_RUN = 3             # underscores in a row taken as a line to write on
RUN_GAP = 1.5                  # of an underscore's width: the most room between two of one run (a space, a slash)
GAP_MIN_H, GAP_MAX_H = 6.0, 40.0           # pt: a white gap between two tints of one column taken as a cell
                                           # (step2flat lattice's writable heights)
COL_TOL = 1.0                  # pt: fills whose left and right edges agree this closely are one column
GAP_MIN_ASPECT = 0.8           # a gap cell is at least this wide for its height (f990ez's are 22 x 12 and 22 x 24; the
                               # 11 x 34 slivers between decorative bars on bm__mu_591cb4130d5e are not cells)


def circle_rects(page) -> list[pymupdf.Rect]:
    drawings = page.get_drawings()
    dots = [pymupdf.Rect(d["rect"]) for d in drawings
            if d.get("fill") is not None and "f" in (d.get("type") or "") and sum(d["fill"][:3]) / 3 < 0.5
            and pymupdf.Rect(d["rect"]).width < 12]
    rings = []
    for d in drawings:
        items = d.get("items") or []
        if not (4 <= len(items) <= 8) or any(it[0] != "c" for it in items) or "s" not in (d.get("type") or ""):
            continue
        r = pymupdf.Rect(d["rect"])
        if not (5 <= r.width <= MARK_MAX and 5 <= r.height <= MARK_MAX and abs(r.width - r.height) <= 1.5):
            continue
        rings.append((r, any(r.contains(x) and x.width < 0.8 * r.width for x in dots)))
    empty = [r for r, dotted in rings if not dotted]
    rs = [r for r, dotted in rings          # a dotted ring counts when an empty one of its size is next to it in line
          if not dotted or any(abs(e.width - r.width) <= 1 and abs((e.y0 + e.y1) - (r.y0 + r.y1)) / 2 <= 0.3 * r.width
                               and 1 < abs(e.x0 - r.x0) <= 3 * r.width for e in empty)]
    rs.sort(key=lambda r: -r.width * r.height)
    out: list[pymupdf.Rect] = []
    for r in rs:                   # a circle inside another (a ring with its dot) counts once, as the outer one
        if any(o.contains(r) or (abs(o.x0 - r.x0) < 1 and abs(o.y0 - r.y0) < 1) for o in out):
            continue
        out.append(r)
    return out


def _is_shape_char(c: str, symbol_font: bool) -> bool:
    o = ord(c)
    return symbol_font or 0x25A0 <= o <= 0x25FF or 0x2610 <= o <= 0x2612 or 0x2700 <= o <= 0x27BF \
        or 0xE000 <= o <= 0xF8FF


def glyph_square_rects(page) -> list[pymupdf.Rect]:
    """Characters that print a hollow square: a symbol-font, shape-block or private-use character whose ink, rendered,
    is a ring around an empty middle (a filled square, a check mark or a bullet is not)."""
    out = []
    for b in page.get_text("rawdict").get("blocks", []):
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                sym = any(k in sp["font"].lower() for k in SYMBOL_FONTS)
                for ch in sp.get("chars", []):
                    c = ch["c"]
                    if not c.strip() or (c.isalnum() and not sym) or not _is_shape_char(c, sym):
                        continue
                    r = pymupdf.Rect(ch["bbox"])
                    if not (3 <= r.width <= 24 and r.height <= 40):
                        continue
                    cy = (r.y0 + r.y1) / 2       # the bbox is the font's line height; the square is the advance width
                    sq = pymupdf.Rect(r.x0 - 1, cy - r.width / 2 - 1, r.x1 + 1, cy + r.width / 2 + 1)
                    pix = page.get_pixmap(clip=sq, dpi=300, colorspace=pymupdf.csGRAY)
                    ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w) < 128
                    ys, xs = np.nonzero(ink)
                    if len(xs) < 8:
                        continue
                    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                    w, h = x1 - x0 + 1, y1 - y0 + 1
                    if w < 6 or h < 6 or not 0.6 <= w / h <= 1.6:
                        continue
                    a = ink[y0:y1 + 1, x0:x1 + 1]
                    middle = ink[y0 + h // 4:y1 - h // 4 + 1, x0 + w // 4:x1 - w // 4 + 1]
                    edges = np.mean([a[:2].any(axis=0).mean(), a[-2:].any(axis=0).mean(),
                                     a[:, :2].any(axis=1).mean(), a[:, -2:].any(axis=1).mean()])
                    if middle.mean() < 0.05 and edges > 0.8:
                        s = 300 / 72
                        out.append(pymupdf.Rect(sq.x0 + x0 / s, sq.y0 + y0 / s, sq.x0 + (x1 + 1) / s, sq.y0 + (y1 + 1) / s))
    return out


def square_rects(page) -> list[pymupdf.Rect]:
    """Square rect paths of checkbox size, stroked or lightly filled; a dark fill with no stroke is a bullet. A square
    inside another counts once, as the outer one."""
    rs = []
    for d in page.get_drawings():
        f = d.get("fill")
        stroked = d.get("color") is not None and "s" in (d.get("type") or "")
        if f is not None and sum(f[:3]) / 3 < 0.5 and not stroked:
            continue
        for it in d.get("items") or []:
            if it[0] != "re":
                continue
            r = pymupdf.Rect(it[1])
            if 3.5 <= r.width <= MARK_MAX and 3.5 <= r.height <= MARK_MAX and abs(r.width - r.height) <= 2:
                rs.append(r)
    rs.sort(key=lambda r: -r.width * r.height)
    out: list[pymupdf.Rect] = []
    for r in rs:
        if not any(o.contains(r) for o in out):
            out.append(r)
    comb = set()
    for run in _runs(out):
        if len(run) >= COMB_RUN:
            comb.update(id(r) for r in run)
    return [r for r in out if id(r) not in comb]


def _runs(rs: list[pymupdf.Rect]) -> list[list[pymupdf.Rect]]:
    """Squares chained left to right, each the same size as the next, in line with it and closer than COMB_GAP of a
    width."""
    rs = sorted(rs, key=lambda r: (r.x0, r.y0))
    runs: list[list[pymupdf.Rect]] = []
    for r in rs:
        for run in runs:
            a = run[-1]
            if abs(a.width - r.width) <= 1 and abs(a.height - r.height) <= 1 and abs(a.y0 - r.y0) <= 1.5 \
                    and -1 <= r.x0 - a.x1 <= COMB_GAP * r.width:
                run.append(r)
                break
        else:
            runs.append([r])
    return runs


def _underscore_runs(page) -> list[list[pymupdf.Rect]]:
    """Typed underscores in a row as their character boxes: UNDERSCORE_RUN or more, or a piece of two set off by a
    slash or dash ("_ _/_ _/_ _ _ _", "__-__"). Minor 5: chained by position along the line, not within one text span
    (nov3__pb_225ba4d2b260 p4 prints each underscore of "_ _ /_ _/_ _ _ _" as its own span), and on through spaces; a
    slash or dash ends a piece (a date's or a phone number's parts stay apart, so a part the finder has already does
    not keep the others out), and any other character between two ends the run."""
    unders, seps, others = [], [], []
    for b in page.get_text("rawdict").get("blocks", []):
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                for ch in sp.get("chars", []):
                    r = pymupdf.Rect(ch["bbox"])
                    if ch["c"] == "_":
                        unders.append(r)
                    elif ch["c"] in PIECE_BREAKS:
                        seps.append(r)
                    elif ch["c"] not in " \xa0":
                        others.append(r)
    stop = seps + others
    unders.sort(key=lambda r: (round(r.y1), r.x0))
    runs: list[list[pymupdf.Rect]] = []
    for r in unders:
        last = runs[-1][-1] if runs else None
        if last is not None and abs(last.y1 - r.y1) <= 1 and -1 <= r.x0 - last.x1 <= RUN_GAP * max(last.width, 1) \
                and not any(o.x0 >= last.x1 - 0.5 and o.x1 <= r.x0 + 0.5 and o.y0 < r.y1 and o.y1 > r.y0 for o in stop):
            runs[-1].append(r)
        else:
            runs.append([r])

    def set_off(run):                      # a slash or dash right before or after the piece, on its line
        a, z = run[0], run[-1]
        return any(abs(s.y1 - a.y1) <= 2 and (-1 <= a.x0 - s.x1 <= RUN_GAP * a.width or -1 <= s.x0 - z.x1 <= RUN_GAP * z.width)
                   for s in seps)
    return [run for run in runs if len(run) >= UNDERSCORE_RUN or (len(run) >= 2 and set_off(run))]


def _h_strokes(page) -> list[list[float]]:
    """[x0, x1, y, typed] of every horizontal stroke (lines, hairline rects) and typed underscore run (3+), collinear
    touching pieces joined; `typed`: the line is underscores alone (minor 5)."""
    segs = []
    for d in page.get_drawings():
        for it in d.get("items") or []:
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.8 and abs(it[1].x - it[2].x) >= 3:
                segs.append([min(it[1].x, it[2].x), max(it[1].x, it[2].x), (it[1].y + it[2].y) / 2, False])
            elif it[0] == "re":
                r = pymupdf.Rect(it[1])
                if r.height < 1.5 and r.width >= 3:
                    segs.append([r.x0, r.x1, (r.y0 + r.y1) / 2, False])
    for run in _underscore_runs(page):           # the underscore's stroke sits near the bottom of its bbox
        segs.append([run[0].x0, run[-1].x1, run[0].y1 - 0.15 * run[0].height, True])
    segs.sort(key=lambda s: (round(s[2]), s[0]))
    out: list[list[float]] = []
    for s in segs:
        if out and abs(out[-1][2] - s[2]) < 1 and s[0] - out[-1][1] <= 1.5:
            out[-1][1] = max(out[-1][1], s[1])
            out[-1][3] = out[-1][3] and s[3]
        else:
            out.append(list(s))
    return out


def underline_rects(page) -> list[pymupdf.Rect]:
    """The band above each line you write on, up to LINE_BAND tall, capped by a rule or text above it; a word on or
    near the line splits it (`Name ______ Date ______`)."""
    hs = _h_strokes(page)
    ws = [w for w in page.get_text("words") if "___" not in w[4]]
    # the "_" and "/_" words of a spaced template are its own line, not labels on it; on any other line they still
    # split it (a drawn rule under "Date _ _/_ _/_ _" keeps its band left of the date)
    tmpl = [pymupdf.Rect(w[:4]) for w in ws if "_" in w[4] and set(w[4]) <= set("_") | set(RUN_SEPARATORS)]
    plain = [pymupdf.Rect(w[:4]) for w in ws if not ("_" in w[4] and set(w[4]) <= set("_") | set(RUN_SEPARATORS))]
    out = []
    for x0, x1, y, typed in hs:
        words = plain if typed else plain + tmpl
        min_w = PIECE_MIN_W if typed else LINE_MIN_W        # a typed date's month is two underscores wide
        if x1 - x0 < min_w:
            continue
        top = y - LINE_BAND
        for a0, a1, ay, _t in hs:
            if y - LINE_BAND < ay < y - 1 and min(a1, x1) - max(a0, x0) > 0.5 * (x1 - x0):
                top = max(top, ay + 0.5)
        if y - top < LINE_MIN_H:
            continue
        segs = [(x0, x1)]
        for w in words:
            if w.x1 <= x0 or w.x0 >= x1 or w.y1 <= top or w.y0 >= y:
                continue
            if w.y1 >= y - 4 or (w.y0 + w.y1) / 2 > top + 0.5 * (y - top):
                segs = [s for a0, a1 in segs for s in ((a0, min(a1, w.x0 - 1)), (max(a0, w.x1 + 1), a1)) if s[1] > s[0]]
            else:
                top = max(top, w.y1 + 0.5)
        for a0, a1 in segs:
            r = pymupdf.Rect(a0, top, a1, y) & page.rect
            if r.width >= min_w and r.height >= LINE_MIN_H:
                out.append(r)
    return out


def _tinted(d) -> bool:
    f = d.get("fill")
    return f is not None and len(f) >= 3 and not all(c > 0.97 for c in f)


def gap_cell_rects(page) -> list[pymupdf.Rect]:
    """Minor 5: the white cell between two tinted cells of one column, one above the other (IRS Yes / No columns on
    lib__f990ez p3: rows drawn as shaded fills, no rule down the table's right edge, so the finder's cell there runs
    open into the margin). The gap is as wide as the two fills, GAP_MIN_H-GAP_MAX_H tall and not much narrower than it
    is tall; a gap with a word in it is a label cell, and one another tint covers is not white."""
    fills = [pymupdf.Rect(d["rect"]) for d in page.get_drawings() if _tinted(d)]
    fills = [r for r in fills if r.height >= 3 and r.width >= 6]
    words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
    cols: dict[tuple[int, int], list[pymupdf.Rect]] = {}
    for r in fills:
        key = next((k for k in cols if abs(k[0] - r.x0) <= COL_TOL and abs(k[1] - r.x1) <= COL_TOL),
                   (round(r.x0), round(r.x1)))
        cols.setdefault(key, []).append(r)
    out = []
    for rs in cols.values():
        rs.sort(key=lambda r: r.y0)
        for a, b in zip(rs, rs[1:]):
            g = pymupdf.Rect(max(a.x0, b.x0), a.y1, min(a.x1, b.x1), b.y0)
            if not (GAP_MIN_H <= g.height <= GAP_MAX_H) or g.width < GAP_MIN_ASPECT * g.height:   # a sliver between bars
                continue
            if any(g.contains(pymupdf.Point((w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2)) for w in words):
                continue
            if any((f & g).get_area() > 0.2 * g.get_area() for f in fills):
                continue
            out.append(g)
    return out


# (rule, finder kind, conf) in the order they claim space: a mark before the line it may sit on
RULES = (("circles", circle_rects, "radio", 0.85), ("glyphs", glyph_square_rects, "checkbox", 0.75),
         ("squares", square_rects, "checkbox", 0.8), ("underlines", underline_rects, "text", 0.6),
         ("gap cells", gap_cell_rects, "text", 0.6))
MARK_KINDS = ("checkbox", "radio")


def _area(r) -> float:
    return max((r[2] - r[0]) * (r[3] - r[1]), 1e-6)


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    if i <= 0:
        return 0.0
    return i / max(min(_area(a), _area(b)), 1e-6)


def _claimed(rect, kind: str, have: list[dict]) -> bool:
    """Whether a box already on the page covers this one. A line is covered by anything overlapping it; a circle or
    square by an option box of about its size or a comb over it (minor 3)."""
    if kind not in MARK_KINDS:
        return any(_overlap(rect, h["rect"]) >= CLAIM for h in have)
    return any(_overlap(rect, h["rect"]) >= CLAIM and (
        h["kind"] == "comb" or h["kind"] in MARK_KINDS
        and max(_area(rect), _area(h["rect"])) <= SAME_BOX_RATIO * min(_area(rect), _area(h["rect"])))
        for h in have)


def added_boxes(pdf_path: str | Path, boxes: list[dict], rect_key) -> list[dict]:
    """The boxes the additive rules find that the finder's `boxes` do not have, numbered after them. The page is
    flattened as the finder flattens it (widget appearances baked in), so a radio drawn by its widget is seen too."""
    from step2flat.pipeline import flatten
    nxt = max((int(b["id"]) for b in boxes), default=0) + 1
    out = []
    with tempfile.TemporaryDirectory() as td:
        flat = os.path.join(td, "flat.pdf")
        flatten(str(pdf_path), flat)
        doc = pymupdf.open(flat)
        try:
            for i, pg in enumerate(doc, start=1):
                have = [b for b in boxes if b["page"] == i]
                for rule, find, kind, conf in RULES:
                    for r in find(pg):
                        rect = [round(float(c), 2) for c in r]
                        if _claimed(rect, kind, have):
                            continue
                        box = {"id": str(nxt), "page": i, "rect": rect, "kind": kind, "key": rect_key(i, rect),
                               "conf": conf, "addon": rule}
                        out.append(box)
                        have.append(box)
                        nxt += 1
        finally:
            doc.close()
    return out
