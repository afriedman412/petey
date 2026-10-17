"""Page reader, a prototype (Andrew, 2026-10-17, on datalab's Indra OCR: "prototype something to do what Indra does
with our existing code"; "we are only aiming to match what Indra does for this experiment").

Indra's output, matched: per page, `lines` (box, text, conf), `blocks` (label, bbox, text) labelled Text /
Section-Header / List-Group / Table / Form / Page-Header / Page-Footer, and markdown (headings as ##, tables as HTML,
page headers and footers left out, blanks as printed). On a clean digital PDF all of it is in the file; read with code
we have, no model:

  * text lines: the PDF's own text layer (pymupdf); conf is 1.0 (nothing is recognised);
  * Page-Header / Page-Footer: lines in the top or bottom band that repeat on other pages (digits aside), or read as a
    form stamp (Page 2 of 4, Rev., OMB No., Cat. No.);
  * Section-Header: `cheap_names.headings` (bold, larger type, capitals, Section / Part), less the bold captions of
    boxes in the page's usual type (ACORD: AGENCY, CARRIER);
  * Table: the grid finder (`grid_naming.grids`) on the form's boxes (AcroForm widgets, else the finder's), runs of
    one-letter boxes taken as one; a table's every line goes in a cell, its headers the lines just over its columns;
  * reading order: a recursive XY-cut over the lines, boxes and tables, a column gutter first, then bands (columns
    whose rows line up, with boxes, read a row at a time); leaves join into blocks when one sits on the last one's
    row or just under it in its column. A block holding boxes is Form, one whose rows start with list markers
    List-Group, else Text; a heading alone on its row is a Section-Header. Boxes are a layout signal only: they are
    not in the output, as in Indra's.

Writes runs/page_reader/<stem>/: <stem>.jsonl (one page a line, Indra's keys), <stem>.md, p<N>.png overlays.

    PYTHONPATH=. venv/bin/python eval/page_reader.py <pdf> ...
"""
from __future__ import annotations

import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid_naming as G  # noqa: E402
from cheap_names import headings  # noqa: E402

from step2flat.lattice import segments  # noqa: E402

from petey.locate.acroform import enumerate_widgets  # noqa: E402
from petey.synth import boxes as B  # noqa: E402
from petey.validate.field_add import clean_caption  # noqa: E402
from petey.validate.field_chain import candidate_captions, row_header  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "runs" / "page_reader"
BAND = 0.09                 # top / bottom share of the page where headers and footers sit
STAMP = re.compile(r"^(page\s+\d+(\s+of\s+\d+)?|form\s+\S+.*\(rev|\(?rev\.?\s|omb\s+no|cat\.?\s+no|\d+\s*$)", re.I)
LIST_MARK = re.compile(r"^(\s*[•●▪◦‣\-–*]\s+|\(?[a-z0-9]{1,3}[.)]\s+)", re.I)
TYPES = {"radiobutton": "radio"}


def text_lines(page) -> list[dict]:
    """The page's text lines, each with its words' boxes (for placing fields between them)."""
    out = []
    words = page.get_text("words")
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            spans = [sp for sp in ln["spans"] if sp["text"].strip()]
            if not spans:
                continue
            t = " ".join(" ".join(sp["text"] for sp in spans).split())
            sp = max(spans, key=lambda x: len(x["text"]))
            out.append({"bbox": [round(v, 2) for v in ln["bbox"]], "text": t, "size": round(sp["size"], 1),
                        "bold": bool(sp["flags"] & 16) or "bold" in sp["font"].lower(),
                        "rotated": abs(ln["dir"][1]) > 0.5})
    for ln in out:
        ln["words"] = [[round(w[0], 2), round(w[2], 2), w[4]] for w in words if _inside(w[:4], ln["bbox"], 0.5)]
        ln["words"].sort(key=lambda w: w[0])
    return out


UNDERLINE = re.compile(r"_{4,}")
COMB_W = 24.0               # pt: a box this narrow or less, in a run of 3+ touching boxes, holds one letter


def combs(fields: list[dict]) -> list[dict]:
    """A run of one-letter boxes (VA 21-4142a's name and SSN, an IRS EIN) as one field with its boxes as `parts`:
    three or more text boxes on one line, of one width up to COMB_W, a few points apart at most. Otherwise each
    letter is a field and a row of them reads as a table."""
    out, by_line = [], collections.defaultdict(list)
    for f in fields:
        r = f["rect"]
        if f["type"] == "text" and r[2] - r[0] <= COMB_W:
            by_line[(f["page"], round(r[1]), round(r[3]))].append(f)
        else:
            out.append(f)
    for key, fs in by_line.items():
        fs.sort(key=lambda f: f["rect"][0])
        runs = [[fs[0]]]
        for a, b in zip(fs, fs[1:]):
            wa, wb = a["rect"][2] - a["rect"][0], b["rect"][2] - b["rect"][0]
            if -1 <= b["rect"][0] - a["rect"][2] <= 4 and abs(wa - wb) <= 2:
                runs[-1].append(b)
            else:
                runs.append([b])
        for run in runs:
            if len(run) < 3:
                out += run
                continue
            f = dict(run[0])
            f["rect"] = [run[0]["rect"][0], min(x["rect"][1] for x in run), run[-1]["rect"][2],
                         max(x["rect"][3] for x in run)]
            f["parts"] = [x["id"] for x in run]
            f.pop("path", None)
            f["paths"] = [x["path"] for x in run if x.get("path")]
            out.append(f)
    return sorted(out, key=lambda f: (f["page"], round(f["rect"][1] / 4), f["rect"][0]))


def _inside(bb, box, pad=2.0) -> bool:
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def _norm(t: str) -> str:
    return re.sub(r"\d+", "#", t.lower()).strip()


def furniture(pages: list[list[dict]], heights: list[float]) -> dict[tuple, str]:
    """{(page, line index): 'page_header' | 'page_footer'}."""
    seen = collections.defaultdict(set)
    for i, (lines, hgt) in enumerate(zip(pages, heights)):
        for ln in lines:
            if ln["bbox"][3] <= BAND * hgt or ln["bbox"][1] >= (1 - BAND) * hgt:
                seen[_norm(ln["text"])].add(i)
    many = max(2, (len(pages) + 1) // 2)
    out = {}
    for i, (lines, hgt) in enumerate(zip(pages, heights)):
        for j, ln in enumerate(lines):
            top, bottom = ln["bbox"][3] <= BAND * hgt, ln["bbox"][1] >= (1 - BAND) * hgt
            if (top or bottom) and (len(seen[_norm(ln["text"])]) >= many or STAMP.match(ln["text"])):
                out[(i, j)] = "page_header" if top else "page_footer"
    return out


def fields_of(pdf: Path) -> tuple[list[dict], str]:
    """The fields: widgets when there are any, else the finder's boxes."""
    ws, _dropped = enumerate_widgets(pdf)
    if ws:
        return [{"id": f"f{w['id'] + 1}", "page": w["page"], "rect": [round(v, 2) for v in w["rect"]],
                 "type": TYPES.get(w["widget_type"], w["widget_type"]), "path": w["path"],
                 **({"tooltip": w["tooltip"]} if w.get("tooltip") else {}),
                 **({"choices": w["choices"]} if w.get("choices") else {})} for w in ws], "widgets"
    return [{"id": f"f{b['id']}", "page": b["page"], "rect": b["rect"], "type": b["kind"], "conf": b["conf"]}
            for b in B.find_boxes(pdf)], "finder"


def tables_of(fields: list[dict], page_lines: dict) -> list[dict]:
    bp = {"fields": {f["id"]: {"widget": {"page": f["page"], "rect": f["rect"], "widget_type": f["type"]}}
                     for f in fields}}
    by_id = {f["id"]: f for f in fields}
    out = []
    for g in G.grids(bp):
        rows, cols = sorted({c["row"] for c in g}), sorted({c["col"] for c in g})
        if len(rows) < 2 or len(cols) < 2:
            continue
        page = g[0]["page"]
        pl = [(tuple(ln["bbox"]), ln["text"]) for ln in page_lines.get(page, [])]
        rs = [by_id[c["name"]]["rect"] for c in g]
        bbox = [min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)]
        top = {c["col"]: by_id[c["name"]]["rect"] for c in sorted(g, key=lambda c: c["row"], reverse=True)}
        left = {c["row"]: by_id[c["name"]]["rect"] for c in sorted(g, key=lambda c: c["col"], reverse=True)}
        heads = [_column_head(top[k], bbox[1], pl) for k in cols]
        labels = [clean_caption(row_header(left[k], pl)) for k in rows]
        cells = [{"field": c["name"], "row": rows.index(c["row"]), "col": cols.index(c["col"])} for c in g]
        out.append({"page": page, "bbox": [round(v, 2) for v in bbox], "rows": len(rows), "cols": len(cols),
                    "headers": heads, "row_labels": labels, "cells": cells})
    return out


def _column_head(rect, table_top: float, pl) -> str | None:
    """A column's header: the lines printed over it just above the table (within HEAD_PT), top to bottom ("Total Pit
    Capacity" / "(barrels)"); not a caption from further up the page, nor prose running across the table."""
    hs = sorted((bb[1], t) for bb, t in pl if bb[3] <= table_top + 2 and table_top - bb[3] <= HEAD_PT
                and not UNDERLINE.search(t)                                       # a blank, not a header
                and min(rect[2], bb[2]) - max(rect[0], bb[0]) > 0.6 * (bb[2] - bb[0]))     # mostly inside the column
    return clean_caption(" ".join(t for _, t in hs)) if hs else None


HEAD_PT = 36.0


def table_grid(t: dict, lines: list[dict], fby: dict) -> list[list[str]]:
    """The table as rows of cell texts (fields as {id}): every line the table holds goes in a cell, so nothing printed
    inside it is lost (row descriptions, a caption inside a cell). A line in a row's band goes to the column at or to
    the right of it (labels precede their box), or to the row label left of the table; a line between rows is a row
    of its own; a line over the first row is a header (already in `headers`). Also: how many lines sit between rows."""
    cols = {}
    for c in t["cells"]:
        r = fby[c["field"]]["rect"]
        lo, hi = cols.get(c["col"], (r[0], r[2]))
        cols[c["col"]] = (min(lo, r[0]), max(hi, r[2]))
    bands = {}
    for c in t["cells"]:
        r = fby[c["field"]]["rect"]
        lo, hi = bands.get(c["row"], (r[1], r[3]))
        bands[c["row"]] = (min(lo, r[1]), max(hi, r[3]))
    ncol = t["cols"]
    rows = {k: {"y": bands[k][0], "label": [], "cells": [[] for _ in range(ncol)]} for k in bands}
    for c in t["cells"]:
        r = fby[c["field"]]["rect"]
        rows[c["row"]]["cells"][c["col"]].append((1, r[0], "{" + c["field"] + "}"))
    extra = []
    for ln in lines:
        bb = ln["bbox"]
        cy, cx = (bb[1] + bb[3]) / 2, (bb[0] + bb[2]) / 2
        if bb[3] <= t["bbox"][1] + 2:
            continue                                            # a header
        k = next((k for k, (lo, hi) in bands.items() if lo - 2 <= cy <= hi + 2), None)
        if k is None:
            extra.append({"y": bb[1], "text": ln["text"]})
            continue
        if bb[2] <= t["bbox"][0] + 2:
            rows[k]["label"].append(ln["text"])
            continue
        col = next((j for j in sorted(cols) if cols[j][1] >= cx), max(cols))
        top = min((fby[c["field"]]["rect"][1] for c in t["cells"] if c["row"] == k and c["col"] == col), default=bb[1])
        rows[k]["cells"][col].append((0 if cy < top else 1, bb[0], ln["text"]))
    extra.sort(key=lambda e: e["y"])
    labels = any(r["label"] for r in rows.values()) or any(t["row_labels"])
    out = []
    for k in sorted(rows, key=lambda k: rows[k]["y"]):
        r = rows[k]
        while extra and extra[0]["y"] < r["y"]:
            e = extra.pop(0)
            out.append([e["text"]] + [""] * (ncol - (0 if labels else 1)))
        lab = " ".join(r["label"]) or (t["row_labels"][k] if k < len(t["row_labels"]) else None) or ""
        out.append(([lab] if labels else []) + [" ".join(x[2] for x in sorted(c)) for c in r["cells"]])
    n_between = len(extra) + sum(1 for row in out if row[0] and not any(row[1:]))
    for e in extra:
        out.append([e["text"]] + [""] * (ncol - (0 if labels else 1)))
    return out, n_between


MAX_EMPTY = 0.4             # a ruled table's body cells: at most this share empty (40-form sample, 2026-10-17: data
                            # tables 0-28% empty, a form's boxed layout 45-93%)
SNAP = 3.0                  # pt: rules this close to one x (or y) are one rule; gaps this small along it are joined


def _snap(segs: list[tuple], at: int) -> list[tuple]:
    """Rules (lo, hi, at) on one axis: snapped to shared positions, collinear pieces joined."""
    segs = sorted(segs, key=lambda s: s[at])
    groups, out = [], []
    for sg in segs:
        if groups and sg[at] - groups[-1][-1][at] <= SNAP:
            groups[-1].append(sg)
        else:
            groups.append([sg])
    for g in groups:
        pos = statistics.median(sg[at] for sg in g)
        spans = sorted((sg[0], sg[1]) if at == 2 else (sg[1], sg[2]) for sg in g)
        cur = list(spans[0])
        for lo, hi in spans[1:]:
            if lo <= cur[1] + SNAP:
                cur[1] = max(cur[1], hi)
            else:
                out.append((cur[0], cur[1], pos))
                cur = [lo, hi]
        out.append((cur[0], cur[1], pos))
    return out


def ruled_tables(page, lines: list[dict]) -> list[dict]:
    """Tables drawn with rules, as pdfplumber's (and pymupdf's) "lines" strategy finds them: the page's rules and box
    sides (`lattice.segments`) snapped and joined; their crossings; cells = the smallest rectangles with crossings at
    all four corners and rules along all four sides; cells sharing a corner are one table; each word goes in the cell
    its centre is in. A lattice is a Table when it is 2+ by 2+ cells and at most MAX_EMPTY of its body cells are
    empty; a form's boxed layout (captions over room to write) is left to the reading order. Field boxes are not used:
    the finder marks a data table's empty cells as boxes."""
    H, V = segments(page)
    H = [h for h in _snap(H, 2) if h[1] - h[0] > SNAP]                     # (x0, x1, y)
    V = [v for v in _snap([(v[1], v[2], v[0]) for v in V], 2) if v[1] - v[0] > SNAP]   # (y0, y1, x)
    on_h = lambda y, a, b: any(abs(h[2] - y) <= 0.5 and h[0] - SNAP <= a and b <= h[1] + SNAP for h in H)
    on_v = lambda x, a, b: any(abs(v[2] - x) <= 0.5 and v[0] - SNAP <= a and b <= v[1] + SNAP for v in V)
    pts = {(v[2], h[2]) for h in H for v in V
           if h[0] - SNAP <= v[2] <= h[1] + SNAP and v[0] - SNAP <= h[2] <= v[1] + SNAP}
    xs_at, ys_at = collections.defaultdict(list), collections.defaultdict(list)
    for x, y in pts:
        xs_at[y].append(x)
        ys_at[x].append(y)
    cells = []
    for x, y in pts:
        found = None
        for y2 in sorted(b for b in ys_at[x] if b > y + 1):
            if not on_v(x, y, y2):
                break
            for x2 in sorted(a for a in xs_at[y] if a > x + 1):
                if not on_h(y, x, x2):
                    break
                if (x2, y2) in pts and on_h(y2, x, x2) and on_v(x2, y, y2):
                    found = (x, y, x2, y2)
                    break
            if found:
                break
        if found:
            cells.append(found)
    # tables: cells sharing a corner
    parent = list(range(len(cells)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    corner = collections.defaultdict(list)
    for i, c in enumerate(cells):
        for k in ((c[0], c[1]), (c[2], c[1]), (c[0], c[3]), (c[2], c[3])):
            corner[k].append(i)
    for ids in corner.values():
        for j in ids[1:]:
            parent[find(j)] = find(ids[0])
    groups = collections.defaultdict(list)
    for i, c in enumerate(cells):
        groups[find(i)].append(c)
    out = []
    for g in groups.values():
        xs, ys = sorted({c[0] for c in g}), sorted({c[1] for c in g})
        if len(xs) < 2 or len(ys) < 2:
            continue
        bbox = [min(c[0] for c in g), min(c[1] for c in g), max(c[2] for c in g), max(c[3] for c in g)]
        text = {c: [] for c in g}
        mine = set()
        for j, ln in enumerate(lines):
            if ln["rotated"] or not _inside(ln["bbox"], bbox, 1):
                continue
            for x0, x1, w in ln["words"]:
                cx, cy = (x0 + x1) / 2, (ln["bbox"][1] + ln["bbox"][3]) / 2
                c = next((c for c in g if c[0] <= cx <= c[2] and c[1] <= cy <= c[3]), None)
                if c:
                    text[c].append((ln["bbox"][1], x0, w))
                    mine.add(j)
        grid = [["" for _ in xs] for _ in ys]
        for c, ws in text.items():
            grid[ys.index(c[1])][xs.index(c[0])] = " ".join(t[2] for t in sorted(ws, key=lambda t: (round(t[0]), t[1])))
        body = [c for row in grid[1:] for c in row]
        if sum(not c for c in body) > MAX_EMPTY * len(body):
            continue        # a form's boxed layout: room to write, not words in rows
        out.append({"page": None, "bbox": [round(v, 2) for v in bbox], "rows": len(ys) - 1, "cols": len(xs),
                    "headers": grid[0], "row_labels": [], "cells": [], "grid": grid[1:], "_mine": mine,
                    "source": "rules"})
    return out


def _overlap_y(a, b) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) > 0.4 * min(a[3] - a[1], b[3] - b[1])


GAP_X = 8.0                 # pt of clear space down a region that makes a column gutter
GAP_Y = 0.5                 # pt of clear space across a region that cuts it into bands


def _gaps(items: list[dict], axis: int, gap: float) -> list[list[dict]]:
    """Split items where nothing crosses a clear strip at least `gap` wide along `axis` (0: x, 1: y)."""
    its = sorted(items, key=lambda it: it["bbox"][axis])
    out, reach = [[its[0]]], its[0]["bbox"][axis + 2]
    for it in its[1:]:
        if it["bbox"][axis] - reach >= gap:
            out.append([])
        out[-1].append(it)
        reach = max(reach, it["bbox"][axis + 2])
    return out


def _aligned(cols: list[list[dict]]) -> bool:
    """Columns whose lines sit on the same rows (From: | mm | dd | yyyy, then To: ...): read across, a row at a time."""
    bands = [[(min(i["bbox"][1] for i in b) + max(i["bbox"][3] for i in b)) / 2 for b in _gaps(c, 1, GAP_Y)]
             for c in cols]
    return len(bands[0]) >= 2 and all(len(b) == len(bands[0]) for b in bands) and \
        all(abs(a - b) <= 4 for col in bands[1:] for a, b in zip(bands[0], col))


def xy_cut(items: list[dict]) -> list[list[dict]]:
    """Recursive XY-cut: a region splits at a column gutter first (so columns read top to bottom before the next),
    else into bands at horizontal gaps; a region neither splits is a leaf. Leaves come back in reading order. A
    region of fields whose columns sit on the same rows is read a row at a time instead."""
    if len(items) <= 1:
        return [items] if items else []
    cols = _gaps(items, 0, GAP_X)
    bands = _gaps(items, 1, GAP_Y)
    if len(cols) > 1 and not (len(bands) > 1 and any("field" in it for it in items) and _aligned(cols)):
        return [leaf for c in cols for leaf in xy_cut(c)]
    if len(bands) > 1:
        return [leaf for b in bands for leaf in xy_cut(b)]
    return [sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))]


TALL = 30.0                 # pt: a box taller than this (a stamp area, a comments box) does not tie rows together


def _rows(items: list[dict]) -> list[list[dict]]:
    rows = []
    for it in sorted(items, key=lambda x: (x["bbox"][1], x["bbox"][0])):
        tall = lambda x: x["bbox"][3] - x["bbox"][1] > TALL
        if rows and not tall(it) and any(_overlap_y(o["bbox"], it["bbox"]) for o in rows[-1] if not tall(o)):
            rows[-1].append(it)
        else:
            rows.append([it])
    return [sorted(r, key=lambda x: x["bbox"][0]) for r in rows]


def _box(items) -> list[float]:
    return [min(i["bbox"][0] for i in items), min(i["bbox"][1] for i in items),
            max(i["bbox"][2] for i in items), max(i["bbox"][3] for i in items)]


def leaf_blocks(leaf: list[dict]) -> list[dict]:
    """A leaf as blocks, top to bottom: its tables; headings alone on their rows (one heading, its lines joined:
    "Give form to the / requester. Do not / send to the IRS."); else rows of words and fields."""
    out, rest = [], []

    def flush():
        if not rest:
            return
        rows = _rows(rest)
        if all(it.get("heading") for r in rows for it in r):
            out.append({"label": "heading", "bbox": _box(rest), "text": " ".join(it["text"] for r in rows for it in r)})
        else:
            out.append({"label": None, "bbox": _box(rest), "rows": rows})
        rest.clear()
    for it in sorted(leaf, key=lambda x: (x["bbox"][1], x["bbox"][0])):
        if "table" in it:
            flush()
            out.append({"label": "table", "bbox": it["bbox"], "table": it["table"]})
        else:
            rest.append(it)
    flush()
    return out


def merge_blocks(blocks: list[dict], lh: float) -> list[dict]:
    """Consecutive leaves of words and fields in one block when the next sits on the last one's row, or just under
    it in the same column; then each block labelled form / list / text."""
    out = []
    for b in blocks:
        p = out[-1] if out else None
        if p and p["label"] == b["label"] == "heading" and (_overlap_y(p["bbox"], b["bbox"]) or (
                0 <= b["bbox"][1] - p["bbox"][3] <= 0.8 * lh and min(p["bbox"][2], b["bbox"][2]) > max(p["bbox"][0], b["bbox"][0]))):
            p["text"] += " " + b["text"]                # Part II | Certification; Give form to the / requester
            p["bbox"] = _box([p, b])
            continue
        if p and p["label"] is None and b["label"] is None:
            last = p["rows"][-1]
            same_row = any(_overlap_y(o["bbox"], it["bbox"]) for o in last for it in b["rows"][0])
            below = 0 <= b["bbox"][1] - p["bbox"][3] <= 0.8 * lh and \
                min(p["bbox"][2], b["bbox"][2]) - max(p["bbox"][0], b["bbox"][0]) > 0
            if same_row or below:
                p["rows"] = _rows([it for r in p["rows"] + b["rows"] for it in r])
                p["bbox"] = _box([it for r in p["rows"] for it in r])
                continue
        out.append(b)
    for b in out:
        if b["label"] is not None:
            continue
        its = [it for r in b["rows"] for it in r]
        b["label"] = ("form" if any("field" in it for it in its) else
                      "list" if sum(bool(LIST_MARK.match(r[0].get("text", ""))) for r in b["rows"])
                      >= max(2, len(b["rows"]) / 2) else "text")
        b["fields"] = [it["field"] for it in its if "field" in it]
        b["lines"] = [t for t in (_row_text(r) for r in b["rows"]) if t]
        del b["rows"]
    return out


def _row_text(row: list[dict]) -> str:
    """A row's lines left to right, each line's words together; boxes are not written."""
    return " ".join(it["text"] for it in row if "field" not in it)


def read(pdf: Path) -> dict:
    t0 = time.time()
    doc = pymupdf.open(pdf)
    pages = [text_lines(pg) for pg in doc]
    sizes = [(pg.rect.width, pg.rect.height) for pg in doc]
    furn = furniture(pages, [h for _, h in sizes])
    heads = headings(pdf)
    head_keys = {(p, tuple(round(v) for v in bb)) for p, hs in heads.items() for bb, _ in hs}
    fields, source = fields_of(pdf)
    fields = combs(fields)
    page_lines = {i + 1: ls for i, ls in enumerate(pages)}
    captions = set()            # (page, line text) of every box's nearest caption
    for f in fields:
        pl = [(tuple(ln["bbox"]), ln["text"]) for ln in page_lines.get(f["page"], [])]
        raw = candidate_captions(f["rect"], pl)
        if raw:
            captions.add((f["page"], raw[0]))
    fby = {f["id"]: f for f in fields}
    tables = []
    for t in tables_of(fields, page_lines):
        lines = page_lines[t["page"]]
        hdr = [h for h in t["headers"] if h]
        labels = {x for x in t["row_labels"] if x}
        # the table's own words: inside its box, a column header just over it, or a row label just left of it
        grab = [t["bbox"][0] - 4, t["bbox"][1] - 40, t["bbox"][2] + 4, t["bbox"][3] + 2]
        mine = {j for j, ln in enumerate(lines) if not ln["rotated"] and (
                (_inside(ln["bbox"], grab, 0) and (_inside(ln["bbox"], t["bbox"], 2) or clean_caption(ln["text"]) in hdr))
                or (ln["bbox"][2] <= t["bbox"][0] + 2 and t["bbox"][1] - 2 <= ln["bbox"][1] <= t["bbox"][3]
                    and clean_caption(ln["text"]) in labels))}
        t["grid"], between = table_grid(t, [lines[j] for j in mine], fby)
        if between > t["rows"] / 2:
            continue        # more lines between its rows than rows: boxes lined up across separate questions
        t["_mine"] = mine
        tables.append(t)
    for i, pg in enumerate(doc):                    # tables drawn with rules, where no box grid already is one
        for t in ruled_tables(pg, page_lines[i + 1]):
            if any(o["page"] == i + 1 and _inside(o["bbox"], t["bbox"], 2) or _inside(t["bbox"], o["bbox"], 2)
                   for o in tables if o["page"] == i + 1):
                continue
            t["page"] = i + 1
            tables.append(t)
    in_table = {c["field"] for t in tables for c in t["cells"]}

    out_pages = []
    for i, lines in enumerate(pages):
        pno, (pw, ph) = i + 1, sizes[i]
        ptables = [t for t in tables if t["page"] == pno]
        items, margin, furn_blocks = [], [], []
        used = set()
        for k, t in enumerate(ptables):
            used |= t["_mine"]
            items.append({"bbox": _box([lines[j] for j in t["_mine"]] + [{"bbox": t["bbox"]}]), "table": k})
        med = statistics.median([ln["size"] for ln in lines]) if lines else 0
        for j, ln in enumerate(lines):
            if j in used:
                continue
            if furn.get((i, j)):
                furn_blocks.append({"label": furn[(i, j)], "bbox": ln["bbox"], "text": ln["text"]})
                continue
            if ln["rotated"]:                       # text set sideways in a margin ("Print or type.")
                margin.append({"label": "margin", "bbox": ln["bbox"], "text": ln["text"]})
                continue
            # a heading that is a field's nearest caption in the page's usual type is the caption (ACORD prints every
            # caption bold in capitals: AGENCY, CARRIER, NAIC CODE)
            head = (pno, tuple(round(v) for v in ln["bbox"])) in head_keys and \
                ((pno, ln["text"]) not in captions or ln["size"] > med + 1)
            items.append({"bbox": ln["bbox"], "text": ln["text"], "heading": head, "words": ln["words"]})
        for f in fields:
            if f["page"] == pno and f["id"] not in in_table:
                # a box may run a point or two into the line under it (W-9's EIN boxes and Part II): cut on its
                # inside
                r = f["rect"]
                d = 1.5 if r[3] - r[1] > 6 else 0
                items.append({"bbox": [r[0], r[1] + d, r[2], r[3] - d], "field": f["id"]})
        lh = statistics.median([ln["bbox"][3] - ln["bbox"][1] for ln in lines]) if lines else 10
        blocks = []
        for leaf in xy_cut(items):
            blocks += leaf_blocks(leaf)
        blocks = merge_blocks(blocks, lh)
        blocks = [b for b in furn_blocks if b["label"] == "page_header"] + blocks + \
            [b for b in furn_blocks if b["label"] == "page_footer"] + margin
        for k, b in enumerate(blocks):
            b["order"] = k + 1
            b["bbox"] = [round(v, 2) for v in b["bbox"]]
        out_pages.append({"page": pno, "width": pw, "height": ph, "blocks": blocks})
    for t in tables:
        t.pop("_mine", None)
    secs = time.time() - t0
    doc.close()
    return {"pdf": str(pdf), "pages": out_pages, "lines": pages, "fields": fields, "tables": tables,
            "timing": {"seconds": round(secs, 3), "per_page": round(secs / max(1, len(pages)), 3)}}


LABELS = {"heading": "Section-Header", "text": "Text", "list": "List-Group", "form": "Form", "table": "Table",
          "page_header": "Page-Header", "page_footer": "Page-Footer", "margin": "Text"}


def _cell(c: str) -> str:
    return " ".join(re.sub(r"\{[fu]\d+\}", "", c).split())


def page_markdown(p: dict, tables: list[dict]) -> str:
    """Indra's markdown for one page: headings as ##, tables as HTML, page headers and footers left out."""
    out = []
    for b in p["blocks"]:
        lab = b["label"]
        if lab in ("page_header", "page_footer"):
            continue
        if lab == "heading":
            out.append("## " + b["text"])
        elif lab == "table":
            t = tables[b["table"]]
            labels = len(t["grid"][0]) > t["cols"] if t["grid"] else False
            hdr = ([""] if labels else []) + [h or "" for h in t["headers"]]
            rows = ["<tr>" + "".join(f"<th>{h}</th>" for h in hdr) + "</tr>"] if any(hdr) else []
            rows += ["<tr>" + "".join(f"<td>{_cell(c)}</td>" for c in row) + "</tr>" for row in t["grid"]
                     if any(_cell(c) for c in row)]
            out.append("<table>\n" + "\n".join(rows) + "\n</table>")
        elif lab == "form":
            out.append("\n".join(b["lines"]))         # a line a row: captions are not one sentence
        elif lab == "list":
            out.append("\n".join(("- " + LIST_MARK.sub("", ln)) if LIST_MARK.match(ln) else "  " + ln
                                 for ln in b["lines"]))
        elif b.get("lines") or b.get("text"):
            out.append(re.sub(r"-\s+(?=[a-z])", "", " ".join(b.get("lines") or [b["text"]])))
    return "\n\n".join(x for x in out if x.strip())


def indra_pages(pdf: Path, r: dict, pages: list[list[dict]]) -> list[dict]:
    """One record a page in Indra's JSON shape (page from 0; boxes in PDF points, Indra's are pixels)."""
    out = []
    for p in r["pages"]:
        tables = [t for t in r["tables"] if t["page"] == p["page"]]
        blocks = []
        for b in p["blocks"]:
            if b["label"] == "table":
                text = "\n".join(" | ".join(_cell(c) for c in row) for row in tables[b["table"]]["grid"])
            else:
                text = "\n".join(b.get("lines") or [b.get("text", "")])
            blocks.append({"label": LABELS[b["label"]], "bbox": b["bbox"], "text": text})
        out.append({"file": str(pdf), "page": p["page"] - 1, "source": "text", "rotation": 0,
                    "lines": [{"box": ln["bbox"], "text": ln["text"], "conf": 1.0} for ln in pages[p["page"] - 1]],
                    "blocks": blocks, "markdown": page_markdown(p, tables),
                    "timings": {"total_ms": round(r["timing"]["per_page"] * 1000, 1)}})
    return out


COLOURS = {"heading": (0.8, 0.1, 0.1), "text": (0.2, 0.4, 0.9), "list": (0.1, 0.6, 0.6), "form": (0.1, 0.6, 0.1),
           "table": (0.9, 0.5, 0.0), "page_header": (0.5, 0.5, 0.5), "page_footer": (0.5, 0.5, 0.5),
           "margin": (0.5, 0.5, 0.5)}


def overlays(pdf: Path, r: dict, out: Path) -> None:
    doc = pymupdf.open(pdf)
    for p in r["pages"]:
        pg = doc[p["page"] - 1]
        for b in p["blocks"]:
            c = COLOURS[b["label"]]
            pg.draw_rect(pymupdf.Rect(b["bbox"]) + (-1, -1, 1, 1), color=c, width=0.8)
            pg.insert_text((b["bbox"][0], b["bbox"][1] - 1), f"{b['order']} {b['label']}", fontsize=5, color=c)
        for f in r["fields"]:
            if f["page"] == p["page"]:
                pg.draw_rect(pymupdf.Rect(f["rect"]), color=(0.6, 0, 0.6), width=0.5)
        pg.get_pixmap(dpi=110).save(str(out / f"p{p['page']}.png"))
    doc.close()


def main() -> int:
    for a in sys.argv[1:]:
        pdf = Path(a)
        r = read(pdf)
        recs = indra_pages(pdf, r, r["lines"])
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", pdf.stem)
        out = OUT / stem
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{stem}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs),
                                           encoding="utf-8")
        (out / f"{stem}.md").write_text("\n\n".join(x["markdown"] for x in recs) + "\n", encoding="utf-8")
        overlays(pdf, r, out)
        labs = collections.Counter(b["label"] for x in recs for b in x["blocks"])
        print(f"{pdf.name}: {len(recs)} pages, blocks {dict(labs)}; {r['timing']['per_page']} s/page -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
