"""Field add (and remove): the Add / remove mode of the blueprint review page, for adding the fields a blueprint
missed and removing the ones it should not have. Removing is recorded from this mode (click a field) or from Review
(`removed` in the record); `--apply` drops those fields, and their boxes are suggestions again afterwards (2026-10-28).

Adding: draw a box over an area of the blank (or click a
suggestion) and the page proposes the field(s) under it, with everything the documents already say about them:

    geometry   the AcroForm widget under the area (path, type, on-state, max length), else the finder's box
               (`boxes.find_boxes`, cached), else the drawn box itself
    caption    the classifier's reading of the box (`classify_form`, cache only), else the printed words the area
               takes in, beside the box on its line, or just above it; an option's caption from
               `captions.caption_right_of`
    name       slug of the caption, else of the tooltip, else a placeholder; the AcroForm labeler
               (`auto_label.label_page_via_llm`, one call, the page's words) only when asked for
    type       from the name through the semantic-type registry (`enrich_field`), as the labelers type; the
               classifier's class is shown and recorded, not applied (two readings stay two, see flat_label)
    options    several option boxes in the area are one group (`category`), keyed by on-state when the widgets'
               on-states tell the options apart (`expand_options`' shape), else by caption; a radio kid brings its
               unclaimed siblings; one option box alone is a boolean `indicator`

Suggestions (outlined on the page, stepped through with n / p): widgets no field covers, and finder boxes no field
covers that the classifier did not call `none`. A suggestion can be dismissed as not a field; the dismissal is
recorded with the rest, a fixture for the "not a field" question the witnesses cannot answer.

Lines (2026-10-28, highlighted apart from the suggestions, not stepped through): the band above every underline no
field or suggestion covers (`finder_addons.underline_rects`, read off the page when the form opens); a click on one,
or just above an underline that no printed box encloses, proposes a text field over the band, named from the caption
left of it or printed under the line.

    PYTHONPATH=. venv/bin/python -m petey.validate.field_add [--port 5007]     # then open http://127.0.0.1:5007/
    PYTHONPATH=. venv/bin/python -m petey.validate.field_add --summary
    PYTHONPATH=. venv/bin/python -m petey.validate.field_add --plan <id>       # what --apply would add
    PYTHONPATH=. venv/bin/python -m petey.validate.field_add --apply <id>      # write it into the blueprint

The page only records (`runs/field_add/<id>.json`: fields added, suggestions dismissed, the blueprint's sha), like
the hand review and the group review. `--apply` inserts the added fields in reading order (after the field that
precedes each on the page), each marked `x_petey_added` (where its geometry, caption and name came from) with
`label_source` as the flat labeler writes it, and `needs_review` on placeholder names. Blueprints offered are the
hand review's. Since 2026-10-13 the review page applies each save to its working copy of the blueprint at once
(`draft.py`), and `--apply` writes that copy while it is open.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Iterable, Optional

import pymupdf
import yaml

from petey.label import auto_label
from petey.label.captions import caption_right_of
from petey.locate.acroform import enumerate_widgets
from petey.paths import RUNS
from petey.semantic_types import enrich_field, registered_names
from petey.synth.boxes import CACHE_DIR as BOX_CACHE, FINDER_VERSION, find_boxes, overlap
from petey.synth.classify import classify_form
from petey.validate import field_ids, printed_fields
from petey_dataset import load as _load, sha as _sha, blueprint_paths, page_sizes, working_path
from petey.validate.retype import resolve_blank

OUT = RUNS / "field_add"
DPI = 144
LABEL_MODEL = auto_label.MODEL
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")     # spec 5.2 allows digits anywhere
OPTION_WIDGETS = ("checkbox", "radiobutton")
CLAIM = 0.5                     # overlap (of the smaller rect) at which a field covers a box
SAME_BOX = 0.9                  # intersection over union at which an added box is a field's own box again
# Jev's is-it-a-field score per finder box (`eval/flat_light.screen`), kept by blank and finder version: a finder box
# scored under SCREEN_KEEP is not suggested (Andrew, 2026-11-01: on publisher-box blueprints the finder's uncovered
# boxes were 92,570, about 1 in 5 real by eye; screened, 36,325), nor used at all: a box drawn over it is the box
# drawn (2026-11-03). A box with no score is suggested as before.
SCREEN_DIR = RUNS / "jev" / "is_field_screen"
SCREEN_KEEP = 0.6


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
_DROP = {"the", "a", "an", "your", "enter", "here", "please", "print", "type", "and", "or", "if", "any", "see",
         "instructions", "optional", "applicable", "check", "box", "this", "below", "above", "following"}
_ITEM_NO = re.compile(r"^\s*(\(?\d{1,3}[a-z]?\)?[.:]?|\(?[a-z]\)[.:]?|[A-Z][.:])\s+")
_LEADERS = re.compile(r"[._…]{2,}.*$")


def record_path(bid: str) -> Path:
    return OUT / f"{bid}.json"


def load_record(bid: str) -> dict:
    p = record_path(bid)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _area(r) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


ENCLOSE_ZOOM = 4                # px per pt the page is read at for a clicked box
ENCLOSE_REACH = 150             # pt above and below the click searched; a box taller than twice this is not proposed
INK = 200                       # gray level under which a pixel is a printed mark
UNDER_GAP = 4.0                 # pt under an underline its own caption starts within
LINE_REACH = 6.0                # pt above an underline's band a click still takes the line (a click that finds no box)
ENCLOSE_PAD = 1.0               # pt the white inside is grown by, out to the printed outline (a checkbox widget covers
                                # its square's outline: the inside alone was 56% of the widget's area on 109 corpus boxes)
OPEN_RULE = 8.0                 # pt a printed mark must run along a side to count as that side's line (letters are shorter)
OPEN_ENDS = 3.0                 # pt the two lines beside an open side may stop apart and still close it


def enclosed_box(blank: Path, page: int, x: float, y: float, open_side: bool = False) -> Optional[list[float]]:
    """The printed box a click at (x, y) falls inside, read off the page (Andrew, 2026-10-27: "in the add/remove page you
    click inside a small box and it automatically selects that box as a field to add", for fields neither the form layer
    nor the finder has): the white area around the click filled out to the printed lines, its bounds in points. None
    when the fill reaches the edge of the area searched (an open blank on an underline, the page margin).

    `open_side` (2026-11-17: "interpret a cell with one open side as a cell when clicking", lib__irs_1040_sch_eic 1_38:
    the rules above and below the Child 3 column run to the content edge with no line at the right): when the fill gets
    out, a cell printed on three sides is closed where the two lines beside its open side stop (`_close_open_side`)."""
    import cv2
    import numpy as np
    doc = pymupdf.open(str(blank))
    try:
        pg = doc[page - 1]
        clip = pymupdf.Rect(0, y - ENCLOSE_REACH, pg.rect.width, y + ENCLOSE_REACH) & pg.rect
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(ENCLOSE_ZOOM, ENCLOSE_ZOOM), clip=clip, colorspace=pymupdf.csGRAY)
        words = [w[:4] for w in pg.get_text("words")]
    finally:
        doc.close()
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
    ink = (img < INK).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))          # close hairline gaps where two rules meet
    px, py = int((x - clip.x0) * ENCLOSE_ZOOM), int((y - clip.y0) * ENCLOSE_ZOOM)
    if not (0 <= px < pix.w and 0 <= py < pix.h):
        return None
    if ink[py, px]:                                             # on a printed mark: the nearest white pixel
        ys, xs = np.nonzero(ink[max(py - 8, 0):py + 9, max(px - 8, 0):px + 9] == 0)
        if not len(xs):
            return None
        k = np.argmin((xs - min(px, 8)) ** 2 + (ys - min(py, 8)) ** 2)
        px, py = max(px - 8, 0) + int(xs[k]), max(py - 8, 0) + int(ys[k])
    def fill(marks):
        mask = np.zeros((pix.h + 2, pix.w + 2), np.uint8)
        _n, _img, _mask, (bx, by, bw, bh) = cv2.floodFill((1 - marks) * 255, mask, (px, py), 128, flags=4)
        return None if bx <= 0 or by <= 0 or bx + bw >= pix.w or by + bh >= pix.h else (bx, by, bw, bh)
    got = fill(ink)
    if got is None and open_side and (closed := _close_open_side(ink, px, py)) is not None:
        got = fill(closed)
    if got is None:
        return None                                             # not enclosed: the fill got out
    bx, by, bw, bh = got
    z, d = ENCLOSE_ZOOM, ENCLOSE_PAD
    box = [clip.x0 + bx / z - d, clip.y0 + by / z - d, clip.x0 + (bx + bw) / z + d, clip.y0 + (by + bh) / z + d]
    return [round(v, 2) for v in _past_caption(box, words, x, y)]


def _side_line(ink, px: int, py: int, dx: int, dy: int) -> Optional[int]:
    """How far (px) from the click the first printed line lies going (dx, dy): a mark running at least `OPEN_RULE` pt
    across the way looked (a rule, not a letter); None when the image edge comes first."""
    h, w = ink.shape
    half = int(OPEN_RULE * ENCLOSE_ZOOM / 2)
    x, y, n = px, py, 0
    while 0 <= x < w and 0 <= y < h:
        if ink[y, x]:
            run = ink[y, max(x - half, 0):x + half + 1] if dy else ink[max(y - half, 0):y + half + 1, x]
            if run.all():
                return n
        x, y, n = x + dx, y + dy, n + 1
    return None


def _line_end(ink, x: int, y: int, dx: int, dy: int) -> int:
    """Where the printed line through (x, y) stops going (dx, dy): its last inked px along the way (x or y)."""
    h, w = ink.shape
    last = x if dx else y
    while 0 <= x < w and 0 <= y < h and (ink[max(y - 1, 0):y + 2, x].any() if dx else ink[y, max(x - 1, 0):x + 2].any()):
        last = x if dx else y
        x, y = x + dx, y + dy
    return last


def _close_open_side(ink, px: int, py: int):
    """`ink` with the open side of a cell printed on three sides drawn in: the click has a line on exactly three sides,
    and the two lines beside the open one stop within `OPEN_ENDS` pt of each other; the side is drawn where the nearer
    one stops. None otherwise."""
    dirs = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
    d = {k: _side_line(ink, px, py, *v) for k, v in dirs.items()}
    open_ = [k for k, v in d.items() if v is None]
    if len(open_) != 1:
        return None
    side = open_[0]
    dx, dy = dirs[side]
    if dx:                                       # the lines above and below, followed to where they stop
        ends = [_line_end(ink, px, py - d["up"], dx, 0), _line_end(ink, px, py + d["down"], dx, 0)]
    else:                                        # the lines left and right
        ends = [_line_end(ink, px - d["left"], py, 0, dy), _line_end(ink, px + d["right"], py, 0, dy)]
    if abs(ends[0] - ends[1]) > OPEN_ENDS * ENCLOSE_ZOOM:
        return None
    at = min(ends) if dx + dy > 0 else max(ends)
    out = ink.copy()
    if dx:
        out[py - d["up"]:py + d["down"] + 1, max(at - 1, 0):at + 2] = 1
    else:
        out[max(at - 1, 0):at + 2, px - d["left"]:px + d["right"] + 1] = 1
    return out


def _past_caption(box: list[float], words: list, x: float, y: float) -> list[float]:
    """A cell's printed caption left out of the field: when every word inside the box is above the click, the field
    starts under them; when every one is left of it, after them (2026-10-27: 137 -> 153 of 223 corpus text fields
    matched their widget)."""
    ins = [w for w in words if w[0] >= box[0] - 0.5 and w[2] <= box[2] + 0.5 and w[1] >= box[1] - 0.5 and w[3] <= box[3] + 0.5]
    if not ins:
        return box
    out = list(box)
    if all(w[3] < y for w in ins):
        out[1] = max(w[3] for w in ins) + 0.5
    elif all(w[2] < x for w in ins):
        out[0] = max(w[2] for w in ins) + 1
    return out


def _center_in(r, sel, pad: float = 0.5) -> bool:
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    return sel[0] - pad <= cx <= sel[2] + pad and sel[1] - pad <= cy <= sel[3] + pad


def _union(rects) -> list[float]:
    return [min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects)]


def _order(page: int, rect) -> tuple:
    return int(page), round(rect[1] / 6), rect[0]


def clean_caption(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = " ".join(s.split())
    s = _LEADERS.sub("", s)
    for _ in range(2):
        s = _ITEM_NO.sub("", s)
    s = s.strip(" :;,.-")
    words = s.split()
    if len(words) > 10:
        s = " ".join(words[:10])
    return s or None


def name_from(text: Optional[str], kind: str) -> Optional[str]:
    """A field name from a caption or tooltip: its first content words, slugged; `_ind` on a lone option (the
    flat labeler's rule). None when nothing usable is left."""
    text = re.sub(r"\([^)]*\)?", " ", clean_caption(text) or "")          # "(see application status at ...)"
    text = re.sub(r"(\w)['\u2019]s\b", r"\1", text)                          # "Veteran's" -> "Veteran"
    toks = [t for t in _slug(text).split("_") if t and t not in _DROP]
    if not toks:
        return None
    name = "_".join(toks[:6])
    if not name[0].isalpha():
        name = "f_" + name
    return name + ("_ind" if kind == "option" and not name.endswith("_ind") else "")


# ---------------------------------------------------------------- what the documents say about a blueprint's blank

def screen_path(blank: Path) -> Path:
    return SCREEN_DIR / (hashlib.sha256(blank.read_bytes() + b"\x00boxes\x00" + FINDER_VERSION.encode()).hexdigest()
                         + ".json")


def screen_scores(blank: Path) -> dict[str, float]:
    """{finder box id: Jev's score} for the blank's boxes under this finder version, {} when none were screened."""
    p = screen_path(blank)
    try:
        return {str(k): float(v) for k, v in json.loads(p.read_text(encoding="utf-8"))["scores"].items()}
    except (OSError, ValueError, KeyError):
        return {}


def _finder_cached(blank: Path) -> bool:
    h = hashlib.sha256(blank.read_bytes() + b"\x00boxes\x00" + FINDER_VERSION.encode()).hexdigest()
    return (BOX_CACHE / f"{h}.json").exists()


def path_stem(path: Optional[str]) -> Optional[str]:
    """A widget path with its last part's index and trailing part number or column letter removed: siblings
    (`Pt7Line4_Weight1[0]` / `Weight2[0]`, `APPRV_C[0]` / `APPRV_D[0]`) share it."""
    if not path:
        return None
    parent, _, last = path.rpartition(".")
    last = re.sub(r"\[\d+\]$", "", last)
    stem = re.sub(r"(\d+|_[A-Z])$", "", last)
    return f"{parent}.{stem}" if stem != last else None


def _norm_tip(t: Optional[str]) -> Optional[str]:
    t = " ".join((t or "").lower().split())
    return t if len(t) >= 12 else None


def field_rects(bp: dict) -> list[dict]:
    """Each box of each field: {name, page, rect, choice, printed} (choice: a checkbox, radio button or dropdown;
    printed: a text box tagged hand-written, a signature, initials or a printed name; each drawn in its own colour on
    the page, 2026-10-31)."""
    from petey.validate.printed_fields import is_printed, is_text
    out = []
    for name, spec in (bp.get("fields") or {}).items():
        if not isinstance(spec, dict):
            continue
        blocks = list((spec.get("widgets") or {}).values()) or ([spec["widget"]] if spec.get("widget") else [])
        for w in blocks:
            if w.get("rect") and w.get("page"):
                out.append({"name": name, "page": int(w["page"]), "rect": [float(c) for c in w["rect"]],
                            "choice": not is_text(spec), "printed": is_printed(spec)})
    return out


class Context:
    """One blueprint's blank, read once per blueprint version: its widgets (with max length), the finder's boxes
    and the classifier's map when cached, and which of them a field already covers."""

    def __init__(self, bid: str, p: Path):
        self.bid, self.path = bid, p
        self.bp = _load(p)
        self.sha = _sha(p)
        self.blank = resolve_blank(self.bp)
        self.fields = field_rects(self.bp)
        self.names = set((self.bp.get("fields") or {}).keys())
        self.pages: list[dict] = []
        self.widgets: list[dict] = []
        self.boxes: Optional[list[dict]] = None
        self.cmap: Optional[dict] = None
        self.screen: dict[str, float] = {}
        self._words: dict[int, list] = {}
        self._bands: Optional[list[tuple[int, list[float]]]] = None
        self._lines: Optional[list[dict]] = None
        if not self.blank or not self.blank.exists():
            return
        self.pages = page_sizes(self.bp, self.blank)
        doc = pymupdf.open(str(self.blank))
        try:
            maxlen: dict[tuple, int] = {}
            for i, pg in enumerate(doc, 1):
                for w in pg.widgets() or []:
                    if getattr(w, "text_maxlen", 0):
                        maxlen[(i, w.field_name, round(w.rect.x0), round(w.rect.y0))] = w.text_maxlen
        finally:
            doc.close()
        ws, _dropped = enumerate_widgets(self.blank)
        owner = {}                                       # a widget whose path a field already holds is that field
        for name, spec in (self.bp.get("fields") or {}).items():
            if isinstance(spec, dict):
                for wb in list((spec.get("widgets") or {}).values()) + [spec.get("widget") or {}]:
                    if wb.get("path"):
                        owner.setdefault(wb["path"], name)
        self.by_tip: dict[str, str] = {}             # tooltip -> the field holding a widget with it
        self.by_stem: dict[str, str] = {}            # path stem -> a field holding a sibling widget
        for w in ws:
            if w["path"] in owner:
                if _norm_tip(w.get("tooltip")):
                    self.by_tip.setdefault(_norm_tip(w["tooltip"]), owner[w["path"]])
                if path_stem(w["path"]):
                    self.by_stem.setdefault(path_stem(w["path"]), owner[w["path"]])
        first = auto_label.first_copy_ids(ws)            # the labeler names Copy A only; B, C ... repeat it
        placed = {f["name"] for f in self.fields}        # fields with a box of their own somewhere
        for w in ws:
            w["sid"] = f"w{w['id']}"
            w["maxlen"] = maxlen.get((w["page"], w["path"], round(w["rect"][0]), round(w["rect"][1])))
            # a box the blueprint covers where it is; by path only when the field holding the path has no box of its
            # own. A box that shares its PDF name with a field placed elsewhere is a separate box the PDF ties to it
            # (FAA 8710: the instructor's and the examiner's 'Rejected Student Pilot Application' boxes, 2026-10-13)
            w["claimed_by"] = self._claimed(w["page"], w["rect"]) or (
                f"{owner[w['path']]} (same path)" if w["path"] in owner and owner[w["path"]] not in placed else None)
            w["shares_path_with"] = owner.get(w["path"]) if not w["claimed_by"] else None
            w["copy"] = w["id"] not in first
        self.widgets = ws
        self.load_finder(run=False)

    def _claimed(self, page: int, rect) -> Optional[str]:
        best, score = None, 0.0
        for f in self.fields:
            if f["page"] == page:
                s = overlap(rect, f["rect"])
                if s > score:
                    best, score = f["name"], s
        return best if score >= CLAIM else None

    def load_finder(self, run: bool) -> None:
        """The finder's boxes (cached, or run now when `run`: local CPU) joined to the classifier's map (cache only)."""
        if not self.blank or not (run or _finder_cached(self.blank)):
            return
        boxes = find_boxes(self.blank)
        try:
            self.cmap = classify_form(self.blank, cache_only=True)
        except Exception:
            self.cmap = None
        cm = (self.cmap or {}).get("boxes") or {}
        out = []
        for b in boxes:
            c = cm.get(b["key"]) or {}
            # a box the finder's minor version added (finder_addons) has no class map entry: a circle or square is an
            # option; an added underline stays unclassified (unscreened, so shown only on a flat blank)
            out.append({**b, "sid": f"b{b['id']}", "class": c.get("class") or (
                "option" if b.get("addon") and b.get("kind") in ("checkbox", "radio") else None),
                        "label": c.get("label"),
                        "group": c.get("group"), "entity": c.get("entity"),
                        "claimed_by": self._claimed(b["page"], b["rect"])})
        self.screen = screen_scores(self.blank)
        # a box Jev's screen scored under the cut is gone for the page, not only hidden (Andrew, 2026-11-03: "let's
        # just make them entirely inert. drawing a box should draw a box"): a hidden box took over boxes drawn on it
        self.boxes = [b for b in out if self.screen.get(str(b["id"]), SCREEN_KEEP) >= SCREEN_KEEP]
        self._lines = None                               # the lines leave out what the suggestions now show

    def bands(self) -> list[tuple[int, list[float]]]:
        """(page, rect) of the band above every line to write on (`finder_addons.underline_rects`: drawn rules and
        typed underscore runs), read off the page now (~0.03 s a page), nothing cached on disk."""
        if self._bands is None:
            from petey.synth.finder_addons import underline_rects
            self._bands = []
            if self.blank and self.blank.exists():
                doc = pymupdf.open(str(self.blank))
                try:
                    for i, pg in enumerate(doc, 1):
                        self._bands += [(i, [round(v, 2) for v in r]) for r in underline_rects(pg)]
                finally:
                    doc.close()
        return self._bands

    def lines(self) -> list[dict]:
        """The underlines no field covers, highlighted on the page to click (Andrew, 2026-10-28: "the underlines are
        highlighted and you can click on one to create a field above it"; "there are other fields to find besides
        signatures"), less those a suggestion already shows. Kept apart from the suggestions, so n / p skip them."""
        if self._lines is None:
            sugg = self.suggestions()
            self._lines = [{"sid": f"u{pg}_{round(r[0])}_{round(r[3])}", "source": "underline", "page": pg, "rect": r,
                            "kind": "text", "what": "an underline no field covers"}
                           for pg, r in self.bands()
                           if not self._claimed(pg, r)
                           and not any(s["page"] == pg and overlap(s["rect"], r) >= CLAIM for s in sugg)]
        return self._lines

    def words(self, page: int) -> list[tuple]:
        if page not in self._words:
            doc = pymupdf.open(str(self.blank))
            try:
                self._words[page] = [tuple(w[:8]) for w in doc[page - 1].get_text("words")]
            finally:
                doc.close()
        return self._words[page]

    def suggestions(self) -> list[dict]:
        out = []
        free_w = [w for w in self.widgets if not w["claimed_by"]]
        for w in free_w:
            out.append({"sid": w["sid"], "source": "widget", "page": w["page"], "rect": w["rect"], "copy": w["copy"],
                        "what": f"{w['widget_type']} widget {w['path'].split('.')[-1]}"
                                + (" (a repeated copy of the form)" if w["copy"] else "")
                                + (f" (shares its PDF name with field {w['shares_path_with']}: the PDF fills both "
                                   f"with one value)" if w.get("shares_path_with") else "")})
        # finder boxes: screened by the classifier when its map is cached; unscreened only on a flat blank, where
        # nothing else marks a field (on a form layer they are mostly printed cells the widgets already cover)
        screened = bool(self.cmap)
        for b in (self.boxes or []) if screened or not self.widgets else []:
            if b["claimed_by"] or (screened and b.get("class") in (None, "none")):
                continue
            if any(w["page"] == b["page"] and overlap(w["rect"], b["rect"]) >= CLAIM for w in free_w):
                continue
            jev = self.screen.get(str(b["id"]))         # those scored under the cut left at load_finder
            out.append({"sid": b["sid"], "source": "finder", "page": b["page"], "rect": b["rect"],
                        "what": f"finder {b['kind']} box" + (f", classifier: {b['class']}" if b.get("class")
                                                             else ", not screened by the classifier")
                                + (f", Jev {jev:.2f}" if jev is not None else "")})
        out.sort(key=lambda s: _order(s["page"], s["rect"]))
        return out


# ---------------------------------------------------------------- proposals: an area -> field(s)

def _text_caption(words: list[tuple], r, sel, under: bool = False) -> tuple[Optional[str], Optional[str]]:
    """Printed words that name a text box at `r`: words the drawn area takes in outside the box; the box's own
    words (a cell's printed label); words just left on its line; for the band above an underline (`under`), the row
    printed right under the line (UNDER_GAP: "Signature of Applicant" under a signature line, where the row above is
    the line before's); the line just above it."""
    def txt(ws):
        return clean_caption(" ".join(w[4] for w in ws))
    inbox = lambda w: _center_in(w[:4], r, pad=1)
    if sel is not None:
        took = [w for w in words if _center_in(w[:4], sel) and not inbox(w)]
        if took and txt(took):
            return txt(took), "page text (in the area)"
    own = [w for w in words if inbox(w)]
    if own and (r[3] - r[1]) > 14 and txt(own):
        return txt(own), "page text (in the box)"
    line = [w for w in words if w[2] <= r[0] + 2 and min(w[3], r[3] + 3) - max(w[1], r[1] - 3) >= 0.5 * (w[3] - w[1])]
    line.sort(key=lambda w: -w[2])
    left, edge = [], r[0]
    for w in line:
        if edge - w[2] > (40 if not left else 12):
            break
        left.insert(0, w)
        edge = w[0]
    if left and txt(left):
        return txt(left), "page text (left of the box)"
    if under:
        below = [w for w in words if r[3] - 1 <= w[1] <= r[3] + UNDER_GAP
                 and min(w[2], r[2]) - max(w[0], r[0]) > 0.5 * (w[2] - w[0])]
        if below:
            y = min(w[1] for w in below)
            row = sorted((w for w in below if abs(w[1] - y) < 3), key=lambda w: w[0])
            if txt(row):
                return txt(row), "page text (under the line)"
    above = [w for w in words if r[1] - 16 <= w[3] <= r[1] + 3 and min(w[2], r[2]) - max(w[0], r[0]) > 0.3 * (w[2] - w[0])]
    if above:
        y = max(w[3] for w in above)
        row = sorted((w for w in above if abs(w[3] - y) < 3), key=lambda w: w[0])
        if txt(row):
            return txt(row), "page text (above the box)"
    return None, None


def _box_info(ctx: Context, page: int, rect) -> Optional[dict]:
    best, score = None, 0.0
    for b in ctx.boxes or []:
        if b["page"] == page:
            s = overlap(rect, b["rect"])
            if s > score:
                best, score = b, s
    return best if score >= CLAIM else None


def free_name(name: str, taken) -> str:
    """`name`, or the nearest free one (Andrew, 2026-10-31: "any suggested duplicate name should just be converted to
    a non-clashing name, either by increasing the iteration value or by adding one"): a trailing number raised until
    free (x_line_2 -> x_line_3), else _2 added (sort_code -> sort_code_2). A field's iteration ends its name
    (docs/NAMING.md), so a number inside it (line_12_amt) is left alone."""
    if name not in taken:
        return name
    m = re.match(r"^(.*)_(\d+)$", name)
    base, k = (m.group(1), int(m.group(2)) + 1) if m else (name, 2)
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


def _named(p: dict, candidates: list[tuple[Optional[str], str]], kind: str, taken: set[str],
           ctx: Optional[Context] = None) -> None:
    """Name options in order of preference, each with the typing it implies: a twin's name verbatim with the
    twin's type, semantic type and pattern; a name made from a caption or tooltip typed through the registry (a
    text box), `indicator` (a lone option) or `category` (a group). The first becomes the proposal's."""
    opts, seen = [], set()
    for text, source in candidates:
        n = text if source.startswith("twin") else name_from(text, kind)
        if n and n not in seen:
            seen.add(n)
            opts.append({"name": n, "source": source})
    if not opts:
        opts.append({"name": f"p{p['page']}_{kind}_{int(p['rect'][0])}_{int(p['rect'][1])}", "source": "placeholder"})
    for o in opts:
        spec = ((ctx.bp.get("fields") or {}).get(o["name"]) or {}) if o["source"].startswith("twin") and ctx else {}
        if spec.get("widgets") and kind != "group":
            # one box beside an option group's (HUD 92800-5B p5 repeats p3's Existing / Proposed, paths Existing-1
            # beside Existing-0): one option, named for the group and its option, typed as one box (Andrew,
            # 2026-10-21: copied as the group's category it was neither a group nor a loose option on Groups)
            stem = path_stem((p.get("widget") or {}).get("path"))
            key = next((k for k, w in spec["widgets"].items() if stem and path_stem(w.get("path")) == stem), None)
            o["twin"] = o["name"]
            if kind == "option":
                o["name"] = f"{o['name']}_{key}_ind" if key else f"{o['name']}_ind"
                o["types"] = {"type": "boolean", "semantic_type": "indicator"}
            else:
                o["types"] = enrich_field(o["name"], "text")
        elif spec:
            o["types"] = {k: spec[k] for k in ("type", "semantic_type", "pattern") if spec.get(k)}
            o["twin"] = o["name"]
        elif kind == "text":
            o["types"] = enrich_field(o["name"], "text")
        elif kind == "option":
            o["types"] = {"type": "boolean", "semantic_type": "indicator"}
        else:
            o["types"] = {"type": p.get("type") or "category"}
        o["name"] = free_name(o["name"], taken)
    p["name"], p["name_source"], p["name_options"] = opts[0]["name"], opts[0]["source"], opts
    for k in ("type", "semantic_type", "pattern"):
        p.pop(k, None)
    p.update(opts[0]["types"])
    if opts[0].get("twin"):
        p["twin"] = opts[0]["twin"]


def switch_kind(p: dict, kind: str, taken: set[str] = frozenset()) -> dict:
    """A one-box proposal made a text box or a checkbox by hand (Andrew, 2026-10-20: "we need a way to designate a
    field a checkbox and not a textfield"; what is under the drawn box decides, and sometimes wrongly). Its name
    options are typed again for the new kind (`_named`: a checkbox is a boolean `indicator` named ..._ind; a text
    box is typed from its name); a name typed by hand stays. A text widget made a checkbox loses its form path, as
    eval/split_yes_no.py does: the page shows a checkbox, the form layer a text box, and extraction reads the page
    (memory: page over metadata); a checkbox made a text box gets its path back."""
    if p.get("kind") not in ("text", "option") or kind not in ("text", "option") or p["kind"] == kind:
        return p
    q = {**p, "kind": kind, "widget": dict(p["widget"]), "evidence": list(p.get("evidence") or [])}
    w = q["widget"]
    if kind == "option":
        if w.get("path") and w.get("widget_type") == "text":
            q["text_path"] = w["path"]
            w["path"] = None
            q["evidence"].append(f"made a checkbox by hand: the form's text widget {q['text_path']} is left out "
                                 "(the page shows a checkbox)")
        else:
            q["evidence"].append("made a checkbox by hand")
        w["widget_type"] = "checkbox"
    else:
        w["widget_type"] = "text"
        if q.get("text_path"):
            w["path"] = q.pop("text_path")
        w.pop("on_state", None)
        q["evidence"].append("made a text box by hand")
    def renamed(n: str) -> str:
        base = n[:-4] if n.endswith("_ind") else n
        base = re.sub(r"^(p\d+)_(text|option)_(\d+_\d+)$", rf"\1_{kind}_\3", base)    # a placeholder says its kind
        return base + "_ind" if kind == "option" else base

    def typed(n: str) -> dict:
        return {"type": "boolean", "semantic_type": "indicator"} if kind == "option" else enrich_field(n, "text")
    opts, seen, now = [], set(), {}
    for o in p.get("name_options") or [{"name": p["name"], "source": p.get("name_source") or "hand"}]:
        n = free_name(renamed(o["name"]), taken)
        now[o["name"]] = n
        if n not in seen:
            seen.add(n)
            opts.append({"name": n, "source": o["source"], "types": typed(n)})
    q["name_options"] = opts
    for k in ("type", "semantic_type", "pattern", "twin"):
        q.pop(k, None)
    # a name typed by hand stays as typed; else the current name, made for the new kind
    q["name"] = p["name"] if p.get("name_source") == "hand" else now.get(p["name"], renamed(p["name"]))
    q.update(typed(q["name"]))
    return q


KIND_EDIT = "x_petey_kind_edit"


def kind_of(spec: dict) -> str:
    """text, printed or choice, as the Add / remove card's kind shows it."""
    if not printed_fields.is_text(spec):
        return "choice"
    return "printed" if printed_fields.is_printed(spec) else "text"


def flip_kind(spec: dict, name: str, kind: str, now: str) -> Optional[str]:
    """One field of the blueprint made text, printed or a choice in place (Andrew, 2026-11-01: "can you add the
    ability to flip a field from choice to text in add/remove (without deleting and re-adding the field)?"): its name,
    id, box and records stay; the type follows the kind as `switch_kind` types a proposal (a choice a boolean
    `indicator`, text typed from its name). A form path of the other kind (a checkbox widget's path on a field made
    text) is set aside in `x_petey_kind_edit`, the page showing what the form layer does not, and comes back when the
    field is flipped back. One box only: a group of several boxes is not one text field."""
    if kind not in ("text", "printed", "choice"):
        raise ValueError(f"unknown kind {kind!r}")
    w = spec.get("widget")
    if not w or spec.get("widgets"):
        raise ValueError(f"{name} is a group of several boxes: only a one-box field changes kind")
    was = kind_of(spec)
    if was == kind:
        return None
    rec = dict(spec.get(KIND_EDIT) or {})
    if (was == "choice") != (kind == "choice"):           # the box itself changes kind, not just the printed tag
        held = rec.pop("path", None), rec.pop("widget_type", None)
        if w.get("path"):
            rec["path"], rec["widget_type"] = w["path"], w.get("widget_type")
            w["path"] = None
        if kind == "choice":
            w["widget_type"] = held[1] if held[0] else "checkbox"
            if held[0]:
                w["path"] = held[0]
            if rec.get("on_state"):
                w["on_state"] = rec.pop("on_state")
            if rec.get("values"):
                spec["values"] = rec.pop("values")
            for k in ("pattern", printed_fields.TAG):
                spec.pop(k, None)
            spec.update({"type": "boolean", "semantic_type": "indicator"})
        else:
            w["widget_type"] = "text"
            if w.get("on_state"):                         # a choice's on-state and options, kept for a flip back
                rec["on_state"] = w.pop("on_state")
            if spec.get("values"):
                rec["values"] = spec["values"]
            if held[0]:
                w["path"] = held[0]
            for k in ("semantic_type", "pattern", "values"):
                spec.pop(k, None)
            spec.update({"type": "string"}, **enrich_field(name[:-4] if name.endswith("_ind") else name, "text"))
    if kind == "printed":
        spec[printed_fields.TAG] = {"source": "field_add", "when": now}
    elif kind == "text":
        spec.pop(printed_fields.TAG, None)
    rec.update({"from": rec.get("from", was), "when": now})
    spec[KIND_EDIT] = rec
    return f"{name}: {was} -> {kind}"


def set_field_kind(bid: str, field: str, kind: str, real: Optional[Path] = None) -> list[str]:
    """Add / remove's kind on a field of the blueprint, in the working copy (`flip_kind`)."""
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    def edit(bp):
        spec = (bp.get("fields") or {}).get(field)
        if not isinstance(spec, dict):
            raise KeyError(field)
        ln = flip_kind(spec, field, kind, now)
        return [ln] if ln else []
    return printed_fields.write(bid, edit, "add", real)


def _twins(ctx: Context, cands: list[dict], evidence: list[str]) -> list[tuple[str, str]]:
    """Fields the blueprint already has for the same thing: a widget with the same publisher tooltip (a header
    repeated on a later page), or a sibling widget (the other part of a split number, the same row in another
    column). Their names are offered first, as-is (`_named` adds a suffix) and their types are copied."""
    out: list[tuple[str, str]] = []
    for c in cands:
        t = ctx.by_tip.get(_norm_tip(c.get("tooltip")) or "")
        if t and (t, "twin: same tooltip") not in out:
            out.append((t, "twin: same tooltip"))
            evidence.append(f"same tooltip as field {t}")
        st = ctx.by_stem.get(path_stem(c.get("path")) or "")
        if st and all(n != st for n, _ in out):
            out.append((st, "twin: sibling path"))
            evidence.append(f"sibling of field {st} (path {c['path'].split('.')[-1]} beside its widget's)")
    return out


def _text_proposal(ctx: Context, c: dict, src: str, sel, taken: set[str]) -> dict:
    page, rect = c["page"], c["rect"]
    box = c if src == "finder" else _box_info(ctx, page, rect)
    evidence = []
    if src == "widget":
        evidence.append(f"AcroForm {c['widget_type']} widget {c['path']}")
        if c.get("copy"):
            evidence.append("this widget repeats an earlier copy of the form (Copy B, C ...); the labeler names only the first")
        if c.get("maxlen"):
            evidence.append(f"max length {c['maxlen']}")
    elif src == "finder":
        evidence.append(f"finder {c.get('kind')} box (confidence {c.get('conf')})")
    elif src == "underline":
        evidence.append("an underline on the page: the band above it is the field's box")
    else:
        evidence.append("no widget or finder box here: the drawn box is the field's box")
    cls_cap = (box or {}).get("label")
    if box and box.get("class"):
        evidence.append(f"classifier: {box['class']}" + (f" for {box['entity']}" if box.get("entity") else "")
                        + (f", caption {cls_cap!r}" if cls_cap else ""))
    cap, cap_src = _text_caption(ctx.words(page), rect, sel, under=src == "underline")
    if cap:
        evidence.append(f"{cap_src}: {cap!r}")
    tip = c.get("tooltip")
    desc = auto_label._description_from_tooltip(tip)
    if tip:
        evidence.append(f"tooltip: {tip!r}")
    twins = _twins(ctx, [c], evidence)
    p = {"kind": "text", "page": page, "rect": rect, "geometry": src,
         "widget": {"page": page, "rect": rect, "widget_type": "text" if src != "widget" else c["widget_type"],
                    "path": c.get("path")},
         "caption": clean_caption(cls_cap) or cap, "page_class": (box or {}).get("class"),
         "entity": (box or {}).get("entity"), "description": desc, "evidence": evidence}
    _named(p, twins + [(cls_cap, "classifier caption"), (cap, cap_src or "page text"), (tip, "tooltip")], "text", taken,
           ctx)
    return p


def _option_caption(ctx: Context, page: int, rect, others) -> Optional[str]:
    doc = pymupdf.open(str(ctx.blank))
    try:
        return caption_right_of(doc[page - 1], rect, words=ctx.words(page), options_rects=others)
    finally:
        doc.close()


def _option_units(opts: list[tuple[dict, str]]) -> list[list[tuple[dict, str]]]:
    """The option boxes of a selection as proposals: each its own field (Andrew, 2026-10-22: selecting several fields
    should not group them; grouping is the Groups tab's), except the radio buttons of one AcroForm field, which are
    one field in the PDF and stay one group."""
    units: list[list] = []
    radios: dict[str, list] = {}
    for c, s in opts:
        if s == "widget" and c.get("widget_type") == "radiobutton" and c.get("path"):
            if c["path"] not in radios:
                radios[c["path"]] = []
                units.append(radios[c["path"]])
            radios[c["path"]].append((c, s))
        else:
            units.append([(c, s)])
    return units


def _options_proposal(ctx: Context, cands: list[tuple[dict, str]], sel, taken: set[str]) -> dict:
    page = cands[0][0]["page"]
    rects = [c["rect"] for c, _ in cands]
    opts, evidence = [], []
    for c, src in cands:
        box = c if src == "finder" else _box_info(ctx, c["page"], c["rect"])
        cap = clean_caption((box or {}).get("label")) or _option_caption(ctx, c["page"], c["rect"],
                                                                         [r for r in rects if r is not c["rect"]])
        wt = c.get("widget_type") if src == "widget" else ("radiobutton" if c.get("kind") == "radio" else "checkbox")
        opts.append({"page": c["page"], "rect": c["rect"], "widget_type": wt, "path": c.get("path"),
                     "on_state": c.get("on_state"), "caption": cap, "tooltip": c.get("tooltip"),
                     "group": (box or {}).get("group")})
    srcs = sorted({s for _, s in cands})
    evidence.append(f"{len(opts)} option box(es) from {' and '.join(srcs)}")
    paths = sorted({o["path"] for o in opts if o["path"]})
    if paths:
        evidence.append("paths: " + ", ".join(pp.split(".")[-1] for pp in paths[:6]) + (" ..." if len(paths) > 6 else ""))
    if len(opts) == 1:
        o = opts[0]
        tip = o.get("tooltip")
        p = {"kind": "option", "page": page, "rect": o["rect"], "geometry": srcs[0],
             "widget": {k: o[k] for k in ("page", "rect", "widget_type", "path")} | ({"on_state": o["on_state"]} if o.get("on_state") else {}),
             "caption": o["caption"], "description": auto_label._description_from_tooltip(tip) or o["caption"],
             "evidence": evidence + ([f"caption: {o['caption']!r}"] if o["caption"] else []) + ([f"tooltip: {tip!r}"] if tip else []),
             "type": "boolean", "semantic_type": "indicator"}
        _named(p, _twins(ctx, [o], p["evidence"]) + [(o["caption"], "option caption"), (tip, "tooltip")], "option",
               taken, ctx)
        return p
    states = [o.get("on_state") for o in opts]
    by_state = all(states) and len(set(states)) == len(states)      # distinct on-states name the options
    used = set()
    for i, o in enumerate(opts):
        k = (str(o["on_state"]) if by_state else _slug(o["caption"] or "")) or f"option_{i + 1}"
        if k[0].isdigit() and not by_state:
            k = "opt_" + k
        base, n = k, 2
        while k in used:
            k, n = f"{base}_{n}", n + 1
        used.add(k)
        o["key"] = k
    groups = {o["group"] for o in opts if o.get("group")}
    question = next(iter(groups)) if len(groups) == 1 else None
    if question:
        evidence.append(f"classifier: one question, {question!r}")
    if not question:                                  # the words beside the first option: left on its line, or above
        first = min(opts, key=lambda o: _order(o["page"], o["rect"]))
        capwords = {t.lower() for o in opts for t in (o["caption"] or "").split()}
        near = [w for w in ctx.words(page) if w[4].lower() not in capwords]
        q, q_src = _text_caption(near, first["rect"], None)
        if q:
            question = q
            evidence.append(f"question, {q_src}: {q!r}")
    if not question and sel is not None:              # else what the area takes in, when it is short
        capwords = {t.lower() for o in opts for t in (o["caption"] or "").split()}
        took = [w for w in ctx.words(page) if _center_in(w[:4], sel) and w[4].lower() not in capwords
                and not any(_center_in(w[:4], r, pad=1) for r in rects)]
        if 0 < len(took) <= 8:
            question = clean_caption(" ".join(w[4] for w in took))
            evidence.append(f"question, page text in the area: {question!r}")
    tip = next((o["tooltip"] for o in opts if o.get("tooltip")), None)
    p = {"kind": "group", "page": page, "rect": _union(rects), "geometry": "+".join(srcs), "type": "category",
         "options": [{k: o[k] for k in ("key", "caption", "page", "rect", "widget_type", "path", "on_state")} for o in opts],
         "caption": question, "description": auto_label._description_from_tooltip(tip), "evidence": evidence,
         "keyed_by": "on-state" if by_state else "caption"}
    twin_cands = [{"path": o["path"], "tooltip": o.get("tooltip")} for o in opts]
    _named(p, _twins(ctx, twin_cands, evidence) + [(question, "question text"), (tip, "tooltip")], "group", taken, ctx)
    p["type"] = "category" if p.get("type") not in ("category", "multi_category") else p["type"]
    return p


def line_at(ctx: Context, page: int, x: float, y: float) -> Optional[list[float]]:
    """The band above the underline a click is on, inside the band or up to LINE_REACH pt above it; the nearest when
    lines are stacked."""
    best = None
    for pg, r in ctx.bands():
        if pg == page and r[0] - 2 <= x <= r[2] + 2 and r[1] - LINE_REACH <= y <= r[3] + 2:
            d = 0.0 if r[1] <= y <= r[3] else min(abs(y - r[1]), abs(y - r[3]))
            if best is None or d < best[0]:
                best = (d, r)
    return list(best[1]) if best else None


PAGE_LINE_BELOW = 10.0          # pt under an Option-click its line is looked for (a click on the line or just above it)
PAGE_LINE_BAND = 14.0           # pt: the tallest band above a line read off the page (finder_addons.LINE_BAND)
PAGE_LINE_MIN_W = 18.0          # pt: a shorter ink run is no line (finder_addons.LINE_MIN_W)
PAGE_LINE_SLOPE = 0.05          # the steepest a line may run (1 in 20): a scanned or hand-set rule is often off level


def page_line_band(blank: Path, page: int, x: float, y: float,
                   min_w: float = PAGE_LINE_MIN_W) -> Optional[list[float]]:
    """Option-click's line read off the page image when the underline finder has none there (2026-11-18: "option-click
    is supposed to make a box on any line"; 54 of 156 lines on 12 queue pages got "nothing here": box edges, which the
    finder does not read as strokes, lines with under 6 pt above them, a word on the line). The first horizontal printed
    line at the click or up to `PAGE_LINE_BELOW` pt under it (a run of ink at least `PAGE_LINE_MIN_W` pt long through
    the click's column); the band above it up to the nearest rule or text above, at most `PAGE_LINE_BAND` pt; across
    only the stretch around the click, cut at words sitting on the line and at printed lines crossing the band (a
    table's cell walls). None when there is no such line, or the click is on a word on the line.

    A slanted line (2026-11-18, bm__mu_4956234a6466 p4 under 4_1: 3 pt off level over 378 pt; one pixel row held 49 pt of
    it a click) is followed as it drifts, a row up or down at a time, up to `PAGE_LINE_SLOPE`; the band sits on its
    highest point, so the box never crosses it.

    `min_w`: the shortest ink run taken for a line (the review page's "align fields" reads lines down to a few points,
    Andrew 2026-11-27: "tiny fields ... are fine if that's actually what's there", dense__dw_003c2045b65e p2 field 100 on
    a 15 pt "___"); Option-click keeps `PAGE_LINE_MIN_W`."""
    import cv2
    import numpy as np
    z = ENCLOSE_ZOOM
    doc = pymupdf.open(str(blank))
    try:
        pg = doc[page - 1]
        clip = pymupdf.Rect(0, y - PAGE_LINE_BAND - 4, pg.rect.width, y + PAGE_LINE_BELOW + 2) & pg.rect
        if clip.is_empty or clip.height < 1:        # a click (or a field's middle) off the page: no line there
            return None
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(z, z), clip=clip, colorspace=pymupdf.csGRAY)
        words = [w[:4] for w in pg.get_text("words") if "___" not in w[4]]
    finally:
        doc.close()
    raw = (np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w) < INK).astype(np.uint8)
    ink = cv2.dilate(raw, np.ones((1, 3), np.uint8))           # bridge a hairline's 1 px gaps along the row
    px = int((x - clip.x0) * z)
    if not 0 <= px < pix.w:
        return None
    def follow(r0: int, step: int) -> list[tuple[int, int]]:
        """(row, column) along the line from the click's column, a row up or down allowed each column."""
        out, r, c, miss = [], r0, px + step, 0
        while 0 <= c < pix.w and miss <= 2:
            nxt = next((rr for rr in (r, r - 1, r + 1) if 0 <= rr < pix.h and ink[rr, c]), None)
            if nxt is None:
                miss += 1
            else:
                r, miss = nxt, 0
                out.append((r, c))
            c += step
        return out
    path = None
    for r in range(max(int((y - clip.y0 - 2) * z), 0), min(int((y - clip.y0 + PAGE_LINE_BELOW) * z), pix.h)):
        if not ink[r, px]:
            continue
        pts = follow(r, -1)[::-1] + [(r, px)] + follow(r, 1)        # the ink run through the click's column
        a, b = pts[0][1], pts[-1][1]
        rows = [q for q, _ in pts]
        solid = np.mean([raw[max(q - 1, 0):q + 2, c].any() for q, c in pts]) * len(pts) / (b - a + 1)
        if (b - a) / z >= min_w and solid >= 0.85 \
                and (max(rows) - min(rows)) <= PAGE_LINE_SLOPE * (b - a) + 2:     # a rule, not a row of text
            path = pts
            break
    if path is None:
        return None
    a, b = path[0][1], path[-1][1]
    r = min(q for q, _ in path)                                 # the line's highest point: the band sits on it
    line_y, x0, x1 = clip.y0 + r / z, clip.x0 + a / z, clip.x0 + b / z
    top = line_y - PAGE_LINE_BAND
    for rr in range(r - 2, max(int((top - clip.y0) * z), 0), -1):  # a rule above, over half the line: the band's top
        if ink[max(rr - 1, 0):rr + 2, a:b + 1].max(axis=0).mean() > 0.5:
            top = clip.y0 + (rr + 1) / z
            break
    segs = [(x0, x1)]
    for w in words:
        if w[2] <= x0 or w[0] >= x1 or w[3] <= top or w[1] >= line_y:
            continue
        if w[3] >= line_y - 4 or (w[1] + w[3]) / 2 > top + 0.5 * (line_y - top):   # sits on the line: cut there
            segs = [s for s0, s1 in segs for s in ((s0, min(s1, w[0] - 1)), (max(s0, w[2] + 1), s1)) if s[1] > s[0]]
        else:                                                   # above the writing space: the band starts under it
            top = max(top, w[3] + 0.5)
    t, bot = int((top - clip.y0) * z), r
    if bot - t >= 2:                                            # printed lines crossing most of the band: cell walls
        cols = ink[t:bot, :].mean(axis=0) > 0.6
        walls = [clip.x0 + c / z for c in np.nonzero(cols)[0] if a + 2 < c < b - 2]
        for wx in walls:
            segs = [s for s0, s1 in segs for s in ((s0, min(s1, wx - 0.5)), (max(s0, wx + 0.5), s1)) if s[1] > s[0]]
    seg = next((s for s in segs if s[0] <= x <= s[1]), None)
    if seg is None or seg[1] - seg[0] < 3 or line_y - top < 3:
        return None
    return [round(seg[0], 2), round(top, 2), round(seg[1], 2), round(line_y, 2)]


def propose(ctx: Context, page: int, rect: Optional[list[float]] = None, sid: Optional[str] = None,
            taken_extra: set[str] = frozenset(), dismissed: Iterable = (), from_page: bool = False) -> dict:
    """Proposed field(s) for a drawn area (`rect`) or a suggestion (`sid`), with notes on what the area holds
    that a field already covers. A suggestion set aside as not a field (`dismissed`: ids, or the page's entries with
    their boxes; and the record's) is not there for a box drawn or a click (Andrew, 2026-10-31: "I want to be able to
    un-suggest boxes so they don't get selected when I draw over them"): the area drawn is the field. Setting aside
    does nothing else: a click there reads the page as if the suggestion was never made, a printed box inside a
    larger box set aside included (Andrew, 2026-11-02: "'not a field' should just remove that pre-identified field
    from the add/remove layout. and nothing else").

    `from_page` (Option-click, 2026-11-16: "creates a field over any line of a height determined by the surrounding
    context ... guess at choice or text based on context"): a click read off the page alone, whatever widget, finder
    box or suggestion is there: the band above the line it is on (or just above), else the printed box around it; a
    small square is a choice, a text box whose caption says signature or initials is printed."""
    taken = ctx.names | set(taken_extra)
    aside_ = [d if isinstance(d, dict) else {"sid": d} for d in dismissed] + (load_record(ctx.bid).get("dismissed") or [])
    gone = {d.get("sid") for d in aside_}
    notes: list[str] = []
    sel = None
    if sid:
        c = next((w for w in ctx.widgets if w["sid"] == sid), None) or next((b for b in ctx.boxes or [] if b["sid"] == sid), None) \
            or next((u for u in ctx.lines() if u["sid"] == sid), None)
        if c is None:
            return {"proposals": [], "notes": [f"no suggestion {sid}"]}
        cands = [(c, "widget" if sid.startswith("w") else "underline" if sid.startswith("u") else "finder")]
        page = c["page"]
    else:
        sel = [float(v) for v in rect]
        point = (sel[2] - sel[0]) < 3 and (sel[3] - sel[1]) < 3
        def hit(r):
            return (sel[0] >= r[0] - 1 and sel[2] <= r[2] + 1 and sel[1] >= r[1] - 1 and sel[3] <= r[3] + 1) if point \
                else (_center_in(r, sel) or overlap(r, sel) >= 0.6 and _area(r) <= _area(sel) * 1.5)
        ws = [w for w in ctx.widgets if w["page"] == page and hit(w["rect"]) and w.get("sid") not in gone]
        bs = [b for b in ctx.boxes or [] if b["page"] == page and hit(b["rect"]) and b.get("sid") not in gone]
        if point and from_page:                            # Option-click: the page alone
            ws, bs = [], []
        if point:                                          # a click: the smallest thing under it
            ws = sorted(ws, key=lambda w: _area(w["rect"]))[:1]
            bs = sorted(bs, key=lambda b: _area(b["rect"]))[:1] if not ws else []
        for w in ws:
            if w["claimed_by"]:
                notes.append(f"{w['widget_type']} widget {w['path'].split('.')[-1]} is already field {w['claimed_by']}")
        free_w = [w for w in ws if not w["claimed_by"]]
        cands = [(w, "widget") for w in free_w]
        for b in bs:
            if b["claimed_by"]:
                if not any(overlap(b["rect"], w["rect"]) >= CLAIM for w in ws):
                    notes.append(f"finder box at {[round(v) for v in b['rect']]} is already field {b['claimed_by']}")
                continue
            if any(overlap(b["rect"], w["rect"]) >= CLAIM for w in ws):
                continue                                   # the widget speaks for it
            if ctx.cmap and b.get("class") == "none" and not point:
                notes.append(f"finder box at {[round(v) for v in b['rect']]}: the classifier says not a field (skipped; click it to use it)")
                continue
            cands.append((b, "finder"))
        if not point:
            # a box drawn is the box drawn (Andrew, 2026-11-03: "a drawn box is a drawn box"): nothing under it, widget
            # or finder box, takes its place; a click on a suggestion still proposes the suggestion
            cands = []
        if not cands:
            # a box drawn is always a field (Andrew, 2026-10-31: "in general you should just let a box be drawn anywhere
            # and become a field. overlapping boxes are common"): what is under it already a field, or set aside by the
            # classifier, is only a note, and the area drawn is the field. A click on such a thing still proposes nothing
            if (ws or bs) and point:
                return {"proposals": [], "notes": notes}
            w_, h_ = sel[2] - sel[0], sel[3] - sel[1]
            geom = "selection"
            if point and ctx.blank:                        # a click on nothing known: the printed box around it
                x, y = (sel[0] + sel[2]) / 2, (sel[1] + sel[3]) / 2
                box = line_at(ctx, page, x, y) if from_page else None
                if box is None and from_page:              # Option-click: any printed line, read off the page
                    box = page_line_band(ctx.blank, page, x, y)
                if box is not None:                        # Option-click: the line first
                    geom = "underline"
                    notes.append("the band above the underline at the click")
                elif (box := enclosed_box(ctx.blank, page, x, y, open_side=True)) is not None:
                    notes.append("the printed box around the click")
                elif not from_page and (box := line_at(ctx, page, x, y)) is not None:
                    geom = "underline"                     # or the line the click is on or just above
                    notes.append("the band above the underline at the click")
                if box is not None and (geom == "underline" or from_page) and ctx._claimed(page, box):
                    what = "underline" if geom == "underline" else "box"
                    return {"proposals": [], "notes": [f"the {what} here is already field {ctx._claimed(page, box)}"]}
                if box is not None:
                    sel = box
                    w_, h_ = sel[2] - sel[0], sel[3] - sel[1]
            if w_ < 3 or h_ < 3:
                return {"proposals": [], "notes": ["nothing here; drag a box over the area to make a field of it"]}
            small_square = w_ <= 16 and h_ <= 16 and abs(w_ - h_) <= 4
            c = {"page": page, "rect": [round(v, 2) for v in sel], "kind": "checkbox" if small_square else "text"}
            cands = [(c, geom)]
            if ctx.widgets and not ws:
                notes.append("this blank has a form layer but no widget here: a filler cannot type into this box")
            elif ws and not point:
                notes.append("the box drawn is not tied to the widget under it: click the widget to use it")
    # a radio kid brings its unclaimed siblings (one AcroForm field, one group)
    for c, src in list(cands):
        if src == "widget" and c["widget_type"] == "radiobutton":
            for w in ctx.widgets:
                if w["path"] == c["path"] and not w["claimed_by"] and all(w is not x for x, _ in cands):
                    cands.append((w, "widget"))
                    notes.append(f"added radio sibling {w['on_state']!r} of {c['path'].split('.')[-1]}")
    is_opt = lambda c, s: (c.get("widget_type") in OPTION_WIDGETS) if s == "widget" else (
        c.get("kind") in ("checkbox", "radio") or c.get("class") == "option")
    opts = [(c, s) for c, s in cands if is_opt(c, s)]
    texts = [(c, s) for c, s in cands if not is_opt(c, s)]
    texts.sort(key=lambda t: _order(t[0]["page"], t[0]["rect"]))
    opts.sort(key=lambda t: _order(t[0]["page"], t[0]["rect"]))
    out = []
    for c, s in texts:
        p = _text_proposal(ctx, c, s, sel, taken)
        taken.add(p["name"])
        out.append(p)
    for unit in _option_units(opts):
        p = _options_proposal(ctx, unit, sel, taken)
        taken.add(p["name"])
        out.append(p)
    for p in out:
        p["sids"] = [c["sid"] for c, _ in cands if c.get("sid") and _center_in(c["rect"], p["rect"], pad=1)]
        if from_page and p["kind"] == "text" and PRINTED_CAPTION.search(p.get("caption") or ""):
            p["printed"] = True                            # signed or initialled by hand: the card shows printed
    return {"proposals": out, "notes": notes}


# a caption that asks for a hand-signed mark (Andrew, 2026-11-04: printed = signatures and initials only)
PRINTED_CAPTION = re.compile(r"\b(signature|signed|sign here|initials?)\b", re.I)


def labeler_name(ctx: Context, p: dict, model: str = LABEL_MODEL, think: bool = True) -> Optional[str]:
    """One call to the AcroForm labeler for this proposal, with the page's printed words. `think=False`: Groups'
    button, without the model's hidden thinking (a few seconds instead of eight)."""
    return labeler_names(ctx, [p], model=model, think=think)[0]


def labeler_names(ctx: Context, ps: list[dict], model: str = LABEL_MODEL, think: bool = True) -> list[Optional[str]]:
    """The labeler's name for each proposal, in order: one call per page with that page's printed words and all of
    its proposals ("rescan page" in Groups, Andrew 2026-10-25: the labeler names a page at a time, and seeing the
    page's groups together keeps their names apart)."""
    by_page: dict[int, list[int]] = {}
    for i, p in enumerate(ps):
        by_page.setdefault(int(p["page"]), []).append(i)
    out: list[Optional[str]] = [None] * len(ps)
    auto_label.CALL_TAG = f"field_add/{ctx.path.stem}"
    for page, idx in by_page.items():
        entries = []
        for n, i in enumerate(idx, 1):
            p = ps[i]
            entry = {"id": n, "page": page, "rect": p["rect"],
                     "widget_type": {"text": "text", "option": "checkbox", "group": "radiobutton"}[p["kind"]]}
            if p["kind"] == "group":
                entry["options"] = [o.get("caption") or o["key"] for o in p["options"]]
            w = next((w for w in ctx.widgets if w.get("path") and w["path"] == (p.get("widget") or {}).get("path")), None)
            if w and w.get("tooltip"):
                entry["tooltip"] = w["tooltip"]
            entries.append(entry)
        doc = pymupdf.open(str(ctx.blank))
        try:
            words = auto_label._words_from_page(doc[page - 1])
        finally:
            doc.close()
        got = auto_label.label_page_via_llm(entries, words, model=model, think=think)
        for n, i in enumerate(idx, 1):
            out[i] = _slug((got.get(n) or "").replace(".", "_")) or None
    return out


# ---------------------------------------------------------------- the plan: record -> blueprint

def spec_of(p: dict, now: str) -> dict:
    """The blueprint field for one added proposal."""
    spec: dict = {"type": p.get("type") or "string"}
    if p.get("semantic_type"):
        spec["semantic_type"] = p["semantic_type"]
    if p.get("pattern") and spec["type"] == "string":
        spec["pattern"] = p["pattern"]
    if p["kind"] == "group":
        widgets = {}
        for o in p["options"]:
            wb = {"page": int(o["page"]), "rect": [float(c) for c in o["rect"]], "widget_type": o["widget_type"],
                  "path": o.get("path")}
            if o.get("on_state"):
                wb["on_state"] = o["on_state"]
            if o.get("caption"):
                wb["caption"] = o["caption"]
            widgets[o["key"]] = wb
        spec["values"] = list(widgets)
        spec["widgets"] = widgets
    else:
        w = p["widget"]
        spec["widget"] = {"page": int(w["page"]), "rect": [float(c) for c in w["rect"]],
                          "widget_type": w["widget_type"], "path": w.get("path")}
        if w.get("on_state"):
            spec["widget"]["on_state"] = w["on_state"]
        if p.get("printed") and p["kind"] == "text":     # the card's kind "printed" (2026-10-31), as Review's w tags it
            spec[printed_fields.TAG] = {"source": "field_add", "when": p.get("when") or now}
    if p.get("description"):
        spec["description"] = p["description"]
    src = p.get("name_source") or "hand"
    spec["label_source"] = ("llm" if src == "labeler" else src if src in ("placeholder", "hand", "tooltip")
                            else "twin" if src.startswith("twin") else "classifier_caption"
                            if src == "classifier caption" else "page_caption")
    if src == "placeholder":
        spec["needs_review"] = True
    spec["x_petey_added"] = {k: v for k, v in {
        "source": "field_add", "when": p.get("when") or now, "geometry": p.get("geometry"),
        "name_from": src, "caption": p.get("caption"), "page_class": p.get("page_class"),
        "entity": p.get("entity"), "finder": FINDER_VERSION if "finder" in (p.get("geometry") or "") else None,
    }.items() if v}
    return spec


def _first_rect(spec: dict) -> Optional[tuple]:
    blocks = list((spec.get("widgets") or {}).values()) or ([spec["widget"]] if spec.get("widget") else [])
    keys = [_order(w["page"], w["rect"]) for w in blocks if w.get("rect") and w.get("page")]
    return min(keys) if keys else None


def plan(bp: dict, added: list[dict], removed: list[dict] = ()) -> dict:
    """`{changes, errors, skipped, fields}`: the blueprint's fields less the removed ones, with the added ones
    inserted, each after the field that precedes it in reading order. An added field may overlap fields (2026-10-31:
    noted in its change line); one whose box is a field's own box again is skipped (added since, by another route); a
    removal of a field that is no longer there is skipped too. An added field may take the name of a removed one."""
    errors, changes, skipped = [], [], []
    fields = dict(bp.get("fields") or {})
    for r in removed:
        if r.get("name") in fields:
            spec = fields.pop(r["name"])
            t = spec.get("type") if isinstance(spec, dict) else None
            changes.append(f"remove {r['name']}" + (f" (p{r['page']}, {t})" if r.get("page") else ""))
        else:
            skipped.append(f"{r.get('name')}: already not in the blueprint")
    rects = field_rects({"fields": fields})
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    new: list[tuple[str, dict]] = []
    used = set(fields)                              # names taken so far: the blueprint's, then each addition's
    for p in added:
        if not NAME_RE.match(p.get("name") or ""):
            errors.append(f"{p.get('name')!r} is not a field name (lower case, digits, underscores)")
            continue
        box = p["rect"] if p["kind"] != "group" else p["options"][0]["rect"]
        # overlapping a field is fine (2026-10-31, "overlapping boxes are common"); only the same box again is not
        # (an addition saved twice, or one a rename made a field meanwhile: je__i_129 2026-10-25)
        same = next((f["name"] for f in rects if f["page"] == p["page"] and _iou(box, f["rect"]) >= SAME_BOX), None)
        if same:
            skipped.append(f"{p['name']}: the same box is field {same}")
            continue
        if p["name"] in used:                       # a clash is renamed, not refused (2026-10-31)
            free = free_name(p["name"], used)
            changes.append(f"{p['name']} is taken: added as {free}")
            p = {**p, "name": free}
        used.add(p["name"])
        over = next((f["name"] for f in rects if f["page"] == p["page"] and overlap(box, f["rect"]) >= CLAIM), None)
        spec = spec_of(p, now)
        new.append((p["name"], spec))
        what = (f"group of {len(p['options'])} ({', '.join(o['key'] for o in p['options'])})" if p["kind"] == "group"
                else spec["type"] + (f"/{spec['semantic_type']}" if spec.get("semantic_type") else ""))
        changes.append(f"add {p['name']} on p{p['page']}: {what}; {p.get('geometry')} geometry, name from "
                       f"{p.get('name_source')}" + (f"; overlaps field {over}" if over else ""))
    if errors:
        return {"changes": changes, "errors": errors, "skipped": skipped, "fields": None}
    order = [(n, _first_rect(s)) for n, s in fields.items() if isinstance(s, dict)]
    after: dict[Optional[str], list] = {}
    for n, s in new:
        k = _first_rect(s)
        prev = None
        for en, ek in order:
            if ek is not None and ek <= k and (prev is None or ek >= prev[1]):
                prev = (en, ek)
        after.setdefault(prev[0] if prev else None, []).append((k, n, s))
    out: dict = {}
    for k, n, s in sorted(after.get(None, []), key=lambda t: t[0]):
        out[n] = s
    for name, spec in fields.items():
        out[name] = spec
        for k, n, s in sorted(after.get(name, []), key=lambda t: t[0]):
            out[n] = s
    return {"changes": changes, "errors": [], "skipped": skipped, "fields": out}


def apply(bid: str) -> dict:
    """Write the record's additions and removals into the blueprint (its working copy while one is open, `draft.py`)."""
    p = working_path(bid)
    bp = _load(p)
    rec = load_record(bid)
    added, removed = rec.get("added") or [], rec.get("removed") or []
    if not added and not removed:
        print(f"{bid}: nothing recorded to add or remove")
        return {}
    pl = plan(bp, added, removed)
    if pl["errors"]:
        raise SystemExit(f"{bid}: not applied:\n  " + "\n  ".join(pl["errors"]))
    freed = removed_boxes(bp, removed)                   # read before the fields go
    for s in pl["skipped"]:
        print(f"  skipped {s}")
    if pl["changes"]:
        from petey import naming          # a name new to the blueprint gets its parts (naming.sync_parts)
        naming.sync_parts(pl["fields"], [n for n in pl["fields"] if n not in (bp.get("fields") or {})])
        bp["fields"] = pl["fields"]
        field_ids.assign(bp)                    # a new field gets the next free id on its page
        p.write_text(yaml.safe_dump(bp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    rec.setdefault("applied", []).append({"when": now, "sha_before": rec.get("blueprint_sha"), "sha_after": _sha(p),
                                          "changes": pl["changes"], "skipped": pl["skipped"]})
    rec["removed_applied"] = (rec.get("removed_applied") or []) + freed      # their boxes are suggestions again (with_removed)
    rec["added"], rec["removed"], rec["blueprint_sha"], rec["updated"] = [], [], _sha(p), now
    record_path(bid).write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{bid}: wrote {p}")
    for c in pl["changes"]:
        print(f"  {c}")
    return pl


# ---------------------------------------------------------------- server


def removed_boxes(bp: dict, removed: list[dict]) -> list[dict]:
    """Each removal once for every box of the field it removes: a removal names the field by its first box only, and
    a Yes / No pair removed came back with its Yes box alone, the No box gone with nothing to click (Andrew,
    2026-10-31, bm__pb_2b940fceba30 p2 question 1). A removal of a field no longer there is kept as it was sent."""
    out = []
    for r in removed:
        spec = (bp.get("fields") or {}).get(r.get("name"))
        boxes = field_rects({"fields": {r["name"]: spec}}) if spec else []
        out += [{**r, "page": b["page"], "rect": b["rect"]} for b in boxes] or [r]
    return out


def with_removed(sugg: list[dict], fields: list[dict], rec: dict) -> list[dict]:
    """The suggestions with removed fields' boxes back in them once the removal is in the working copy (Andrew,
    2026-10-28: "when you remove a field, it should revert to orange instead of disappearing entirely"): a widget or
    finder box there is a suggestion again of itself; where none is (screened out, or a box drawn by hand) the removed
    field's own box is one (`source` "removed_box", proposed as a drawn area). A removal not yet applied keeps its box
    out: the field is still there, drawn to be removed."""
    pending = [r for r in rec.get("removed") or [] if r.get("rect")]
    out = [x for x in sugg if not any(r["page"] == x["page"] and overlap(r["rect"], x["rect"]) >= CLAIM for r in pending)]
    for r in rec.get("removed_applied") or []:
        if not r.get("rect") or not r.get("page"):
            continue
        taken = [x for x in out if x["page"] == r["page"]] + [f for f in fields if f.get("page") == r["page"] and f.get("rect")]
        if any(overlap(r["rect"], x["rect"]) >= CLAIM for x in taken):
            continue
        out.append({"sid": f"r{r['page']}_{round(r['rect'][0])}_{round(r['rect'][1])}", "source": "removed_box", "page": r["page"], "rect": r["rect"],
                    "what": f"the box of {r.get('name') or 'a removed field'} (removed)"})
    out.sort(key=lambda x: _order(x["page"], x["rect"]))
    return out


class State:
    def __init__(self) -> None:
        self.paths = blueprint_paths()
        self.png: dict[tuple[str, int], bytes] = {}
        self._ctx: dict[str, Context] = {}

    def ctx(self, bid: str) -> Context:
        p = working_path(bid, self.paths)
        c = self._ctx.get(bid)
        if c is None or c.sha != _sha(p):
            c = self._ctx[bid] = Context(bid, p)
        return c

    def listing(self) -> list[dict]:
        out = []
        for bid, p in self.paths.items():
            rec = load_record(bid)
            out.append({"id": bid, "source": bid.split("__")[0], "form": p.stem,
                        "added": len(rec.get("added") or []), "dismissed": len(rec.get("dismissed") or []),
                        "removed": len(rec.get("removed") or []),
                        "applied": sum(len(a.get("changes") or []) for a in rec.get("applied") or [])})
        return out

    def detail(self, bid: str) -> dict:
        c = self.ctx(bid)
        rec = load_record(bid)
        sugg = with_removed(c.suggestions(), c.fields, rec)
        return {"id": bid, "path": str(self.paths[bid]), "blank": str(c.blank) if c.blank else None, "sha": c.sha,
                "pages": c.pages, "fields": c.fields, "suggestions": sugg, "lines": c.lines(),
                "field_specs": {k: {x: v.get(x) for x in ("type", "semantic_type", "description", "x_petey_id") if v.get(x)}
                                for k, v in (c.bp.get("fields") or {}).items() if isinstance(v, dict)},
                "finder": "cached" if c.boxes is not None else "not run",
                "classifier": "cached" if c.cmap else "not cached", "has_widgets": bool(c.widgets),
                "added": rec.get("added") or [], "dismissed": rec.get("dismissed") or [],
                "removed": rec.get("removed") or [],
                "stale": bool(rec) and rec.get("blueprint_sha") != c.sha, "applied": rec.get("applied") or [],
                "semantic_types": registered_names(), "label_model": LABEL_MODEL,
                "plan": {k: v for k, v in plan(c.bp, rec.get("added") or [], rec.get("removed") or []).items()
                         if k != "fields"}}

    def page_png(self, bid: str, page: int) -> Optional[bytes]:
        key = (bid, page)
        if key not in self.png:
            blank = self.ctx(bid).blank
            if not blank or not blank.exists():
                return None
            doc = pymupdf.open(str(blank))
            try:
                if not 1 <= page <= len(doc):
                    return None
                self.png[key] = doc[page - 1].get_pixmap(dpi=DPI).tobytes("png")
            finally:
                doc.close()
        return self.png[key]

    def save(self, bid: str, body: dict) -> dict:
        c = self.ctx(bid)
        rec = load_record(bid)
        rec.update({"blueprint": str(self.paths[bid]), "form": c.path.stem, "blueprint_sha": c.sha,
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
        for k in ("added", "dismissed", "removed"):          # only what the caller sent: Review sends removals only
            if k in body:
                rec[k] = body[k] or []
        OUT.mkdir(parents=True, exist_ok=True)
        record_path(bid).write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        pl = plan(c.bp, rec.get("added") or [], rec.get("removed") or [])
        return {"saved": rec["updated"], "changes": pl["changes"], "errors": pl["errors"], "skipped": pl["skipped"]}


def summary() -> None:
    paths = blueprint_paths()
    print(f"{'blueprint':44} {'added':>5} {'dismissed':>9} {'applied':>7} {'stale':>5}  updated")
    n = 0
    for rp in sorted(OUT.glob("*.json")):
        rec = json.loads(rp.read_text(encoding="utf-8"))
        p = working_path(rp.stem, paths)
        if p is None:
            continue
        stale = rec.get("blueprint_sha") != _sha(p)
        print(f"{rp.stem[:44]:44} {len(rec.get('added') or []):5} {len(rec.get('dismissed') or []):9} "
              f"{sum(len(a.get('changes') or []) for a in rec.get('applied') or []):7} {'yes' if stale else '':>5}  "
              f"{rec.get('updated')}")
        n += 1
    if not n:
        print(f"no records yet under {OUT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--plan", metavar="ID", help="print what --apply would add to this blueprint")
    ap.add_argument("--apply", metavar="ID", help="write the recorded fields into this blueprint")
    args = ap.parse_args()
    if args.summary:
        summary()
        return 0
    if args.plan or args.apply:
        bid = args.plan or args.apply
        if bid not in blueprint_paths():
            raise SystemExit(f"no blueprint {bid!r} (ids look like lib__fw9, je__<form>, rl__<form>, fl__<form>)")
        if args.apply:
            apply(bid)
            return 0
        rec = load_record(bid)
        pl = plan(_load(working_path(bid)), rec.get("added") or [], rec.get("removed") or [])
        for c in pl["changes"] or ["nothing to add"]:
            print(f"  {c}")
        for s in pl["skipped"]:
            print(f"  skip {s}")
        for e in pl["errors"]:
            print(f"  ERROR {e}")
        return 0
    print("the review page serves this tab: PYTHONPATH=. venv/bin/python -m petey_review.blueprint_review")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
