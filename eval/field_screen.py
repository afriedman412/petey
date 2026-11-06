"""A learned is-field screen for the light path's boxes (2026-11-04, Andrew: "we never tried training a model
though, and hopefully it would pick up on more subtle clues than that"). An experiment: nothing here is wired into
the light path.

Each light-path box on the tuning set (runs/benchmark/dev_key, the light run's predictions and kept blueprints in
runs/benchmark/dev_predictions) is real when the benchmark scorer's `match` puts it on a key field, else junk. Its
features are read from the flat page alone and are generic (no word lists): the box's size, shape, place and kind;
Jev's is-field score; the character classes of the words inside it; the gaps to the nearest words on each side (their
length, digits, a closing colon); the drawn rules under, over and beside it and the smallest drawn cell holding it;
and how it sits among the page's other boxes (same row, same size, same column, overlap, the nearest box above or
below).

Gradient-boosted trees, scored leave-one-domain-out (Andrew: "we are relying on domains now"; the domain is the
form's in runs/benchmark/domains.json, "untagged" when it has none): for each domain, a model trained on the other
domains' boxes screens it, its cut picked on the training domains alone (out-of-fold scores by form, best F1 of kept
real boxes against the key's fields). The control is Jev's score alone, its cut picked the same way. Boxes under the
cut are dropped from the light predictions into <out>/screen_model and <out>/screen_jev, for benchmark_score.

2026-11-04, tuning set as rebuilt 12:21 that day (925 pages, 291 forms; 31,289 light boxes, 25,982 real): fields
found F1 84.8 -> 87.3 (P 81.2 -> 88.0, R 88.7 -> 86.6); Jev alone 84.7. Gain in 15 of 17 domains (finance and courts
+4.0, health and insurance +3.1, tax 80.3 -> 82.1, immigration 94.7 -> 96.6); employment -0.8, transport -0.2. The
same day on the previous build (899 pages): 84.8 -> 87.1. After Jev the model leans on shape, same-size neighbours,
the gap to the words on the left, overlap with another box and the holding cell; without the in-box text features it
ranks the held-out domains about as well. Not yet checked on the benchmark key or the CommonForms sample.

Needs scikit-learn and numpy (not petey dependencies; the tests cover the features without them):

    PYTHONPATH=. <python with scikit-learn> eval/field_screen.py [--key DIR --pred DIR --out DIR]
    PYTHONPATH=. venv/bin/python eval/benchmark_score.py runs/benchmark/screen/screen_model --key runs/benchmark/dev_key
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petey_dataset.benchmark.score import IOU, match  # noqa: E402

from petey.paths import RUNS  # noqa: E402

KEY = RUNS / "benchmark" / "dev_key"
PRED = RUNS / "benchmark" / "dev_predictions"
DOMAINS = RUNS / "benchmark" / "domains.json"
OUT = RUNS / "benchmark" / "screen"
CAP = 200.0          # pt: a gap to the nearest words past this is "none"
FOLDS = 4            # inner folds (by form) for picking a held-out domain's cut


def segs(page) -> tuple[list, list, list]:
    """The page's drawn rules and boxes: horizontal [(x0, x1, y)], vertical [(x, y0, y1)], rects [Rect]."""
    hs, vs, rs = [], [], []
    for d in page.get_drawings():
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.y - b.y) < 1.0 and abs(a.x - b.x) > 3:
                    hs.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2))
                elif abs(a.x - b.x) < 1.0 and abs(a.y - b.y) > 3:
                    vs.append(((a.x + b.x) / 2, min(a.y, b.y), max(a.y, b.y)))
            elif it[0] == "re":
                r = it[1]
                if r.height < 2.0 and r.width > 3:           # a thin filled rect is a rule
                    hs.append((r.x0, r.x1, (r.y0 + r.y1) / 2))
                elif r.width < 2.0 and r.height > 3:
                    vs.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
                elif r.width > 3 and r.height > 3:
                    rs.append(pymupdf.Rect(r))
                    hs += [(r.x0, r.x1, r.y0), (r.x0, r.x1, r.y1)]
                    vs += [(r.x0, r.y0, r.y1), (r.x1, r.y0, r.y1)]
    return hs, vs, rs


def _classes(t: str) -> tuple[float, float, float]:
    """Shares of digits, letters and other printed characters."""
    n = max(1, len(t))
    return (sum(c.isdigit() for c in t) / n, sum(c.isalpha() for c in t) / n,
            sum((not c.isalnum()) and not c.isspace() for c in t) / n)


def _iou(a, b) -> float:
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def features(r, kind: str, jev, words: list, drawn: tuple, others: list, size: tuple) -> dict[str, float]:
    """One box's features. `words` are the page's (x0, y0, x1, y1, text), `drawn` is `segs`, `others` every box's rect
    on the page (this one included), `size` the page's (width, height) in points."""
    hs, vs, rs = drawn
    W, H = size
    x0, y0, x1, y1 = r
    w, h = x1 - x0, y1 - y0
    f = {"w": w, "h": h, "log_area": math.log(max(1, w * h)), "aspect": w / max(1, h), "x0": x0 / W, "y0": y0 / H,
         "x1": x1 / W, "choice": float(kind == "choice"), "jev": jev if jev is not None else -1}
    inside = [wd for wd in words if x0 - 1 <= (wd[0] + wd[2]) / 2 <= x1 + 1 and y0 - 1 <= (wd[1] + wd[3]) / 2 <= y1 + 1]
    t = "".join(wd[4] for wd in inside)
    d, a, p = _classes(t)
    f.update({"in_chars": len(t), "in_words": len(inside), "in_digit": d, "in_alpha": a, "in_punct": p,
              "in_cover": sum((wd[2] - wd[0]) * (wd[3] - wd[1]) for wd in inside) / max(1, w * h)})

    def on_row(wd):
        return min(y1, wd[3]) - max(y0, wd[1]) > 0.3 * min(h, wd[3] - wd[1])

    def on_col(wd):
        return min(x1, wd[2]) - max(x0, wd[0]) > 0
    around = {"left": [(x0 - wd[2], wd) for wd in words if wd[2] <= x0 + 1 and on_row(wd)],
              "right": [(wd[0] - x1, wd) for wd in words if wd[0] >= x1 - 1 and on_row(wd)],
              "above": [(y0 - wd[3], wd) for wd in words if wd[3] <= y0 + 1 and on_col(wd)],
              "below": [(wd[1] - y1, wd) for wd in words if wd[1] >= y1 - 1 and on_col(wd)]}
    for side, near in around.items():
        g, wd = min(near, key=lambda t: t[0]) if near else (CAP, None)
        f[f"{side}_gap"] = min(CAP, max(0.0, g))
        f[f"{side}_len"] = len(wd[4]) if wd else 0
        f[f"{side}_digit"] = _classes(wd[4])[0] if wd else 0
        f[f"{side}_colon"] = float(bool(wd) and wd[4].endswith(":"))

    def along(yy):
        return min(1.0, sum(max(0, min(x1, s[1]) - max(x0, s[0])) for s in hs if abs(s[2] - yy) <= 3) / max(1, w))

    def edge(xx):
        return float(any(abs(s[0] - xx) <= 3 and s[1] <= y0 + h * 0.3 and s[2] >= y1 - h * 0.3 for s in vs))
    f.update({"rule_bottom": along(y1), "rule_top": along(y0), "rule_left": edge(x0), "rule_right": edge(x1),
              "h_inside": float(sum(1 for s in hs if y0 + 2 < s[2] < y1 - 2 and min(x1, s[1]) - max(x0, s[0]) > 0.5 * w)),
              "v_inside": float(sum(1 for s in vs if x0 + 2 < s[0] < x1 - 2 and min(y1, s[2]) - max(y0, s[1]) > 0.5 * h))})
    cells = [c for c in rs if c.x0 <= x0 + 2 and c.y0 <= y0 + 2 and c.x1 >= x1 - 2 and c.y1 >= y1 - 2]
    c = min(cells, key=lambda c: c.get_area()) if cells else None
    f["cell_w_ratio"] = c.width / max(1, w) if c else 0
    f["cell_h_ratio"] = c.height / max(1, h) if c else 0
    oth = [o for o in others if list(o) != list(r)]
    f["same_row"] = float(sum(1 for o in oth if abs((o[1] + o[3]) / 2 - (y0 + y1) / 2) < 3))
    f["same_size"] = float(sum(1 for o in oth if abs((o[2] - o[0]) - w) < 1.5 and abs((o[3] - o[1]) - h) < 1.5))
    f["same_col"] = float(sum(1 for o in oth if abs(o[0] - x0) < 2 and abs(o[2] - x1) < 2))
    f["max_iou"] = max((_iou(r, o) for o in oth), default=0)
    f["v_gap"] = min([min(abs(o[1] - y1), abs(y0 - o[3])) for o in oth if min(x1, o[2]) - max(x0, o[0]) > 0] or [CAP])
    f["page_boxes"] = float(len(others))
    f["page_words"] = float(len(words))
    return f


def jev_scores(bp: dict) -> dict[str, float]:
    """{prediction id: Jev's is-field score} from a kept light blueprint (ids as `benchmark_light.to_prediction`'s)."""
    out = {}
    for n, s in (bp.get("fields") or {}).items():
        j = (s.get("x_petey_geometry") or {}).get("jev_is_field")
        if s.get("widgets"):
            for k, v in zip(s["widgets"], j if isinstance(j, list) else [j] * len(s["widgets"])):
                out[f"{n}.{k}"] = v
        else:
            out[n] = j
    return out


def page_rows(key: dict, pred: dict, bp: dict, pdf: Path) -> list[dict]:
    """[{id, y, f}] for one page's light boxes: y 1 when the scorer's match puts the box on a key field."""
    m = match({f["id"]: f["rect"] for f in key["fields"]}, {f["id"]: f["rect"] for f in pred["fields"]}, IOU)
    page = pymupdf.open(pdf)[0]
    words = [w[:5] for w in page.get_text("words")]
    drawn = segs(page)
    rects = [f["rect"] for f in pred["fields"]]
    jev = jev_scores(bp)
    return [{"id": f["id"], "y": int(f["id"] in m),
             "f": features(f["rect"], f["kind"], jev.get(f["id"]), words, drawn, rects,
                           (page.rect.width, page.rect.height))} for f in pred["fields"]]


def best_cut(p, real, key_total: int) -> float:
    """The cut on scores `p` keeping the best F1 of kept real boxes against `key_total` key fields."""
    best = (-1.0, 0.0)
    for i in range(48):
        c = i * 0.02
        kept = [r for s, r in zip(p, real) if s >= c]
        tp = sum(kept)
        P, R = tp / max(1, len(kept)), tp / max(1, key_total)
        f1 = 2 * P * R / (P + R) if P + R else 0.0
        if f1 > best[0]:
            best = (f1, c)
    return best[1]


def domain_of(form: str, domains: dict) -> str:
    return (domains.get(form) or {}).get("domain") or "untagged"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--key", type=Path, default=KEY)
    ap.add_argument("--pred", type=Path, default=PRED, help="the light run's predictions (light/, light_bp/)")
    ap.add_argument("--domains", type=Path, default=DOMAINS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    domains = json.loads(args.domains.read_text())
    index = json.loads((args.key / "index.json").read_text())
    rows = []
    for x in index:
        pid = x["page_id"]
        pf = args.pred / "light" / f"{pid}.json"
        if not pf.exists():
            continue
        form = pid.rsplit("__p", 1)[0]
        for r in page_rows(json.loads((args.key / f"{pid}.json").read_text()), json.loads(pf.read_text()),
                           json.loads((args.pred / "light_bp" / f"{pid}.json").read_text()),
                           args.key / "pages" / f"{pid}.pdf"):
            rows.append(r | {"page": pid, "form": form, "domain": domain_of(form, domains)})
    print(f"{len(rows)} boxes, {sum(r['y'] for r in rows)} real", flush=True)
    names = sorted(rows[0]["f"])
    X = np.array([[r["f"][k] for k in names] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows])
    dom = np.array([r["domain"] for r in rows])
    forms = np.array([r["form"] for r in rows])
    pages = np.array([r["page"] for r in rows])
    key_fields = {x["page_id"]: x["fields"] for x in index}
    jev = X[:, names.index("jev")]

    def model():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=0)
    keep = {"screen_model": np.ones(len(rows), bool), "screen_jev": np.ones(len(rows), bool)}
    for d in sorted(set(dom)):
        te, tr = dom == d, dom != d
        total = sum(key_fields[p] for p in set(pages[tr]))
        oof = np.zeros(tr.sum())
        for a, b in GroupKFold(FOLDS).split(X[tr], y[tr], forms[tr]):
            oof[b] = model().fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])[:, 1]
        cut = best_cut(oof, y[tr], total)
        keep["screen_model"][te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] >= cut
        jcut = best_cut(jev[tr], y[tr], total)
        keep["screen_jev"][te] = jev[te] >= jcut
        print(f"  {d:30} boxes {te.sum():6}  cut {cut:.2f} drops {(~keep['screen_model'][te]).sum():5} "
              f"({(~keep['screen_model'][te] & (y[te] == 1)).sum()} real)   Jev cut {jcut:.2f} drops "
              f"{(~keep['screen_jev'][te]).sum()}", flush=True)
    for arm, k in keep.items():
        drop = collections.defaultdict(set)
        for r, kk in zip(rows, k):
            if not kk:
                drop[r["page"]].add(r["id"])
        d = args.out / arm
        d.mkdir(parents=True, exist_ok=True)
        for f in (args.pred / "light").glob("*.json"):
            p = json.loads(f.read_text())
            p["fields"] = [x for x in p["fields"] if x["id"] not in drop[f.stem]]
            kept = {x["id"] for x in p["fields"]}
            p["groups"] = [g for g in ([i for i in g if i in kept] for g in p["groups"]) if len(g) >= 2]
            (d / f.name).write_text(json.dumps(p))
    print(f"dropped boxes left out of {args.out}/screen_model and screen_jev")
    return 0


if __name__ == "__main__":
    sys.exit(main())
