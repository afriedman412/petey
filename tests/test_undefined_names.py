"""Every name the package and its eval scripts use is defined (2026-11-06: four were not; one, in the local case
generator, sat inside a try / except and silently dropped every checkbox's on-state since 2026-09-30)."""
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_undefined_names():
    pytest.importorskip("pyflakes")
    r = subprocess.run([sys.executable, "-m", "pyflakes", str(ROOT / "petey"), str(ROOT / "eval")],
                       capture_output=True, text=True)
    assert "undefined name" not in r.stdout, "\n".join(l for l in r.stdout.splitlines() if "undefined name" in l)


def test_the_local_generator_reads_checkbox_on_states(tmp_path):
    from petey.synth.local import widget_limits
    doc = pymupdf.open()
    page = doc.new_page()
    w = pymupdf.Widget()
    w.field_type, w.field_name, w.rect = pymupdf.PDF_WIDGET_TYPE_CHECKBOX, "agree", pymupdf.Rect(50, 50, 62, 62)
    page.add_widget(w)
    doc.save(str(tmp_path / "blank.pdf"))
    lim = widget_limits(tmp_path / "blank.pdf")
    assert lim["agree"]["on_states"], lim         # was always [] (the NameError was swallowed)
