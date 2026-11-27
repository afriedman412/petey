"""Blueprints are read with libyaml (Andrew, 2026-11-19: the fast parser everywhere). The pure-Python parser took
101 s over the 301 blueprints, libyaml 20 s; both build the same data. No fallback to it either (2026-11-27: "it
shouldn't run"): `yaml.CSafeLoader` directly, so a missing libyaml fails at the first read instead of running slow.
petey-dataset and petey-review have the same check."""
import re
import subprocess
from pathlib import Path

import yaml

from petey.extract import load_blueprint

REPO = Path(__file__).resolve().parents[1]
# the pure-Python parser called, passed as the loader, or kept as a fallback for a missing libyaml
SLOW = re.compile(r"yaml\.(safe_load|safe_load_all|full_load|unsafe_load|load_all)\(|yaml\.(SafeLoader|FullLoader|Loader|"
                  r"UnsafeLoader|BaseLoader)\b")

BPT = """\
form_id: sample
source_pdf: blanks/sample.pdf
fields:
  applicant_name:
    type: string
    description: "Name of applicant (print) — café"
    widget: {page: 1, rect: [36.0, 94.0, 453.6, 108.0]}
  date_signed:
    type: date
    x_petey_review: null
    options: ['Yes', 'No', 'N/A', 'Off']
    zip: 01234
    on: yes
"""


def test_libyaml_installed():
    assert hasattr(yaml, "CSafeLoader"), "PyYAML was built without libyaml: every blueprint read falls back to the slow parser"


def test_fast_and_slow_parsers_agree():
    assert yaml.load(BPT, Loader=yaml.CSafeLoader) == yaml.safe_load(BPT)


def test_load_blueprint_uses_libyaml(tmp_path):
    (tmp_path / "s.bpt").write_text(BPT, encoding="utf-8")
    bp = load_blueprint(tmp_path / "s.bpt")
    assert bp == yaml.safe_load(BPT)
    assert bp["fields"]["date_signed"]["options"] == ["Yes", "No", "N/A", "Off"]


def test_no_slow_parser_left():
    files = subprocess.run(["git", "ls-files", "*.py"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    slow = [f for f in files if f != "tests/test_yaml_loader.py"
            and SLOW.search((REPO / f).read_text(encoding="utf-8", errors="replace"))]
    assert not slow, f"use yaml.load(..., Loader=yaml.CSafeLoader): {slow}"
