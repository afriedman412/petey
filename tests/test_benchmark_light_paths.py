"""The light path's benchmark runner reads the dataset's key and writes beside the dataset's other predictions (its
defaults pointed at runs/ beside this repo, empty since the 2026-11-05 split)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

import petey_dataset  # noqa: E402

import benchmark_light as L  # noqa: E402


def test_defaults_are_the_datasets():
    assert L.KEY == petey_dataset.KEY
    assert L.OUT == petey_dataset.BENCHMARK / "predictions"
    assert not str(L.KEY).startswith(str(ROOT / "runs"))
