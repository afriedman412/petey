"""The petey package never imports the web app (`petey_review`, its own repo since 2026-11-05): the app imports the
package wholesale, nothing comes back."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(p: Path):
    for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_the_package_never_imports_the_app():
    crossings = [(str(p.relative_to(ROOT)), m) for d in ("petey", "step2flat", "eval")
                 for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts
                 for m in _imports(p) if m == "petey_review" or m.startswith("petey_review.")]
    assert crossings == [("eval/grid_equiv_eval.py", "petey_review")]      # the one old eval that drives the page's State
