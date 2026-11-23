"""acquisition/add_signature_fields.py names the nov3 forms by their section (2026-11-04)."""


def test_signature_sweep_names_nov3_forms():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acquisition"))
    import add_signature_fields as A
    assert A.review_id(Path("runs/nov3/blueprints/pb_0123456789ab.bpt")) == "nov3__pb_0123456789ab"


def test_signature_sweep_names_id_named_files():
    # every blueprint in one folder, named by its review id (2026-11-22)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acquisition"))
    import add_signature_fields as A
    assert A.review_id(Path("blueprints/nov3__pb_0123456789ab.bpt")) == "nov3__pb_0123456789ab"
