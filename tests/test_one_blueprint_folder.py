"""Every blueprint in the dataset's one folder, named by its review id (2026-11-22): the page check's records keep
the names they had when each section had its own folder, the library reader takes lib__ files only, and the
test forms find their library blueprints."""
from petey.validate import page_check as PC


def test_page_check_record_names_unchanged(tmp_path, monkeypatch):
    import petey_dataset
    monkeypatch.setattr(petey_dataset, "BLUEPRINTS", tmp_path)
    monkeypatch.setattr(PC, "OUT", tmp_path / "page_check")
    p = tmp_path / "lib__fw9.bpt"
    p.write_text("fields: {}\n")
    assert PC.record_path(p, {}).name.startswith("lib__fw9__")
    outside = tmp_path / "elsewhere" / "fw9.bpt"
    outside.parent.mkdir()
    outside.write_text("fields: {}\n")
    name = PC.record_path(outside, {}).name
    assert name.startswith("fw9__") and not name.startswith("lib__")


def test_test_forms_use_the_library_files():
    from petey.validate.test_forms import TEST_FORMS
    fw9 = next(f for f in TEST_FORMS if f.stem == "fw9")
    assert fw9.blueprint().name == "lib__fw9.bpt" and fw9.in_library
