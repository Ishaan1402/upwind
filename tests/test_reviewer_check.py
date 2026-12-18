from backend.bench import reviewer_check


def test_items_have_one_planted_error_per_case(tmp_path, monkeypatch):
    monkeypatch.setattr(reviewer_check, "OUT", tmp_path)
    items = reviewer_check.build()
    clean = {x["case"]: x for x in items if x["kind"] == "clean"}
    planted = [x for x in items if x.get("unsupported")]
    assert len(clean) == len(planted) == reviewer_check.CASES
    assert sum(x["kind"] == "empty" for x in items) == reviewer_check.USELESS
    for x in planted:
        assert x["text"] != clean[x["case"]]["text"]
    assert not any("explanation in the evidence" in x["text"] for x in items)
    assert items == reviewer_check.build()
