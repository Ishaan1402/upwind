import asyncio
import json

from backend.bench import confirm, reviewer_check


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


def test_results_caps_and_scores_are_isolated_per_set(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reviewer_check, "OUT", tmp_path)
    v1_item = dict(item="c1:clean:a", case="c1", kind="clean", text="Clean.", unsupported=False)
    v2_item = dict(item="c1:wind_direction:b", case="c1", kind="wind_direction", text="Wrong.", unsupported=True)
    (tmp_path / "items.json").write_text(json.dumps([v1_item]))
    (tmp_path / "items-v2.json").write_text(json.dumps([v2_item]))

    rows = [dict(id="c1", inputs=dict(location={"name": "Test"}, observation={"aqi": 80}, signals=[]))]
    monkeypatch.setattr(reviewer_check, "read_jsonl", lambda path: rows if str(path).endswith(".gz") else (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    ))

    async def fake_ask(name, prompt, request):
        if "Wrong." in request:
            return '{"label": "U", "issues": ["direction_distance"], "useful": false}', 1000, 1000
        return '{"label": "S", "issues": [], "useful": true}', 1000, 1000

    monkeypatch.setattr(confirm, "ask", fake_ask)

    # Run v1, then seed v1 as over cap to verify v2 has its own file and cap.
    asyncio.run(reviewer_check.run("gpt-oss-120b", cap_usd=0.05, concurrency=1, folder=tmp_path,
                                   items_file="items.json", set_name="v1"))
    v1_path = tmp_path / "gpt-oss-120b-v1.jsonl"
    v2_path = tmp_path / "gpt-oss-120b-v2.jsonl"
    assert v1_path.exists() and not v2_path.exists()

    # Over-fund v1 cost record so v1 cap is exhausted.
    v1_row = json.loads(v1_path.read_text().strip())
    v1_row["cost_usd"] = 0.05
    v1_path.write_text(json.dumps(v1_row) + "\n")

    asyncio.run(reviewer_check.run("gpt-oss-120b", cap_usd=0.05, concurrency=1, folder=tmp_path,
                                   items_file="items-v2.json", set_name="v2"))
    assert v2_path.exists()

    s1 = reviewer_check.score("gpt-oss-120b", items_file="items.json", set_name="v1")
    s2 = reviewer_check.score("gpt-oss-120b", items_file="items-v2.json", set_name="v2")
    assert s1["clean_passed"] == dict(k=1, n=1)
    assert s1["cost_usd"] == 0.05
    assert s2["planted_caught"] == dict(k=1, n=1)
    assert s2["cost_usd"] < 0.01

    capsys.readouterr()
    reviewer_check.main(["score", "--reviewer", "gpt-oss-120b", "--set", "v2"])
    scored = json.loads(capsys.readouterr().out)
    assert scored["planted_caught"] == dict(k=1, n=1)
    assert scored["cost_usd"] == s2["cost_usd"]
