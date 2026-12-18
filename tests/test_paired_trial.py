"""Offline checks. Never call a provider in CI."""

import asyncio
import json
import shutil

import pytest

from backend.bench import judges, trial, trial_report
from backend.bench.cases import DATA, read_jsonl, write_jsonl
from backend.bench.control_gate import compare_controls
from backend.bench.provenance import wrong_source
from backend.llm_judge import JudgeResult

FOLDER = DATA / "trial-20261218"


def test_published_trial_replays():
    result = trial_report.snapshot()
    assert result == json.loads(
        (DATA.parents[1] / "evidence_assets/trial.json").read_text()
    )
    assert (
        result["lock"]
        == "45d572b0827b1fa8e673dfe1dbeb18c02e3e0212e9aafdc213b3fce695616a16"
    )
    assert (
        trial.digest(read_jsonl(FOLDER / "controls.jsonl"))
        == "bd804e848739917f1e8e9e5aa4050fb87e3711f08243383056398f011462f08a"
    )
    passed = result["groups"]["all"]["passed"]
    assert (passed["before"], passed["after"], passed["gained"], passed["lost"]) == (
        21,
        39,
        22,
        4,
    )
    assert passed["p"] == pytest.approx(0.00053352117538)
    high = result["exploratory_aqi"]["101+"]
    assert (high["before"], high["after"], high["n"]) == (16, 21, 30)
    assert result["eligible"] == result["judged"] == 102
    v = result["controls"]["judge"]
    assert (v["tp"], v["fp"], v["tn"], v["fn"], v["unavailable"], v["both"]["k"]) == (
        73,
        1,
        71,
        0,
        5,
        69,
    )


def test_review_and_input_integrity(tmp_path):
    shutil.copytree(FOLDER, tmp_path, dirs_exist_ok=True)
    trial.blind(tmp_path)
    pairs = read_jsonl(tmp_path / "review.jsonl")
    assert all(set(opt) == {"blind", "text"} for p in pairs for opt in p["options"])
    labels = read_jsonl(tmp_path / "labels.jsonl")
    write_jsonl(tmp_path / "labels.jsonl", labels[:-1])
    with pytest.raises(ValueError, match="every answer"):
        trial_report.report(tmp_path)
    write_jsonl(tmp_path / "labels.jsonl", labels + labels[:1])
    with pytest.raises(ValueError, match="duplicate"):
        trial_report.report(tmp_path)
    labels[0]["hash"] = "stale"
    write_jsonl(tmp_path / "labels.jsonl", labels)
    with pytest.raises(ValueError, match="stale labels"):
        trial_report.report(tmp_path)
    rows, _ = trial.load(tmp_path)
    rows[0]["packet"]["observation"]["aqi"] += 1
    write_jsonl(tmp_path / "packets.jsonl.gz", rows)
    with pytest.raises(ValueError, match="changed cases"):
        trial.load(tmp_path)


def test_no_paid_run_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(trial.llm, "DEEPSEEK_API_KEY", "unused")
    folder = tmp_path / "new"
    trial.freeze(folder, [FOLDER / "packets.jsonl.gz"])
    with pytest.raises(ValueError, match="cap"):
        asyncio.run(trial.run(folder, "generate", 0, 2))


def test_heldout_source_regression_blocks_comparison():
    result = trial.compare(FOLDER)
    row = next(r for r in result["rows"] if r["metric"] == "AirNow labeled modeled")
    assert result["regressed"] and row["regression"] and len(row["new"]) == 8
    assert row["base"] == 0
    packet = {"observation": {"source": "AirNow"}}
    assert not wrong_source(packet, "The modeled atmospheric column is clear.")
    assert not wrong_source(
        packet, "That is a real surface reading, not a modeled one."
    )
    assert not wrong_source(
        {"observation": {"source": "Open-Meteo"}}, "That's a modeled reading."
    )


def test_control_gate_rejects_wrong_panel_or_quality_drop():
    items = read_jsonl(FOLDER / "controls.jsonl")
    args = ("deepseek-v4-flash", "88397656250f")
    result = {"control_ids": [i["id"] for i in items], "control_errors": []}
    assert not any(r["regression"] for r in compare_controls(result, *args))
    result["control_errors"] = [i["id"] for i in items if i["label"] == "supported"]
    assert compare_controls(result, *args)[0]["regression"]
    result["control_ids"].pop()
    with pytest.raises(ValueError, match="panel"):
        compare_controls(result, *args)


@pytest.mark.parametrize("recover,expected", [(True, 2), (False, 1)])
def test_only_retry_unavailable_judgments(monkeypatch, tmp_path, recover, expected):
    from backend import llm_judge

    calls = []

    async def fake(packet, text):
        calls.append(text)
        if len(calls) == 1:
            return JudgeResult(
                "unknown", reasoning="Judge unavailable: JSONDecodeError"
            )
        return JudgeResult("fail", grounded=False)

    monkeypatch.setattr(llm_judge, "judge_narrative", fake)
    out = tmp_path / "verdicts.jsonl"
    for _ in range(2):
        asyncio.run(
            judges.run_judge(
                "deepseek-v4-flash",
                [{"id": "trial", "case": "1", "text": "claim"}],
                {"1": {}},
                out,
                pause_s=0,
                recover=recover,
            )
        )
    assert len(calls) == expected
    (row,) = read_jsonl(out)
    assert row["grounded"] is (False if recover else None)
    assert row["retry_reasons"] == (["parse"] if recover else [])


def test_wind_and_fire_bearings_are_separate():
    from backend.bench.wind import check

    packet = {
        "signals": [
            {"id": "wind", "status": "present", "direction_deg": 246},
            {"id": "fire", "bearing": "N"},
        ]
    }
    assert not check("Wind from the west-southwest.", packet)
    assert check("Wind from the north.", packet)[0]["claim"] == "north"
    assert (
        check("Wind from the west-southwest. A fire lies east.", packet)[0]["claim"]
        == "east"
    )
    packet["signals"][0]["direction_deg"] = 359
    assert not check("10 mph from the north.", packet)
    assert check("10 mph from the south.", packet)
