"""Unit tests for backend.bench.weekly (zero network, zero model calls)."""

import json
from pathlib import Path

import pytest

from backend.bench import weekly


def _verdicts(n=30, u_indices=(), useful_false=()):
    rows = []
    for i in range(n):
        rows.append(
            {
                "case": f"c{i:02d}",
                "label": "U" if i in u_indices else "S",
                "issues": [{"type": "altitude", "quote": "q", "why": "w"}] if i in u_indices else [],
                "useful": i not in useful_false,
                "error": None,
            }
        )
    return rows


def _drafts(n=30):
    return [{"case": f"c{i:02d}", "draft": f"Draft {i}", "fallback": False} for i in range(n)]


def test_weekly_compare_first_run_records_baseline():
    res = weekly.compare_weekly(_verdicts(30, u_indices=(0, 1)), _drafts(30), None)
    assert res["status"] == "baseline_recorded"
    assert res["regressed"] is False
    assert res["previous"] is None
    assert res["current"]["n"] == 30
    assert res["current"]["unsupported"]["k"] == 2


def test_weekly_compare_requires_all_30_graded():
    with pytest.raises(ValueError, match="all 30"):
        weekly.compare_weekly(_verdicts(29), _drafts(30), None)


def test_weekly_compare_flags_significant_regression_and_passes_stable():
    prev = _verdicts(30, u_indices=())
    stable = _verdicts(30, u_indices=(0,))
    ok = weekly.compare_weekly(stable, _drafts(30), prev)
    assert ok["status"] == "passed"
    assert ok["regressed"] is False

    worse = _verdicts(30, u_indices=tuple(range(8)))
    bad = weekly.compare_weekly(worse, _drafts(30), prev)
    assert bad["status"] == "regressed"
    assert bad["regressed"] is True
    assert bad["paired"]["unsupported"]["regressed"] is True


def test_weekly_compare_cli_records_baseline(tmp_path: Path):
    cur = tmp_path / "cur.jsonl"
    dr = tmp_path / "drafts.jsonl"
    out = tmp_path / "summary.json"
    cur.write_text("\n".join(json.dumps(r) for r in _verdicts(30)) + "\n")
    dr.write_text("\n".join(json.dumps(r) for r in _drafts(30)) + "\n")
    with pytest.raises(FileNotFoundError):
        weekly.main(["compare", "--current", str(cur), "--drafts", str(dr), "--previous", str(tmp_path / "missing.jsonl"), "--out", str(out)])
    rc = weekly.main(["compare", "--current", str(cur), "--drafts", str(dr), "--allow-baseline", "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text())["status"] == "baseline_recorded"


def test_weekly_grades_served_answer_after_claim_gate(tmp_path: Path):
    import asyncio
    from backend.bench.cases import read_jsonl

    cases = [
        {
            "id": "c00",
            "packet": {
                "location": {"name": "Bend, OR"},
                "observation": {"aqi": 130, "category": "Unhealthy for Sensitive Groups", "primary_pollutant": "PM2.5", "source": "AirNow"},
                "signals": [],
                "hypotheses": [],
                "open_questions": [],
            },
        }
    ]
    bad = "Smoke is staying high above the ground, so the air here is fine."
    seen = []

    async def fake_write(c):
        return bad, False, 1200, 120

    async def fake_grade(prompt, request, api_key):
        seen.append(json.loads(request)["answer"])
        return json.dumps({"label": "S", "issues": [], "useful": True}), 800, 100

    stats = asyncio.run(
        weekly.run_weekly(
            cases, tmp_path / "d.jsonl", tmp_path / "v.jsonl",
            limit=1, concurrency=1, cap_usd=0.05,
            write_fn=fake_write, grade_fn=fake_grade,
        )
    )
    assert stats["write"]["gated"] == 1
    assert seen[0] != bad
    row = read_jsonl(tmp_path / "d.jsonl")[0]
    assert row["raw"] == bad and row["served"] == seen[0] and "altitude" in row["gate"]
    assert row["fallback"] is True and row["writer_fallback"] is False


def test_weekly_30_realistic_cases_fit_under_cap_with_real_usage(tmp_path: Path):
    import asyncio
    from backend.bench.cases import load_cases
    from backend.llm import SYSTEM_PROMPT, text_evidence

    cases = load_cases(Path("backend/bench/data/live-20261218.jsonl.gz"))[:30]
    assert len(cases) == 30
    prompt = weekly.REVIEWER_PROMPT_PATH.read_text(encoding="utf-8")

    async def fake_write(c):
        pt = SYSTEM_PROMPT + json.dumps(text_evidence(c["packet"]), ensure_ascii=False)
        return "Measured AirNow AQI reading.", False, round(len(pt) / 4), 140

    async def fake_grade(sys_prompt, request, api_key):
        return json.dumps({"label": "S", "issues": [], "useful": True}), round((len(sys_prompt) + len(request)) / 4), 500

    stats = asyncio.run(
        weekly.run_weekly(
            cases, tmp_path / "d.jsonl", tmp_path / "v.jsonl",
            limit=30, concurrency=1, cap_usd=weekly.WEEKLY_CAP_USD,
            write_fn=fake_write, grade_fn=fake_grade,
        )
    )
    assert stats["write"]["written"] == 30
    assert stats["write"]["skipped_cap"] == 0
    assert stats["grade"]["graded"] == 30
    assert stats["grade"]["skipped_cap"] == 0
    assert stats["spent_usd"] < weekly.WEEKLY_CAP_USD


def test_weekly_grade_uses_reviewer_txt_parse_review_and_medium_reasoning(tmp_path: Path):
    import asyncio
    from backend.bench.cases import read_jsonl

    assert weekly.GRADER_MODEL == "openai/gpt-oss-120b"
    assert weekly.GRADER_BASE_URL == "https://openrouter.ai/api/v1"
    assert weekly.GRADER_MAX_TOKENS == 3000
    assert weekly.GRADER_EXTRA_BODY == {"reasoning": {"effort": "medium", "exclude": True}}

    seen = []

    async def fake_call(prompt, request, api_key):
        seen.append((prompt, json.loads(request)))
        # Verify confirm.parse_review unwraps {"final": {...}}.
        return json.dumps({"final": {"label": "S", "issues": [], "useful": True}}), 800, 120

    packets = {"c00": {"location": {"name": "Bend, OR"}, "observation": {"aqi": 110, "source": "AirNow"}, "signals": []}}
    drafts = [{"case": "c00", "draft": "Measured AirNow AQI 110.", "fallback": False}]
    out = tmp_path / "v.jsonl"
    stats = asyncio.run(weekly.grade_weekly(drafts, packets, out, call_fn=fake_call))
    assert stats["graded"] == 1 and stats["errors"] == 0 and stats["skipped_cap"] == 0
    expected_prompt = (Path("backend/bench/reviewer.txt")).read_text(encoding="utf-8")
    assert seen[0][0] == expected_prompt
    assert "answer" in seen[0][1] and "evidence" in seen[0][1]
    rows = read_jsonl(out)
    assert rows[0]["label"] == "S" and rows[0]["useful"] is True


def test_weekly_cap_counts_failed_calls_at_max_tokens_and_stops_with_concurrency_margin(tmp_path: Path):
    import asyncio
    from backend.bench.cases import read_jsonl

    packets = {
        f"c{i:02d}": {"location": {"name": "Bend, OR"}, "observation": {"aqi": 110, "source": "AirNow"}, "signals": []}
        for i in range(10)
    }
    drafts = [{"case": f"c{i:02d}", "draft": "Measured AirNow AQI 110.", "fallback": False} for i in range(10)]
    out = tmp_path / "fail_cap.jsonl"

    async def always_boom(prompt, request, api_key):
        raise RuntimeError("boom")

    # With cap=0.006, concurrency=2, each worst-case call is ~$0.00195 -> margin is ~$0.0039,
    # so stop triggers as soon as spent >= $0.0021 (after 2 failed calls charged at max_tokens cost).
    stats = asyncio.run(
        weekly.grade_weekly(drafts, packets, out, concurrency=2, cap_usd=0.006, call_fn=always_boom)
    )
    assert stats["errors"] >= 1
    assert stats["skipped_cap"] >= 1
    assert stats["spent_usd"] <= 0.006
    rows = read_jsonl(out)
    assert all(r["cost_usd"] > 0.0015 for r in rows)


def test_weekly_run_shares_single_cap_across_rewrites_and_grading(tmp_path: Path):
    import asyncio

    cases = [
        {
            "id": f"c{i:02d}",
            "packet": {
                "location": {"name": "Bend, OR"},
                "observation": {"aqi": 110, "source": "AirNow"},
                "signals": [],
                "hypotheses": [],
                "open_questions": [],
            },
        }
        for i in range(20)
    ]

    async def fake_write(c):
        return "Measured AirNow AQI 110.", False

    async def fake_grade(prompt, request, api_key):
        return json.dumps({"label": "S", "issues": [], "useful": True}), 500, 100

    # Small shared cap forces rewrites + grading together to halt before exceeding $0.01.
    stats = asyncio.run(
        weekly.run_weekly(
            cases, tmp_path / "d.jsonl", tmp_path / "v.jsonl",
            limit=20, concurrency=1, cap_usd=0.01,
            write_fn=fake_write, grade_fn=fake_grade,
        )
    )
    assert stats["spent_usd"] <= 0.01
    assert stats["write"]["skipped_cap"] > 0 or stats["grade"]["skipped_cap"] > 0
