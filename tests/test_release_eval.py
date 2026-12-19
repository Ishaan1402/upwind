import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend import release_eval as gate
from backend.routers import why


def test_rotation():
    assert len({r["id"] for day in range(6) for r in gate.select_pairs(day)}) == 72


def verdict(ok):
    return {"verdict": "fail", "grounded": ok, "judge_model": gate.DEFAULT_JUDGE_MODEL}


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "ungrounded",
        "unavailable",
        "fallback",
        "bad_controls",
        "missing_control",
        "mixed",
        "empty",
    ],
)
def test_gate_blocks_failed_and_incomplete_runs(fault):
    pairs = gate.select_pairs(0)
    controls = [
        {"id": r["id"], "verdict": verdict(r["expected"] == "pass")} for r in pairs
    ]
    rows = [
        {
            "scenario": name,
            "narrative": "candidate",
            "verdict": verdict(True),
            "fallback": False,
        }
        for name in gate.SCENARIOS
    ]
    assert gate.evaluate(rows, controls, pairs)["passed"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "ungrounded":
        rows[0]["verdict"] = rows[1]["verdict"] = verdict(False)
    elif fault == "fallback":
        rows[0]["fallback"] = True
    elif fault == "unavailable":
        rows[0]["verdict"] = verdict(None)
    elif fault == "bad_controls":
        for i in (0, 2):
            controls[i]["verdict"]["grounded"] = not controls[i]["verdict"]["grounded"]
    elif fault == "mixed":
        controls[0]["verdict"]["judge_model"] = "different"
    elif fault == "missing_control":
        controls.pop()
    else:
        rows[0]["narrative"] = " "
    assert not gate.evaluate(rows, controls, pairs)["passed"]


def test_ssh_needs_live_gate_and_exact_commit():
    base = Path(__file__).resolve().parents[1] / ".github/workflows"
    deploy = (base / "deploy.yml").read_text()
    evaluation = (base / "eval.yml").read_text()
    assert (
        "python -m backend.release_eval" in evaluation and "git pull" not in evaluation
    )
    checks, ssh = deploy.split("\n  deploy:\n")
    assert (
        "python -m backend.release_eval" in checks and "continue-on-error" not in checks
    )
    assert "needs: [tests, offline, quality, benchmark]" in ssh and "if: always()" not in ssh
    assert checks.count("needs: [tests, offline]") == 2
    assert "needs: [offline, quality, benchmark]" in checks
    assert "needs.offline.result == 'success'" in checks
    assert "Exact offline score match OK" in checks
    assert "python -m backend.bench.confirm replay --trial 2" in checks
    assert "python -m backend.bench compare" in checks
    assert (
        "revision='${{ github.sha }}'" in ssh
        and 'git merge --ff-only "$revision"' in ssh
    )


@pytest.mark.parametrize("partial", [True, False])
def test_broken_model_output_replaced_not_cached(monkeypatch, partial):
    async def evidence(*args):
        yield "signals", []

    async def generate(*args, stream_meta):
        if partial:
            yield "unfinished"
            stream_meta.fell_back = True

    cache, background, record = Mock(), Mock(), Mock()
    for name, fn in dict(
        iter_evidence_signals=evidence,
        get_cached_narrative=lambda *a, **kw: None,
        generate_narrative_briefing_stream=generate,
        set_cached_narrative=cache,
        _schedule_background=background,
        record_why=record,
        record_signal_events=Mock(),
        ENFORCE_OBSERVATION_TOKENS=False,
    ).items():
        monkeypatch.setattr(why, name, fn)

    async def collect():
        response = await why.stream_why_explanation(
            lat=35,
            lon=-78,
            zip_code="27601",
            city="Raleigh",
            state="NC",
            name="Raleigh",
            country_code="US",
            aqi=32,
            primary_pollutant="PM2.5",
            category="Good",
        )
        assert response.headers["x-accel-buffering"] == "no"
        return [s async for s in response.body_iterator]

    events = asyncio.run(collect())
    final = json.loads(events[-1].split("data: ")[1])
    assert final["fallback_used"] and "unfinished" not in final["narrative"]
    assert record.call_args.kwargs["fallback_used"]
    assert (
        record.call_args.kwargs["completion_ms"]
        >= record.call_args.kwargs["first_text_ms"]
    )
    cache.assert_not_called()
    background.assert_not_called()


def test_prevents_partial_generation_being_marked_success(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from backend import llm
    import openai

    async def chunks():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="cut off"), finish_reason="length"
                )
            ]
        )

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.chat.completions.create.return_value = chunks()
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setattr(llm, "DEEPSEEK_API_KEY", "unit-test")
    meta = llm.StreamMeta()

    async def collect():
        return [
            t
            async for t in llm.generate_narrative_briefing_stream(
                {}, {"aqi": 32}, [], [], [], meta
            )
        ]

    assert asyncio.run(collect()) == ["cut off"]
    assert meta.fell_back


def test_claim_audit_cannot_hide_a_contradiction_behind_a_pass():
    from backend.llm_judge import _grounding

    ok = {"claim": "air", "evidence": "AQI 23", "supported": True}
    wrong = {"claim": "all sites", "evidence": "two of three", "supported": False}
    for cases, expected in [
        ([ok], True),
        ([ok, wrong], False),
        ([dict(ok, evidence="missing")], False),
        ([dict(ok, supported="false")], None),
        ([], None),
    ]:
        assert _grounding({"checks": cases, "grounded": True})[0] is expected


def test_quota_retry_never_rejudges_a_failure(monkeypatch):
    from unittest.mock import AsyncMock
    from backend.llm_judge import JudgeResult

    wait = AsyncMock()
    monkeypatch.setattr(gate.asyncio, "sleep", wait)
    fail = JudgeResult("fail", grounded=False)
    call = AsyncMock(side_effect=[JudgeResult("unknown", reasoning="429"), fail, fail])
    monkeypatch.setattr(gate, "judge_narrative", call)
    assert asyncio.run(gate._rate_aware_judge({}, "first")) is fail
    assert asyncio.run(gate._rate_aware_judge({}, "second")) is fail
    assert call.await_count == 3
    wait.assert_awaited_once_with(65)
