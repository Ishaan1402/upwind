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
        for i in range(6):  # 4 of 10 grounded is below the calibrated bar of 5
            rows[i]["verdict"] = verdict(False)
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
    assert "cron: '0 11 * * 1-6'" in evaluation
    assert "cron: '0 11 * * 0'" in evaluation
    assert "if: github.ref == 'refs/heads/main' && (github.event_name == 'workflow_dispatch' || github.event.schedule == '0 11 * * 0')" in evaluation
    assert "OPENROUTER_API_KEY" in evaluation
    assert "--limit 30" in evaluation and "--cap-usd" not in evaluation
    assert "backend.bench.weekly run" in evaluation
    assert "python -m backend.bench.confirm replay --trial 2" in evaluation
    assert "qwen/qwen3.8-27b" not in evaluation
    checks, ssh = deploy.split("\n  deploy:\n")
    assert (
        "python -m backend.release_eval" in checks and "continue-on-error" not in checks
    )
    assert "needs: [tests, offline, changes, quality]" in ssh
    # deploy may run with a skipped live gate only when the paths check said it wasn't needed
    assert "needs.tests.result == 'success' && needs.offline.result == 'success'" in ssh
    assert "needs.changes.result == 'success'" in ssh
    assert "needs.quality.result == 'success' || (needs.quality.result == 'skipped' && needs.changes.outputs.live == 'false')" in ssh
    assert "needs: [tests, offline, changes]" in checks and "if: needs.changes.outputs.live == 'true'" in checks
    assert "needs: [offline, quality]" in checks
    assert "needs.offline.result == 'success'" in checks
    assert "OPENROUTER_API_KEY" in checks
    assert "qwen/qwen3.8-27b" not in checks
    assert "\n  benchmark:\n" not in checks
    assert "Exact offline score match OK" in checks
    assert "python -m backend.bench.confirm replay --trial 2" in checks
    assert (
        "revision='${{ github.sha }}'" in ssh
        and 'git merge --ff-only "$revision"' in ssh
    )


@pytest.mark.parametrize("partial", [True, False, "blocked"])
def test_broken_model_output_replaced_not_cached(monkeypatch, partial):
    async def evidence(*args):
        yield "signals", []

    async def generate(*args, stream_meta):
        if partial == "blocked":
            yield "rejected draft"
        elif partial:
            yield "unfinished"
            stream_meta.fell_back = True

    cache, background, record = Mock(), Mock(), Mock()
    for name, fn in dict(
        iter_evidence_signals=evidence,
        blocked_claims=lambda packet, text: ["source"] if text == "rejected draft" else [],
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
    assert all("unfinished" not in event and "rejected draft" not in event for event in events)
    tokens = [json.loads(e.split("data: ")[1])["token"] for e in events if e.startswith("event: llm_token")]
    assert tokens == [final["narrative"]]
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
    wait.assert_awaited_once_with(gate.QUOTA_BACKOFF_S[0])


def test_quota_backoff_is_bounded(monkeypatch):
    from unittest.mock import AsyncMock
    from backend.llm_judge import JudgeResult

    wait = AsyncMock()
    monkeypatch.setattr(gate.asyncio, "sleep", wait)
    quota = JudgeResult("unknown", reasoning="Judge unavailable: RateLimitError 429")
    call = AsyncMock(return_value=quota)
    monkeypatch.setattr(gate, "judge_narrative", call)
    assert asyncio.run(gate._rate_aware_judge({}, "x")) is quota  # still unjudged, so the gate fails
    assert call.await_count == 1 + len(gate.QUOTA_BACKOFF_S)
    assert [c.args[0] for c in wait.await_args_list] == list(gate.QUOTA_BACKOFF_S)
    assert sum(gate.QUOTA_BACKOFF_S) <= 30


def test_generate_with_retry_retries_once_on_provider_error(monkeypatch):
    calls = []

    async def flaky(*args, stream_meta):
        calls.append(1)
        if len(calls) == 1:
            stream_meta.fell_back = True
            yield "fallback text"
        else:
            yield "healthy draft"

    monkeypatch.setattr(gate, "generate_narrative_briefing_stream", flaky)
    text, meta, _ = asyncio.run(
        gate._generate_with_retry({}, {}, [], [], [], pause_s=0)
    )
    assert len(calls) == 2
    assert text == "healthy draft"
    assert not meta.fell_back

    # Two consecutive provider errors still return fallback without a 3rd attempt.
    calls.clear()

    async def always_fail(*args, stream_meta):
        calls.append(1)
        stream_meta.fell_back = True
        yield "fallback"

    monkeypatch.setattr(gate, "generate_narrative_briefing_stream", always_fail)
    text, meta, _ = asyncio.run(
        gate._generate_with_retry({}, {}, [], [], [], pause_s=0)
    )
    assert len(calls) == 2
    assert meta.fell_back


def test_openrouter_judge_arm_and_hard_usd_cap(tmp_path, monkeypatch):
    from backend.bench import judges
    from backend import llm_judge

    assert "openrouter-gpt-oss-120b" in judges.ARMS
    assert judges.ARMS["openrouter-gpt-oss-120b"][0] == "https://openrouter.ai/api/v1"
    assert judges.ARMS["openrouter-gpt-oss-120b"][1] == "OPENROUTER_API_KEY"
    assert judges.ARMS["openrouter-gpt-oss-120b"][2] == "openai/gpt-oss-120b"

    called = []

    async def fake_judge(payload, text):
        called.append(text)
        return llm_judge.JudgeResult(
            verdict="pass", grounded=True, judge_model="openai/gpt-oss-120b",
            judge_input_tokens=100_000, judge_output_tokens=20_000,
        )

    monkeypatch.setattr(llm_judge, "judge_narrative", fake_judge)
    items = [
        {"id": f"i{k}", "case": "c", "packet": {"signals": []}, "text": f"t{k}"}
        for k in range(5)
    ]
    res = asyncio.run(
        judges.run_judge(
            "openrouter-gpt-oss-120b", items, {}, tmp_path / "v.jsonl",
            token_budget=10_000_000, pause_s=0, concurrency=1, cap_usd=0.03,
        )
    )
    # Each call costs (100k*0.15 + 20k*0.60)/1e6 = $0.027; cap $0.03 stops after 2 calls ($0.054 >= $0.03).
    assert len(called) == 2
    assert res["remaining"] == 3
    assert res["spend_usd"] > 0.03


def test_release_judge_uses_checked_reviewer_setup(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from backend import llm_judge

    captured = []
    responses = [
        '{"final": {"label": "S", "issues": [], "useful": true}}',
        '{"label": "U", "issues": [{"type": "altitude", "quote": "high aloft", "why": "not measured"}], "useful": false}',
    ]

    async def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            model="openai/gpt-oss-120b",
            usage=SimpleNamespace(prompt_tokens=600, completion_tokens=150),
            choices=[SimpleNamespace(message=SimpleNamespace(content=responses[len(captured) - 1]))],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=fake_create))))
    monkeypatch.setattr(llm_judge, "JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm_judge, "DEFAULT_JUDGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(llm_judge, "FALLBACK_JUDGE_MODEL", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("openai.AsyncOpenAI", lambda **kw: client)

    payload = {
        "location": {"name": "Bend, OR"},
        "observation": {"aqi": 110, "source": "AirNow"},
        "signals": [],
        "hypotheses": [{"id": "secret"}],
        "open_questions": ["hidden"],
    }
    ok = asyncio.run(gate._rate_aware_judge(payload, "Measured AirNow AQI 110."))
    bad = asyncio.run(gate._rate_aware_judge(payload, "Smoke is high aloft."))

    expected_prompt = (Path("backend/bench/reviewer.txt")).read_text(encoding="utf-8")
    assert captured[0]["messages"][0]["content"] == expected_prompt
    req_body = json.loads(captured[0]["messages"][1]["content"])
    assert "hypotheses" not in req_body["evidence"] and "open_questions" not in req_body["evidence"]
    assert captured[0]["max_tokens"] == 3000
    assert captured[0]["extra_body"] == {"reasoning": {"effort": "medium", "exclude": True}}
    assert ok.verdict == "pass" and ok.grounded is True
    assert bad.verdict == "fail" and bad.grounded is False
    assert "altitude" in bad.hallucinations[0]


def _checked_judge(monkeypatch, replies):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from backend import llm_judge

    calls = []

    async def fake_create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            model="openai/gpt-oss-120b",
            usage=SimpleNamespace(prompt_tokens=600, completion_tokens=150),
            choices=[SimpleNamespace(message=SimpleNamespace(content=replies[len(calls) - 1]))],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=fake_create))))
    monkeypatch.setattr(llm_judge, "JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(llm_judge, "DEFAULT_JUDGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(llm_judge, "FALLBACK_JUDGE_MODEL", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("openai.AsyncOpenAI", lambda **kw: client)
    payload = {"location": {"name": "Bend, OR"}, "observation": {"aqi": 110}, "signals": []}
    return calls, asyncio.run(llm_judge.judge_narrative(payload, "Measured AirNow AQI 110.", checked=True))


@pytest.mark.parametrize("bad", ['{"label": "S", "issues": []}', "", "not json at all"])
def test_unreadable_checked_reply_is_retried_once(monkeypatch, bad):
    calls, verdict = _checked_judge(monkeypatch, [bad, '{"label": "S", "issues": [], "useful": true}'])
    assert len(calls) == 2
    assert verdict.verdict == "pass" and verdict.grounded is True
    assert verdict.format_retries == 1
    assert verdict.judge_input_tokens == 1200 and verdict.judge_output_tokens == 300  # both calls counted
    assert verdict.raw_reply == '{"label": "S", "issues": [], "useful": true}'


def test_checked_judge_recovers_on_second_retry(monkeypatch):
    calls, verdict = _checked_judge(monkeypatch, ["", "invalid", '{"label": "S", "issues": [], "useful": true}'])
    assert len(calls) == 3
    assert verdict.grounded is True and verdict.format_retries == 2
    assert verdict.judge_input_tokens == 1800 and verdict.judge_output_tokens == 450


def test_unreadable_three_times_stays_unjudged_and_fails_the_gate(monkeypatch):
    calls, verdict = _checked_judge(monkeypatch, ["", '{"label": "S"}', "still broken"])
    assert len(calls) == 3
    assert verdict.verdict == "unknown" and verdict.grounded is None and verdict.judge_model is None
    assert verdict.format_retries == 2 and verdict.raw_reply == "still broken"
    assert verdict.rejected_replies == ["", '{"label": "S"}', "still broken"]
    assert "unreadable" in verdict.reasoning


def test_a_readable_judgment_is_never_asked_again(monkeypatch):
    bad = '{"label": "U", "issues": [{"type": "altitude", "quote": "x", "why": "y"}], "useful": false}'
    calls, verdict = _checked_judge(monkeypatch, [bad, '{"label": "S", "issues": [], "useful": true}'])
    assert len(calls) == 1 and verdict.verdict == "fail" and verdict.format_retries == 0


def test_release_rows_keep_raw_reply_retries_and_tokens():
    from backend.llm_judge import JudgeResult

    rec = gate._judge_record(JudgeResult(verdict="pass", grounded=True, judge_model="m", judge_input_tokens=5,
                                         judge_output_tokens=7, raw_reply="{}", format_retries=1))
    assert rec["judge_tokens"] == [5, 7] and rec["format_retries"] == 1 and rec["raw_reply"] == "{}"
    assert rec["verdict"] == "pass" and rec["judge_model"] == "m"


def _passing_run():
    pairs = gate.select_pairs(0)
    controls = [{"id": r["id"], "verdict": verdict(r["expected"] == "pass")} for r in pairs]
    rows = [{"scenario": n, "narrative": "candidate", "verdict": verdict(True), "fallback": False} for n in gate.SCENARIOS]
    return pairs, controls, rows


def test_calibrated_answer_bar_is_five_of_ten():
    pairs, controls, rows = _passing_run()
    for i in range(5):
        rows[i]["verdict"] = verdict(False)
    assert gate.evaluate(rows, controls, pairs)["passed"]
    rows[5]["verdict"] = verdict(False)
    result = gate.evaluate(rows, controls, pairs)
    assert not result["passed"] and "fewer than 5 grounded generations" in result["errors"]


@pytest.mark.parametrize("kind", sorted(gate.KINDS))
def test_only_blocking_pairs_block(kind):
    pairs, controls, rows = _passing_run()
    i = next(n for n, r in enumerate(pairs) if r["kind"] == kind and r["expected"] == "fail")
    controls[i]["verdict"]["grounded"] = True  # the judge misses the planted error
    result = gate.evaluate(rows, controls, pairs)
    assert result["passed"] is (kind in gate.REPORT_ONLY_KINDS)
    assert result["pair_results"][kind] is False
    assert gate.REPORT_ONLY_KINDS == {"scope"}


def test_unreadable_report_only_control_still_fails():
    pairs, controls, rows = _passing_run()
    i = next(n for n, r in enumerate(pairs) if r["kind"] == "scope")
    controls[i]["verdict"] = {"verdict": "unknown", "grounded": None, "judge_model": None}
    assert not gate.evaluate(rows, controls, pairs)["passed"]


def test_review_wrapped_as_a_json_string_is_read():
    # Seen in calibration run 2: {"final": "{\"label\": ...}"} came back twice and left a control unjudged.
    from backend.bench.confirm import parse_review

    raw = json.dumps({"final": json.dumps({"label": "S", "issues": [], "useful": True})})
    assert parse_review(raw) == {"label": "S", "useful": True, "issues": []}
    with pytest.raises(ValueError):
        parse_review(json.dumps({"final": "not json"}))


def test_run_is_concurrent_in_input_order_and_never_sleeps(monkeypatch, tmp_path):
    from backend.llm import StreamMeta
    from backend.llm_judge import JudgeResult

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate, "CONCURRENCY", 4)
    state = {"now": 0, "peak": 0, "slept": []}
    real_sleep = asyncio.sleep

    async def no_sleep(delay, *a):
        state["slept"].append(delay)
        await real_sleep(0)

    async def busy(n):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        for _ in range(n):  # finish in a scrambled order
            await real_sleep(0)
        state["now"] -= 1

    async def fake_generate(loc, obs, signals, hypotheses, questions, *, pause_s=2.0):
        await busy(len(loc.get("name", "")) % 5)
        meta = StreamMeta()
        meta.input_tokens, meta.output_tokens = 100, 50
        return f"answer for {loc.get('name')}", meta, 1

    async def fake_judge(payload, text):
        await busy(len(text) % 7)
        return JudgeResult("pass", grounded=True, judge_model=gate.DEFAULT_JUDGE_MODEL)

    monkeypatch.setattr(gate, "_generate_with_retry", fake_generate)
    monkeypatch.setattr(gate, "_rate_aware_judge", fake_judge)
    monkeypatch.setattr(gate.asyncio, "sleep", no_sleep)
    assert asyncio.run(gate.run()) in (0, 1)
    corpus = json.loads((tmp_path / "corpus.json").read_text())
    controls = json.loads((tmp_path / "controls.json").read_text())
    assert [r["scenario"] for r in corpus] == [c["name"] for c in gate.CORPUS]
    assert [c["id"] for c in controls] == [c["id"] for c in gate.fixed_pairs()]
    assert 1 < state["peak"] <= 4  # ran side by side, never above the limit
    assert state["slept"] == []  # no pacing pauses left


WATCHED = __import__("re").compile(
    __import__("re").search(r"watched='([^']+)'", (Path(__file__).resolve().parents[1] / ".github/workflows/deploy.yml").read_text()).group(1)
)


@pytest.mark.parametrize("path,live", [
    ("backend/llm.py", True), ("backend/llm_judge.py", True), ("backend/release_eval.py", True),
    ("backend/engine/score.py", True), ("backend/bench/reviewer.txt", True), ("backend/requirements.txt", True),
    (".github/workflows/deploy.yml", True), ("backend/bench/confirm.py", True),
    ("frontend/src/App.tsx", False), ("docs/benchmark.md", False), ("backend/evidence_assets/index.html", False),
    ("backend/services/firms.py", False), ("tests/test_llm.py", False), ("backend/llmx.py", False),
])
def test_live_gate_path_filter(path, live):
    assert bool(WATCHED.search(path)) is live
