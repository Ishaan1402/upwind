"""Deterministic fallback narrative regression tests."""

import asyncio
import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend import llm_judge
from backend.llm import generate_fallback_narrative, SYSTEM_PROMPT, text_evidence
from backend.llm_judge import JUDGE_SYSTEM_PROMPT

LOC = {"name": "Test Town"}
GOOD_OBS = {"aqi": 35, "primary_pollutant": "PM2.5", "category": "Good"}


def _signals(*present_ids):
    signals = []
    for sid in ("aerosol_plume", "firms_upwind", "hms_smoke", "wfigs_incident"):
        signals.append({"id": sid, "status": "present" if sid in present_ids else "absent"})
    return signals


def test_good_aqi_fallback_leads_with_clean_air():
    text = generate_fallback_narrative(LOC, GOOD_OBS, _signals(), [], [])
    assert text.startswith("Air quality in Test Town is currently Good")
    assert "aloft" not in text


def test_good_aqi_hms_plume_gets_regional_context_without_altitude():
    text = generate_fallback_narrative(LOC, GOOD_OBS, _signals("hms_smoke"), [], [])
    assert "clean and healthy" in text
    assert "not elevated" in text
    assert "aloft" not in text


def test_good_aqi_wfigs_incident_gets_regional_context_without_altitude():
    text = generate_fallback_narrative(LOC, GOOD_OBS, _signals("wfigs_incident"), [], [])
    assert "clean and healthy" in text
    assert "not elevated" in text
    assert "aloft" not in text


@pytest.mark.honesty
def test_evidence_states_measured_or_modeled():
    airnow = text_evidence({"observation": {"source": "AirNow", "reporting_area": "Capitol"}, "signals": []})
    model = text_evidence({"observation": {"source": "Open-Meteo"}, "signals": []})
    assert "measured reading" in airnow["observation"]["reading"] and "Capitol" in airnow["observation"]["reading"]
    assert "modeled estimate" in model["observation"]["reading"]
    assert "reading" not in text_evidence({"observation": {"source": "unknown"}, "signals": []})["observation"]


def test_fallback_names_provenance_and_does_not_overstate_cause():
    obs = {"aqi": 120, "primary_pollutant": "PM2.5", "category": "Unhealthy for Sensitive Groups", "source": "Open-Meteo"}
    weak = [{"id": "urban_industrial_pm", "title": "Localized Urban / Industrial PM", "confidence": "medium", "support": []}]
    none = [{"id": "wildfire_smoke", "title": "Wildfire Smoke", "confidence": "low", "support": ["x"]}]
    text = generate_fallback_narrative(LOC, obs, [], weak, [])
    assert "modeled estimate" in text and "a guess rather than a finding" in text and "most likely" not in text
    # Urban sources rank first by elimination, so even high confidence is not stated as a finding.
    text = generate_fallback_narrative(LOC, obs, [], [{**weak[0], "confidence": "high"}], [])
    assert "a guess rather than a finding" in text and "points to" not in text
    text = generate_fallback_narrative(LOC, obs, [], none, [])
    assert "can't pin down the cause" in text and "wildfire" not in text.lower()
    smoke = [{"id": "wildfire_smoke", "title": "Wildfire Smoke Transport", "confidence": "medium",
              "support": ["Detected 3 NASA FIRMS hotspots upwind (12 mi W)", "Surface PM2.5/PM10 is elevated as primary pollutant (AQI 120)"]}]
    text = generate_fallback_narrative(LOC, {**obs, "primary_pollutant": "PM10"}, [], smoke, [])
    assert "Wildfire smoke is possible but not confirmed" in text and "satellite fire tracking" in text
    assert "dust" not in text and "Surface PM" not in text


def test_writer_uses_reviewed_prompt():
    import json
    from pathlib import Path
    from backend.llm import WRITER_MODEL

    lock = Path(__file__).parents[1] / "backend/bench/data/confirmation-2/lock.json"
    arm = json.loads(lock.read_text())["arms"]["B"]
    assert (SYSTEM_PROMPT, WRITER_MODEL) == (arm["prompt"], arm["model"])
    assert "Omit unverified news" in SYSTEM_PROMPT
    assert "Do not attach a fire name to a hotspot" in SYSTEM_PROMPT


@pytest.mark.honesty
def test_judge_prompt_flags_invented_fire_size():
    """Track C Part 1: the judge prompt must flag narratives that attribute an
    invented size/acreage/rank to a news-only fire name."""
    assert "cluster of smaller fires" in JUDGE_SYSTEM_PROMPT
    assert "invented size" in JUDGE_SYSTEM_PROMPT.lower()
    assert "news mention" in JUDGE_SYSTEM_PROMPT


def _fake_openai(fake_create):
    class FakeCompletions:
        async def create(self, **kwargs):
            return await fake_create(**kwargs)

    class FakeClient:
        def __init__(self, *a, **k):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    return FakeClient


def _judge_response(content):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    )


def test_judge_falls_back_on_5xx():
    """Track Part 2 #10: a 5xx/timeout on the primary judge model must try the
    fallback model instead of aborting."""
    calls = {"n": 0}

    async def fake_create(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("HTTP 503 Service Unavailable")
        return _judge_response('{"verdict": "pass", "hallucinations": [], "leaked_jargon": []}')

    with patch.object(llm_judge, "GROQ_API_KEY", "test-key"), \
         patch("openai.AsyncOpenAI", _fake_openai(fake_create)):
        verdict = asyncio.run(llm_judge.judge_narrative({"signals": []}, "A narrative."))

    assert verdict.verdict == "pass"
    assert verdict.judge_model == llm_judge.FALLBACK_JUDGE_MODEL
    assert calls["n"] == 2


def test_judge_falls_back_on_404_decommissioned_model():
    """Groq returns 404 when a model ID is retired; that must not abort the
    chain (this is what broke nightly Narrative Eval after 2026-08-16)."""
    calls = {"models": []}

    async def fake_create(**kwargs):
        calls["models"].append(kwargs["model"])
        if kwargs["model"] == llm_judge.DEFAULT_JUDGE_MODEL:
            raise Exception(
                "Error code: 404 - {'error': {'message': "
                "'The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.', "
                "'type': 'invalid_request_error', 'code': 'model_not_found'}}"
            )
        return _judge_response('{"verdict": "pass", "hallucinations": [], "leaked_jargon": []}')

    with patch.object(llm_judge, "GROQ_API_KEY", "test-key"), \
         patch("openai.AsyncOpenAI", _fake_openai(fake_create)):
        verdict = asyncio.run(llm_judge.judge_narrative({"signals": []}, "A narrative."))

    assert verdict.verdict == "pass"
    assert verdict.judge_model == llm_judge.FALLBACK_JUDGE_MODEL
    assert calls["models"] == [llm_judge.DEFAULT_JUDGE_MODEL, llm_judge.FALLBACK_JUDGE_MODEL]


def test_shipped_judge_defaults_are_current_groq_ids():
    src = inspect.getsource(llm_judge)
    assert 'os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")' in src
    assert 'os.getenv("JUDGE_FALLBACK_MODEL", "openai/gpt-oss-20b")' in src
    kwargs = llm_judge._completion_kwargs("openai/gpt-oss-120b")
    assert kwargs["max_tokens"] >= 2048
    assert kwargs["extra_body"]["reasoning_effort"] == "low"


def test_retryable_judge_error_treats_404_as_fallback():
    class NotFound(Exception):
        status_code = 404

    assert llm_judge._is_retryable_judge_error(NotFound("model gone"))
    assert llm_judge._is_retryable_judge_error(Exception("Error code: 404 - model_not_found"))
    assert not llm_judge._is_retryable_judge_error(Exception("Error code: 400 - bad_request"))


def test_stream_captures_trailing_usage_chunk():
    import openai
    from unittest.mock import AsyncMock
    from backend import llm

    captured = {}

    async def chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "), finish_reason=None)],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="world."), finish_reason="stop")],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=420, completion_tokens=85),
        )

    async def fake_create(**kwargs):
        captured.update(kwargs)
        return chunks()

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.chat.completions.create.side_effect = fake_create
    meta = llm.StreamMeta()

    async def collect():
        return [t async for t in llm.generate_narrative_briefing_stream(
            LOC, GOOD_OBS, _signals(), [], [], stream_meta=meta
        )]

    with patch.object(llm, "DEEPSEEK_API_KEY", "unit-test"), \
         patch.object(openai, "AsyncOpenAI", lambda **kwargs: client):
        out = asyncio.run(collect())

    assert "".join(out) == "Hello world."
    assert captured["stream_options"] == {"include_usage": True}
    assert not meta.fell_back
    assert meta.input_tokens == 420
    assert meta.output_tokens == 85


def test_stream_timeout_or_error_after_finish_counts_as_success():
    import openai
    from unittest.mock import AsyncMock
    from backend import llm

    async def chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Finished answer."), finish_reason="stop")],
            usage=None,
        )
        raise asyncio.TimeoutError("timed out waiting for usage chunk")

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.chat.completions.create.return_value = chunks()
    meta = llm.StreamMeta()

    async def collect():
        return [t async for t in llm.generate_narrative_briefing_stream(
            LOC, GOOD_OBS, _signals(), [], [], stream_meta=meta
        )]

    with patch.object(llm, "DEEPSEEK_API_KEY", "unit-test"), \
         patch.object(openai, "AsyncOpenAI", lambda **kwargs: client):
        out = asyncio.run(collect())

    assert "".join(out) == "Finished answer."
    assert not meta.fell_back
    assert meta.input_tokens == 0
    assert meta.output_tokens == 0


def test_stream_ending_without_usage_after_finish_counts_as_success():
    import openai
    from unittest.mock import AsyncMock
    from backend import llm

    async def chunks():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Done."), finish_reason="stop")],
            usage=None,
        )

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.chat.completions.create.return_value = chunks()
    meta = llm.StreamMeta()

    async def collect():
        return [t async for t in llm.generate_narrative_briefing_stream(
            LOC, GOOD_OBS, _signals(), [], [], stream_meta=meta
        )]

    with patch.object(llm, "DEEPSEEK_API_KEY", "unit-test"), \
         patch.object(openai, "AsyncOpenAI", lambda **kwargs: client):
        out = asyncio.run(collect())

    assert "".join(out) == "Done."
    assert not meta.fell_back


def test_stream_is_closed_when_reading_stops_early():
    import openai
    from unittest.mock import AsyncMock
    from backend import llm

    closed = []

    class Stream:
        def __init__(self):
            self.items = [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Done."), finish_reason="stop")], usage=None),
                SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2)),
                SimpleNamespace(choices=[], usage=None),  # never read: we stop after the usage chunk
            ]

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.items:
                raise StopAsyncIteration
            return self.items.pop(0)

        async def close(self):
            closed.append(len(self.items))

    client = AsyncMock()
    client.__aenter__.return_value = client
    client.chat.completions.create.return_value = Stream()
    meta = llm.StreamMeta()

    async def collect():
        return [t async for t in llm.generate_narrative_briefing_stream(LOC, GOOD_OBS, _signals(), [], [], stream_meta=meta)]

    with patch.object(llm, "DEEPSEEK_API_KEY", "unit-test"), \
         patch.object(openai, "AsyncOpenAI", lambda **kwargs: client):
        out = asyncio.run(collect())

    assert "".join(out) == "Done." and not meta.fell_back
    assert closed == [1]  # closed once, with the unread chunk still pending
