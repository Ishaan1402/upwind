import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import db, evidence, metrics, release_eval
from backend.evidence_probe import journey
from backend.evidence_run import make
from backend.main import app


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    path = str(tmp_path / "traffic.db")
    db.init_db(path)
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(evidence, "ARCHIVE", tmp_path)
    monkeypatch.setattr(evidence, "CACHE", {})
    return path


def test_timings_and_privacy(isolated):
    endpoint = evidence.STREAM
    metrics.record_why(
        endpoint, loc_key="private_test_zip", total_ms=7, db_path=isolated
    )
    for t in range(1, 201):
        metrics.record_why(
            endpoint,
            cache_hit=t % 2 == 0,
            first_text_ms=t,
            completion_ms=2 * t,
            db_path=isolated,
        )
    metrics.record_why("/api/why", completion_ms=9999, db_path=isolated)
    with TestClient(app) as client:
        for path in ("/evidence", "/evidence/"):
            html = client.get(path)
            assert html.status_code == 200 and "upwind-evidence-v1" in html.text
        assert client.get("/api/evidence?days=90").json()["days"] == 90
        assert client.get("/api/evidence?days=-1").status_code == 400
        res = client.get("/api/evidence")
        assert "private_test_zip" not in res.text
        d = res.json()["traffic"]
        assert (
            d["completed"] == 200
            and d["first"]["p95"] == 190
            and d["complete"]["p95"] == 380
        )
        assert d["cached"]["p95"] is None and d["cached"]["n"] == 100
        assert client.get("/api/evidence/run/unknown").status_code == 404
        runs = res.json()["runs"]
        assert {r["result"] for r in runs} == {"passed", "incomplete"}
        assert "cases" not in runs[0]
        case = client.get("/api/evidence/run/50114216322-1").json()
        assert case["result"] == "incomplete" and len(case["cases"]) == 22
        assert any(x["issue"] == "unjudged" and x["evidence"] for x in case["cases"])


def test_tagged_traffic_no_cross_contamination(isolated):
    for probe in [False, True]:
        event = metrics.probe_request.set(probe)
        try:
            metrics.record_request(
                "GET", evidence.STREAM, 429 if probe else 200, 2, db_path=isolated
            )
            metrics.record_signal_events(
                evidence.STREAM,
                [dict(step="nws_dust_scan", status="warning" if probe else "absent")],
                db_path=isolated,
            )
            metrics.record_why(
                evidence.STREAM,
                completion_ms=42,
                llm_generated=True,
                judge_verdict="fail",
                llm_input_tokens=301,
                llm_output_tokens=130,
                fallback_used=probe,
                db_path=isolated,
            )
        finally:
            metrics.probe_request.reset(event)
    d = evidence.snapshot(7)
    assert d["traffic"]["limited"] == 0 and d["probes"]["limited"] == 1
    assert d["traffic"]["fallback"] == 0 and d["probes"]["fallback"] == 1
    assert d["traffic"]["flagged"] == 1 and d["probes"]["judged"] == 0
    assert (
        d["traffic"]["feeds"][0]["empty"] == 1
        and d["probes"]["feeds"][0]["unavailable"] == 1
    )
    assert d["traffic"]["writer_usd"] > 0 and d["probes"]["writer_usd"] is None


def test_partial_run_is_not_a_pass(tmp_path):
    record = make(
        tmp_path, "123", 1, "a" * 40, "nightly", "success", "2026-12-18T00:00:00Z"
    )
    assert record["result"] == "incomplete" and record["grounded"] is None
    (tmp_path / "quality.json").write_text(json.dumps({"sha": "b" * 40}))
    with pytest.raises(ValueError):
        make(tmp_path, "123", 1, "a" * 40, "nightly", "success", "")


def test_publication_and_checks():
    workflows = Path(".github/workflows")
    for name in ("eval", "deploy"):
        code = (workflows / f"{name}.yml").read_text()
        assert "RUN_KIND:" in code and "if: always() && github.ref" in code
        assert "bash scripts/publish_evidence.sh" in code
        assert "python -m backend.release_eval" in code
    assert len(release_eval.fixed_pairs()) == 12
    assert len({r["kind"] for r in release_eval.fixed_pairs()}) == 6


def test_http_200_without_final_frame_is_a_failed_probe():
    def respond(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"revision": "local"})
        if req.url.path == "/api/aqi":
            return httpx.Response(
                200,
                json={
                    "location": {"lat": 1, "lon": 2, "zip_code": "27601"},
                    "observation": {
                        "aqi": 2,
                        "primary_pollutant": "O3",
                        "category": "Good",
                    },
                    "observation_token": "sample",
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='event: llm_token\ndata: {"token":"sample"}\n\n',
        )

    async def check():
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=httpx.MockTransport(respond)
        ) as client:
            return await journey(client, "27601")

    row = asyncio.run(check())
    assert not row["ok"] and row["stage"] == "stream" and "sample" not in str(row)


def test_map_geometry_is_not_model_evidence():
    from backend.llm import text_evidence

    fir = dict(id="firms_upwind", count=8, nearest={"distance_km": 4}, hotspots=[1, 2])
    packet = {"signals": [fir, {"id": "nws_dust_alert", "status": "absent"}]}
    clean = text_evidence(packet)
    assert "hotspots" not in clean["signals"][0] and fir["hotspots"] == [1, 2]
    assert (
        clean["signals"][0]["count"] == 8
        and clean["signals"][0]["nearest"] == fir["nearest"]
    )
    assert clean["signals"][1] == packet["signals"][1]
    assert text_evidence({"signals": {"count": 8}}) == {"signals": {"count": 8}}


def test_verifier_shadow_replay():
    from backend.alert_audit import veto
    import hashlib
    import backend.alert_audit as guard

    s = json.loads((evidence.BASE / "study.json").read_text())
    assert (
        hashlib.sha256(Path(guard.__file__).read_bytes()).hexdigest()[:12]
        == s["versions"]["guard.py"]
    )
    assert sorted(r["id"] for r in s["cases"]) == list(range(24))
    for r in s["cases"]:
        assert r["v2"] == ("fail" if veto(r["state"], r["text"]) else r["v1"])
    flagged = [
        r
        for r in s["cases"]
        if r["review"] in ("explicit_contradiction", "unsupported_absence")
    ]
    assert len(flagged) == 10 and sum(r["v2"] == "fail" for r in flagged) == 8
    assert not veto("unavailable", "Unavailable does not mean no alerts apply.")
    assert veto("unavailable", "The query was unavailable. No reports apply.")


def test_archived_gate_rechecks_controls(tmp_path):
    from backend.eval_corpus import CORPUS

    def verdict(supported):
        return dict(
            judge_model="release",
            verdict="pass" if supported else "fail",
            grounded=supported,
        )

    rows = [
        dict(
            scenario=c["name"], narrative="draft", fallback=False, verdict=verdict(True)
        )
        for c in CORPUS
    ]
    controls = [
        dict(id=c["id"], verdict=verdict(c["expected"] == "pass"))
        for c in release_eval.fixed_pairs()
    ]
    sha = "a" * 40
    (tmp_path / "corpus.json").write_text(json.dumps(rows))
    (tmp_path / "quality.json").write_text(
        json.dumps(dict(sha=sha, passed=True, grounded=10, pairs_correct=6, blocking_pairs_correct=5))
    )

    def archive():
        (tmp_path / "controls.json").write_text(json.dumps(controls))
        return make(tmp_path, 111, 1, sha, "nightly", "success", "2026-12-17")

    assert archive()["result"] == "passed"
    controls[0]["verdict"] = verdict(not controls[0]["verdict"]["grounded"])
    assert archive()["result"] == "failed"
    controls.pop()
    assert archive()["result"] == "incomplete"


def test_trial2_served_and_rendered_from_results_json(isolated, monkeypatch, tmp_path):
    expected = json.loads(
        Path("backend/bench/data/confirmation-2/results.json").read_text()
    )
    with TestClient(app) as client:
        page = client.get("/evidence")
        assert page.status_code == 200
        assert 'id="trial2"' in page.text
        assert 'id="trial2-foot"' not in page.text
        assert "renderTrial2(data.trial2)" in page.text
        assert '["Reviewer · outcome", "Baseline", "Candidate", "Change in pp (95% CI)", "p"]' in page.text
        assert "Blocked by checks" in page.text
        assert "Gate" not in page.text.split('id="trial2"')[1].split('id="trial"')[0]
        assert "claim_gate_4rule" not in page.text
        assert "measured_vs_modeled" not in page.text

        res = client.get("/api/evidence")
        assert res.status_code == 200
        t2 = res.json()["trial2"]
        assert t2 == expected
        assert t2["n"]["elevated"] == 130
        assert t2["r1"]["elevated_u"]["a"]["k"] == 46
        assert t2["r1"]["elevated_u"]["b"]["k"] == 15
        assert t2["r2"]["elevated_u"]["a"]["k"] == 57
        assert t2["r2"]["elevated_u"]["b"]["k"] == 13
        assert t2["both_u"]["elevated"]["a"]["k"] == 37
        assert t2["both_u"]["elevated"]["b"]["k"] == 4
        assert t2["b_fallback"]["gate"]["k"] == 0
        assert t2["b_fallback"]["writer"]["k"] == 2

    # Missing confirmation-2/results.json returns trial2=None instead of HTTP 500.
    monkeypatch.setattr(evidence, "BASE", tmp_path / "missing_assets")
    (tmp_path / "missing_assets").mkdir()
    (tmp_path / "missing_assets" / "trial.json").write_text(
        (Path("backend/evidence_assets/trial.json")).read_text()
    )
    (tmp_path / "missing_assets" / "benchmark.json").write_text(
        (Path("backend/evidence_assets/benchmark.json")).read_text()
    )
    evidence.CACHE.clear()
    with TestClient(app) as client:
        res = client.get("/api/evidence")
        assert res.status_code == 200
        assert res.json()["trial2"] is None

    # Broken JSON in confirmation-2/results.json also returns trial2=None instead of HTTP 503.
    bad_results = tmp_path / "bench" / "data" / "confirmation-2" / "results.json"
    bad_results.parent.mkdir(parents=True)
    bad_results.write_text("{not valid json")
    evidence.CACHE.clear()
    with TestClient(app) as client:
        res = client.get("/api/evidence")
        assert res.status_code == 200
        assert res.json()["trial2"] is None


def test_weekly_dashboard_counts(tmp_path):
    from backend.evidence_run import bench_summary
    row = {"schema": 1, "current": {"n": 30, "unsupported": {"k": 3, "n": 30},
           "useful": {"k": 26, "n": 30}, "fallback": {"k": 1, "n": 30}},
           "paired": {"unsupported": {"regressed": True}}}
    path = tmp_path / "weekly-summary.json"
    path.write_text(json.dumps(row))
    summary = bench_summary(tmp_path)
    assert summary["weekly"]["unsupported"] == {"k": 3, "n": 30}
    assert summary["regressions"] == ["unsupported"]
    row["current"]["fallback"]["n"] = 28
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="counts"):
        bench_summary(tmp_path)


def test_signed_lookup_stream_cache_and_metrics(isolated, monkeypatch):
    from unittest.mock import AsyncMock
    from backend.routers import aqi, why
    from backend.llm_judge import JudgeResult

    from functools import partial
    from backend.middleware import rate_limit

    # Give this multi-request journey a fresh rate limiter and restore the
    # original middleware stack on teardown, including its request history.
    monkeypatch.setattr(app, "middleware_stack", None)
    # Metrics functions capture their default database path at import time.
    for name in ("record_why", "record_signal_events", "update_why_verdict"):
        monkeypatch.setattr(why, name, partial(getattr(metrics, name), db_path=isolated))
    monkeypatch.setattr(rate_limit, "record_request", partial(metrics.record_request, db_path=isolated))
    location = dict(name="Rosedale", lat=39.6239, lon=-87.3086, country_code="US", zip_code="47874")
    observation = dict(source="AirNow", aqi=48, category="Good", primary_pollutant="PM2.5",
                       pollutants={"PM2.5": 48})
    for module in (aqi, why):
        monkeypatch.setattr(module, "OBSERVATION_TOKEN_SECRET", "local-test-only")
    monkeypatch.setattr(why, "ENFORCE_OBSERVATION_TOKENS", True)
    monkeypatch.setattr(why, "DEEPSEEK_API_KEY", "local-test-only")
    monkeypatch.setattr(aqi, "geocode_location", lambda _: location)
    monkeypatch.setattr(aqi, "fetch_airnow_observation", AsyncMock(return_value=observation))
    monkeypatch.setattr(aqi, "fetch_openmeteo_aqi", AsyncMock(return_value=None))

    async def inputs(*args):
        yield "signals", []

    async def writer(*args, stream_meta):
        stream_meta.input_tokens, stream_meta.output_tokens = 100, 10
        yield "AQI 48 is Good. "
        yield "Fine particles lead the index."

    judge = AsyncMock(return_value=JudgeResult("pass", grounded=True))
    monkeypatch.setattr(why, "iter_evidence_signals", inputs)
    monkeypatch.setattr(why, "generate_narrative_briefing_stream", writer)
    monkeypatch.setattr(why, "judge_narrative", judge)
    with TestClient(app) as client:
        reading = client.get("/api/aqi?zip=47874").json()
        params = dict(lat=location["lat"], lon=location["lon"], observation_token=reading["observation_token"])
        assert client.get("/api/why/stream", params=dict(params, lat=40)).status_code == 400
        for _ in range(2):
            response = client.get("/api/why/stream", params=params)
            assert response.status_code == 200
            frames = response.text.strip().split("\n\n")
            assert any("event: signals_ready" in f for f in frames)
            assert frames[-1].startswith("event: complete")
            result = json.loads(frames[-1].split("data: ")[1])
            assert result["narrative"] == "AQI 48 is Good. Fine particles lead the index."
            assert not result["fallback_used"]
        judge.assert_awaited_once()
        probe = client.get("/api/why/stream", params=params, headers={"X-Upwind-Probe": "scheduled-v1"})
        assert "event: complete" in probe.text
        snapshot = client.get("/api/evidence").json()
        assert snapshot["probes"]["completed"] == snapshot["probes"]["requests"] == 1
        traffic = snapshot["traffic"]
        assert (traffic["completed"], traffic["cached"]["n"], traffic["generated"]) == (2, 1, 1)
