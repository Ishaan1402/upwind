from unittest.mock import Mock, AsyncMock
from fastapi.testclient import TestClient
from backend.main import app
from backend.routers import aqi, why
from backend.observation_token import verify_observation_token


def test_provider_survives_real_lookup_and_stream(monkeypatch):
    location = dict(lat=35.0, lon=-78.0, city="Raleigh", country_code="US")
    obs = dict(
        source="Open-Meteo",
        aqi=60,
        primary_pollutant="PM2.5",
        category="Moderate",
        as_of="2026-12-17T13:00Z",
        pollutants={"PM2.5": 9},
    )
    for module in (aqi, why):
        monkeypatch.setattr(module, "OBSERVATION_TOKEN_SECRET", "testing")
    monkeypatch.setattr(why, "ENFORCE_OBSERVATION_TOKENS", True)
    monkeypatch.setattr(aqi, "geocode_location", lambda *_: location)
    monkeypatch.setattr(aqi, "fetch_airnow_observation", AsyncMock(return_value=None))
    monkeypatch.setattr(aqi, "fetch_openmeteo_aqi", AsyncMock(return_value=obs))
    captured = []

    async def evidence(loc, observation):
        captured.append((loc, observation))
        yield "signals", []

    monkeypatch.setattr(why, "iter_evidence_signals", evidence)
    monkeypatch.setattr(
        why, "get_cached_narrative", Mock(return_value=("cached", False))
    )
    for name in ("record_why", "record_signal_events"):
        monkeypatch.setattr(why, name, Mock())
    with TestClient(app) as client:
        data = client.get("/api/aqi?zip=27601").json()
        token = data["observation_token"]
        params = {
            **location,
            "observation_token": token,
            **{k: obs[k] for k in ("aqi", "primary_pollutant", "category")},
        }
        result = client.get("/api/why/stream", params=params)
        assert result.status_code == 200 and "Modeled AQI" in result.text
        assert captured == [(location, obs)]
        assert (
            client.get("/api/why/stream", params={**params, "aqi": 1}).status_code
            == 400
        )
        forged = {**obs, "source": "AirNow"}
        assert not verify_observation_token(token, location, forged, "testing")
        assert why._narrative_key(location, obs) != why._narrative_key(location, forged)
        assert why._narrative_key(location, obs) != why._narrative_key(
            location, {**obs, "as_of": "later"}
        )


def test_unsigned_unknown_is_not_airnow():
    coverage = why.coverage_for_location({"country_code": "us"}, {"source": "unknown"})
    assert "AirNow" not in str(coverage)
    assert "unverified" in coverage["aqi_index"]
