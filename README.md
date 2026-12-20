# Upwind

[![Deploy Upwind](https://github.com/Ishaan1402/upwind/actions/workflows/deploy.yml/badge.svg)](https://github.com/Ishaan1402/upwind/actions/workflows/deploy.yml)
[![Narrative Eval](https://github.com/Ishaan1402/upwind/actions/workflows/eval.yml/badge.svg)](https://github.com/Ishaan1402/upwind/actions/workflows/eval.yml)
[![Security Checks](https://github.com/Ishaan1402/upwind/actions/workflows/security.yml/badge.svg)](https://github.com/Ishaan1402/upwind/actions/workflows/security.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-getupwind.me-blue?style=flat-square)](https://getupwind.me)
[![Evidence](https://img.shields.io/badge/Evidence-getupwind.me%2Fevidence-blue?style=flat-square)](https://getupwind.me/evidence/)

An AQI map for the US that explains why the air is bad instead of just displaying a number. Upwind breaks down local air quality spikes, pulling satellite feeds, sensor data, and current events to rank the most likely causes.

## How explanations are checked

The API streams evidence collection progress and holds the explanation until deterministic claim checks finish. Blocked drafts and interrupted generations are replaced before display. A separate LLM judge reviews fresh drafts in the background and can replace cached text for later requests.

GitHub Actions runs offline checks daily. The [fixed grounding suite](docs/release-eval.md) runs on Sundays and on candidate production revisions. The weekly job also compares 30 answers with the previous sample. The [evidence page](https://getupwind.me/evidence/) separates historical comparisons, release checks and service measurements.

The map uses [OpenFreeMap](https://openfreemap.org/) vector tiles with [OpenStreetMap](https://www.openstreetmap.org/copyright) data.

| Class                 | Likely Triggers                                        |
| --------------------- | ------------------------------------------------------ |
| **Wildfire Smoke**    | PM2.5 + satellite fire hotspots + AOD plumes           |
| **Ozone Episode**     | High ground O3 + high heat (≥75°F)                     |
| **Windblown Dust**    | High coarse PM10 + high winds                          |
| **Thermal Inversion** | Fine PM2.5 + cold, calm weather + shallow mixing layer |
| **Urban Pollution**   | Local PM2.5 + clean overhead AOD + no fire hotspots    |


> **Note**: Upwind provides evidence and heuristics based on public satellite and monitor feeds. It is **not** physical air sampling or lab testing. The application's conclusions are ranked observational hypotheses, not verdicts.

---



## Stack

- **Backend:** Python 3.12, FastAPI, SQLite
- **Frontend:** React 18, Vite, MapLibre GL / Leaflet

## Global coverage

The app accepts any location, but data quality differs by country. The API
returns a `coverage` object so clients can be explicit about the mode:

| Mode | When | Data sources |
| ---- | ---- | ------------ |
| `us` | US ZIP/location or AirNow-confirmed | AirNow, Open-Meteo, OpenAQ (US), FIRMS |
| `international` | Non-US country code known | Open-Meteo, OpenAQ (country), FIRMS; no AirNow |
| `unknown` | Country could not be confirmed | Best-effort global feeds with a disclaimer |

Outside the US, the AQI is the US-style index from Open-Meteo, not a local
regulatory index. Attribution remains an evidence-based hypothesis.

## Metrics & evidence

Visit `/evidence/` on the running server. Live summaries use best-effort SQLite telemetry for 1, 7, 30 or 90 days. Five daily probes (Raleigh, Chicago, Houston, Denver and Seattle) appear separately from app traffic. Manual workflow runs also run the probes. Run detail contains only fixed, non-customer fixtures. The public API does not return live drafts, locations or cache contents. Judge decisions do not establish factual accuracy or atmospheric cause.

Run `python -m pytest tests/test_evidence.py tests/test_release_eval.py tests/test_pilot_provenance.py` offline. For a local telemetry export use `python -m backend.metrics report --days 30 --out metrics.json`. Keep the full report private.

Observation tokens from `/api/aqi` prevent clients from fabricating AQI
observations when `ENFORCE_OBSERVATION_TOKENS=1` is set in production.

---

## Acknowledgements

- Air quality index: U.S. EPA [AirNow](https://www.airnow.gov/)
- Monitor concentrations: [OpenAQ](https://openaq.org/)
- Weather & aerosol data: [Open-Meteo.com](https://open-meteo.com) 
- Fire hotspots: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) (LANCE/ESDIS)

---



## Environment Variables

Copy `.env.example` to `.env` before running:


| Variable                 | Type     | Description                              |
| ------------------------ | -------- | ---------------------------------------- |
| `AIRNOW_KEY`             | Optional | Primary US monitor data feed             |
| `OPENAQ_API_KEY`         | Optional | US reference-monitor concentrations (OpenAQ v3) |
| `FIRMS_MAP_KEY`          | Optional | NASA satellite thermal hotspot detection |
| `DEEPSEEK_API_KEY`       | Optional | My briefing LLM of choice                |
| `GROQ_API_KEY`           | Optional | LLM Judge                                |
| `RATE_LIMIT_AQI_PER_MIN` | Optional | Max `/api/aqi` requests/min per IP       |
| `ENFORCE_OBSERVATION_TOKENS` | Optional | Require signed observation tokens on Why APIs (`1` in production) |
| `OBSERVATION_TOKEN_SECRET` | Optional | HMAC secret for observation tokens       |
| `LLM_INPUT_PRICE_PER_1M` | Optional | Cost estimate input price (USD / 1M tokens) |
| `LLM_OUTPUT_PRICE_PER_1M` | Optional | Cost estimate output price (USD / 1M tokens) |


---



## Local Dev



### 1. Backend API

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```



### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`
