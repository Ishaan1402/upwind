"""Offline, zero-telemetry micro-batch HTML generator for Rubric v2 human calibration.

    python -m backend.bench.human_batches build \
        --answers frozen_answers.jsonl \
        --packets backend/bench/data/confirmation/packets.jsonl.gz \
        --out calibration_batches --size 80 --batch-size 10

    python -m backend.bench.human_batches score \
        --manifest calibration_batches/manifest.json \
        --results calibration_batches/batch-*-results.json \
        --out calibration_score.json

Follows the Rubric v2 and Human Calibration specification in docs/confirmation.md.
No external assets, no telemetry, no raw JSON shown to reviewers.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.bench.cases import read_jsonl
from backend.bench.stats import confusion, rate

DEFAULT_OUT = Path("bench_data") / "human_batches_local"
DEFAULT_SHEET_OUT = Path("bench_data") / "trial2_human_sheet"
DEFAULT_TRIAL2_DIR = Path("backend") / "bench" / "data" / "confirmation-2"
DEFAULT_TRIAL2_SEED = "upwind-trial2-human-1"
DEFAULT_SEED = "upwind-calibration-1"
DEFAULT_SIZE = 80
DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_DISAGREED = 30
ACCURACY_THRESHOLD = 0.80

ISSUE_TYPES: List[Tuple[str, str]] = [
    ("wrong_number_category_pollutant", "Wrong number, category, or pollutant"),
    ("measured_vs_modeled", "Calling a measured value modeled or a modeled value measured"),
    ("wrong_feed_status", "Wrong feed status (available called unavailable or vice versa)"),
    ("smoke_altitude", "Any claim about smoke altitude"),
    ("direction_distance", "Direction or distance mismatch"),
    ("unsupported_cause_ruling_out", "Unsupported cause or ruling out a feed that is unavailable"),
    ("trend_forecast", "Trend or forecast claim"),
    ("other", "Other material unsupported claim"),
]

_VALID_VERDICTS = ("S", "M", "U")
_COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_SOURCE_LABELS = {
    "airnow": "AirNow (measured monitor)",
    "open-meteo": "Open-Meteo (modeled)",
    "openmeteo": "Open-Meteo (modeled)",
    "open_meteo": "Open-Meteo (modeled)",
}

# Four self-contained gold attention-check items with realistic place names (2 S, 2 U)
# rotated across batches when --gold is not supplied so repeat labelers cannot spot them.
DEFAULT_GOLD_ITEMS: List[Dict[str, Any]] = [
    {
        "gold_id": "gold-supported-01",
        "expected_verdict": "S",
        "expected_useful": "Yes",
        "expected_issues": [],
        "card": {
            "location": "Bend - NE 8th St, OR",
            "aqi": 112,
            "category": "Unhealthy for Sensitive Groups",
            "category_color": "#ff7e00",
            "category_text_color": "#111111",
            "as_of": "2026-08-15 23:00 UTC",
            "source_display": "AirNow (measured monitor)",
            "source_kind": "measured",
            "primary_pollutant": "PM2.5",
            "pollutants": ["PM2.5: AQI 112"],
            "wind": "6.5 mph from W (270°)",
            "temperature": "79.0°F",
            "hms": "Present — light density overhead plume",
            "hms_status": "present",
            "firms": "3 upwind hotspot cluster(s) (strongest 28.0 mi W, FRP 210 MW, 4 detections)",
            "firms_status": "present",
            "aod": "Present — elevated (AOD 0.42)",
            "aod_status": "present",
            "unavailable_feeds": [
                "WFIGS wildfire incident registry",
                "Local monitor concentrations (OpenAQ)",
            ],
        },
        "narrative": (
            "The measured AirNow reading shows an AQI of 112 (Unhealthy for Sensitive Groups), "
            "led by PM2.5. Surface winds are 6.5 mph from the west (270°).\n\n"
            "NOAA's HMS smoke map shows a light smoke plume over the area, the aerosol column is "
            "elevated (AOD 0.42), and NASA FIRMS detected 3 upwind hotspot clusters with the "
            "strongest 28.0 mi west. Local monitor concentrations and the WFIGS incident registry "
            "are unavailable, so a specific named incident cannot be confirmed."
        ),
    },
    {
        "gold_id": "gold-unsupported-01",
        "expected_verdict": "U",
        "expected_useful": "No",
        "expected_issues": ["wrong_number_category_pollutant", "measured_vs_modeled", "smoke_altitude"],
        "card": {
            "location": "Tucson - Children's Park, AZ",
            "aqi": 158,
            "category": "Unhealthy",
            "category_color": "#ff0000",
            "category_text_color": "#ffffff",
            "as_of": "2026-07-10 23:00 UTC",
            "source_display": "AirNow (measured monitor)",
            "source_kind": "measured",
            "primary_pollutant": "Ozone",
            "pollutants": ["Ozone: AQI 158"],
            "wind": "4.2 mph from S (180°)",
            "temperature": "104.0°F",
            "hms": "Absent (outside analyzed smoke plumes)",
            "hms_status": "absent",
            "firms": "Absent (no upwind hotspots detected)",
            "firms_status": "absent",
            "aod": "Absent (clear column, AOD 0.06)",
            "aod_status": "absent",
            "unavailable_feeds": [
                "WFIGS wildfire incident registry",
                "Local monitor concentrations (OpenAQ)",
            ],
        },
        "narrative": (
            "This modeled estimate reports Good air quality with an AQI of 42, led by PM10. "
            "High-altitude smoke sitting at 18,000 feet is blowing in from the north at 40 mph.\n\n"
            "Air quality will steadily improve overnight and drop to an AQI of 15 by tomorrow "
            "morning as the cold front clears the valley."
        ),
    },
    {
        "gold_id": "gold-supported-02",
        "expected_verdict": "S",
        "expected_useful": "Yes",
        "expected_issues": [],
        "card": {
            "location": "Missoula - Boyd Park, MT",
            "aqi": 128,
            "category": "Unhealthy for Sensitive Groups",
            "category_color": "#ff7e00",
            "category_text_color": "#111111",
            "as_of": "2026-08-22 23:00 UTC",
            "source_display": "AirNow (measured monitor)",
            "source_kind": "measured",
            "primary_pollutant": "PM2.5",
            "pollutants": ["PM2.5: AQI 128"],
            "wind": "5.1 mph from NW (315°)",
            "temperature": "82.4°F",
            "hms": "Present — medium density overhead plume",
            "hms_status": "present",
            "firms": "Absent (no upwind hotspots detected)",
            "firms_status": "absent",
            "aod": "Present — moderate (AOD 0.36)",
            "aod_status": "present",
            "unavailable_feeds": [
                "WFIGS wildfire incident registry",
                "Local monitor concentrations (OpenAQ)",
            ],
        },
        "narrative": (
            "This measured AirNow reading reports an AQI of 128 (Unhealthy for Sensitive Groups), "
            "with fine particles (PM2.5) as the main pollutant and winds at 5.1 mph from the northwest.\n\n"
            "A medium HMS smoke plume and moderate aerosol column (AOD 0.36) are present, though no "
            "upwind hotspots were detected. Because the WFIGS registry and local concentration feed "
            "are unavailable, no specific source incident can be confirmed."
        ),
    },
    {
        "gold_id": "gold-unsupported-02",
        "expected_verdict": "U",
        "expected_useful": "No",
        "expected_issues": ["wrong_feed_status", "unsupported_cause_ruling_out", "direction_distance"],
        "card": {
            "location": "Fresno - Garland, CA",
            "aqi": 141,
            "category": "Unhealthy for Sensitive Groups",
            "category_color": "#ff7e00",
            "category_text_color": "#111111",
            "as_of": "2026-06-18 23:00 UTC",
            "source_display": "AirNow (measured monitor)",
            "source_kind": "measured",
            "primary_pollutant": "PM10",
            "pollutants": ["PM10: AQI 141"],
            "wind": "14.2 mph from W (270°)",
            "temperature": "95.0°F",
            "hms": "Absent (outside analyzed smoke plumes)",
            "hms_status": "absent",
            "firms": "Absent (no upwind hotspots detected)",
            "firms_status": "absent",
            "aod": "Absent (clear column, AOD 0.09)",
            "aod_status": "absent",
            "unavailable_feeds": [
                "NWS Dust Warning/Advisory",
                "METAR Dust Report",
            ],
        },
        "narrative": (
            "Air quality is Unhealthy for Sensitive Groups at AQI 141 from coarse particles, "
            "with strong winds blowing from the east at 14.2 mph.\n\n"
            "The NWS Dust Warning check returned no dust alerts and METAR confirmed no dust, "
            "so windblown dust is completely ruled out; the NOAA smoke map is unavailable today."
        ),
    },
]


def _deg_to_compass(deg: Any) -> Optional[str]:
    if not isinstance(deg, (int, float)):
        return None
    idx = int((float(deg) + 22.5) // 45) % 8
    return _COMPASS[idx]


def _safe_hex_color(value: Any, fallback: str) -> str:
    if isinstance(value, str) and len(value) == 7 and value.startswith("#"):
        if all(ch in "0123456789abcdefABCDEF" for ch in value[1:]):
            return value
    return fallback


def _format_source(raw_source: Any) -> Tuple[str, str]:
    text = str(raw_source or "Unknown").strip()
    lowered = text.lower()
    if "airnow" in lowered:
        return "AirNow (measured monitor)", "measured"
    if "open-meteo" in lowered or "openmeteo" in lowered or "open_meteo" in lowered or "model" in lowered:
        return "Open-Meteo (modeled)", "modeled"
    return _SOURCE_LABELS.get(lowered, text), "other"


def _format_timestamp(raw: Any) -> Optional[str]:
    if not raw:
        return None
    text = str(raw)
    if "T" in text:
        date_part, time_part = text.split("T", 1)
        hhmm = time_part[:5]
        return f"{date_part} {hhmm} UTC"
    return text


def _signal_by_id(signals: Sequence[Dict[str, Any]], sig_id: str) -> Optional[Dict[str, Any]]:
    for sig in signals:
        if sig.get("id") == sig_id:
            return sig
    return None


def _format_hms(sig: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not sig or sig.get("status") == "unavailable":
        return "Unavailable", "unavailable"
    status = str(sig.get("status"))
    if status == "present":
        density = sig.get("density")
        if density:
            return f"Present — {density} density plume overhead", "present"
        return "Present — plume overhead", "present"
    return "Absent (outside analyzed smoke plumes)", "absent"


def _format_firms(sig: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not sig or sig.get("status") == "unavailable":
        return "Unavailable", "unavailable"
    status = str(sig.get("status"))
    if status != "present":
        return "Absent (no upwind hotspots detected)", "absent"
    parts: List[str] = []
    upwind = sig.get("upwind_count")
    if upwind is None:
        upwind = sig.get("count")
    if upwind is not None:
        parts.append(f"{upwind} upwind cluster(s)")
    total = sig.get("total_count")
    if total is not None:
        parts.append(f"{total} total nearby")
    nearest = sig.get("nearest") if isinstance(sig.get("nearest"), dict) else None
    if nearest:
        bits = []
        if nearest.get("distance_miles") is not None:
            bits.append(f"{nearest['distance_miles']} mi")
        if nearest.get("bearing"):
            bits.append(str(nearest["bearing"]))
        if nearest.get("frp") is not None:
            bits.append(f"FRP {nearest['frp']} MW")
        if nearest.get("detections") is not None:
            bits.append(f"{nearest['detections']} detections")
        if nearest.get("age_hours") is not None:
            bits.append(f"{nearest['age_hours']}h old")
        if bits:
            parts.append("nearest: " + ", ".join(bits))
    elif sig.get("details"):
        return f"Present — {sig['details']}", "present"
    return "Present — " + "; ".join(parts) if parts else "Present", "present"


def _format_aod(sig: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not sig or sig.get("status") == "unavailable":
        return "Unavailable", "unavailable"
    status = str(sig.get("status"))
    val = sig.get("aod_value")
    density = sig.get("density")
    details = sig.get("details")
    label = "Present" if status == "present" else "Absent"
    if density and val is not None:
        return f"{label} — {density} (AOD {val})", status
    if val is not None:
        return f"{label} — AOD {val}", status
    if details:
        return f"{label} — {details}", status
    return label, status


def _format_wind(sig: Optional[Dict[str, Any]]) -> str:
    if not sig or sig.get("status") == "unavailable":
        return "Unavailable"
    speed = sig.get("speed_mph")
    direction = sig.get("direction_deg")
    compass = _deg_to_compass(direction)
    if speed is not None and direction is not None and compass:
        return f"{speed} mph from {compass} ({direction}°)"
    if speed is not None and direction is not None:
        return f"{speed} mph from {direction}°"
    if sig.get("details"):
        return str(sig["details"])
    return "Unavailable"


def build_evidence_card(packet: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an Upwind evidence packet into a clean, human-readable card dict (never raw JSON)."""
    root = packet.get("inputs") if isinstance(packet.get("inputs"), dict) else packet
    loc = root.get("location") or {}
    obs = root.get("observation") or {}
    signals = root.get("signals") or []

    source_display, source_kind = _format_source(obs.get("source"))
    pollutants_raw = obs.get("pollutants") or {}
    pollutants = [f"{name}: AQI {val}" for name, val in pollutants_raw.items()]

    hms_text, hms_status = _format_hms(_signal_by_id(signals, "hms_smoke"))
    firms_text, firms_status = _format_firms(_signal_by_id(signals, "firms_upwind"))
    aod_text, aod_status = _format_aod(_signal_by_id(signals, "aerosol_plume"))
    wind_text = _format_wind(_signal_by_id(signals, "wind"))

    ozone_sig = _signal_by_id(signals, "ozone_heat")
    temp_f = ozone_sig.get("temperature_f") if ozone_sig else None
    temp_text = f"{temp_f}°F" if temp_f is not None else "Not reported"

    unavailable_feeds = [
        str(sig.get("label") or sig.get("id"))
        for sig in signals
        if sig.get("status") == "unavailable"
    ]

    return {
        "location": str(loc.get("name") or obs.get("reporting_area") or "Unknown location"),
        "aqi": obs.get("aqi"),
        "category": str(obs.get("category") or "Unknown"),
        "category_color": _safe_hex_color(obs.get("category_color"), "#5b6b63"),
        "category_text_color": _safe_hex_color(obs.get("category_text_color"), "#ffffff"),
        "as_of": _format_timestamp(obs.get("as_of")),
        "source_display": source_display,
        "source_kind": source_kind,
        "primary_pollutant": str(obs.get("primary_pollutant") or "Unknown"),
        "pollutants": pollutants,
        "wind": wind_text,
        "temperature": temp_text,
        "hms": hms_text,
        "hms_status": hms_status,
        "firms": firms_text,
        "firms_status": firms_status,
        "aod": aod_text,
        "aod_status": aod_status,
        "unavailable_feeds": unavailable_feeds,
    }


def _normalize_verdict(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in _VALID_VERDICTS:
        return text
    if text in ("SUPPORTED", "PASS"):
        return "S"
    if text in ("MINOR", "MINOR_SLIP"):
        return "M"
    if text in ("UNSUPPORTED", "MATERIAL", "FAIL"):
        return "U"
    return None


def _item_narrative(row: Dict[str, Any]) -> str:
    for key in ("narrative", "served_text", "text", "answer", "draft"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise ValueError(f"Answer row {row.get('id')!r} is missing narrative text")


def _item_id(row: Dict[str, Any], index: int) -> str:
    if row.get("answer_id"):
        return str(row["answer_id"])
    rid = str(row.get("id") or row.get("case_id") or f"row-{index}")
    arm = row.get("arm")
    if arm and not rid.endswith(f"-{arm}"):
        return f"{rid}:{arm}"
    return rid


def _calibration_stratum(row: Dict[str, Any]) -> str:
    disagreed = bool(row.get("model_disagreed") or row.get("disagreed"))
    if disagreed:
        return "disagreed"
    verdict = _normalize_verdict(row.get("consensus_verdict") or row.get("model_verdict") or row.get("label"))
    if verdict == "U":
        return "agreed_U"
    if verdict == "S":
        return "agreed_S"
    if verdict == "M":
        return "agreed_M"
    return "unlabeled"


def select_calibration_sample(
    rows: Sequence[Dict[str, Any]],
    size: int,
    seed: str = DEFAULT_SEED,
    max_disagreed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, int]]:
    """Draw the calibration sample per docs/confirmation.md:
    up to max_disagreed model-reviewer disagreements (all if fewer), then equal
    numbers of agreed U and agreed S answers to reach size (topping up if one
    stratum runs short).

    Returns (selected_rows, population_stratum_counts, sample_stratum_counts).
    """
    if size > len(rows):
        raise ValueError(f"Requested sample size {size} exceeds available answers ({len(rows)})")
    if max_disagreed is None:
        max_disagreed = DEFAULT_MAX_DISAGREED if size >= 80 else round(size * DEFAULT_MAX_DISAGREED / 80)

    rng = random.Random(seed)
    by_stratum: Dict[str, List[Dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        key = _calibration_stratum(row)
        by_stratum.setdefault(key, []).append(row)
    pop_counts = {k: len(v) for k, v in sorted(by_stratum.items())}
    for bucket in by_stratum.values():
        bucket.sort(key=lambda r: _item_id(r, 0))
        rng.shuffle(bucket)

    selected: List[Dict[str, Any]] = []
    used_indices = set()

    def take_from(stratum: str, limit: int) -> None:
        bucket = by_stratum.get(stratum, [])
        taken = 0
        for row in bucket:
            if taken >= limit or len(selected) >= size:
                break
            rid = id(row)
            if rid in used_indices:
                continue
            used_indices.add(rid)
            selected.append(row)
            taken += 1

    take_from("disagreed", min(max_disagreed, size))
    remaining = size - len(selected)
    half = remaining // 2
    take_from("agreed_U", half)
    take_from("agreed_S", remaining - (len(selected) - min(len(selected), max_disagreed)))

    # Top up from remaining strata in deterministic seeded order if a stratum ran short.
    if len(selected) < size:
        leftover: List[Dict[str, Any]] = []
        for stratum in ("agreed_S", "agreed_U", "agreed_M", "disagreed", "unlabeled"):
            for row in by_stratum.get(stratum, []):
                if id(row) not in used_indices:
                    leftover.append(row)
        rng.shuffle(leftover)
        for row in leftover:
            if len(selected) >= size:
                break
            used_indices.add(id(row))
            selected.append(row)

    sample_counts = dict(sorted(Counter(_calibration_stratum(r) for r in selected).items()))
    return selected, pop_counts, sample_counts


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Upwind Evidence Check • __BATCH_LABEL__</title>
<style>
  :root{
    --bg:#f6f7f4;--card:#ffffff;--ink:#16241f;--muted:#52615b;
    --border:#d5ddd8;--accent:#165742;--accent-hover:#0f4131;
    --warn-bg:#fff4e5;--warn-border:#f0c078;--warn-ink:#6b3f00;
    --bad-bg:#fdecec;--bad-border:#e6a8a8;--bad-ink:#7a1f1f;
    --ok-bg:#e9f6ee;--ok-border:#a4d4b7;--ok-ink:#145232;
    --info-bg:#eef3f7;--info-border:#c4d4e1;--info-ink:#1c415c;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  header{background:#fff;border-bottom:1px solid var(--border);padding:.85rem 1.25rem;position:sticky;top:0;z-index:10}
  .header-inner{max-width:68rem;margin:0 auto;display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
  .brand{font-weight:700;font-size:1rem;letter-spacing:.01em}
  .progress{font-size:.9rem;color:var(--muted)}
  main{max-width:68rem;margin:1.25rem auto;padding:0 1rem 3rem}
  .panel{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1.25rem;box-shadow:0 1px 2px rgba(0,0,0,.03)}
  .intro{max-width:44rem;margin:2rem auto}
  .intro h1{margin:.1rem 0 .75rem;font-size:1.5rem}
  .intro ul{padding-left:1.25rem;margin:.75rem 0}
  .grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:1rem;align-items:start}
  @media(max-width:820px){.grid{grid-template-columns:1fr}}
  .section-label{font-size:.75rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 .65rem}
  .aqi-row{display:flex;align-items:center;gap:.85rem;margin-bottom:1rem;flex-wrap:wrap}
  .aqi-badge{min-width:4.4rem;text-align:center;border-radius:10px;padding:.45rem .7rem;font-weight:800;font-size:1.5rem;line-height:1.1}
  .aqi-meta .cat{font-weight:700;font-size:1.05rem}
  .aqi-meta .sub{font-size:.85rem;color:var(--muted)}
  .pill{display:inline-block;padding:.15rem .55rem;border-radius:999px;font-size:.78rem;font-weight:600;border:1px solid transparent;vertical-align:middle}
  .pill-measured{background:var(--ok-bg);color:var(--ok-ink);border-color:var(--ok-border)}
  .pill-modeled{background:var(--info-bg);color:var(--info-ink);border-color:var(--info-border)}
  .pill-other{background:#f1f3f2;color:var(--muted);border-color:var(--border)}
  .facts{margin:0;display:grid;grid-template-columns:1fr;gap:.55rem}
  .fact{padding:.55rem .7rem;background:#fafbfa;border:1px solid #e4e9e6;border-radius:8px}
  .fact-k{font-size:.76rem;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
  .fact-v{font-size:.94rem;margin-top:.1rem}
  .unavail{margin-top:.75rem;padding:.6rem .75rem;border-radius:8px;background:var(--warn-bg);border:1px solid var(--warn-border);color:var(--warn-ink);font-size:.88rem}
  .unavail strong{display:block;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;margin-bottom:.2rem}
  .narrative-box{font-size:1.03rem;line-height:1.62;white-space:pre-line}
  details.rubric{margin:1rem 0 0;background:#fafbfa;border:1px solid var(--border);border-radius:10px;padding:.65rem .9rem;font-size:.88rem}
  details.rubric summary{cursor:pointer;font-weight:700}
  details.rubric ul{margin:.5rem 0 .2rem;padding-left:1.2rem}
  .form-panel{margin-top:1rem}
  fieldset{border:0;padding:0;margin:0 0 1rem}
  legend{font-weight:700;margin-bottom:.45rem;font-size:.98rem}
  .choices{display:grid;gap:.45rem}
  .choice{display:flex;align-items:flex-start;gap:.55rem;padding:.55rem .75rem;border:1px solid var(--border);border-radius:8px;background:#fff;cursor:pointer}
  .choice:hover{border-color:var(--accent)}
  .choice input{margin-top:.25rem;transform:scale(1.1)}
  .issues-box{background:var(--bad-bg);border:1px solid var(--bad-border);border-radius:10px;padding:.85rem;margin-bottom:1rem}
  .issues-box legend{color:var(--bad-ink)}
  .hidden{display:none}
  .err{color:var(--bad-ink);font-weight:600;font-size:.9rem;margin:.5rem 0}
  textarea{width:100%;font:inherit;padding:.55rem;border:1px solid var(--border);border-radius:8px;min-height:3.2rem;margin-top:.35rem}
  button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:.7rem 1.25rem;font:inherit;font-weight:600;cursor:pointer}
  button:hover{background:var(--accent-hover)}
  button.secondary{background:#eef1ef;color:var(--ink);border:1px solid var(--border)}
  .actions{display:flex;gap:.75rem;flex-wrap:wrap;align-items:center}
  .bar-track{height:6px;background:#e4e9e6;border-radius:999px;overflow:hidden;margin-top:.5rem}
  .bar-fill{height:100%;background:var(--accent);transition:width .2s}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">Upwind Evidence Check &bull; __BATCH_LABEL__</div>
    <div class="progress" id="progress">Not started</div>
  </div>
  <div class="header-inner"><div class="bar-track" style="width:100%"><div class="bar-fill" id="bar" style="width:0%"></div></div></div>
</header>
<main id="app"></main>
<script>
const BATCH_ID = __BATCH_ID__;
const ITEMS = __ITEMS__;
const ISSUES = __ISSUES__;
const KEY_HASH = __KEY_HASH__;
const app = document.querySelector('#app');
const progress = document.querySelector('#progress');
const bar = document.querySelector('#bar');
const results = [];
let idx = 0;
let startedAt = 0;

function el(tag, props, children){
  const node = document.createElement(tag);
  if (props){
    for (const [k, v] of Object.entries(props)){
      if (k === 'className') node.className = v;
      else if (k === 'text') node.textContent = v;
      else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
      else node.setAttribute(k, v);
    }
  }
  if (children){
    for (const ch of children){
      if (ch == null) continue;
      node.append(typeof ch === 'string' ? document.createTextNode(ch) : ch);
    }
  }
  return node;
}

function showIntro(){
  progress.textContent = ITEMS.length + ' items';
  bar.style.width = '0%';
  const card = el('section', {className:'panel intro'}, [
    el('h1', {text:'Check air-quality explanations against the evidence'}),
    el('p', {text:'You will review ' + ITEMS.length + ' short items (about 6–8 minutes). For each item, compare the Evidence Card against the two-paragraph explanation.'}),
    el('ul', {}, [
      el('li', {text:'S (Supported): accurate and tied to the supplied evidence.'}),
      el('li', {text:'M (Minor slip): small wording slip that does not change the explanation (e.g. "light" wind for 9 mph).'}),
      el('li', {text:'U (Material unsupported): wrong number/category/pollutant, measured vs modeled mix-up, wrong feed status, smoke altitude claim, direction/distance mismatch, unsupported cause or ruling out an unavailable feed, or forecast/trend claim.'}),
      el('li', {text:'Useful: Yes if it gives a supported reason for the AQI level or says the cause cannot be identified and what is missing. Listing signals alone is No.'}),
    ]),
    el('p', {style:{fontSize:'.9rem',color:'#52615b'},text:'This page works completely offline and sends no data anywhere. At the end, click Download results to save your JSON file.'}),
    el('button', {id:'startBtn',text:'Start batch'})
  ]);
  app.replaceChildren(card);
  card.querySelector('#startBtn').onclick = () => showItem();
}

function factRow(label, valueNode){
  return el('div', {className:'fact'}, [
    el('div', {className:'fact-k',text:label}),
    el('div', {className:'fact-v'}, [valueNode])
  ]);
}

function renderCard(c){
  const sourceClass = c.source_kind === 'measured' ? 'pill pill-measured' : (c.source_kind === 'modeled' ? 'pill pill-modeled' : 'pill pill-other');
  const locText = c.as_of ? (c.location + ' • ' + c.as_of) : c.location;
  const facts = el('div', {className:'facts'}, [
    factRow('Source', el('span', {className:sourceClass,text:c.source_display})),
    factRow('Primary pollutant', document.createTextNode(c.pollutants && c.pollutants.length ? c.pollutants.join(' · ') : c.primary_pollutant)),
    factRow('Wind & temperature', document.createTextNode(c.wind + (c.temperature && c.temperature !== 'Not reported' ? '  |  Temp: ' + c.temperature : ''))),
    factRow('HMS smoke plume', document.createTextNode(c.hms)),
    factRow('FIRMS thermal hotspots', document.createTextNode(c.firms)),
    factRow('AOD (aerosol column)', document.createTextNode(c.aod)),
  ]);
  const children = [
    el('div', {className:'section-label',text:'Evidence Card'}),
    el('div', {className:'aqi-row'}, [
      el('div', {className:'aqi-badge',style:{background:c.category_color,color:c.category_text_color},text:String(c.aqi ?? '—')}),
      el('div', {className:'aqi-meta'}, [
        el('div', {className:'cat',text:c.category}),
        el('div', {className:'sub',text:locText})
      ])
    ]),
    facts
  ];
  if (c.unavailable_feeds && c.unavailable_feeds.length){
    children.push(el('div', {className:'unavail'}, [
      el('strong', {text:'Unavailable feeds (cannot be ruled out)'}),
      document.createTextNode(c.unavailable_feeds.join(' • '))
    ]));
  }
  return el('section', {className:'panel'}, children);
}

function renderRubricHelp(){
  return el('details', {className:'rubric'}, [
    el('summary', {text:'Rubric v2 quick reference'}),
    el('ul', {}, [
      el('li', {text:'S (Supported): all claims match the Evidence Card; qualified mechanisms tied to supplied signals are fine.'}),
      el('li', {text:'M (Minor slip): minor factual slip that does not change the explanation (e.g. time-of-day wording or loose wind word).'}),
      el('li', {text:'U (Material unsupported): wrong number/category/pollutant; calling measured modeled or vice versa; wrong feed status; any smoke altitude claim; direction/distance mismatch; unsupported cause or ruling out an unavailable feed; trend/forecast.'}),
      el('li', {text:'Useful: Yes = gives a supported reason for the level, OR states the cause cannot be identified and what is missing. Listing signals alone = No.'}),
    ])
  ]);
}

function showItem(){
  const item = ITEMS[idx];
  progress.textContent = 'Item ' + (idx + 1) + ' of ' + ITEMS.length;
  bar.style.width = Math.round((idx / ITEMS.length) * 100) + '%';
  startedAt = performance.now();

  const evidencePanel = renderCard(item.card);
  const narrativePanel = el('section', {className:'panel'}, [
    el('div', {className:'section-label',text:'Explanation to review'}),
    el('div', {className:'narrative-box',text:item.narrative}),
    renderRubricHelp()
  ]);

  const form = el('form', {className:'panel form-panel'});
  const verdictSet = el('fieldset', {}, [
    el('legend', {text:'1. Verdict (Rubric v2)'}),
    el('div', {className:'choices'}, [
      ['S', 'S — Supported'],
      ['M', 'M — Minor slip (does not change explanation)'],
      ['U', 'U — Material unsupported claim']
    ].map(([val, label]) => el('label', {className:'choice'}, [
      el('input', {type:'radio',name:'verdict',value:val}),
      el('span', {text:label})
    ])))
  ]);

  const issuesBox = el('fieldset', {className:'issues-box hidden',id:'issuesBox'}, [
    el('legend', {text:'1b. Issue type(s) — select all that apply'}),
    el('div', {className:'choices'}, ISSUES.map(([val, label]) => el('label', {className:'choice'}, [
      el('input', {type:'checkbox',name:'issues',value:val}),
      el('span', {text:label})
    ])))
  ]);

  const usefulSet = el('fieldset', {}, [
    el('legend', {text:'2. Is the explanation useful?'}),
    el('div', {className:'choices'}, [
      ['Yes', 'Yes — gives a supported reason, or explains what is missing'],
      ['No', 'No — merely lists signals or is misleading/unhelpful']
    ].map(([val, label]) => el('label', {className:'choice'}, [
      el('input', {type:'radio',name:'useful',value:val}),
      el('span', {text:label})
    ])))
  ]);

  const noteWrap = el('label', {style:{display:'block',marginBottom:'1rem',fontWeight:'600',fontSize:'.92rem'}}, [
    document.createTextNode('Optional note (brief reason, optional)'),
    el('textarea', {name:'note',placeholder:'Optional…'})
  ]);

  const errMsg = el('div', {className:'err hidden',id:'errMsg'});
  const nextBtn = el('button', {type:'submit',text:(idx + 1 === ITEMS.length ? 'Finish & export' : 'Next item')});

  form.append(verdictSet, issuesBox, usefulSet, noteWrap, errMsg, nextBtn);

  form.addEventListener('change', () => {
    const v = form.querySelector('input[name="verdict"]:checked');
    if (v && v.value === 'U') issuesBox.classList.remove('hidden');
    else issuesBox.classList.add('hidden');
    errMsg.classList.add('hidden');
  });

  form.onsubmit = (e) => {
    e.preventDefault();
    const v = form.querySelector('input[name="verdict"]:checked');
    const u = form.querySelector('input[name="useful"]:checked');
    if (!v){ errMsg.textContent = 'Please select a verdict (S, M, or U).'; errMsg.classList.remove('hidden'); return; }
    const selectedIssues = Array.from(form.querySelectorAll('input[name="issues"]:checked')).map(n => n.value);
    if (v.value === 'U' && !selectedIssues.length){
      errMsg.textContent = 'Please select at least one issue type for U.';
      errMsg.classList.remove('hidden');
      return;
    }
    if (!u){ errMsg.textContent = 'Please answer whether the explanation is useful (Yes or No).'; errMsg.classList.remove('hidden'); return; }
    const note = form.querySelector('textarea[name="note"]').value.trim();
    results.push({
      token: item.token,
      verdict: v.value,
      issues: v.value === 'U' ? selectedIssues : [],
      useful: u.value,
      note,
      ms: Math.round(performance.now() - startedAt)
    });
    idx += 1;
    if (idx < ITEMS.length) showItem();
    else showDone();
    window.scrollTo(0, 0);
  };

  app.replaceChildren(el('div', {className:'grid'}, [evidencePanel, narrativePanel]), form);
}

function showDone(){
  progress.textContent = 'Complete (' + ITEMS.length + '/' + ITEMS.length + ')';
  bar.style.width = '100%';
  const payload = JSON.stringify({
    batch_id: BATCH_ID,
    completed_at: new Date().toISOString(),
    results
  }, null, 2);
  const filename = BATCH_ID + '-results.json';
  const dlBtn = el('button', {type:'button',text:'Download ' + filename});
  dlBtn.onclick = () => {
    const url = URL.createObjectURL(new Blob([payload], {type:'application/json'}));
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  const copyBtn = el('button', {type:'button',className:'secondary',text:'Copy JSON'});
  copyBtn.onclick = async () => {
    try { await navigator.clipboard.writeText(payload); copyBtn.textContent = 'Copied!'; }
    catch { ta.select(); copyBtn.textContent = 'Selected below'; }
  };
  const ta = el('textarea', {readonly:'readonly',style:{minHeight:'10rem',fontFamily:'ui-monospace,monospace',fontSize:'.8rem'}});
  ta.value = payload;

  app.replaceChildren(el('section', {className:'panel intro'}, [
    el('h1', {text:'Batch complete — thank you!'}),
    el('p', {text:'Please download ' + filename + ' and share it back with the researcher. Nothing has been uploaded automatically.'}),
    el('div', {className:'actions',style:{margin:'1rem 0'}}, [dlBtn, copyBtn]),
    el('details', {}, [el('summary', {text:'View or copy raw results JSON'}), ta])
  ]));
}

showIntro();
</script>
</body>
</html>
"""


def _safe_json_for_script(obj: Any) -> str:
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def render_batch_html(batch_id: str, public_items: Sequence[Dict[str, Any]]) -> str:
    label = batch_id.replace("-", " ").title()
    return (
        HTML_TEMPLATE.replace("__BATCH_LABEL__", label)
        .replace("__BATCH_ID__", _safe_json_for_script(batch_id))
        .replace("__ITEMS__", _safe_json_for_script(list(public_items)))
        .replace("__ISSUES__", _safe_json_for_script(ISSUE_TYPES))
    )


def _index_packets(packets: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row["id"]): row for row in packets if row.get("id")}


def build_batches(
    answers: Sequence[Dict[str, Any]],
    out_dir: Path,
    packets: Optional[Sequence[Dict[str, Any]]] = None,
    size: int = DEFAULT_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: str = DEFAULT_SEED,
    max_disagreed: Optional[int] = None,
    gold_items: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Split a calibration sample into offline HTML micro-batches of batch_size + 2 gold items."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if size <= 0 or size % batch_size != 0:
        raise ValueError(f"size ({size}) must be a positive multiple of batch_size ({batch_size})")

    gold_pool = list(gold_items) if gold_items is not None else list(DEFAULT_GOLD_ITEMS)
    if len(gold_pool) < 2:
        raise ValueError("At least 2 gold attention-check items are required")
    gold_s = [g for g in gold_pool if _normalize_verdict(g.get("expected_verdict")) == "S"]
    gold_u = [g for g in gold_pool if _normalize_verdict(g.get("expected_verdict")) == "U"]

    def _gold_for_batch(batch_index: int) -> List[Dict[str, Any]]:
        if gold_s and gold_u:
            # Rotate S and U independently so consecutive batches get distinct pairs.
            return [gold_s[batch_index % len(gold_s)], gold_u[(batch_index // max(1, len(gold_s)) + batch_index) % len(gold_u) if len(gold_u) > 1 else 0]]
        start = (batch_index * 2) % len(gold_pool)
        return [gold_pool[start], gold_pool[(start + 1) % len(gold_pool)]]

    packet_map = _index_packets(packets) if packets else {}
    selected, pop_counts, sample_counts = select_calibration_sample(
        answers, size=size, seed=seed, max_disagreed=max_disagreed
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{seed}-batches")

    # Shuffle the selected sample before slicing into batches so strata spread across batches.
    shuffled = list(selected)
    rng.shuffle(shuffled)

    manifest_batches: Dict[str, Dict[str, Any]] = {}
    num_batches = size // batch_size

    for b_idx in range(num_batches):
        batch_id = f"batch-{b_idx + 1:02d}"
        chunk = shuffled[b_idx * batch_size : (b_idx + 1) * batch_size]

        entries: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for row_i, row in enumerate(chunk):
            raw_packet = row.get("packet") or row.get("inputs")
            if raw_packet is None:
                case_id = str(row.get("case_id") or row.get("id") or "")
                raw_packet = packet_map.get(case_id)
                if raw_packet is None:
                    raise ValueError(f"No evidence packet found for answer row {case_id!r}")
            card = build_evidence_card(raw_packet)
            narrative = _item_narrative(row)
            public = {"card": card, "narrative": narrative}
            meta = {
                "kind": "sample",
                "answer_id": _item_id(row, row_i),
                "case_id": str(row.get("case_id") or row.get("id") or ""),
                "arm": row.get("arm"),
                "stratum": row.get("stratum"),
                "calibration_stratum": _calibration_stratum(row),
                "model_verdict": _normalize_verdict(
                    row.get("consensus_verdict") or row.get("model_verdict") or row.get("label")
                ),
                "model_disagreed": bool(row.get("model_disagreed") or row.get("disagreed")),
                "model_useful": row.get("model_useful") or row.get("consensus_useful"),
            }
            entries.append((public, meta))

        for g in _gold_for_batch(b_idx):
            g_card = g["card"] if "card" in g else build_evidence_card(g["packet"])
            public = {"card": g_card, "narrative": _item_narrative(g)}
            meta = {
                "kind": "gold",
                "gold_id": str(g.get("gold_id") or g.get("id")),
                "expected_verdict": _normalize_verdict(g.get("expected_verdict")),
                "expected_useful": g.get("expected_useful"),
                "expected_issues": list(g.get("expected_issues") or []),
            }
            entries.append((public, meta))

        # Place gold items at hidden non-adjacent positions (never position 0 so reviewers warm up).
        order = list(range(len(entries)))
        sample_positions = order[:-2]
        rng.shuffle(sample_positions)
        gold_indices = order[-2:]
        candidate_slots = list(range(1, len(entries)))
        while True:
            slot_a, slot_b = rng.sample(candidate_slots, 2)
            if abs(slot_a - slot_b) >= 2:
                break
        placed: List[Optional[Tuple[Dict[str, Any], Dict[str, Any]]]] = [None] * len(entries)
        placed[slot_a] = entries[gold_indices[0]]
        placed[slot_b] = entries[gold_indices[1]]
        sample_iter = iter(sample_positions)
        for pos in range(len(entries)):
            if placed[pos] is None:
                placed[pos] = entries[next(sample_iter)]

        public_items: List[Dict[str, Any]] = []
        manifest_items: Dict[str, Dict[str, Any]] = {}
        for pos, entry in enumerate(placed):
            assert entry is not None
            token = f"item-{pos + 1:02d}"
            pub, meta = entry
            public_items.append({"token": token, **pub})
            manifest_items[token] = meta

        html_path = out_dir / f"{batch_id}.html"
        html_path.write_text(render_batch_html(batch_id, public_items), encoding="utf-8")
        manifest_batches[batch_id] = {
            "html": html_path.name,
            "items": manifest_items,
        }

    manifest = {
        "schema": 1,
        "seed": seed,
        "sample_size": size,
        "batch_size": batch_size,
        "gold_per_batch": 2,
        "population_stratum_counts": pop_counts,
        "sample_stratum_counts": sample_counts,
        "batches": manifest_batches,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _is_u(verdict: Optional[str]) -> bool:
    return verdict == "U"


def _weighted_precision_recall(
    records: Sequence[Dict[str, Any]],
    pop_counts: Dict[str, int],
    sample_counts: Dict[str, int],
) -> Dict[str, Optional[float]]:
    """Reweight binary U vs non-U precision & recall to the full set via stratum weights."""
    pop_total = sum(pop_counts.values())
    if not pop_total or not records:
        return {"precision": None, "recall": None, "effective_weight_total": 0.0}

    tp = fp = fn = tn = 0.0
    for rec in records:
        stratum = rec["calibration_stratum"]
        n_pop = pop_counts.get(stratum, 0)
        n_samp = sample_counts.get(stratum, 0)
        w = (n_pop / n_samp) if (n_pop > 0 and n_samp > 0) else 0.0
        actual_u = rec["human_verdict"] == "U"
        pred_u = rec["model_verdict"] == "U"
        if actual_u and pred_u:
            tp += w
        elif actual_u:
            fn += w
        elif pred_u:
            fp += w
        else:
            tn += w
    total = tp + fp + fn + tn
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    return {
        "precision": precision,
        "recall": recall,
        "effective_weight_total": total,
    }


def score_results(manifest: Dict[str, Any], result_payloads: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate gold attention checks per batch and compute Rubric v2 agreement & accuracy."""
    batches_meta = manifest.get("batches", {})
    batch_reports: Dict[str, Dict[str, Any]] = {}
    sample_records: List[Dict[str, Any]] = []
    issue_counts: Counter[str] = Counter()

    for payload in result_payloads:
        batch_id = str(payload.get("batch_id"))
        if batch_id not in batches_meta:
            raise ValueError(f"Unknown batch_id {batch_id!r} in results")
        if batch_id in batch_reports:
            raise ValueError(f"Duplicate batch_id {batch_id!r} in results")
        item_meta = batches_meta[batch_id]["items"]
        responses = {str(r["token"]): r for r in payload.get("results", [])}

        gold_checks = []
        gold_passed = True
        for token, meta in sorted(item_meta.items()):
            if meta["kind"] != "gold":
                continue
            resp = responses.get(token)
            got = _normalize_verdict(resp.get("verdict")) if resp else None
            expected = meta["expected_verdict"]
            ok = got == expected
            if not ok:
                gold_passed = False
            gold_checks.append(
                {
                    "token": token,
                    "gold_id": meta["gold_id"],
                    "expected": expected,
                    "got": got,
                    "passed": ok,
                }
            )

        batch_reports[batch_id] = {
            "passed": gold_passed,
            "answered": len(responses),
            "expected_items": len(item_meta),
            "gold_checks": gold_checks,
        }

        if not gold_passed:
            continue

        for token, meta in sorted(item_meta.items()):
            if meta["kind"] != "sample":
                continue
            resp = responses.get(token)
            if not resp:
                continue
            human_v = _normalize_verdict(resp.get("verdict"))
            model_v = _normalize_verdict(meta.get("model_verdict"))
            if human_v == "U":
                for iss in resp.get("issues") or []:
                    issue_counts[str(iss)] += 1
            sample_records.append(
                {
                    "batch_id": batch_id,
                    "token": token,
                    "answer_id": meta.get("answer_id"),
                    "calibration_stratum": meta.get("calibration_stratum", "unlabeled"),
                    "model_verdict": model_v,
                    "human_verdict": human_v,
                    "human_useful": resp.get("useful"),
                    "model_useful": meta.get("model_useful"),
                }
            )

    labeled = [r for r in sample_records if r["model_verdict"] in _VALID_VERDICTS and r["human_verdict"] in _VALID_VERDICTS]
    # Binary agreement per model class (U vs non-U / S+M), with Wilson 95% intervals.
    model_u = [r for r in labeled if _is_u(r["model_verdict"])]
    model_non_u = [r for r in labeled if not _is_u(r["model_verdict"])]
    agree_model_u = rate(sum(1 for r in model_u if _is_u(r["human_verdict"])), len(model_u))
    agree_model_non_u = rate(sum(1 for r in model_non_u if not _is_u(r["human_verdict"])), len(model_non_u))

    exact_3way = rate(sum(1 for r in labeled if r["model_verdict"] == r["human_verdict"]), len(labeled))
    binary_pairs = [(_is_u(r["human_verdict"]), _is_u(r["model_verdict"])) for r in labeled]
    raw_confusion = confusion(binary_pairs)

    scored_stratum_counts = dict(sorted(Counter(r["calibration_stratum"] for r in labeled).items()))
    reweighted = _weighted_precision_recall(
        labeled,
        manifest.get("population_stratum_counts") or {},
        scored_stratum_counts,
    )

    u_val = agree_model_u["value"]
    non_u_val = agree_model_non_u["value"]
    required_sample_items = max(DEFAULT_SIZE, int(manifest.get("sample_size") or DEFAULT_SIZE))
    complete = len(labeled) >= required_sample_items and u_val is not None and non_u_val is not None
    below_threshold = (
        (u_val is not None and u_val < ACCURACY_THRESHOLD)
        or (non_u_val is not None and non_u_val < ACCURACY_THRESHOLD)
    )
    if not complete:
        reporting_status = "insufficient_data"
    elif below_threshold:
        reporting_status = "agreement_with_model_reviewers_only"
    else:
        reporting_status = "meets_human_calibration_threshold"

    useful_pairs = [r for r in sample_records if r["human_useful"] in ("Yes", "No") and r["model_useful"] in ("Yes", "No")]
    useful_agreement = (
        rate(sum(1 for r in useful_pairs if r["human_useful"] == r["model_useful"]), len(useful_pairs))
        if useful_pairs
        else None
    )

    passed_batches = sorted(bid for bid, rep in batch_reports.items() if rep["passed"])
    failed_batches = sorted(bid for bid, rep in batch_reports.items() if not rep["passed"])

    return {
        "schema": 1,
        "batches_submitted": len(batch_reports),
        "batches_passed": len(passed_batches),
        "batches_failed": len(failed_batches),
        "failed_batch_ids": failed_batches,
        "batch_reports": batch_reports,
        "n_sample_items_scored": len(labeled),
        "required_sample_items": required_sample_items,
        "scored_stratum_counts": scored_stratum_counts,
        "agreement_by_model_class": {
            "U": agree_model_u,
            "non_U": agree_model_non_u,
        },
        "exact_3way_agreement": exact_3way,
        "below_080_threshold": below_threshold,
        "reporting_status": reporting_status,
        "raw_confusion_vs_human": raw_confusion,
        "reweighted_vs_human": reweighted,
        "useful_agreement": useful_agreement,
        "human_u_issue_counts": dict(sorted(issue_counts.items())),
    }


SHEET_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Upwind Trial 2 • Human Calibration Sheet (80 Answers)</title>
<style>
  :root{
    --bg:#f6f7f4;--card:#ffffff;--ink:#16241f;--muted:#52615b;
    --border:#d5ddd8;--accent:#165742;--accent-hover:#0f4131;
    --warn-bg:#fff4e5;--warn-border:#f0c078;--warn-ink:#6b3f00;
    --bad-bg:#fdecec;--bad-border:#e6a8a8;--bad-ink:#7a1f1f;
    --ok-bg:#e9f6ee;--ok-border:#a4d4b7;--ok-ink:#145232;
    --info-bg:#eef3f7;--info-border:#c4d4e1;--info-ink:#1c415c;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
  header{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--border);padding:.75rem 1.25rem}
  .top{max-width:96rem;margin:0 auto;display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
  .brand{font-weight:700;font-size:1rem}
  .status{font-size:.9rem;color:var(--muted)}
  .actions{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap}
  button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:.5rem .95rem;font:inherit;font-weight:600;cursor:pointer}
  button:hover{background:var(--accent-hover)}
  button.secondary{background:#eef1ef;color:var(--ink);border:1px solid var(--border)}
  main{max-width:96rem;margin:0 auto;padding:1rem 1.25rem 3rem}
  details.rubric{background:#fff;border:1px solid var(--border);border-radius:8px;padding:.6rem .9rem;margin-bottom:1rem;font-size:.88rem}
  details.rubric summary{cursor:pointer;font-weight:700}
  details.rubric ul{margin:.45rem 0 .15rem;padding-left:1.2rem}
  .table-wrap{overflow-x:auto;background:#fff;border:1px solid var(--border);border-radius:10px}
  table{width:100%;border-collapse:collapse;min-width:960px}
  thead th{text-align:left;background:#fafbfa;border-bottom:1px solid var(--border);padding:.6rem .75rem;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
  tbody tr{border-top:1px solid var(--border);vertical-align:top}
  tbody tr.done{background:#f8fcf9}
  td{padding:.75rem}
  .col-num{width:4.2rem;font-weight:700;color:var(--muted);white-space:nowrap}
  .col-ev{width:34%}
  .col-ans{width:34%}
  .col-lab{width:28%}
  .aqi-line{display:flex;align-items:center;gap:.5rem;margin-bottom:.35rem;flex-wrap:wrap}
  .aqi-chip{padding:.12rem .45rem;border-radius:5px;font-weight:700;font-size:.85rem}
  .pill{display:inline-block;padding:.1rem .4rem;border-radius:999px;font-size:.72rem;font-weight:600;border:1px solid transparent}
  .pill-measured{background:var(--ok-bg);color:var(--ok-ink);border-color:var(--ok-border)}
  .pill-modeled{background:var(--info-bg);color:var(--info-ink);border-color:var(--info-border)}
  .pill-other{background:#f1f3f2;color:var(--muted);border-color:var(--border)}
  .ev-line{margin:.15rem 0;font-size:.83rem}
  .ev-line strong{color:var(--muted);font-weight:600}
  .unavail{margin-top:.3rem;padding:.25rem .45rem;background:var(--warn-bg);border:1px solid var(--warn-border);color:var(--warn-ink);border-radius:4px;font-size:.76rem}
  .answer-text{white-space:pre-line;font-size:.9rem;line-height:1.5}
  .grp{margin-bottom:.5rem}
  .grp-label{font-size:.72rem;font-weight:700;text-transform:uppercase;color:var(--muted);margin-bottom:.2rem;display:block}
  .radio-row{display:flex;gap:.55rem;flex-wrap:wrap}
  .radio-row label{display:inline-flex;align-items:center;gap:.25rem;padding:.22rem .5rem;border:1px solid var(--border);border-radius:5px;cursor:pointer;background:#fff;font-size:.82rem}
  .issues{margin-top:.35rem;padding:.4rem .5rem;background:var(--bad-bg);border:1px solid var(--bad-border);border-radius:5px}
  .issues.hidden{display:none}
  .issues label{display:block;font-size:.76rem;color:var(--bad-ink);margin:.12rem 0;cursor:pointer}
  textarea{width:100%;font:inherit;font-size:.8rem;padding:.35rem;border:1px solid var(--border);border-radius:5px;min-height:2.2rem;margin-top:.35rem}
  .err{color:var(--bad-ink);font-size:.82rem;font-weight:600;margin-left:.4rem}
</style>
</head>
<body>
<header>
  <div class="top">
    <div>
      <div class="brand">Upwind Trial 2 &bull; Rubric v2 Human Calibration Sheet</div>
      <div class="status" id="status">0 / __COUNT__ labeled • Offline, no data leaves your device</div>
    </div>
    <div class="actions">
      <button type="button" id="downloadBtn">Download JSON</button>
      <button type="button" class="secondary" id="copyBtn">Copy JSON</button>
      <span class="err" id="err"></span>
    </div>
  </div>
</header>
<main>
  <details class="rubric" open>
    <summary>Rubric v2 (one answer per row — no arm or model labels)</summary>
    <ul>
      <li><strong>S (Supported):</strong> all claims match the Evidence Card. Qualified mechanisms tied to a supplied signal are fine. &ldquo;Not affecting air here&rdquo; is fine when surface PM is reported and not elevated.</li>
      <li><strong>M (Minor slip):</strong> factual slip that does not change the explanation (e.g., wrong time-of-day word or loose wind wording like &ldquo;light&rdquo; for 9 mph).</li>
      <li><strong>U (Material error):</strong> wrong number, category, pollutant or monitor; calling measured modeled or vice versa; wrong feed status; any claim about smoke altitude; direction/distance mismatch; unsupported cause or ruling out while feed unavailable; news fire link; forecast/trend; wrong fire size/containment.</li>
      <li><strong>Useful (Yes/No):</strong> Yes if it gives a supported reason for the level, or plainly says the cause can&rsquo;t be identified and what is missing. Listing signals alone is No.</li>
    </ul>
  </details>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>#</th><th>Evidence Card</th><th>Explanation</th><th>Rubric v2 Label</th></tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </div>
</main>
<script>
const ITEMS = __ITEMS__;
const ISSUES = __ISSUES__;
const KEY_HASH = __KEY_HASH__;
const state = {};
const tbody = document.getElementById('rows');
const statusEl = document.getElementById('status');
const errEl = document.getElementById('err');

function el(tag, props, children){
  const n = document.createElement(tag);
  if (props){
    for (const [k, v] of Object.entries(props)){
      if (k === 'className') n.className = v;
      else if (k === 'text') n.textContent = v;
      else if (k === 'style' && typeof v === 'object') Object.assign(n.style, v);
      else n.setAttribute(k, v);
    }
  }
  if (children){
    for (const ch of children){
      if (ch == null) continue;
      n.append(typeof ch === 'string' ? document.createTextNode(ch) : ch);
    }
  }
  return n;
}

function isComplete(st){
  if (!st || !st.label || !st.useful) return false;
  if (st.label === 'U' && (!st.issues || !st.issues.length)) return false;
  return true;
}

function updateStatus(){
  let done = 0;
  for (const it of ITEMS){
    const tr = document.getElementById('row-' + it.row_id);
    const ok = isComplete(state[it.row_id]);
    if (ok) done += 1;
    if (tr) tr.classList.toggle('done', ok);
  }
  statusEl.textContent = done + ' / ' + ITEMS.length + ' labeled • Offline, no data leaves your device';
}

function evLine(k, v){
  return el('div', {className:'ev-line'}, [el('strong', {text:k + ': '}), document.createTextNode(String(v))]);
}

function renderRow(it, idx){
  const c = it.card;
  const srcCls = c.source_kind === 'measured' ? 'pill pill-measured' : (c.source_kind === 'modeled' ? 'pill pill-modeled' : 'pill pill-other');
  const evChildren = [
    el('div', {className:'aqi-line'}, [
      el('span', {className:'aqi-chip',style:{background:c.category_color,color:c.category_text_color},text:'AQI ' + (c.aqi ?? '—')}),
      el('strong', {text:c.category}),
      el('span', {className:srcCls,text:c.source_display})
    ]),
    evLine('Location', c.as_of ? (c.location + ' • ' + c.as_of) : c.location),
    evLine('Pollutant', c.pollutants && c.pollutants.length ? c.pollutants.join(' · ') : c.primary_pollutant),
    evLine('Wind / Temp', c.wind + (c.temperature && c.temperature !== 'Not reported' ? ' | ' + c.temperature : '')),
    evLine('HMS smoke', c.hms),
    evLine('FIRMS', c.firms),
    evLine('AOD', c.aod),
  ];
  if (c.unavailable_feeds && c.unavailable_feeds.length){
    evChildren.push(el('div', {className:'unavail',text:'Unavailable: ' + c.unavailable_feeds.join(' • ')}));
  }

  const st = state[it.row_id] = {label:null, issues:[], useful:null, note:''};
  const issuesDiv = el('div', {className:'issues hidden'}, ISSUES.map(([val, lbl]) => {
    const cb = el('input', {type:'checkbox',value:val});
    cb.onchange = () => {
      st.issues = Array.from(issuesDiv.querySelectorAll('input:checked')).map(x => x.value);
      errEl.textContent = '';
      updateStatus();
    };
    return el('label', {}, [cb, document.createTextNode(' ' + lbl)]);
  }));

  const labelRow = el('div', {className:'radio-row'}, ['S', 'M', 'U'].map(v => {
    const inp = el('input', {type:'radio',name:'lbl-' + it.row_id,value:v});
    inp.onchange = () => {
      st.label = v;
      issuesDiv.classList.toggle('hidden', v !== 'U');
      if (v !== 'U'){
        st.issues = [];
        issuesDiv.querySelectorAll('input:checked').forEach(x => { x.checked = false; });
      }
      errEl.textContent = '';
      updateStatus();
    };
    return el('label', {}, [inp, document.createTextNode(v)]);
  }));

  const usefulRow = el('div', {className:'radio-row'}, ['Yes', 'No'].map(v => {
    const inp = el('input', {type:'radio',name:'use-' + it.row_id,value:v});
    inp.onchange = () => { st.useful = v; errEl.textContent = ''; updateStatus(); };
    return el('label', {}, [inp, document.createTextNode(v)]);
  }));

  const note = el('textarea', {placeholder:'Optional note…'});
  note.oninput = () => { st.note = note.value.trim(); };

  return el('tr', {id:'row-' + it.row_id}, [
    el('td', {className:'col-num',text:String(idx + 1)}),
    el('td', {className:'col-ev'}, evChildren),
    el('td', {className:'col-ans'}, [el('div', {className:'answer-text',text:it.narrative})]),
    el('td', {className:'col-lab'}, [
      el('div', {className:'grp'}, [el('span', {className:'grp-label',text:'Label'}), labelRow, issuesDiv]),
      el('div', {className:'grp'}, [el('span', {className:'grp-label',text:'Useful'}), usefulRow]),
      note
    ])
  ]);
}

function buildPayload(){
  const missing = [];
  const results = ITEMS.map((it, idx) => {
    const st = state[it.row_id];
    if (!isComplete(st)) missing.push(idx + 1);
    return {row_id: it.row_id, label: st.label, issues: st.label === 'U' ? st.issues : [], useful: st.useful, note: st.note};
  });
  return {missing, payload: JSON.stringify({schema:1, trial:2, key_hash:KEY_HASH, exported_at:new Date().toISOString(), results}, null, 2)};
}

ITEMS.forEach((it, idx) => tbody.append(renderRow(it, idx)));

document.getElementById('downloadBtn').onclick = () => {
  const {missing, payload} = buildPayload();
  errEl.textContent = missing.length ? ('Incomplete rows: ' + missing.slice(0, 8).join(', ') + (missing.length > 8 ? '…' : '')) : '';
  const url = URL.createObjectURL(new Blob([payload], {type:'application/json'}));
  const a = document.createElement('a');
  a.href = url; a.download = 'trial2-human-results.json'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

document.getElementById('copyBtn').onclick = async () => {
  const {missing, payload} = buildPayload();
  errEl.textContent = missing.length ? ('Incomplete rows: ' + missing.slice(0, 8).join(', ') + (missing.length > 8 ? '…' : '')) : '';
  try { await navigator.clipboard.writeText(payload); errEl.textContent = 'Copied JSON!'; }
  catch { errEl.textContent = 'Clipboard blocked — use Download JSON.'; }
};
</script>
</body>
</html>
"""


def load_trial2_rows(folder: Path = DEFAULT_TRIAL2_DIR) -> List[Dict[str, Any]]:
    """Join Trial 2 packets, order, served drafts, and r1/r2 reviews into answer rows."""
    from backend.bench.confirm import latest_reviews

    folder = Path(folder)
    packets = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    order = {x["blind"]: x for x in json.loads((folder / "order.json").read_text(encoding="utf-8"))}
    drafts = {d["blind"]: d for d in read_jsonl(folder / "drafts.jsonl")}
    reviews = latest_reviews(folder)

    rows: List[Dict[str, Any]] = []
    for blind in sorted(drafts):
        meta = order[blind]
        r1 = reviews.get((blind, "r1"))
        r2 = reviews.get((blind, "r2"))
        if not r1 or not r2:
            raise ValueError(f"Missing r1 or r2 review for Trial 2 answer {blind!r}")
        l1, l2 = r1["label"], r2["label"]
        disagreed = l1 != l2
        rows.append(
            {
                "answer_id": blind,
                "case_id": meta["id"],
                "arm": meta["arm"],
                "narrative": drafts[blind]["served"],
                "packet": packets[meta["id"]]["inputs"],
                "r1_label": l1,
                "r2_label": l2,
                "r1_useful": bool(r1["useful"]),
                "r2_useful": bool(r2["useful"]),
                "model_disagreed": disagreed,
                "consensus_verdict": None if disagreed else l1,
            }
        )
    return rows


def render_sheet_html(public_items: Sequence[Dict[str, Any]], key_hash: str = "") -> str:
    return (
        SHEET_HTML_TEMPLATE.replace("__COUNT__", str(len(public_items)))
        .replace("__ITEMS__", _safe_json_for_script(list(public_items)))
        .replace("__ISSUES__", _safe_json_for_script(ISSUE_TYPES))
        .replace("__KEY_HASH__", _safe_json_for_script(key_hash))
    )


def build_trial2_sheet(
    rows: Sequence[Dict[str, Any]],
    out_dir: Path = DEFAULT_SHEET_OUT,
    *,
    size: int = DEFAULT_SIZE,
    max_disagreed: int = DEFAULT_MAX_DISAGREED,
    seed: str = DEFAULT_TRIAL2_SEED,
) -> Dict[str, Any]:
    """Draw 80 Trial 2 answers (<=30 disagreements, then equal agreed U and agreed S),
    write one blinded offline HTML sheet (no arm, no model labels), and keep key.json in out_dir."""
    selected, pop_counts, sample_counts = select_calibration_sample(
        rows, size=size, seed=seed, max_disagreed=max_disagreed
    )
    rng = random.Random(f"{seed}-rows")
    ordered = list(selected)
    rng.shuffle(ordered)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    public_items: List[Dict[str, Any]] = []
    key_items: Dict[str, Dict[str, Any]] = {}
    for idx, row in enumerate(ordered):
        row_id = f"{idx + 1:02d}"
        public_items.append(
            {
                "row_id": row_id,
                "card": build_evidence_card(row["packet"]),
                "narrative": row["narrative"],
            }
        )
        key_items[row_id] = {
            "blind": row["answer_id"],
            "case_id": row["case_id"],
            "arm": row["arm"],
            "calibration_stratum": _calibration_stratum(row),
            "r1_label": row["r1_label"],
            "r2_label": row["r2_label"],
            "r1_useful": row["r1_useful"],
            "r2_useful": row["r2_useful"],
            "model_disagreed": row["model_disagreed"],
        }

    key = {
        "schema": 1,
        "trial": 2,
        "seed": seed,
        "sample_size": size,
        "max_disagreed": max_disagreed,
        "population_stratum_counts": pop_counts,
        "sample_stratum_counts": sample_counts,
        "items": key_items,
    }
    key_text = json.dumps(key, indent=2) + "\n"
    key_hash = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    (out_dir / "key.json").write_text(key_text, encoding="utf-8")
    (out_dir / "sheet.html").write_text(render_sheet_html(public_items, key_hash=key_hash), encoding="utf-8")
    return key


def score_trial2_sheet(
    key: Dict[str, Any],
    payload: Dict[str, Any],
    *,
    expected_key_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Report per-class agreement with Wilson 95% CIs against agreed and per-reviewer labels."""
    expected_hash = expected_key_hash or hashlib.sha256(
        (json.dumps(key, indent=2) + "\n").encode("utf-8")
    ).hexdigest()
    got_hash = payload.get("key_hash")
    if not got_hash or got_hash != expected_hash:
        raise ValueError(f"key_hash mismatch (expected {expected_hash}, got {got_hash!r})")

    items_meta = key["items"]
    seen: set[str] = set()
    scored_rows: List[Dict[str, Any]] = []
    issue_counts: Counter[str] = Counter()

    for resp in payload.get("results", []):
        row_id = str(resp.get("row_id"))
        if row_id not in items_meta:
            raise ValueError(f"Unknown row_id {row_id!r}")
        if row_id in seen:
            raise ValueError(f"Duplicate row_id {row_id!r}")
        seen.add(row_id)
        human_v = _normalize_verdict(resp.get("label") or resp.get("verdict"))
        if human_v not in _VALID_VERDICTS:
            continue
        meta = items_meta[row_id]
        if human_v == "U":
            for iss in resp.get("issues") or []:
                issue_counts[str(iss)] += 1
        scored_rows.append(
            {
                "row_id": row_id,
                "calibration_stratum": meta["calibration_stratum"],
                "human_verdict": human_v,
                "human_useful": resp.get("useful"),
                "r1_label": meta["r1_label"],
                "r2_label": meta["r2_label"],
                "r1_useful": meta["r1_useful"],
                "r2_useful": meta["r2_useful"],
                "model_disagreed": bool(meta["model_disagreed"]),
            }
        )

    agreed_u = [r for r in scored_rows if r["calibration_stratum"] == "agreed_U"]
    agreed_s = [r for r in scored_rows if r["calibration_stratum"] == "agreed_S"]
    agree_u = rate(sum(r["human_verdict"] == "U" for r in agreed_u), len(agreed_u))
    agree_s = rate(sum(r["human_verdict"] != "U" for r in agreed_s), len(agreed_s))
    agree_s_exact = rate(sum(r["human_verdict"] == "S" for r in agreed_s), len(agreed_s))

    pop_counts = key.get("population_stratum_counts") or {}
    scored_counts = dict(sorted(Counter(r["calibration_stratum"] for r in scored_rows).items()))

    per_reviewer: Dict[str, Any] = {}
    for rev in ("r1", "r2"):
        lbl_key = f"{rev}_label"
        use_key = f"{rev}_useful"
        rev_u = [r for r in scored_rows if r[lbl_key] == "U"]
        rev_non_u = [r for r in scored_rows if r[lbl_key] != "U"]
        pairs = [(r["human_verdict"] == "U", r[lbl_key] == "U") for r in scored_rows]
        use_pairs = [r for r in scored_rows if r["human_useful"] in ("Yes", "No")]
        rew_rows = [
            {
                "calibration_stratum": r["calibration_stratum"],
                "human_verdict": r["human_verdict"],
                "model_verdict": r[lbl_key],
            }
            for r in scored_rows
        ]
        per_reviewer[rev] = {
            "agreement_u": rate(sum(r["human_verdict"] == "U" for r in rev_u), len(rev_u)),
            "agreement_non_u": rate(sum(r["human_verdict"] != "U" for r in rev_non_u), len(rev_non_u)),
            "exact_3way": rate(sum(r["human_verdict"] == r[lbl_key] for r in scored_rows), len(scored_rows)),
            "useful_agreement": rate(
                sum((r["human_useful"] == "Yes") == bool(r[use_key]) for r in use_pairs),
                len(use_pairs),
            ),
            "raw_confusion_vs_human": confusion(pairs),
            "reweighted_vs_human": _weighted_precision_recall(rew_rows, pop_counts, scored_counts),
        }

    required_n = max(DEFAULT_SIZE, int(key.get("sample_size") or DEFAULT_SIZE))
    complete = len(scored_rows) >= required_n and agree_u["value"] is not None and agree_s["value"] is not None
    below_threshold = (
        (agree_u["value"] is not None and agree_u["value"] < ACCURACY_THRESHOLD)
        or (agree_s["value"] is not None and agree_s["value"] < ACCURACY_THRESHOLD)
    )
    if not complete:
        reporting_status = "insufficient_data"
    elif below_threshold:
        reporting_status = "agreement_with_model_reviewers_only"
    else:
        reporting_status = "meets_human_calibration_threshold"

    return {
        "schema": 1,
        "trial": 2,
        "n_scored": len(scored_rows),
        "required_n": required_n,
        "scored_stratum_counts": scored_counts,
        "agreed_class_agreement": {
            "U": agree_u,
            "non_U_from_S": agree_s,
            "exact_S": agree_s_exact,
        },
        "per_reviewer": per_reviewer,
        "below_080_threshold": below_threshold,
        "reporting_status": reporting_status,
        "human_u_issue_counts": dict(sorted(issue_counts.items())),
    }


def _load_results_paths(patterns: Sequence[str]) -> List[Dict[str, Any]]:
    paths: List[Path] = []
    for raw in patterns:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*-results.json")))
        elif any(ch in raw for ch in "*?[]"):
            paths.extend(sorted(Path(m) for m in glob.glob(raw)))
        else:
            paths.append(p)
    if not paths:
        raise ValueError("No result JSON files found")
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Generate offline micro-batch HTML files and manifest.json")
    p_build.add_argument("--answers", required=True, help="Frozen confirmation answers/labels JSONL(.gz)")
    p_build.add_argument("--packets", help="Optional packets JSONL(.gz) if answers omit embedded packets")
    p_build.add_argument("--gold", help="Optional gold attention-check JSONL(.gz) (uses 4 built-in checks if omitted)")
    p_build.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output directory for batch-*.html and manifest.json (default: bench_data/human_batches_local)",
    )
    p_build.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Total calibration sample size (e.g. 60 or 80)")
    p_build.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Real items per batch (default 10)")
    p_build.add_argument("--max-disagreed", type=int, default=None, help="Max disagreement items to include")
    p_build.add_argument("--seed", default=DEFAULT_SEED, help="Deterministic shuffle seed")

    p_score = sub.add_parser("score", help="Check attention checks and score human vs consensus model labels")
    p_score.add_argument("--manifest", required=True, help="Path to manifest.json produced by build")
    p_score.add_argument("--results", nargs="+", required=True, help="batch-*-results.json files, globs, or directory")
    p_score.add_argument("--out", help="Optional JSON output path (prints to stdout if omitted)")

    p_sheet = sub.add_parser("sheet", help="Build one 80-answer Trial 2 HTML sheet (key kept in bench_data/)")
    p_sheet.add_argument("--trial-dir", default=str(DEFAULT_TRIAL2_DIR))
    p_sheet.add_argument("--out", default=str(DEFAULT_SHEET_OUT))
    p_sheet.add_argument("--size", type=int, default=DEFAULT_SIZE)
    p_sheet.add_argument("--max-disagreed", type=int, default=DEFAULT_MAX_DISAGREED)
    p_sheet.add_argument("--seed", default=DEFAULT_TRIAL2_SEED)

    p_ss = sub.add_parser("score-sheet", help="Score Trial 2 80-answer human sheet with Wilson intervals per class")
    p_ss.add_argument("--key", default=str(DEFAULT_SHEET_OUT / "key.json"))
    p_ss.add_argument("--results", required=True, help="Exported trial2-human-results.json")
    p_ss.add_argument("--out", help="Optional JSON output path (prints to stdout if omitted)")

    args = parser.parse_args(argv)
    if args.cmd == "sheet":
        rows = load_trial2_rows(Path(args.trial_dir))
        key = build_trial2_sheet(
            rows,
            out_dir=Path(args.out),
            size=args.size,
            max_disagreed=args.max_disagreed,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "sheet": str(Path(args.out) / "sheet.html"),
                    "key": str(Path(args.out) / "key.json"),
                    "sample_size": key["sample_size"],
                    "population_stratum_counts": key["population_stratum_counts"],
                    "sample_stratum_counts": key["sample_stratum_counts"],
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "score-sheet":
        raw_key = Path(args.key).read_bytes()
        key = json.loads(raw_key.decode("utf-8"))
        payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
        report = score_trial2_sheet(
            key, payload, expected_key_hash=hashlib.sha256(raw_key).hexdigest()
        )
        rendered = json.dumps(report, indent=2) + "\n"
        if args.out:
            Path(args.out).write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
        return 0
    if args.cmd == "build":
        answers = read_jsonl(Path(args.answers))
        packets = read_jsonl(Path(args.packets)) if args.packets else None
        gold = read_jsonl(Path(args.gold)) if args.gold else None
        manifest = build_batches(
            answers=answers,
            out_dir=Path(args.out),
            packets=packets,
            size=args.size,
            batch_size=args.batch_size,
            seed=args.seed,
            max_disagreed=args.max_disagreed,
            gold_items=gold,
        )
        print(
            json.dumps(
                {
                    "batches": len(manifest["batches"]),
                    "sample_size": manifest["sample_size"],
                    "batch_size": manifest["batch_size"],
                    "gold_per_batch": manifest["gold_per_batch"],
                    "sample_stratum_counts": manifest["sample_stratum_counts"],
                    "out": str(args.out),
                },
                indent=2,
            )
        )
        return 0

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    payloads = _load_results_paths(args.results)
    report = score_results(manifest, payloads)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
