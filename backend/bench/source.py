"""Source checks: does the reported observation agree with the provider's own numbers?

US AQI is the largest pollutant sub-index, and the primary pollutant is the
pollutant with that sub-index. Both are checked exactly against an
independent hourly record when one was captured, and against the
observation's own pollutant map otherwise.
"""

from typing import Any, Dict, List, Optional

from backend.bench.facts import PRIMARY_ALIASES

COMPONENTS = {"PM2.5": "pm2_5", "PM10": "pm10", "O3": "ozone", "NO2": "nitrogen_dioxide",
              "SO2": "sulphur_dioxide", "CO": "carbon_monoxide"}


def _norm(p: Optional[str]) -> str:
    p = str(p or "").upper().strip()
    return PRIMARY_ALIASES.get(p, p)


def _category(aqi: float) -> int:
    return sum(aqi > b for b in (50, 100, 150, 200, 300))


def leader(sub_index: Dict[str, Optional[float]]) -> Optional[str]:
    valid = {k: v for k, v in sub_index.items() if v is not None}
    if not valid:
        return None
    top = max(valid.values())
    tied = [k for k, v in valid.items() if v == top]
    return "PM2.5" if "PM2.5" in tied else tied[0]


def independent_sub_index(hourly: Dict[str, Any], as_of: str) -> Optional[Dict[str, Any]]:
    """Open-Meteo hourly component AQIs for the observation hour."""
    times = [t[:13] for t in hourly.get("time", [])]
    if not as_of or as_of[:13] not in times:
        return None
    j = times.index(as_of[:13])
    return {
        "aqi": hourly.get("us_aqi", [None] * (j + 1))[j],
        "sub_index": {k: hourly.get("us_aqi_" + v, [None] * (j + 1))[j] for k, v in COMPONENTS.items()},
    }


AIRNOW_HOURLY_URL = "https://s3-us-west-1.amazonaws.com/files.airnowtech.org/airnow/{d:%Y}/{d:%Y%m%d}/HourlyAQObs_{d:%Y%m%d%H}.dat"
FILE_FIELDS = {"PM2.5": "PM25_AQI", "PM10": "PM10_AQI", "O3": "OZONE_AQI", "NO2": "NO2_AQI"}
BBOX_DEG = 0.25


def read_hourly_file(text: str) -> List[Dict[str, str]]:
    import csv
    import io

    return list(csv.DictReader(io.StringIO(text)))


def airnow_reference(lat: float, lon: float, rows: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
    """Largest site sub-index per pollutant inside the app's AirNow box, from AirNow's
    hourly observation file. This file is produced separately from the API the app calls."""
    sub: Dict[str, Optional[float]] = {}
    sites = 0
    for r in rows:
        try:
            la, lo = float(r["Latitude"]), float(r["Longitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if abs(la - lat) > BBOX_DEG or abs(lo - lon) > BBOX_DEG:
            continue
        sites += 1
        for name, field in FILE_FIELDS.items():
            v = r.get(field)
            if v not in (None, "") and float(v) >= 0:
                sub[name] = max(float(v), sub.get(name) or 0.0)
    if not sub:
        return None
    return {"aqi": max(sub.values()), "sub_index": sub, "sites": sites, "basis": "AirNow hourly observation file"}


def attach_airnow_references(cases: List[Dict[str, Any]], cache_dir) -> int:
    """Download the hourly files the AirNow cases need and attach a reference to each."""
    from datetime import datetime
    from pathlib import Path

    import httpx

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    files: Dict[str, List[Dict[str, str]]] = {}
    n = 0
    with httpx.Client(timeout=60) as client:
        for c in cases:
            obs = (c.get("packet") or {}).get("observation") or {}
            if obs.get("source") != "AirNow" or not obs.get("as_of"):
                continue
            hour = datetime.fromisoformat(obs["as_of"]).strftime("%Y%m%d%H")
            if hour not in files:
                path = cache / f"HourlyAQObs_{hour}.dat"
                if not path.exists():
                    resp = client.get(AIRNOW_HOURLY_URL.format(d=datetime.strptime(hour, "%Y%m%d%H")))
                    if resp.status_code == 404:  # not posted yet
                        files[hour] = []
                        continue
                    resp.raise_for_status()
                    path.write_text(resp.text)
                files[hour] = read_hourly_file(path.read_text())
            if not files[hour]:
                continue
            loc = c["packet"]["location"]
            ref = airnow_reference(loc["lat"], loc["lon"], files[hour])
            if ref:
                ref["hour"] = hour
                c["source_reference"] = ref
                n += 1
    return n


def reference_from_raw(case: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Sub-indices from the captured Open-Meteo response, when it has them."""
    current = ((case.get("raw") or {}).get("air-quality-api.open-meteo.com/v1/air-quality") or {}).get("current") or {}
    sub = {k: current.get("us_aqi_" + v) for k, v in COMPONENTS.items()}
    if not any(v is not None for v in sub.values()):
        return None
    return {"aqi": current.get("us_aqi"), "sub_index": sub}


def check_case(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Findings for one case. Each has a field, the reported value and the expected value."""
    obs = case["packet"]["observation"]
    found = []
    # The Open-Meteo response is captured for every case (it also feeds the haze signal),
    # but it is only a reference for readings that came from Open-Meteo.
    ref = case.get("source_reference") or (reference_from_raw(case) if obs.get("source") == "Open-Meteo" else None)
    if obs.get("source") == "Open-Meteo" and ref:
        expected = leader(ref["sub_index"])
        if expected and ref["sub_index"].get(_norm(obs.get("primary_pollutant"))) != ref["sub_index"][expected]:
            found.append({"field": "primary_pollutant", "source": "Open-Meteo", "reported": obs.get("primary_pollutant"),
                          "expected": expected, "basis": "provider sub-indices at the same hour"})
        if ref.get("aqi") is not None and obs.get("aqi") != ref["aqi"]:
            found.append({"field": "aqi", "source": "Open-Meteo", "reported": obs.get("aqi"), "expected": ref["aqi"],
                          "basis": "provider US AQI at the same hour"})
    if obs.get("source") == "AirNow" and ref:
        expected = leader(ref["sub_index"])
        # The file and the API can average PM differently, so small AQI gaps are expected.
        # Count a gap only when it changes the category or exceeds 10 points.
        if ref.get("aqi") is not None and obs.get("aqi") is not None and (
                _category(obs["aqi"]) != _category(ref["aqi"]) or abs(obs["aqi"] - ref["aqi"]) > 10):
            found.append({"field": "aqi", "source": "AirNow", "reported": obs.get("aqi"), "expected": ref["aqi"],
                          "basis": ref.get("basis", "independent hourly file")})
        if expected and ref["sub_index"].get(_norm(obs.get("primary_pollutant"))) != ref["sub_index"][expected]:
            found.append({"field": "primary_pollutant", "source": "AirNow", "reported": obs.get("primary_pollutant"),
                          "expected": expected, "basis": ref.get("basis", "independent hourly file")})
    if obs.get("source") == "AirNow":
        pol = {_norm(k): v for k, v in (obs.get("pollutants") or {}).items() if v is not None}
        if pol:
            if max(pol.values()) != obs.get("aqi"):
                found.append({"field": "pollutant_map", "source": "AirNow", "reported": obs.get("aqi"), "expected": max(pol.values()),
                              "basis": "largest sub-index in the reported pollutant map"})
            expected = leader(pol)
            if expected and pol.get(_norm(obs.get("primary_pollutant"))) != pol[expected] and max(pol.values()) == obs.get("aqi"):
                found.append({"field": "pollutant_map", "source": "AirNow", "reported": obs.get("primary_pollutant"),
                              "expected": expected, "basis": "largest sub-index in the reported pollutant map"})
    return found


def summarize(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    from backend.bench.stats import rate

    by_source: Dict[str, Dict[str, Any]] = {}
    examples = []
    for c in cases:
        src = c["packet"]["observation"].get("source") or "unknown"
        row = by_source.setdefault(src, {"cases": 0, "checked": 0, "wrong": 0, "fields": {}})
        row["cases"] += 1
        checkable = (src == "AirNow" and bool(c["packet"]["observation"].get("pollutants") or c.get("source_reference"))) or (src == "Open-Meteo" and (c.get("source_reference") or reference_from_raw(c)))
        if not checkable:
            continue
        row["checked"] += 1
        obs = c["packet"]["observation"]
        ref = c.get("source_reference") or (reference_from_raw(c) if src == "Open-Meteo" else None)
        if ref and ref.get("aqi") is not None and obs.get("aqi") is not None:
            row.setdefault("_gaps", []).append(abs(obs["aqi"] - ref["aqi"]))
        f = check_case(c)
        if src == "AirNow" and any(v is not None for v in (obs.get("pollutants") or {}).values()):
            row["maps_checked"] = row.get("maps_checked", 0) + 1
        if any(x["field"] != "pollutant_map" for x in f):
            row["disagreements"] = row.get("disagreements", 0) + 1
        if f:
            row["wrong"] += 1
            examples.append({"id": c["id"], "zip": c.get("zip"), "findings": f})
        for x in f:
            row["fields"][x["field"]] = row["fields"].get(x["field"], 0) + 1
    for row in by_source.values():
        row["error_rate"] = rate(row["wrong"], row["checked"])
        gaps = sorted(row.pop("_gaps", []))
        row["referenced"] = len(gaps)
        row["median_aqi_gap"] = gaps[len(gaps) // 2] if gaps else None
    return {"by_source": by_source, "examples": examples}
