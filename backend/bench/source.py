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
    ref = case.get("source_reference") or reference_from_raw(case)
    if obs.get("source") == "Open-Meteo" and ref:
        expected = leader(ref["sub_index"])
        if expected and _norm(obs.get("primary_pollutant")) != expected:
            found.append({"field": "primary_pollutant", "source": "Open-Meteo", "reported": obs.get("primary_pollutant"),
                          "expected": expected, "basis": "provider sub-indices at the same hour"})
        if ref.get("aqi") is not None and obs.get("aqi") != ref["aqi"]:
            found.append({"field": "aqi", "source": "Open-Meteo", "reported": obs.get("aqi"), "expected": ref["aqi"],
                          "basis": "provider US AQI at the same hour"})
    if obs.get("source") == "AirNow":
        pol = {_norm(k): v for k, v in (obs.get("pollutants") or {}).items() if v is not None}
        if pol:
            if max(pol.values()) != obs.get("aqi"):
                found.append({"field": "aqi", "source": "AirNow", "reported": obs.get("aqi"), "expected": max(pol.values()),
                              "basis": "largest sub-index in the reported pollutant map"})
            expected = leader(pol)
            if expected and _norm(obs.get("primary_pollutant")) != expected and max(pol.values()) == obs.get("aqi"):
                found.append({"field": "primary_pollutant", "source": "AirNow", "reported": obs.get("primary_pollutant"),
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
        checkable = src == "AirNow" or (src == "Open-Meteo" and (c.get("source_reference") or reference_from_raw(c)))
        if not checkable:
            continue
        row["checked"] += 1
        f = check_case(c)
        if f:
            row["wrong"] += 1
            examples.append({"id": c["id"], "zip": c.get("zip"), "findings": f})
        for x in f:
            row["fields"][x["field"]] = row["fields"].get(x["field"], 0) + 1
    for row in by_source.values():
        row["error_rate"] = rate(row["wrong"], row["checked"])
    return {"by_source": by_source, "examples": examples}
