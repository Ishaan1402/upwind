"""Exercise the checked-out source adapters on the same inputs, without network calls."""

import json

from backend.bench import source
from backend.bench.cases import DATA, load_cases
from backend.services.airnow import _build_aqi_observation
from backend.services.openmeteo import OPENMETEO_COMPONENT_AQI, primary_from_component_aqi


def previous_airnow(rows):
    """Reproduce the latest-hour, last-row map at 0559323 for the frozen inputs."""
    from datetime import datetime

    valid = [(datetime.fromisoformat(r["UTC"]).replace(minute=0, second=0, microsecond=0), r)
             for r in rows if r.get("UTC") and r.get("AQI") is not None and int(r["AQI"]) >= 0]
    hour = max(t for t, _ in valid)
    latest = [r for t, r in valid if t == hour]
    top = max(latest, key=lambda r: int(r["AQI"]))
    return {"source": "AirNow", "aqi": int(top["AQI"]), "primary_pollutant": top["Parameter"],
            "pollutants": {r["Parameter"]: int(r["AQI"]) for r in latest}}


def comparison(old, new):
    if old.keys() != new.keys():
        raise ValueError("changed replay panel")
    return {"n": len(old), "before": sum(old.values()), "current": sum(new.values()),
            "fixed": sorted(k for k in old if old[k] and not new[k]),
            "introduced": sorted(k for k in old if not old[k] and new[k]),
            "remaining": sorted(k for k in old if old[k] and new[k])}


def replay():
    followup = load_cases(DATA / "live-20261218-after.jsonl.gz")
    report = {}
    for name, external in [("airnow_map", False), ("airnow_hourly_disagreement", True)]:
        by_version = []
        for build in (previous_airnow, _build_aqi_observation):
            outcomes = {}
            for case in followup:
                if case["packet"]["observation"]["source"] != "AirNow":
                    continue
                if external and not case.get("source_reference"):
                    continue
                obs = build(case["raw"]["www.airnowapi.org/aq/data/"])
                if not obs:
                    raise ValueError("missing observation for " + case["id"])
                flags = source.check_case({**case, "packet": {"observation": obs}})
                outcomes[case["id"]] = any((f["field"] != "pollutant_map") == external for f in flags)
            by_version.append(outcomes)
        report[name] = comparison(*by_version)

    for name, cases in [("initial", load_cases()), ("followup", followup)]:
        before, current = {}, {}
        for c in cases:
            obs = c["packet"]["observation"]
            if obs["source"] != "Open-Meteo":
                continue
            ref = c.get("source_reference") or source.reference_from_raw(c)
            sub = ref["sub_index"]
            values = {OPENMETEO_COMPONENT_AQI[k]: v for k, v in sub.items()}
            old = obs["pollutants"]
            prev = "O3" if (old.get("OZONE") or 0) > max(80, old.get("PM2.5") or 0) else "PM2.5"
            top = max(v for v in sub.values() if v is not None)
            before[c["id"]] = sub.get(prev) != top
            current[c["id"]] = sub.get(primary_from_component_aqi(values)) != top
        report["openmeteo_lead_" + name] = comparison(before, current)
    return report


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
