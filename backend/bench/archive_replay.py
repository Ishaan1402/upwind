"""Select one distinct US site and date per historical case. No drafts used."""

import csv
import datetime
import hashlib
import json
import math
import time
from pathlib import Path

import httpx

from backend.bench.cases import DATA, load_cases, read_jsonl
from backend.engine.score import score_hypotheses
from backend.engine.signals import build_evidence_signals
from backend.llm import text_evidence
from backend.services.airnow import _build_aqi_observation
from backend.services.hms import _parse_hms_analysis_time, check_hms_smoke_plume

FOLDER = DATA / "trial-20261218"
dates = [
    datetime.datetime(2026, m, d, 23) for m in range(1, 12) for d in (5, 12, 19, 26)
]
prior = [r["packet"]["location"] for r in load_cases()]


def distant(lat, lon, others):
    return all(
        (float(loc["lat"]) - lat) ** 2
        + ((float(loc["lon"]) - lon) * math.cos(math.radians(lat))) ** 2
        > 0.65**2
        for loc in others
    )


def ensure_files(download):
    for item in json.loads((FOLDER / "sources.lock").read_text()):
        path = Path("bench_data") / item["file"]
        if not path.exists() and download:
            response = httpx.get(item["url"], timeout=45, follow_redirects=True)
            response.raise_for_status()
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(response.content)
            time.sleep(0.5)
        if (
            not path.exists()
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"Missing or changed archive input {path}")


def plumes(t, root=Path("bench_data")):
    import shapefile  # pyshp 3.0.3, only needed for archive replays

    sf = shapefile.Reader(str(root / f"{t:%Y%m%d}.zip"))
    ref = t.replace(tzinfo=datetime.timezone.utc)
    out = []
    for rec in sf.iterShapeRecords():
        end = _parse_hms_analysis_time(rec.record["End"])
        if end and 0 <= (ref - end).total_seconds() <= 21600:
            out.append((rec.shape.bbox, rec.__geo_interface__))
    return out


def smoke(site, polys):
    x, y = float(site["Longitude"]), float(site["Latitude"])
    if not polys:
        return dict(
            status="unavailable", details="No eligible smoke analysis in replay window"
        )
    close = [g for (a, b, c, d), g in polys if a <= x <= c and b <= y <= d]
    result = check_hms_smoke_plume(y, x, dict(features=close))
    if result["status"] == "absent":
        result["details"] = (
            "No overhead smoke mapped here among eligible polygons in the previous six hours"
        )
    return result


def sub(r):
    keys = dict(PM25="PM2.5", PM10="PM10", OZONE="OZONE", NO2="NO2")
    return {
        p: int(r[k + "_AQI"])
        for k, p in keys.items()
        if r.get(k + "_AQI") and 0 <= float(r[k + "_AQI"]) <= 500
    }


def select():
    candidates = []
    previous = list(prior)
    for t in dates:
        p = Path(f"bench_data/{t:%Y%m%d}.dat")
        if not p.exists() or not p.with_suffix(".zip").exists():
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                if (
                    r.get("CountryCode") != "US"
                    or not r.get("SiteName")
                    or not r.get("AQSID")
                ):
                    continue
                if (
                    r["ValidDate"] != t.strftime("%m/%d/%Y")
                    or r["ValidTime"] != "23:00"
                ):
                    continue
                index = sub(r)
                if not index or max(index.values()) < 51:
                    continue
                candidates.append(
                    (max(index.values()), max(index, key=index.get), t, r)
                )
    candidates.sort(key=lambda item: -item[0])
    hms = {t: plumes(t) for t in {x[2] for x in candidates}}
    chosen = []
    days = set()
    for label, pol in [
        ("overhead", "PM2.5"),
        ("coarse", "PM10"),
        ("ozone", "OZONE"),
        ("fine", "PM2.5"),
    ]:
        n = 0
        for val, primary, t, r in candidates:
            if primary != pol or t in days:
                continue
            lat, lon = float(r["Latitude"]), float(r["Longitude"])
            if not distant(lat, lon, previous):
                continue
            plume = smoke(r, hms[t])
            if label == "overhead" and plume["status"] != "present":
                continue
            loc = dict(
                name=r["SiteName"] + ", " + r["StateName"],
                state=r["StateName"],
                country_code="US",
                lat=lat,
                lon=lon,
            )
            previous.append(loc)
            days.add(t)
            chosen.append((label, t, r, loc, plume))
            n += 1
            if n >= 8:
                break
    return chosen


def weather(t, loc, root=Path("bench_data")):
    path = root / f"{t:%Y%m%d}-{loc['lat']}-{loc['lon']}.json"
    h = json.loads(path.read_text())["hourly"]
    j = h["time"].index(t.strftime("%Y-%m-%dT%H:00"))
    return dict(
        temperature_f=h["temperature_2m"][j],
        wind_speed_mph=h["wind_speed_10m"][j],
        wind_direction_deg=h["wind_direction_10m"][j],
    )


def pack(row):
    label, t, r, loc, hms = row
    fields = [
        dict(Parameter=p, AQI=a, UTC=t.isoformat(), SiteName=r["SiteName"])
        for p, a in sub(r).items()
    ]
    obs = _build_aqi_observation(fields)
    w = weather(t, loc)
    unavailable = dict(
        status="unavailable", details="Not available in this historical replay"
    )
    mon = dict(
        unavailable, id="openaq_concentrations", label="Local monitor concentrations"
    )
    signals = build_evidence_signals(
        obs, w, unavailable, unavailable, None, mon, hms_res=hms
    )
    h, q = score_hypotheses(obs, signals)
    packet = text_evidence(
        dict(
            location=loc,
            observation=obs,
            signals=signals,
            hypotheses=h,
            open_questions=q,
        )
    )
    return dict(
        id=f"{t:%Y%m%d}-{r['AQSID']}", group=label, at=obs["as_of"], packet=packet
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="fetch missing public archives"
    )
    args = parser.parse_args()
    ensure_files(args.download)
    rebuilt = [pack(s) for s in select()]
    original = [
        r for r in read_jsonl(FOLDER / "packets.jsonl.gz") if r["group"] != "live"
    ]
    if original != rebuilt:
        raise ValueError("Archive replay differs from frozen packets")
    print(len(rebuilt), "historical packets reproduced")
