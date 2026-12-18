"""Pick and build the confirmation trial cases from public archives. No model calls.

    python -m backend.bench.confirm build   # fetch into bench_data/confirm and write the case folder
    python -m backend.bench.confirm check   # rebuild, fetching any missing archive, and compare hashes and cases

Rules are in docs/confirmation.md. Each case keeps the raw evidence once and the ranker output of both arms:
A is the ranker at ARM_A, B is the ranker in this checkout. Writer input is made at generation time by each
arm's own llm module, so nothing here depends on a prompt.
"""

import argparse
import copy
import csv
import datetime
import hashlib
import json
import math
import random
import subprocess
import time
import types
from collections import Counter
from pathlib import Path

import httpx

from backend.bench import archive_replay as replay
from backend.bench.cases import DATA, load_cases, read_jsonl, write_jsonl
from backend.config import FIRMS_MAP_KEY
from backend.engine.score import score_hypotheses
from backend.engine.signals import build_evidence_signals
from backend.services.airnow import _build_aqi_observation
from backend.services.aod import classify_aod
from backend.services.hms import _DENSITY_MAP as DENSITY_MAP, _parse_hms_analysis_time, point_in_polygon
from backend.services.firms import (
    build_upwind_bbox,
    firms_search_radius_miles,
    parse_firms_acq_datetime,
    parse_firms_csv_rows,
    summarize_firms_rows,
)

REPO = Path(__file__).resolve().parents[2]
OUT = DATA / "confirmation"
CACHE = Path("bench_data") / "confirm"
ARM_A = "ad7f8f0"
SEED = "upwind-confirmation-1"
ELEVATED = {"smoke_pm25": 80, "pm25": 40, "pm10": 40, "ozone": 40}
ELEVATED_N = 200
AMBIGUOUS_N = 60
PER_CLUSTER = 2
STATE_SHARE = 0.25
NEAR_DEG = 0.25
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api"
SATELLITES = (
    ("VIIRS_SNPP_NRT", "VIIRS_SNPP_SP"),
    ("VIIRS_NOAA20_NRT", "VIIRS_NOAA20_SP"),
    ("VIIRS_NOAA21_NRT", None),
)
UNAVAILABLE = dict(status="unavailable", details="Not available in this historical replay")


def trial_dates():
    return [
        datetime.datetime(year, month, day, 23)
        for year, months in ((2025, range(1, 13)), (2026, range(1, 12)))
        for month in months
        for day in (2, 9, 16, 23)
    ]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Archive:
    """Download once into CACHE, record url and hash, never keep the FIRMS key."""

    def __init__(self, offline):
        self.offline = offline
        self.lock = {}

    def get(self, name, url, check=None):
        path = CACHE / name
        shown = url.replace(FIRMS_MAP_KEY, "{MAP_KEY}") if FIRMS_MAP_KEY else url
        if not path.exists():
            if self.offline:
                raise ValueError(f"missing archive input {path}")
            body = None
            for attempt in range(3):
                try:
                    response = httpx.get(url, timeout=60, follow_redirects=True)
                except httpx.HTTPError:
                    time.sleep(2 * (attempt + 1))
                    continue
                if response.status_code == 404:
                    self.lock[name] = dict(url=shown, status=404)
                    return None
                if response.status_code == 200:
                    body = response.content
                    break
                time.sleep(2 * (attempt + 1))
            if body is None:
                raise ValueError(f"could not fetch {shown}")
            if check and not check(body):
                raise ValueError(f"unexpected response from {shown}: {body[:80]!r}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".part").write_bytes(body)
            path.with_suffix(".part").rename(path)
            time.sleep(0.2)
        self.lock[name] = dict(url=shown, sha256=sha(path))
        return path


def is_csv(body):
    return b"latitude" in body.split(b"\n", 1)[0].lower()


def is_hourly(body):
    return "hourly" in json.loads(body)


def prior_sites():
    """Sites from the 210 dev captures and the December trial. Their AQSIDs and anything within NEAR_DEG."""
    december = read_jsonl(DATA / "trial-20261218" / "packets.jsonl.gz")
    locs = [r["packet"]["location"] for r in load_cases()] + [r["packet"]["location"] for r in december]
    ids = {r["id"].split("-", 1)[1] for r in december if r["group"] != "live"}
    return ids, [(float(x["lat"]), float(x["lon"])) for x in locs]


def near(lat, lon, others):
    return any(
        (lat - a) ** 2 + ((lon - b) * math.cos(math.radians(lat))) ** 2 <= NEAR_DEG**2
        for a, b in others
    )


def airnow_url(t):
    return (
        "https://s3-us-west-1.amazonaws.com/files.airnowtech.org/airnow/"
        f"{t:%Y}/{t:%Y%m%d}/HourlyAQObs_{t:%Y%m%d%H}.dat"
    )


def candidates(archive, dates):
    prior_ids, prior_locs = prior_sites()
    out = []
    for t in dates:
        path = archive.get(f"{t:%Y%m%d}.dat", airnow_url(t))
        if path is None:
            continue
        with path.open(encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                if r.get("CountryCode") != "US" or not r.get("AQSID") or not r.get("SiteName"):
                    continue
                if r.get("StateName") in (None, "", "N/A"):
                    continue
                if r["ValidDate"] != t.strftime("%m/%d/%Y") or r["ValidTime"] != "23:00":
                    continue
                index = replay.sub(r)
                if not index:
                    continue
                lat, lon = float(r["Latitude"]), float(r["Longitude"])
                if r["AQSID"] in prior_ids or near(lat, lon, prior_locs):
                    continue
                out.append(
                    dict(
                        t=t,
                        row=r,
                        site=r["AQSID"],
                        state=r["StateName"],
                        cluster=f"{t:%Y%m%d}-{r['StateName']}",
                        aqi=max(index.values()),
                        lead=max(index, key=index.get),
                    )
                )
    return out


def shuffled(rows, label):
    order = sorted(rows, key=lambda c: (c["cluster"], c["site"]))
    random.Random(f"{SEED}-{label}").shuffle(order)
    return order


def pick(rows, quotas, total, label, used=()):
    """Fill each cell in turn, then top up from any cell, with the cluster, state and site caps."""
    order = shuffled(rows, label)
    state_cap = math.floor(STATE_SHARE * total)
    chosen, clusters, states, sites = [], Counter(), Counter(), set(used)

    def ok(c):
        return c["site"] not in sites and clusters[c["cluster"]] < PER_CLUSTER and states[c["state"]] < state_cap

    def take(c):
        chosen.append(c)
        clusters[c["cluster"]] += 1
        states[c["state"]] += 1
        sites.add(c["site"])

    for cell, quota in quotas.items():
        n = 0
        for c in order:
            if n >= quota or len(chosen) >= total:
                break
            if c["cell"] == cell and ok(c):
                take(c)
                n += 1
    for c in order:
        if len(chosen) >= total:
            break
        if ok(c):
            take(c)
    return chosen


def availability(archive):
    """FIRMS product date spans. Kept with the cases, since the live file changes every day."""
    kept = OUT / "firms_availability.csv"
    if kept.exists() and not (CACHE / kept.name).exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / kept.name).write_bytes(kept.read_bytes())
    path = archive.get(kept.name, f"{FIRMS_URL}/data_availability/csv/{FIRMS_MAP_KEY}/ALL", is_csv_like)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"data_id", "min_date", "max_date"} <= rows[0].keys():
        raise ValueError(f"unexpected FIRMS availability header: {list(rows[0]) if rows else None}")
    return {r["data_id"]: (r["min_date"], r["max_date"]) for r in rows}


def firms_sources(spans, t):
    """One product per VIIRS satellite live uses: near-real-time if the archive still has the day before and the
    day of t, otherwise standard processing."""
    start, end = (t - datetime.timedelta(days=1)).date().isoformat(), t.date().isoformat()
    covered = lambda s: s in spans and spans[s][0] <= start and end <= spans[s][1]
    return [next(s for s in pair if s and covered(s)) for pair in SATELLITES if any(s and covered(s) for s in pair)]


def is_csv_like(body):
    return b"data_id" in body.split(b"\n", 1)[0]


def firms_at(archive, t, loc, weather, sources):
    if not sources:
        return dict(UNAVAILABLE, hotspots=[])
    wind_dir = weather.get("wind_direction_deg")
    radius = firms_search_radius_miles(weather.get("wind_speed_mph"))
    box = build_upwind_bbox(loc["lat"], loc["lon"], wind_dir if wind_dir is not None else 180.0, radius)
    area = ",".join(f"{v:.4f}" for v in box)
    start = (t - datetime.timedelta(days=1)).date().isoformat()
    ref = t.replace(tzinfo=datetime.timezone.utc)
    rows = []
    for source in sources:
        path = archive.get(
            f"firms/{t:%Y%m%d}-{loc['lat']}-{loc['lon']}-{source}.csv",
            f"{FIRMS_URL}/area/csv/{FIRMS_MAP_KEY}/{source}/{area}/2/{start}",
            is_csv,
        )
        rows += before(parse_firms_csv_rows(path.read_text()), ref)
    result = summarize_firms_rows(rows, loc["lat"], loc["lon"], wind_dir, radius, ref)
    result["sources"] = list(sources)
    return result


def before(rows, ref):
    """Drop detections without a time or after the replayed hour; live can't see the future."""
    kept = []
    for r in rows:
        at = parse_firms_acq_datetime(r.get("acq_date"), r.get("acq_time"))
        if at is not None and at <= ref:
            kept.append(r)
    return kept


def weather_at(archive, t, loc):
    day = t.date().isoformat()
    archive.get(
        f"{t:%Y%m%d}-{loc['lat']}-{loc['lon']}.json",
        "https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={loc['lat']}&longitude={loc['lon']}&start_date={day}&end_date={day}"
        "&hourly=temperature_2m%2Cwind_speed_10m%2Cwind_direction_10m"
        "&wind_speed_unit=mph&temperature_unit=fahrenheit",
        is_hourly,
    )
    return replay.weather(t, loc, CACHE)


def aod_at(archive, t, loc):
    day = t.date().isoformat()
    path = archive.get(
        f"aod/{t:%Y%m%d}-{loc['lat']}-{loc['lon']}.json",
        "https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={loc['lat']}&longitude={loc['lon']}&start_date={day}&end_date={day}"
        "&hourly=aerosol_optical_depth",
        is_hourly,
    )
    hourly = json.loads(path.read_text())["hourly"]
    stamp = t.strftime("%Y-%m-%dT%H:00")
    value = hourly["aerosol_optical_depth"][hourly["time"].index(stamp)] if stamp in hourly["time"] else None
    if value is None:
        return dict(UNAVAILABLE, aod_value=None, density=None)
    return {**classify_aod(float(value)), "as_of": t.replace(tzinfo=datetime.timezone.utc).isoformat()}


def location(c):
    r = c["row"]
    return dict(
        name=r["SiteName"] + ", " + r["StateName"],
        state=r["StateName"],
        country_code="US",
        lat=float(r["Latitude"]),
        lon=float(r["Longitude"]),
    )


class Feeds:
    def __init__(self, archive):
        self.archive = archive
        self.plumes = {}
        self.done = {}
        self._spans = None

    def sources(self, t):
        if self._spans is None:
            self._spans = availability(self.archive)
        return firms_sources(self._spans, t)

    def hms(self, c):
        t = c["t"]
        if t not in self.plumes:
            path = self.archive.get(
                f"{t:%Y%m%d}.zip",
                "https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/Shapefile/"
                f"{t:%Y}/{t:%m}/hms_smoke{t:%Y%m%d}.zip",
            )
            self.plumes[t] = replay.plumes(t, CACHE) if path else None
        if self.plumes[t] is None:
            return dict(UNAVAILABLE)
        return replay.smoke(c["row"], self.plumes[t])

    def all(self, c):
        key = (c["t"], c["site"])
        if key not in self.done:
            loc = location(c)
            weather = weather_at(self.archive, c["t"], loc)
            self.done[key] = dict(
                weather=weather,
                hms=self.hms(c),
                aod=aod_at(self.archive, c["t"], loc),
                firms=firms_at(self.archive, c["t"], loc, weather, self.sources(c["t"])),
            )
        return self.done[key]


def ring_parity(c):
    """Even-odd containment over every ring of the smoke polygons, ignoring ring order and orientation.

    pyshp warns that many HMS shapes are made only of interior rings; this checks the plume status and density
    that replay.smoke gives against a reading that doesn't depend on ring orientation."""
    t, x, y = c["t"], float(c["row"]["Longitude"]), float(c["row"]["Latitude"])
    path = CACHE / f"{t:%Y%m%d}.zip"
    if not path.exists():
        return dict(status="unavailable", density=None)
    import shapefile

    ref = t.replace(tzinfo=datetime.timezone.utc)
    found = []
    for rec in shapefile.Reader(str(path)).iterShapeRecords():
        end = _parse_hms_analysis_time(rec.record["End"])
        if not end or not 0 <= (ref - end).total_seconds() <= 21600:
            continue
        a, b, cc, d = rec.shape.bbox
        if not (a <= x <= cc and b <= y <= d):
            continue
        parts = list(rec.shape.parts) + [len(rec.shape.points)]
        rings = [rec.shape.points[i:j] for i, j in zip(parts, parts[1:])]
        if sum(point_in_polygon(x, y, [list(p) for p in ring]) for ring in rings if len(ring) > 2) % 2:
            found.append(str(rec.record["Density"]))
    if not found:
        return dict(status="absent", density=None)
    levels = {DENSITY_MAP.get(v.strip().lower()) for v in found}
    return dict(status="present", density="heavy" if "heavy" in levels else ("medium" if "medium" in levels else "light"))


def fire_question(feeds):
    """Ambiguous stratum: a fire or smoke feed shows something, or one is down."""
    return any(feeds[k].get("status") in ("present", "unavailable") for k in ("hms", "aod", "firms"))


def at_commit(commit, path, name):
    source = subprocess.run(
        ["git", "show", f"{commit}:{path}"], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout
    module = types.ModuleType(name)
    module.__file__ = f"{commit}:{path}"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, hashlib.sha256(source.encode()).hexdigest()


def pack(c, feeds, rankers):
    t, r = c["t"], c["row"]
    fields = [dict(Parameter=p, AQI=a, UTC=t.isoformat(), SiteName=r["SiteName"]) for p, a in replay.sub(r).items()]
    observation = _build_aqi_observation(fields)
    monitor = dict(UNAVAILABLE, id="openaq_concentrations", label="Local monitor concentrations")
    signals = build_evidence_signals(
        observation, feeds["weather"], feeds["aod"], feeds["firms"], None, monitor, hms_res=feeds["hms"]
    )
    arms = {}
    for arm, rank in rankers.items():
        hypotheses, questions = rank(copy.deepcopy(observation), copy.deepcopy(signals))
        arms[arm] = dict(hypotheses=hypotheses, open_questions=questions)
    row = dict(
        id=f"{t:%Y%m%d}-{c['site']}",
        stratum=c["stratum"],
        cell=c["cell"],
        cluster=c["cluster"],
        aqi=c["aqi"],
        lead=c["lead"],
        inputs=dict(location=location(c), observation=observation, signals=signals),
        arms=arms,
    )
    return json.loads(json.dumps(row))


def elevated_cell(feeds):
    def cell(c):
        if c["lead"] == "PM2.5":
            return "smoke_pm25" if feeds.hms(c).get("status") == "present" else "pm25"
        return {"PM10": "pm10", "OZONE": "ozone"}.get(c["lead"], "other")

    return cell


def build(offline=False):
    archive = Archive(offline)
    feeds = Feeds(archive)
    dates = trial_dates()
    pool = candidates(archive, dates)
    no_firms = sorted({f"{c['t']:%Y-%m-%d}" for c in pool if not feeds.sources(c["t"])})
    pool = [c for c in pool if feeds.sources(c["t"])]
    high = [c for c in pool if c["aqi"] >= 101]
    cell = elevated_cell(feeds)
    high = [{**c, "cell": cell(c), "stratum": "elevated"} for c in high]
    elevated = pick(high, ELEVATED, ELEVATED_N, "elevated")

    mid = [c for c in pool if 51 <= c["aqi"] <= 100]
    ambiguous, clusters, seen = [], Counter(), {c["site"] for c in elevated}
    examined = 0
    for c in shuffled(mid, "ambiguous"):
        if len(ambiguous) >= AMBIGUOUS_N:
            break
        if c["site"] in seen or clusters[c["cluster"]] >= PER_CLUSTER:
            continue
        examined += 1
        if fire_question(feeds.all(c)):
            ambiguous.append({**c, "stratum": "ambiguous", "cell": "ambiguous"})
            clusters[c["cluster"]] += 1
            seen.add(c["site"])

    old, old_digest = at_commit(ARM_A, "backend/engine/score.py", "score_arm_a")
    rankers = {"A": old.score_hypotheses, "B": score_hypotheses}
    cases = elevated + ambiguous
    rows = [pack(c, feeds.all(c), rankers) for c in cases]
    ring_mismatch = [
        f"{c['t']:%Y%m%d}-{c['site']}"
        for c in cases
        if (feeds.all(c)["hms"].get("status"), feeds.all(c)["hms"].get("density")) != tuple(ring_parity(c).values())
        and feeds.all(c)["hms"].get("status") != "unavailable"
    ]

    def count(rows, key):
        return dict(sorted(Counter(r[key] for r in rows).items()))

    summary = dict(
        seed=SEED,
        dates=len(dates),
        dates_with_airnow=len({c["t"] for c in pool}) + len(no_firms),
        dates_without_firms_archive=no_firms,
        firms_sources={f"{t:%Y-%m-%d}": feeds.sources(t) for t in sorted({c["t"] for c in cases})},
        pool=dict(elevated=len(high), elevated_by_cell=count(high, "cell"), ambiguous_aqi=len(mid)),
        elevated=dict(n=len(elevated), by_cell=count(elevated, "cell"), clusters=len({c["cluster"] for c in elevated}),
                      top_states=Counter(c["state"] for c in elevated).most_common(5)),
        ambiguous=dict(n=len(ambiguous), examined=examined, clusters=len({c["cluster"] for c in ambiguous})),
        feeds={k: dict(sorted(Counter(feeds.all(c)[k].get("status") for c in cases).items()))
               for k in ("hms", "aod", "firms")},
        firms_satellites=dict(sorted(Counter(len(feeds.sources(c["t"])) for c in cases).items())),
        hms_ring_mismatch=ring_mismatch,
        arm_a=dict(commit=ARM_A, score_sha256=old_digest),
        arm_b=dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "backend"))),
    )
    return rows, summary, archive.lock


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=("build", "check"))
    args = parser.parse_args()
    if args.job == "build":
        if OUT.exists():
            raise ValueError(f"{OUT} exists; cases are built once")
        if not FIRMS_MAP_KEY:
            raise ValueError("FIRMS_MAP_KEY is needed for the hotspot archive")
        rows, summary, lock = build()
        if summary["arm_b"]["dirty"]:
            raise ValueError("commit backend changes before building so arm B is a commit")
        OUT.mkdir(parents=True)
        (OUT / "firms_availability.csv").write_bytes((CACHE / "firms_availability.csv").read_bytes())
        write_jsonl(OUT / "packets.jsonl.gz", rows)
        (OUT / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
        (OUT / "sources.lock").write_text(json.dumps(
            [dict(file=k, **v) for k, v in sorted(lock.items())], indent=1) + "\n")
        print(json.dumps({k: summary[k] for k in ("elevated", "ambiguous", "feeds", "firms_satellites", "hms_ring_mismatch")}))
    else:
        rows, _, lock = build()
        frozen = {x["file"]: x for x in json.loads((OUT / "sources.lock").read_text())}
        changed = [k for k, v in lock.items() if frozen.get(k, {}).get("sha256") != v.get("sha256")]
        if changed or rows != read_jsonl(OUT / "packets.jsonl.gz"):
            raise ValueError(f"rebuild differs ({len(changed)} changed inputs)")
        print(len(rows), "confirmation cases reproduced")


if __name__ == "__main__":
    main()
