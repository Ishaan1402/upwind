"""Pick and build the confirmation trial cases from public archives. No model calls.

    python -m backend.bench.confirm build   # fetch into bench_data/confirm and write the case folder
    python -m backend.bench.confirm check   # rebuild, fetching any missing archive, and compare hashes and cases
    python -m backend.bench.confirm freeze --prompt backend/bench/candidate.txt --cap-usd 3
    python -m backend.bench.confirm generate
    python -m backend.bench.confirm review --reviewer r1   # then r2, then r3 on disagreements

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
TRIAL = 1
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


DAYS = (2, 9, 16, 23)
# Trial 1's cases became development data when its gate was changed after generation. Trial 2 uses other days,
# also clear of the December trial's 5/12/19/26, and fewer cases so it fits what is left of the $3 cap.
TRIALS = {
    1: dict(OUT=DATA / "confirmation", SEED="upwind-confirmation-1", DAYS=(2, 9, 16, 23),
            ELEVATED={"smoke_pm25": 80, "pm25": 40, "pm10": 40, "ozone": 40}, ELEVATED_N=200, AMBIGUOUS_N=60,
            PROTOCOL=REPO / "docs" / "confirmation.md"),
    2: dict(OUT=DATA / "confirmation-2", SEED="upwind-confirmation-2", DAYS=(7, 14, 21, 28),
            ELEVATED={"smoke_pm25": 52, "pm25": 26, "pm10": 26, "ozone": 26}, ELEVATED_N=130, AMBIGUOUS_N=0,
            PROTOCOL=REPO / "docs" / "confirmation-2.md"),
}


def use_trial(n):
    globals().update(TRIALS[n])
    globals()["TRIAL"] = n


def trial_dates():
    return [
        datetime.datetime(year, month, day, 23)
        for year, months in ((2025, range(1, 13)), (2026, range(1, 12)))
        for month in months
        for day in DAYS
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
    if TRIAL > 1:  # and every earlier confirmation trial
        for n in range(1, TRIAL):
            earlier = read_jsonl(TRIALS[n]["OUT"] / "packets.jsonl.gz")
            locs += [r["inputs"]["location"] for r in earlier]
            ids |= {r["id"].split("-", 1)[1] for r in earlier}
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


# Generation. Nothing below runs until the protocol and lock.json are committed.

PROTOCOL = REPO / "docs" / "confirmation.md"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


SERVED_CODE = ("backend/llm.py", "backend/llm_judge.py", "backend/bench/guard.py", "backend/bench/wind.py",
               "backend/bench/provenance.py", "backend/bench/facts.py", "backend/bench/reviewer.txt")


def code_digests():
    """Files that shape arm B's served answer or the reviewer input. Later commits may touch anything else."""
    return {f: digest((REPO / f).read_text()) for f in SERVED_CODE}


def check_code(lock):
    if code_digests() != lock["arms"]["B"]["code"]:
        raise ValueError("arm B code or the reviewer prompt changed since freeze")
    if digest(PROTOCOL.read_text()) != lock["protocol"]:
        raise ValueError("protocol changed since freeze")


def arm_code(commit):
    """The llm module of a commit, loaded from git, so arm A runs the code it had."""
    return at_commit(commit, "backend/llm.py", f"llm_{commit}")


def design(rows, prompt_b, cap_usd):
    from backend import llm

    old, old_digest = arm_code(ARM_A)
    head = git("rev-parse", "HEAD")
    return dict(
        schema="confirm-1",
        protocol=digest(PROTOCOL.read_text()),
        cases={r["id"]: digest(r) for r in rows},
        cap_usd=cap_usd,
        reviewer=dict(prompt=REVIEWER_PROMPT.read_text(), models={k: v["model"] for k, v in REVIEWERS.items()},
                      prices=PRICES),
        arms=dict(
            A=dict(commit=ARM_A, llm=old_digest, model=old.WRITER_MODEL, prompt=old.SYSTEM_PROMPT, gate=False),
            B=dict(commit=head, code=code_digests(), model=llm.WRITER_MODEL, prompt=prompt_b, gate=True),
        ),
    )


def freeze(prompt_file, cap_usd):
    """Lock cases, code, prompts, protocol and cap together, and draw the blind order. Run once."""
    import secrets

    if (OUT / "lock.json").exists():
        raise ValueError("already frozen")
    if git("status", "--porcelain", "backend", "docs"):
        raise ValueError("commit code and protocol first")
    rows = read_jsonl(OUT / "packets.jsonl.gz")
    lock = design(rows, Path(prompt_file).read_text(), cap_usd)
    if lock["arms"]["A"]["model"] != lock["arms"]["B"]["model"]:
        raise ValueError("arms must use the same writer model")
    order = [dict(id=r["id"], arm=arm, blind=secrets.token_hex(6)) for r in rows for arm in ("A", "B")]
    random.SystemRandom().shuffle(order)
    (OUT / "lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    (OUT / "order.json").write_text(json.dumps(order) + "\n")
    print("frozen", len(rows), digest(lock))


def deepseek_peak(now):
    """DeepSeek's peak-price hours, 01-04 and 06-10 UTC. Estimates use peak prices anyway; this just saves money."""
    return 1 <= now.hour < 4 or 6 <= now.hour < 10


def writer_input(row, arm):
    return dict(**row["inputs"], **row["arms"][arm])


async def draft(row, arm, lock, modules):
    """One answer as the arm would serve it. B's draft goes through the claim gate, as production does."""
    from backend.llm_judge import blocked_claims

    module = modules[arm]
    payload = writer_input(row, arm)
    meta = module.StreamMeta()
    parts = [
        piece
        async for piece in module.generate_narrative_briefing_stream(
            payload["location"], payload["observation"], payload["signals"], payload["hypotheses"],
            payload["open_questions"], stream_meta=meta, system_prompt=lock["arms"][arm]["prompt"],
        )
    ]
    text = "".join(parts).strip()
    fell_back = bool(meta.fell_back or not text)
    gate = [] if fell_back or not lock["arms"][arm]["gate"] else blocked_claims(payload, text)
    served = text
    if gate:
        served = module.generate_fallback_narrative(
            payload["location"], payload["observation"], payload["signals"], payload["hypotheses"],
            payload["open_questions"],
        )
    tokens_in = int(getattr(meta, "input_tokens", 0) or 0)
    tokens_out = int(getattr(meta, "output_tokens", 0) or 0)
    return dict(
        raw=text, served=served, fallback=fell_back or bool(gate),
        writer_fallback=fell_back, gate=gate,
        tokens_in=tokens_in, tokens_out=tokens_out,
    )


def reserve(row, arm, lock):
    from backend.llm import text_evidence

    return guess(lock["arms"][arm].get("model", "deepseek-v4-flash"),
                 lock["arms"][arm]["prompt"] + json.dumps(text_evidence(writer_input(row, arm)), indent=2), 280)


async def generate(concurrency=4, offpeak=True, modules=None, folder=None):
    """Write every blind draft once; reruns only fill gaps. Stops before starting if the cap can't cover the rest."""
    import asyncio

    from backend import llm
    from backend.bench.cases import append_jsonl

    folder = folder or OUT
    lock = json.loads((folder / "lock.json").read_text())
    rows = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    if lock["cases"] != {k: digest(v) for k, v in rows.items()}:
        raise ValueError("cases changed since freeze")
    if modules is None:
        check_code(lock)
        old, old_digest = arm_code(ARM_A)
        if old_digest != lock["arms"]["A"]["llm"]:
            raise ValueError("arm A code differs from the lock")
        modules = dict(A=old, B=llm)
    if offpeak and deepseek_peak(datetime.datetime.now(datetime.timezone.utc)):
        raise ValueError("DeepSeek peak hours; run outside 01-04 and 06-10 UTC")
    path = folder / "drafts.jsonl"
    done = {d["blind"] for d in read_jsonl(path)} if path.exists() else set()
    order = json.loads((folder / "order.json").read_text())
    todo = [x for x in order if x["blind"] not in done]
    need = sum(reserve(rows[x["id"]], x["arm"], lock) for x in todo)
    print("estimate", round(need, 4), "spent", round(spent(folder), 4), flush=True)
    if spent(folder) + need > lock["cap_usd"]:
        raise ValueError("the locked cap can't cover the remaining drafts")
    sem = asyncio.Semaphore(concurrency)

    async def one(x):
        async with sem:
            started = time.perf_counter()
            est = reserve(rows[x["id"]], x["arm"], lock)
            result = await draft(rows[x["id"]], x["arm"], lock, modules)
            model = lock["arms"][x["arm"]].get("model", "deepseek-v4-flash")
            real_cost = (
                cost(model, result["tokens_in"], result["tokens_out"])
                if (result["tokens_in"] or result["tokens_out"])
                else None
            )
            append_jsonl(path, dict(
                blind=x["blind"], ms=round(1000 * (time.perf_counter() - started)),
                cost_usd=est, reserve_usd=est, real_cost_usd=real_cost, **result,
            ))

    await asyncio.gather(*(one(x) for x in todo))
    print(json.dumps(dict(drafts=len(done) + len(todo))))


# Review. Each reviewer sees the same evidence for both arms (no ranking) and one served answer, never the arm.

REVIEWER_PROMPT = Path(__file__).with_name("reviewer.txt")
# Both passed the planted-error check (backend/bench/reviewer_check.py) and are from neither writer's family.
# Trial 1's qwen3-32b tie-breaker called every empty answer useful, so there is no third reviewer: each reviewer
# is scored on its own and B has to win under both.
REVIEWERS = {
    "r1": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", key="GEMINI_API_KEY",
               model="gemini-3.5-flash", out_tokens=400),
    "r2": dict(base_url="https://openrouter.ai/api/v1", key="OPENROUTER_API_KEY", model="openai/gpt-oss-120b",
               out_tokens=1200),
}
# USD per million input and output tokens. DeepSeek at its peak rate, so estimates hold at any hour.
PRICES = {"deepseek-v4-flash": (0.30, 1.20), "openai/gpt-oss-120b": (0.15, 0.60), "gemini-3.5-flash": (0.30, 1.00)}
LABELS = ("S", "M", "U")


def cost(model, tokens_in, tokens_out):
    rate_in, rate_out = PRICES[model]
    return (tokens_in * rate_in + tokens_out * rate_out) / 1e6


def guess(model, text, out_tokens):
    """Upper-bound estimate before a call: about 3 characters per token."""
    return cost(model, len(text) / 3, out_tokens)


def reviewer_evidence(row):
    from backend.llm import text_evidence

    return text_evidence(dict(row["inputs"]))


def reviewer_request(row, answer):
    return json.dumps(dict(evidence=reviewer_evidence(row), answer=answer), ensure_ascii=False)


def parse_review(raw):
    import re

    answer = json.loads(re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip())
    if "label" not in answer and len(answer) == 1:
        inner = next(iter(answer.values()))
        if isinstance(inner, str):  # or as {"final": "{...}"}, the review encoded as a string
            try:
                inner = json.loads(inner)
            except ValueError:
                pass
        if isinstance(inner, dict):
            answer = inner  # gpt-oss sometimes wraps it as {"final": {...}}
    if answer.get("label") not in LABELS or type(answer.get("useful")) is not bool:
        raise ValueError("invalid review")
    issues = answer.get("issues") or []
    if not isinstance(issues, list) or (answer["label"] != "S" and not issues):
        raise ValueError("missing issues")
    return dict(label=answer["label"], useful=answer["useful"], issues=issues)


async def ask(reviewer, prompt, request):
    import os

    from openai import AsyncOpenAI

    spec = REVIEWERS[reviewer]
    kwargs = dict(model=spec["model"], temperature=0.0, response_format={"type": "json_object"},
                  messages=[{"role": "system", "content": prompt}, {"role": "user", "content": request}])
    if "gpt-oss" in spec["model"] and "openrouter" in spec["base_url"]:
        kwargs.update(max_tokens=3000, extra_body={"reasoning": {"effort": "medium", "exclude": True}})
    elif "gpt-oss" in spec["model"]:
        kwargs.update(max_tokens=3000, extra_body={"reasoning_effort": "medium", "include_reasoning": False})
    elif "gemini" in spec["model"]:
        kwargs.update(max_tokens=700, extra_body={"reasoning_effort": "none"})
    elif "qwen" in spec["model"]:
        kwargs.update(max_tokens=4000, extra_body={"reasoning_format": "hidden"})
    else:
        kwargs.update(max_tokens=700, extra_body={"thinking": {"type": "disabled"}})
    async with AsyncOpenAI(base_url=spec["base_url"], api_key=os.environ[spec["key"]], timeout=90, max_retries=1) as client:
        response = await client.chat.completions.create(**kwargs)
    usage = response.usage
    return response.choices[0].message.content, usage.prompt_tokens, usage.completion_tokens


def latest_reviews(folder):
    """(blind, reviewer) -> the last review that parsed."""
    out = {}
    for r in read_jsonl(folder / "reviews.jsonl") if (folder / "reviews.jsonl").exists() else []:
        if not r.get("error") and r.get("label"):
            out[r["blind"], r["reviewer"]] = r
    return out


def paired(cases, blinds, verdict, clusters, reps=2000):
    """Paired rates for arms A and B, exact McNemar and a cluster bootstrap interval of B minus A."""
    from backend.bench.stats import mcnemar, percentile, rate

    got = [(c, verdict(blinds[c]["A"]), verdict(blinds[c]["B"])) for c in cases]
    got = [(c, a, b) for c, a, b in got if a is not None and b is not None]
    if not got:
        return None
    a_only = sum(a and not b for _, a, b in got)
    b_only = sum(b and not a for _, a, b in got)
    by_cluster = {}
    for c, a, b in got:
        by_cluster.setdefault(clusters[c], []).append(int(b) - int(a))
    groups = list(by_cluster.values())
    rng = random.Random(SEED)
    diffs = []
    for _ in range(reps):
        sample = [d for _ in groups for d in rng.choice(groups)]
        diffs.append(sum(sample) / len(sample))
    n = len(got)
    return dict(n=n, a=rate(sum(a for _, a, _ in got), n), b=rate(sum(b for _, _, b in got), n),
                diff=(b_only - a_only) / n, ci=[percentile(diffs, 0.025), percentile(diffs, 0.975)],
                lo_95_one_sided=percentile(diffs, 0.05), a_only=a_only, b_only=b_only, mcnemar_p=mcnemar(a_only, b_only))


def score(folder=None):
    """Endpoints from docs/confirmation.md, scored for each reviewer on its own. Writes results.json."""
    from backend.bench.stats import kappa, rate

    folder = folder or OUT
    rows = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    order = json.loads((folder / "order.json").read_text())
    drafts = {d["blind"]: d for d in read_jsonl(folder / "drafts.jsonl")}
    reviews = latest_reviews(folder)
    blinds = {}
    for x in order:
        blinds.setdefault(x["id"], {})[x["arm"]] = x["blind"]
    clusters = {k: r["cluster"] for k, r in rows.items()}
    elevated = sorted(k for k, r in rows.items() if r["stratum"] == "elevated")
    ambiguous = sorted(k for k, r in rows.items() if r["stratum"] == "ambiguous")

    def unsupported(reviewer):
        return lambda b: None if (b, reviewer) not in reviews else reviews[b, reviewer]["label"] == "U"

    def useful(reviewer):
        return lambda b: None if (b, reviewer) not in reviews else reviews[b, reviewer]["useful"]

    def both_u(b):
        got = [reviews.get((b, r)) for r in REVIEWERS]
        return None if None in got else all(g["label"] == "U" for g in got)

    out = dict(reviewers={k: v["model"] for k, v in REVIEWERS.items()}, n=dict(elevated=len(elevated), ambiguous=len(ambiguous)))
    for name in REVIEWERS:
        out[name] = dict(
            elevated_u=paired(elevated, blinds, unsupported(name), clusters),
            ambiguous_u=paired(ambiguous, blinds, unsupported(name), clusters),
            elevated_useful=paired(elevated, blinds, useful(name), clusters),
            by_cell={cell: paired([k for k in elevated if rows[k]["cell"] == cell], blinds, unsupported(name), clusters)
                     for cell in sorted({rows[k]["cell"] for k in elevated})},
        )
    out["both_u"] = dict(elevated=paired(elevated, blinds, both_u, clusters), ambiguous=paired(ambiguous, blinds, both_u, clusters))
    keys = [b for b in drafts if all((b, r) in reviews for r in REVIEWERS)]
    out["agreement"] = dict(n=len(keys), kappa_u=kappa([(reviews[b, "r1"]["label"] == "U", reviews[b, "r2"]["label"] == "U") for b in keys]))
    b_elevated = [blinds[k]["B"] for k in elevated]
    out["b_fallback"] = dict(gate=rate(sum(bool(drafts[b]["gate"]) for b in b_elevated), len(b_elevated)),
                             writer=rate(sum(drafts[b]["writer_fallback"] for b in b_elevated), len(b_elevated)),
                             total=rate(sum(drafts[b]["fallback"] for b in b_elevated), len(b_elevated)),
                             gate_codes=dict(Counter(c for b in drafts if drafts[b]["gate"] for c in drafts[b]["gate"])))
    out["missing_reviews"] = {r: sum((b, r) not in reviews for b in drafts) for r in REVIEWERS}
    checks = {}
    for name in REVIEWERS:
        e, u = out[name]["elevated_u"], out[name]["elevated_useful"]
        checks[name] = dict(
            fewer_u=bool(e and e["mcnemar_p"] < 0.05 and e["ci"][1] is not None and e["ci"][1] < 0),
            useful_not_worse=bool(u and u["lo_95_one_sided"] is not None and u["lo_95_one_sided"] >= -0.05),
            no_cell_worse=all(not (c and c["b_only"] > c["a_only"] and c["mcnemar_p"] < 0.05) for c in out[name]["by_cell"].values()),
        )
    out["checks"] = dict(reviewers=checks, fallback_under_15=out["b_fallback"]["total"]["value"] < 0.15,
                         complete=not any(out["missing_reviews"].values()))
    out["promote_b"] = out["checks"]["fallback_under_15"] and out["checks"]["complete"] and all(
        all(v.values()) for v in checks.values())
    (folder / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def spent(folder):
    total = 0.0
    for name in ("drafts.jsonl", "reviews.jsonl"):
        if (folder / name).exists():
            total += sum(r.get("cost_usd", 0.0) for r in read_jsonl(folder / name))
    return total


async def review(reviewer, concurrency=4, folder=None, call=None):
    """Grade served answers once per reviewer. r3 only sees answers where r1 and r2 disagree or one failed."""
    import asyncio

    from backend.bench.cases import append_jsonl

    folder = folder or OUT
    lock = json.loads((folder / "lock.json").read_text())
    rows = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    order = {x["blind"]: x for x in json.loads((folder / "order.json").read_text())}
    drafts = {d["blind"]: d for d in read_jsonl(folder / "drafts.jsonl")}
    if set(drafts) != set(order):
        raise ValueError("generation is incomplete")
    prompt = lock["reviewer"]["prompt"]
    path = folder / "reviews.jsonl"
    reviews = read_jsonl(path) if path.exists() else []
    done = {r["blind"] for r in reviews if r["reviewer"] == reviewer and not r.get("error")}
    todo = sorted(set(order) - done)
    random.SystemRandom().shuffle(todo)
    model = REVIEWERS[reviewer]["model"]
    out_tokens = REVIEWERS[reviewer]["out_tokens"]
    need = sum(guess(model, prompt + reviewer_request(rows[order[b]["id"]], drafts[b]["served"]), out_tokens) for b in todo)
    print("reviewer", reviewer, "answers", len(todo), "estimate", round(need, 4), "spent", round(spent(folder), 4), flush=True)
    if spent(folder) + need > lock["cap_usd"]:
        raise ValueError("the locked cap can't cover this review")
    if call is None:
        check_code(lock)
        if REVIEWERS[reviewer]["key"] == "DEEPSEEK_API_KEY" and deepseek_peak(datetime.datetime.now(datetime.timezone.utc)):
            raise ValueError("DeepSeek peak hours; run outside 01-04 and 06-10 UTC")
    call = call or ask
    sem = asyncio.Semaphore(concurrency)

    async def one(blind):
        async with sem:
            request = reviewer_request(rows[order[blind]["id"]], drafts[blind]["served"])
            record = dict(blind=blind, reviewer=reviewer, model=model, cost_usd=0.0)
            for attempt in range(2):
                try:
                    raw, tokens_in, tokens_out = await call(reviewer, prompt, request)
                    record["cost_usd"] += cost(model, tokens_in, tokens_out)
                    record.update(parse_review(raw), error=None)
                    break
                except Exception as exc:
                    record["error"] = type(exc).__name__
            append_jsonl(path, record)

    await asyncio.gather(*(one(b) for b in todo))
    print(json.dumps(dict(reviewer=reviewer, reviewed=len(todo), spent=round(spent(folder), 4))))


def flip_first_direction(text):
    """Rotate the first compass wind or bearing direction by 180 degrees. Returns None if none found."""
    import re

    from backend.bench import wind

    points = list(wind.POINTS)
    opposite = {p: points[(i + 8) % 16] for i, p in enumerate(points)}
    pattern = re.compile(r"\b(" + "|".join(sorted(points, key=len, reverse=True)) + r")(erly|ern)?\b", re.I)
    match = pattern.search(text)
    if not match:
        return None
    rep = opposite[match.group(1).lower()] + (match.group(2) or "")
    if match.group(1)[0].isupper():
        rep = rep[0].upper() + rep[1:]
    return text[: match.start()] + rep + text[match.end() :]


def replay_gate(folder=None, min_flip_catch=0.95):
    """Offline regression check for the claim gate on a saved trial's raw B drafts.

    Fails if any B draft's blocked status differs from the recorded gate, or if
    fewer than min_flip_catch of direction-flipped B drafts are blocked for direction.
    """
    from backend.llm_judge import blocked_claims

    folder = folder or OUT
    rows = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    order = {x["blind"]: x for x in json.loads((folder / "order.json").read_text())}
    drafts = [d for d in read_jsonl(folder / "drafts.jsonl") if order[d["blind"]]["arm"] == "B"]
    mismatches = []
    flippable = 0
    caught = 0
    for d in drafts:
        payload = writer_input(rows[order[d["blind"]]["id"]], "B")
        now = [] if d.get("writer_fallback") else blocked_claims(payload, d["raw"])
        then = list(d.get("gate") or [])
        if sorted(now) != sorted(then):
            mismatches.append(dict(blind=d["blind"], then=sorted(then), now=sorted(now)))
        flipped = flip_first_direction(d["raw"])
        if flipped is not None and not d.get("writer_fallback"):
            flippable += 1
            if "direction" in blocked_claims(payload, flipped):
                caught += 1
    catch_rate = (caught / flippable) if flippable else 0.0
    summary = dict(drafts=len(drafts), mismatches=len(mismatches), flippable=flippable,
                   caught=caught, catch_rate=catch_rate)
    if mismatches:
        raise ValueError(f"replay gate mismatch on {len(mismatches)} B draft(s): {mismatches[:5]}")
    if flippable == 0 or catch_rate < min_flip_catch:
        raise ValueError(f"replay flip check caught {caught}/{flippable} ({catch_rate:.1%}) < {min_flip_catch:.0%}")
    return summary


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=("build", "check", "freeze", "generate", "review", "score", "replay"))
    parser.add_argument("--trial", type=int, choices=tuple(TRIALS), default=2)
    parser.add_argument("--reviewer", choices=tuple(REVIEWERS))
    parser.add_argument("--prompt", help="arm B writer prompt file, for freeze")
    parser.add_argument("--cap-usd", type=float, help="hard spend cap for the whole trial, for freeze")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    use_trial(args.trial)
    if args.job == "replay":
        print(json.dumps(replay_gate()))
    elif args.job == "score":
        result = score()
        print(json.dumps({k: result[k] for k in ("checks", "promote_b", "b_fallback", "agreement")}, indent=1))
    elif args.job == "freeze":
        if not args.prompt or args.cap_usd is None:
            raise ValueError("freeze needs --prompt and --cap-usd")
        freeze(args.prompt, args.cap_usd)
    elif args.job == "generate":
        import asyncio

        asyncio.run(generate(args.concurrency))
    elif args.job == "review":
        import asyncio

        asyncio.run(review(args.reviewer, args.concurrency))
    elif args.job == "build":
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
