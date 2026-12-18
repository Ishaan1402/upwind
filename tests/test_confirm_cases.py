"""Case selection for the confirmation trial. Offline: no archive or model calls."""

import datetime
import json
from collections import Counter

from backend.bench import confirm


def rows(n, cluster, state, cell, start=0):
    return [
        dict(site=f"{cluster}-{start + i}", cluster=cluster, state=state, cell=cell, aqi=120, lead="PM2.5")
        for i in range(n)
    ]


def test_dates_avoid_the_december_trial_days():
    dates = confirm.trial_dates()
    assert len(dates) == 92 and len(set(dates)) == 92
    assert all(t.hour == 23 and t.day in (2, 9, 16, 23) for t in dates)
    assert dates[0] == datetime.datetime(2025, 1, 2, 23) and dates[-1] == datetime.datetime(2026, 11, 23, 23)


def test_pick_keeps_cluster_state_and_site_caps():
    pool = rows(10, "d1-CA", "CA", "ozone") + rows(10, "d2-CA", "CA", "ozone")
    pool += [r for i in range(40) for r in rows(3, f"d{i}-TX", f"S{i}", "pm10")]
    pool += rows(2, "d1-CA", "CA", "ozone")  # same sites again
    chosen = confirm.pick(pool, {"ozone": 8, "pm10": 8}, 40, "test")
    assert len(chosen) == 40
    assert max(Counter(c["cluster"] for c in chosen).values()) <= confirm.PER_CLUSTER
    assert Counter(c["state"] for c in chosen)["CA"] <= 10
    assert len({c["site"] for c in chosen}) == len(chosen)
    assert chosen == confirm.pick(list(reversed(pool)), {"ozone": 8, "pm10": 8}, 40, "test")


def test_pick_fills_quotas_before_topping_up():
    pool = [r for i in range(30) for r in rows(1, f"a{i}", f"A{i}", "pm25")]
    pool += [r for i in range(30) for r in rows(1, f"b{i}", f"B{i}", "ozone")]
    chosen = confirm.pick(pool, {"pm25": 5, "ozone": 15}, 20, "quota")
    assert Counter(c["cell"] for c in chosen) == {"pm25": 5, "ozone": 15}


def test_replayed_hotspots_stop_at_the_replayed_hour():
    ref = datetime.datetime(2025, 7, 9, 23, tzinfo=datetime.timezone.utc)
    detections = [
        dict(acq_date="2025-07-09", acq_time="2010"),
        dict(acq_date="2025-07-09", acq_time="2300"),
        dict(acq_date="2025-07-09", acq_time="2330"),
        dict(acq_date="2025-07-10", acq_time="0805"),
        dict(acq_date=None, acq_time="0805"),
    ]
    assert [d["acq_time"] for d in confirm.before(detections, ref)] == ["2010", "2300"]


def test_ambiguous_needs_a_fire_signal_or_a_feed_down():
    quiet = dict(hms=dict(status="absent"), aod=dict(status="absent"), firms=dict(status="absent"))
    assert not confirm.fire_question(quiet)
    assert confirm.fire_question({**quiet, "aod": dict(status="present")})
    assert confirm.fire_question({**quiet, "firms": dict(status="unavailable")})


def test_firms_sources_take_one_product_per_satellite():
    spans = {
        "VIIRS_NOAA20_NRT": ("2026-09-01", "2026-12-17"),
        "VIIRS_NOAA21_NRT": ("2026-09-01", "2026-12-17"),
        "VIIRS_NOAA20_SP": ("2018-04-01", "2026-06-30"),
        "VIIRS_SNPP_SP": ("2012-01-20", "2026-06-30"),
    }
    spans["VIIRS_NOAA21_NRT"] = ("2024-01-17", "2026-12-17")
    assert confirm.firms_sources(spans, datetime.datetime(2026, 10, 9, 23)) == ["VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]
    assert confirm.firms_sources(spans, datetime.datetime(2025, 7, 9, 23)) == [
        "VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA21_NRT"]
    assert confirm.firms_sources(spans, datetime.datetime(2026, 8, 2, 23)) == ["VIIRS_NOAA21_NRT"]
    del spans["VIIRS_NOAA21_NRT"]
    assert confirm.firms_sources(spans, datetime.datetime(2026, 8, 2, 23)) == []


def test_case_keeps_one_evidence_set_and_both_rankings():
    site = dict(
        SiteName="Test Site", StateName="AZ", AQSID="040000001", Latitude="33.5", Longitude="-112.1",
        PM25_AQI="", PM10_AQI="", OZONE_AQI="126", NO2_AQI="",
    )
    case = dict(
        t=datetime.datetime(2025, 7, 9, 23), row=site, site="040000001", state="AZ", cluster="20250709-AZ",
        aqi=126, lead="OZONE", cell="ozone", stratum="elevated",
    )
    feeds = dict(
        weather=dict(temperature_f=104.0, wind_speed_mph=7.0, wind_direction_deg=240.0),
        hms=dict(status="absent", details="No overhead smoke"),
        aod=confirm.classify_aod(0.12),
        firms=dict(status="absent", hotspots=[], count=0, total_count=0, nearest=None, alignment=None, details="none"),
    )
    seen = []

    def old(observation, signals):
        seen.append(signals)
        return [dict(id="ozone_episode", confidence="high", score=80)], []

    row = confirm.pack(case, feeds, {"A": old, "B": confirm.score_hypotheses})
    assert row["id"] == "20250709-040000001" and row["stratum"] == "elevated"
    assert set(row["inputs"]) == {"location", "observation", "signals"}
    assert row["inputs"]["observation"]["aqi"] == 126
    assert row["arms"]["A"]["hypotheses"][0]["id"] == "ozone_episode"
    assert row["arms"]["B"]["hypotheses"]
    assert seen[0] is not row["inputs"]["signals"]
    assert json.loads(json.dumps(row)) == row


def test_ring_check_ignores_ring_orientation(tmp_path, monkeypatch):
    shapefile = __import__("pytest").importorskip("shapefile")
    from backend.bench import archive_replay as replay

    t = datetime.datetime(2025, 7, 9, 23)
    w = shapefile.Writer(str(tmp_path / "hms"), shapeType=shapefile.POLYGON)
    w.field("Start", "C")
    w.field("End", "C")
    w.field("Density", "C")
    # Counterclockwise, which shapefiles read as a hole: the kind pyshp warns about in HMS files.
    w.poly([[(-113.0, 33.0), (-111.0, 33.0), (-111.0, 34.0), (-113.0, 34.0), (-113.0, 33.0)]])
    w.record("2025190 1700", "2025190 2200", "16")
    w.close()
    import zipfile

    with zipfile.ZipFile(tmp_path / "20250709.zip", "w") as z:
        for ext in ("shp", "shx", "dbf"):
            z.write(tmp_path / f"hms.{ext}", f"hms.{ext}")
    monkeypatch.setattr(confirm, "CACHE", tmp_path)
    row = dict(Latitude="33.5", Longitude="-112.0")
    assert confirm.ring_parity(dict(t=t, row=row)) == dict(status="present", density="medium")
    assert replay.smoke(row, replay.plumes(t, tmp_path))["status"] == "present"
    outside = dict(Latitude="35.5", Longitude="-112.0")
    assert confirm.ring_parity(dict(t=t, row=outside))["status"] == "absent"


def test_built_cases_meet_the_protocol():
    from backend.bench.cases import read_jsonl

    folder = confirm.OUT
    rows = read_jsonl(folder / "packets.jsonl.gz")
    elevated = [r for r in rows if r["stratum"] == "elevated"]
    ambiguous = [r for r in rows if r["stratum"] == "ambiguous"]
    assert len(elevated) == confirm.ELEVATED_N and len(ambiguous) == confirm.AMBIGUOUS_N
    assert all(r["aqi"] >= 101 for r in elevated) and all(51 <= r["aqi"] <= 100 for r in ambiguous)
    assert len({r["id"].split("-", 1)[1] for r in rows}) == len(rows)
    for group in (elevated, ambiguous):
        assert max(Counter(r["cluster"] for r in group).values()) <= confirm.PER_CLUSTER
    assert max(Counter(r["inputs"]["location"]["state"] for r in elevated).values()) <= 50
    assert all(set(r["arms"]) == {"A", "B"} for r in rows)
    december = {r["id"].split("-", 1)[0] for r in read_jsonl(confirm.DATA / "trial-20261218" / "packets.jsonl.gz")}
    assert not december & {r["id"].split("-", 1)[0] for r in rows}
    lock = json.loads((folder / "sources.lock").read_text())
    assert all("{MAP_KEY}" in x["url"] for x in lock if "firms.modaps" in x["url"])
