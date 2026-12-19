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


class FakeWriter:
    """Stands in for an arm's llm module."""

    class StreamMeta:
        fell_back = False

    def __init__(self, text):
        self.text, self.calls = text, []

    async def generate_narrative_briefing_stream(self, location, observation, signals, hypotheses, questions,
                                                 stream_meta=None, system_prompt=None):
        self.calls.append((hypotheses, system_prompt))
        yield self.text

    def generate_fallback_narrative(self, *args):
        return "fallback text"


def test_generation_uses_each_arms_code_and_gates_only_b(tmp_path):
    import asyncio

    from backend.bench.cases import read_jsonl, write_jsonl

    obs = dict(aqi=130, category="Unhealthy for Sensitive Groups", primary_pollutant="PM2.5", source="AirNow")
    row = dict(
        id="20250709-1", stratum="elevated", cell="pm25", cluster="c", aqi=130, lead="PM2.5",
        inputs=dict(location=dict(name="X", lat=1.0, lon=2.0), observation=obs, signals=[]),
        arms=dict(A=dict(hypotheses=[dict(id="a")], open_questions=[]),
                  B=dict(hypotheses=[dict(id="b")], open_questions=[])),
    )
    write_jsonl(tmp_path / "packets.jsonl.gz", [row])
    lock = dict(
        cases={row["id"]: confirm.digest(row)}, cap_usd=1.0,
        arms=dict(A=dict(prompt="prompt A", gate=False), B=dict(prompt="prompt B", gate=True)),
    )
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    (tmp_path / "order.json").write_text(json.dumps([dict(id=row["id"], arm="B", blind="b1"),
                                                     dict(id=row["id"], arm="A", blind="a1")]))
    bad = "Smoke is staying high above the ground, so the air here is fine."
    a, b = FakeWriter(bad), FakeWriter(bad)
    asyncio.run(confirm.generate(1, offpeak=False, modules=dict(A=a, B=b), folder=tmp_path))
    drafts = {d["blind"]: d for d in read_jsonl(tmp_path / "drafts.jsonl")}
    assert a.calls == [([dict(id="a")], "prompt A")] and b.calls == [([dict(id="b")], "prompt B")]
    assert drafts["a1"]["served"] == bad and drafts["a1"]["gate"] == []
    assert "altitude" in drafts["b1"]["gate"] and drafts["b1"]["served"] == "fallback text"
    assert drafts["b1"]["raw"] == bad and drafts["b1"]["fallback"] and not drafts["b1"]["writer_fallback"]
    assert drafts["a1"]["real_cost_usd"] is None and drafts["a1"]["reserve_usd"] == drafts["a1"]["cost_usd"]
    asyncio.run(confirm.generate(1, offpeak=False, modules=dict(A=a, B=b), folder=tmp_path))
    assert len(read_jsonl(tmp_path / "drafts.jsonl")) == 2 and len(a.calls) == 1


def test_generation_records_real_cost_from_usage_alongside_reserve(tmp_path):
    import asyncio

    from backend.bench.cases import read_jsonl, write_jsonl

    class UsageWriter(FakeWriter):
        class StreamMeta:
            fell_back = False
            input_tokens = 0
            output_tokens = 0

        async def generate_narrative_briefing_stream(self, location, observation, signals, hypotheses, questions,
                                                     stream_meta=None, system_prompt=None):
            stream_meta.input_tokens = 1000
            stream_meta.output_tokens = 250
            yield self.text

    obs = dict(aqi=130, category="Unhealthy for Sensitive Groups", primary_pollutant="PM2.5", source="AirNow")
    row = dict(
        id="20250709-2", stratum="elevated", cell="pm25", cluster="c", aqi=130, lead="PM2.5",
        inputs=dict(location=dict(name="X", lat=1.0, lon=2.0), observation=obs, signals=[]),
        arms=dict(A=dict(hypotheses=[], open_questions=[]), B=dict(hypotheses=[], open_questions=[])),
    )
    write_jsonl(tmp_path / "packets.jsonl.gz", [row])
    lock = dict(
        cases={row["id"]: confirm.digest(row)}, cap_usd=1.0,
        arms=dict(A=dict(prompt="prompt A", gate=False), B=dict(prompt="prompt B", gate=True)),
    )
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    (tmp_path / "order.json").write_text(json.dumps([dict(id=row["id"], arm="B", blind="b1"),
                                                     dict(id=row["id"], arm="A", blind="a1")]))
    asyncio.run(confirm.generate(1, offpeak=False, modules=dict(A=FakeWriter("ok"), B=UsageWriter("ok")),
                                 folder=tmp_path))
    drafts = {d["blind"]: d for d in read_jsonl(tmp_path / "drafts.jsonl")}
    assert drafts["b1"]["tokens_in"] == 1000 and drafts["b1"]["tokens_out"] == 250
    assert drafts["b1"]["real_cost_usd"] == confirm.cost("deepseek-v4-flash", 1000, 250)
    assert drafts["b1"]["reserve_usd"] == drafts["b1"]["cost_usd"]
    assert drafts["a1"]["tokens_in"] == 0 and drafts["a1"]["tokens_out"] == 0
    assert drafts["a1"]["real_cost_usd"] is None


def test_review_is_blind_and_each_reviewer_is_scored_alone(tmp_path):
    import asyncio

    from backend.bench.cases import write_jsonl

    obs = dict(aqi=130, category="Unhealthy for Sensitive Groups", primary_pollutant="PM2.5", source="AirNow")
    rows = [
        dict(id=f"20250709-{i}", stratum="elevated", cell="pm25", cluster=f"c{i}", aqi=130, lead="PM2.5",
             inputs=dict(location=dict(name="X", lat=1.0, lon=2.0), observation=obs, signals=[]),
             arms=dict(A=dict(hypotheses=[dict(id="secret-a")], open_questions=[]),
                       B=dict(hypotheses=[dict(id="secret-b")], open_questions=[])))
        for i in range(4)
    ]
    write_jsonl(tmp_path / "packets.jsonl.gz", rows)
    order = [dict(id=r["id"], arm=arm, blind=f"{arm}{i}") for i, r in enumerate(rows) for arm in "AB"]
    (tmp_path / "order.json").write_text(json.dumps(order))
    (tmp_path / "lock.json").write_text(json.dumps(dict(cap_usd=1.0, reviewer=dict(prompt="grade it"))))
    write_jsonl(tmp_path / "drafts.jsonl", [
        dict(blind=x["blind"], served=f"answer {x['blind']}", cost_usd=0.01, gate=[], writer_fallback=False,
             fallback=False) for x in order])
    seen, failed = [], []

    async def call(reviewer, prompt, request):
        seen.append((reviewer, request))
        answer = json.loads(request)["answer"]
        if reviewer == "r2" and answer == "answer B3" and len(failed) < 2:  # fails both tries of the first run
            failed.append(answer)
            return "not json", 1000, 100
        label = "U" if answer.startswith("answer A") and (reviewer == "r1" or answer != "answer A0") else "S"
        issues = [dict(type="altitude", quote="x", why="y")] if label == "U" else []
        return json.dumps(dict(label=label, issues=issues, useful=True)), 1000, 100

    for reviewer in ("r1", "r2"):
        asyncio.run(confirm.review(reviewer, 2, folder=tmp_path, call=call))
    assert not any("secret" in request or '"arm"' in request for _, request in seen)
    result = confirm.score(tmp_path)
    assert result["missing_reviews"] == {"r1": 0, "r2": 1} and not result["promote_b"]
    asyncio.run(confirm.review("r2", 2, folder=tmp_path, call=call))  # retries only the failed answer
    result = confirm.score(tmp_path)
    assert result["missing_reviews"] == {"r1": 0, "r2": 0}
    assert result["r1"]["elevated_u"]["a_only"] == 4 and result["r2"]["elevated_u"]["a_only"] == 3
    assert result["both_u"]["elevated"]["a"]["k"] == 3
    assert confirm.spent(tmp_path) > 0.08


def test_parse_review_rejects_bad_output():
    import pytest

    assert confirm.parse_review('<think>hm</think>{"label": "S", "issues": [], "useful": false}')["label"] == "S"
    for raw in ('{"label": "X", "issues": [], "useful": true}', '{"label": "U", "issues": [], "useful": true}',
                '{"label": "S", "issues": [], "useful": "yes"}', "not json"):
        with pytest.raises(Exception):
            confirm.parse_review(raw)


def test_flip_first_direction():
    assert confirm.flip_first_direction("Winds from the south.") == "Winds from the north."
    assert confirm.flip_first_direction("Northwest wind at 8 mph.") == "Southeast wind at 8 mph."
    assert confirm.flip_first_direction("A west-northwesterly breeze.") == "A east-southeasterly breeze."
    assert confirm.flip_first_direction("No compass words here.") is None


def test_replay_trial2_passes():
    result = confirm.replay_gate(confirm.DATA / "confirmation-2")
    assert result["drafts"] == 130
    assert result["mismatches"] == 0
    assert result["flippable"] > 0
    assert result["catch_rate"] >= 0.95


def test_replay_fails_on_gate_mismatch_and_low_flip_catch(tmp_path):
    import pytest

    from backend.bench.cases import write_jsonl

    obs = dict(aqi=130, category="Unhealthy for Sensitive Groups", primary_pollutant="PM2.5", source="AirNow")
    row = dict(
        id="20250709-0", stratum="elevated", cell="pm25", cluster="c", aqi=130, lead="PM2.5",
        inputs=dict(location=dict(name="X", lat=1.0, lon=2.0), observation=obs,
                    signals=[dict(id="wind", status="present", direction_deg=180)]),
        arms=dict(A=dict(hypotheses=[], open_questions=[]), B=dict(hypotheses=[], open_questions=[])),
    )
    write_jsonl(tmp_path / "packets.jsonl.gz", [row])
    (tmp_path / "order.json").write_text(json.dumps([dict(id=row["id"], arm="B", blind="b1")]))

    # Mismatch: recorded as blocked, now passes.
    write_jsonl(tmp_path / "drafts.jsonl", [
        dict(blind="b1", raw="Winds from the south.", gate=["direction"], writer_fallback=False)
    ])
    with pytest.raises(ValueError, match="mismatch"):
        confirm.replay_gate(tmp_path)

    # Code-set mismatch: both blocked, but different gate codes.
    write_jsonl(tmp_path / "drafts.jsonl", [
        dict(blind="b1", raw="Winds from the north.", gate=["altitude"], writer_fallback=False)
    ])
    with pytest.raises(ValueError, match="mismatch"):
        confirm.replay_gate(tmp_path)

    # Low flip catch: no flippable direction words in draft.
    write_jsonl(tmp_path / "drafts.jsonl", [
        dict(blind="b1", raw="Calm air right now.", gate=[], writer_fallback=False)
    ])
    with pytest.raises(ValueError, match="flip check"):
        confirm.replay_gate(tmp_path)
