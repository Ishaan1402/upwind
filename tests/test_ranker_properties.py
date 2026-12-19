"""Properties the ranker must keep on every stored real packet, no labels needed."""

import pytest

from backend.bench.cases import DATA, read_jsonl
from backend.engine.score import score_hypotheses

FILES = ["live-20261218.jsonl.gz", "live-20261218-after.jsonl.gz", "trial-20261218/packets.jsonl.gz"]
FIRE_FEEDS = ("firms_upwind", "hms_smoke", "aerosol_plume")
RANK = {"low": 0, "medium": 1, "high": 2}
ELIMINATION = ("urban_industrial_pm", "winter_stagnation")


def packets():
    rows = []
    for name in FILES:
        path = DATA / name
        if path.exists():
            rows += [r["packet"] for r in read_jsonl(path) if r.get("packet")]
    return rows


PACKETS = packets()


def rank(packet, signals=None):
    hyps, questions = score_hypotheses(packet["observation"], signals or packet["signals"])
    return {h["id"]: h for h in hyps}, questions


def texts(hyps, questions):
    return [s for h in hyps.values() for s in h["support"] + h["against"]] + questions


def test_packets_loaded():
    assert len(PACKETS) >= 300


@pytest.mark.parametrize("i", range(len(PACKETS)))
def test_no_altitude_claims(i):
    # Nothing in a packet measures a vertical profile.
    hyps, questions = rank(PACKETS[i])
    assert not [t for t in texts(hyps, questions) if "aloft" in t.lower() or "high-altitude" in t.lower()]


@pytest.mark.parametrize("i", range(len(PACKETS)))
def test_outage_is_not_a_clean_reading(i):
    packet = PACKETS[i]
    hyps, questions = rank(packet)
    status = {s["id"]: s.get("status") for s in packet["signals"]}
    if status.get("aerosol_plume") == "unavailable":
        assert not any("Clear column" in t for t in texts(hyps, questions))
    if any(status.get(f) == "unavailable" for f in FIRE_FEEDS) and hyps["wildfire_smoke"]["confidence"] == "low":
        for h in ELIMINATION:
            assert hyps[h]["confidence"] != "high", h


@pytest.mark.parametrize("i", range(len(PACKETS)))
def test_losing_a_fire_feed_never_raises_an_elimination_hypothesis(i):
    packet = PACKETS[i]
    before, _ = rank(packet)
    for feed in FIRE_FEEDS:
        signals = [
            {**s, "status": "unavailable"} if s["id"] == feed and s.get("status") == "absent" else s
            for s in packet["signals"]
        ]
        if signals == packet["signals"]:
            continue
        after, _ = rank(packet, signals)
        for h in ELIMINATION:
            assert RANK[after[h]["confidence"]] <= RANK[before[h]["confidence"]], (feed, h)


@pytest.mark.parametrize("i", range(len(PACKETS)))
def test_ozone_needs_to_lead_the_index(i):
    packet = PACKETS[i]
    hyps, _ = rank(packet)
    primary = (packet["observation"].get("primary_pollutant") or "").upper()
    if "O3" not in primary and "OZONE" not in primary:
        assert hyps["ozone_episode"]["confidence"] == "low"
