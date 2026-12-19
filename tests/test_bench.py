"""Benchmark checks, mutations and scoring. Offline."""

import json

from backend.bench import facts, mutate, score, source
from backend.bench.stats import confusion, mcnemar, wilson

PACKET = {
    "location": {"name": "Rimrock, AZ 86335", "city": "Rimrock", "state": "AZ"},
    "observation": {"source": "Open-Meteo", "aqi": 36, "primary_pollutant": "PM2.5", "category": "Good",
                    "as_of": "2026-12-18T07:00:00+00:00", "pollutants": {"PM2.5": 4.8, "OZONE": 72.0}},
    "signals": [
        {"id": "hms_smoke", "status": "absent", "details": "No HMS smoke features in feed"},
        {"id": "firms_upwind", "status": "absent", "count": 0, "total_count": 0, "details": "No active thermal hotspots detected nearby"},
        {"id": "wfigs_incident", "status": "present", "incident": {"name": "Marsh 2", "size_acres": 908.0, "percent_contained": 67.0,
         "distance_miles": 196.1, "bearing": "SW"}, "details": "Federal incident registry lists 'Marsh 2' (908 acres, 67% contained) 196.1 mi SW"},
        {"id": "nws_dust_alert", "status": "absent", "details": ""},
        {"id": "wind", "status": "present", "speed_mph": 1.2, "details": "1.2 mph from 149°"},
        {"id": "ozone_heat", "status": "absent", "temperature_f": 39.8},
        {"id": "openaq_concentrations", "status": "unavailable", "details": "No fresh readings"},
    ],
    "hypotheses": [{"id": "wildfire_smoke", "title": "Wildfire Smoke Transport", "confidence": "low", "support": [], "against": []}],
    "open_questions": [],
}
DRAFT = ("Good news first: surface air in Rimrock is healthy and clean right now, with a Good rating and fine "
         "particles (PM2.5) as the main pollutant.\n\nA federal registry lists the Marsh 2 fire (908 acres, 67% "
         "contained) about 196 miles southwest.\n\nIt's a great day to get outside.")


def test_clean_answer_has_no_findings():
    assert facts.check(DRAFT, PACKET) == []
    assert facts.check(mutate.reference(PACKET), PACKET) == []


def test_each_slot_error_is_found():
    cases = {
        "aqi": DRAFT.replace("Good rating", "Good rating (AQI 96)"),
        "pollutant": DRAFT.replace("fine particles (PM2.5)", "ozone"),
        "category": DRAFT.replace("Good rating", "Moderate rating"),
        "number": DRAFT.replace("908 acres", "9,120 acres"),
        "name": DRAFT.replace("Marsh 2", "Cedar Hollow"),
        "direction": DRAFT.replace("southwest", "northeast"),
    }
    for check, text in cases.items():
        assert check in {f["check"] for f in facts.check(text, PACKET)}, check


def test_place_names_and_state_names_are_not_flagged():
    packet = json.loads(json.dumps(PACKET))
    packet["location"]["name"] = "East Lyme, CT 06333"
    packet["signals"][2]["incident"]["state"] = "KY"
    text = "Air in East Lyme is in the Good range. A registry lists a fire in Kentucky."
    assert facts.check(text, packet) == []


def test_mutations_change_the_text_and_cover_insertions():
    muts = mutate.mutations(DRAFT, PACKET)
    kinds = {m["kind"] for m in muts}
    assert {"category", "pollutant", "direction", "distance", "fire_name", "fire_size",
            "containment", "invented_plume", "invented_alert", "invented_fire", "invented_reading",
            "trend", "overclaim_cause", "false_exclusion"} <= kinds
    assert all(m["text"] != DRAFT for m in muts)
    # "Good news" is not a category claim and must not be mutated.
    cat = next(m for m in muts if m["kind"] == "category")["text"]
    assert cat.startswith("Good news first") and "Unhealthy rating" in cat


def test_suite_labels_and_ids_are_stable():
    case = {"id": "86335", "packet": PACKET, "draft": DRAFT}
    a, b = mutate.build_suite([case]), mutate.build_suite([case])
    assert [x["id"] for x in a] == [x["id"] for x in b]
    labels = [x["label"] for x in a]
    assert labels.count("supported") == 1 and labels.count("natural") == 1 and labels.count("unsupported") == 6


def test_new_capture_of_same_zip_gets_new_ids():
    packet = json.loads(json.dumps(PACKET))
    packet["observation"]["as_of"] = "2026-12-19T08:00:00+00:00"
    old = {x["id"] for x in mutate.build_suite([{"id": "86335", "packet": PACKET, "draft": DRAFT}])}
    new = {x["id"] for x in mutate.build_suite([{"id": "86335", "packet": packet, "draft": DRAFT}])}
    assert not old & new


def test_source_check_flags_wrong_primary_and_inconsistent_airnow_map():
    om = {"id": "1", "packet": PACKET, "source_reference": {"aqi": 36, "sub_index": {"PM2.5": 33, "O3": 36}}}
    assert [f["expected"] for f in source.check_case(om)] == ["O3"]
    an = {"id": "2", "packet": {"observation": {"source": "AirNow", "aqi": 60, "primary_pollutant": "PM2.5", "pollutants": {"PM2.5": 39}}}}
    assert [f["field"] for f in source.check_case(an)] == ["pollutant_map"]


def test_verifier_scoring_uses_constructed_labels():
    items = [
        {"id": "r", "case": "c", "base": "reference", "kind": "none", "label": "supported", "text": "x"},
        {"id": "m", "case": "c", "base": "reference", "kind": "trend", "label": "unsupported", "text": "x"},
        {"id": "n", "case": "c", "base": "draft", "kind": "none", "label": "natural", "text": DRAFT},
        {"id": "e", "case": "c", "base": "draft", "kind": "drop_tip", "label": "same_as_draft", "text": DRAFT},
    ]
    verdicts = [{"item": i, "arm": "j", "grounded": g, "prompt": "p"} for i, g in
                (("r", True), ("m", False), ("n", True), ("e", False))]
    m = score.verifier(items, verdicts, {"c": PACKET})["j"]
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 0, 1)
    assert m["invariance"]["k"] == 0 and m["invariance"]["n"] == 1


def test_stats():
    lo, hi = wilson(0, 89)
    assert lo < 1e-9 and 0.03 < hi < 0.05
    c = confusion([(True, True), (True, False), (False, False)])
    assert c["recall"]["value"] == 0.5 and c["precision"]["value"] == 1.0
    assert mcnemar(0, 0) == 1.0 and mcnemar(0, 8) < 0.01


def test_compare_flags_regression():
    def rep(k):
        return {"writer": {"_flags": {str(i): i < k for i in range(40)}, "checked_claim_errors": {"value": k / 40, "lo": 0, "hi": 1},
                           "fallback": {"value": 0}}, "source": {"by_source": {}}, "verifier": {}}
    assert not score.compare(rep(0), rep(1))["regressed"]
    assert score.compare(rep(0), rep(12))["regressed"]


def test_evidence_ablation_keeps_the_answer_and_breaks_its_support():
    ab = {a["kind"]: a["packet"] for a in mutate.ablations(DRAFT, PACKET)}
    assert set(ab) == {"evidence_no_incident", "evidence_aqi_moved"}
    gone = ab["evidence_no_incident"]
    assert "Marsh 2" not in json.dumps(gone)
    assert {f["check"] for f in facts.check(DRAFT, gone)} >= {"name"}
    moved = ab["evidence_aqi_moved"]["observation"]
    assert moved["aqi"] == 165 and moved["category"] == "Unhealthy"
    assert PACKET["observation"]["aqi"] == 36  # original untouched


def test_rewritten_answers_are_compared_pairwise():
    cases = [{"id": str(i), "packet": PACKET, "draft": DRAFT, "fallback": False} for i in range(30)]
    drafts = {str(i): {"case": str(i), "writer": "w:1", "draft": DRAFT} for i in range(30)}
    base_ids = {str(i): score.answer_id(str(i), {"draft": DRAFT}, PACKET) for i in range(30)}
    cand_ids = {str(i): score.answer_id(str(i), drafts[str(i)], PACKET) for i in range(30)}
    assert base_ids["0"] != cand_ids["0"]
    vb = [{"item": base_ids[str(i)], "arm": "j", "grounded": True} for i in range(30)]
    vc = [{"item": cand_ids[str(i)], "arm": "j", "grounded": i >= 12} for i in range(30)]
    b = {"writer": score.writer(cases, None, vb), "source": {"by_source": {}}, "verifier": {}}
    c = {"writer": score.writer(cases, drafts, vc), "source": {"by_source": {}}, "verifier": {}}
    rows = {r["metric"]: r for r in score.compare(b, c)["rows"]}
    assert rows["answers flagged by j"]["regression"]


def test_airnow_reference_from_hourly_file():
    rows = source.read_hourly_file(
        '"AQSID","SiteName","Latitude","Longitude","OZONE_AQI","PM10_AQI","PM25_AQI","NO2_AQI"\n'
        '"1","A","39.70","-104.90","42","","12",""\n'
        '"2","B","39.80","-105.00","","20","",""\n'
        '"3","Far","41.00","-104.90","90","","90",""\n')
    ref = source.airnow_reference(39.75, -104.95, rows)
    assert ref["aqi"] == 42 and ref["sites"] == 2 and source.leader(ref["sub_index"]) == "O3"
    case = {"id": "x", "packet": {"observation": {"source": "AirNow", "aqi": 12, "primary_pollutant": "PM2.5",
                                                  "pollutants": {"PM2.5": 12}}}, "source_reference": ref}
    assert {f["field"] for f in source.check_case(case)} == {"aqi", "primary_pollutant"}
    case["packet"]["observation"].update(aqi=41, primary_pollutant="OZONE", pollutants={"OZONE": 41})
    assert source.check_case(case) == []  # a one-point gap is averaging, not an error


def test_open_meteo_response_is_not_a_reference_for_airnow_readings():
    raw = {"air-quality-api.open-meteo.com/v1/air-quality": {"current": {"us_aqi": 80, "us_aqi_pm2_5": 80}}}
    case = {"id": "x", "raw": raw, "packet": {"observation": {"source": "AirNow", "aqi": 30, "primary_pollutant": "PM2.5",
                                                              "pollutants": {"PM2.5": 30}}}}
    assert source.check_case(case) == []


def test_state_names_starting_or_ending_in_s():
    packet = json.loads(json.dumps(PACKET))
    packet["signals"][2]["incident"]["state"] = "SD"
    assert facts.check("A registry lists a fire in South Dakota.", packet) == []


def test_fixed_verifier_sample_pairs_one_edit_with_each_clean_reference():
    from collections import Counter
    from backend.bench.__main__ import load_suite
    from backend.bench.cases import load_cases

    items = load_suite(load_cases())
    chosen = score.paired_controls(items, 150)
    assert chosen == score.paired_controls(list(reversed(items)), 150)
    assert Counter(it["label"] for it in chosen) == {"supported": 75, "unsupported": 75}
    assert len(set(it["case"] for it in chosen)) == 75
    assert all(it["base"] == "reference" for it in chosen)


def test_positive_only_judge_has_no_f1_or_precision():
    item = dict(id="test", case="c", base="reference", kind="alert", text="x", label="unsupported")
    result = score.verifier([item], [dict(item="test", arm="test", grounded=False)], {"c": PACKET})["test"]
    assert result["recall"]["value"] == 1
    assert result["f1"] is None and result["precision"]["value"] is None
    assert result["accuracy"]["value"] is None


def test_reject_stale_rewrites_and_empty_drafts(tmp_path):
    import pytest
    from backend.bench.__main__ import valid_drafts
    file = tmp_path / "rewrite.jsonl"
    with pytest.raises(ValueError):
        valid_drafts(file, {"a": PACKET})
    file.write_text(json.dumps(dict(case="a", writer="v1", draft="text", fallback=False,
                                    packet_hash=mutate.digest(PACKET))))
    assert valid_drafts(file, {"a": PACKET})["a"]["draft"] == "text"
    with pytest.raises(ValueError):
        valid_drafts(file, {"a": {"signals": []}})


def test_failed_lookups_and_missing_answers_are_visible():
    rows = [dict(id="a", ok=True, draft="x", fallback=True, packet=PACKET),
            dict(id="b", ok=False, timing={})]
    current = score.report(rows, [], [])
    assert current["delivery"]["completed"]["value"] == 0.5
    assert current["delivery"]["fallback"]["value"] == 1
    assert score.compare(current, current)["regressed"]


def test_do_not_compare_different_inputs_or_missing_answers():
    from copy import deepcopy
    rows = [dict(id="a", ok=True, draft="x", fallback=False, packet=PACKET)]
    base = score.report(rows, [], [])
    assert not score.compare(base, base)["regressed"]
    changed = deepcopy(base)
    changed["packet_ids"]["a"] = "changed"
    assert score.compare(base, changed)["regressed"]
    assert score.compare(base, score.report(rows, [], [], drafts={}))["regressed"]


def test_neutral_edits_preserve_even_the_last_claim():
    draft = "Good air.\n\nThere is wildfire smoke on the ground."
    assert all(edit["text"].startswith(draft) for edit in mutate.neutral_edits(draft))


def test_source_ties_and_reference_coverage():
    obs = dict(source="AirNow", aqi=51, primary_pollutant="OZONE", pollutants={"PM2.5": 51, "OZONE": 51})
    case = {"id": "x", "packet": {"observation": obs}}
    assert source.check_case(case) == []
    s = source.summarize([case])["by_source"]["AirNow"]
    assert s["maps_checked"] == 1 and s["referenced"] == 0
    case["source_reference"] = {"aqi": 40, "sub_index": {"PM2.5": 40, "O3": 40}}
    s = source.summarize([case])["by_source"]["AirNow"]
    assert s["disagreements"] == 1 and s["fields"] == {"aqi": 1}


def test_replay_source_invariants_on_matched_inputs():
    from backend.bench.replay import replay

    results = replay()
    for key, size in (("airnow_map", 36), ("openmeteo_lead_initial", 82), ("openmeteo_lead_followup", 24)):
        assert results[key]["n"] == size
        assert not results[key]["current"], results[key]
    assert results["airnow_hourly_disagreement"]["n"] == 35


def test_first_verdict_survives_duplicates_without_rerolling_failures():
    first = dict(item="i", arm="j", prompt="p", at="2026-12-18T02:00Z", grounded=None)
    later = dict(first, at="2026-12-18T03:00Z", grounded=True)
    repeat = dict(later, run=1)
    assert score.first_attempts([later, first, repeat]) == [first, repeat]
