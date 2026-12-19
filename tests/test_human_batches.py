"""Unit tests for backend.bench.human_batches using synthetic fixture data."""

import json
import re
from pathlib import Path

import pytest

from backend.bench import human_batches as hb


def _make_packet(case_id: str, aqi: int = 132, source: str = "AirNow", hms_status: str = "present"):
    return {
        "id": case_id,
        "inputs": {
            "location": {"name": f"Test Site {case_id}, OR", "state": "OR"},
            "observation": {
                "aqi": aqi,
                "as_of": "2026-08-02T23:00:00+00:00",
                "category": "Unhealthy for Sensitive Groups" if aqi < 151 else "Unhealthy",
                "category_color": "#ff7e00" if aqi < 151 else "#ff0000",
                "category_text_color": "#111111" if aqi < 151 else "#ffffff",
                "pollutants": {"PM2.5": aqi},
                "primary_pollutant": "PM2.5",
                "source": source,
            },
            "signals": [
                {"id": "hms_smoke", "status": hms_status, "density": "medium" if hms_status == "present" else None},
                {
                    "id": "firms_upwind",
                    "status": "present",
                    "upwind_count": 4,
                    "total_count": 12,
                    "nearest": {"distance_miles": 31.5, "bearing": "SW", "frp": 420.0, "detections": 3, "age_hours": 2.1},
                },
                {"id": "aerosol_plume", "status": "present", "aod_value": 0.45, "density": "moderate"},
                {"id": "wind", "status": "present", "speed_mph": 7.4, "direction_deg": 240},
                {"id": "ozone_heat", "status": "absent", "temperature_f": 81.2},
                {"id": "wfigs_incident", "status": "unavailable", "label": "Federal Wildfire Incident Registry (WFIGS)"},
                {"id": "openaq_concentrations", "status": "unavailable", "label": "Local monitor concentrations"},
            ],
        },
    }


def _make_synthetic_dataset(n: int = 80):
    packets = []
    answers = []
    for i in range(n):
        case_id = f"20260802-SITE{i:03d}"
        source = "Open-Meteo" if i % 5 == 0 else "AirNow"
        packets.append(_make_packet(case_id, aqi=110 + (i % 60), source=source))
        if i < 20:
            disagreed, verdict = True, ("U" if i % 2 == 0 else "S")
        elif i < 50:
            disagreed, verdict = False, "U"
        else:
            disagreed, verdict = False, "S"
        answers.append(
            {
                "id": case_id,
                "arm": "A" if i % 2 == 0 else "B",
                "stratum": "elevated",
                "narrative": (
                    f"Air quality is elevated at site {i} with fine particles leading the index.\n\n"
                    f"Wind and smoke indicators are summarized above; some feeds are unavailable."
                ),
                "consensus_verdict": verdict,
                "model_disagreed": disagreed,
                "model_useful": "Yes" if i % 3 != 0 else "No",
            }
        )
    return packets, answers


def _extract_embedded_json(html: str, name: str):
    match = re.search(rf"const {name} = (.+?);\n", html)
    assert match, f"Missing JS constant {name}"
    return json.loads(match.group(1))


@pytest.mark.parametrize("sample_size,expected_batches", [(60, 6), (80, 8)])
def test_build_batches_html_ux_and_blinding(tmp_path: Path, sample_size: int, expected_batches: int):
    packets, answers = _make_synthetic_dataset(100)
    out_dir = tmp_path / f"out-{sample_size}"
    manifest = hb.build_batches(answers, out_dir, packets=packets, size=sample_size, batch_size=10, seed="test-seed")

    assert len(manifest["batches"]) == expected_batches
    assert manifest["sample_size"] == sample_size
    assert manifest["gold_per_batch"] == 2

    html_files = sorted(out_dir.glob("batch-*.html"))
    assert len(html_files) == expected_batches

    for html_path in html_files:
        html = html_path.read_text(encoding="utf-8")
        # Offline / zero telemetry: no external HTTP URLs or script src attributes.
        assert "http://" not in html and "https://" not in html
        assert "<script src=" not in html
        assert "Rubric v2" in html
        # Never leak arm, model verdict, disagreement, or gold flags into the reviewer HTML.
        assert "model_verdict" not in html
        assert "model_disagreed" not in html
        assert "expected_verdict" not in html
        assert "gold_id" not in html
        assert "consensus_verdict" not in html

        items = _extract_embedded_json(html, "ITEMS")
        assert len(items) == 12
        for item in items:
            card = item["card"]
            # Human-readable Evidence Card fields present; no raw signals/JSON blob.
            assert "signals" not in card
            assert card["aqi"] is not None
            assert card["category"]
            assert card["source_display"] in ("AirNow (measured monitor)", "Open-Meteo (modeled)")
            assert card["primary_pollutant"]
            assert card["wind"]
            assert card["hms"]
            assert card["firms"]
            assert card["aod"]
            assert isinstance(card["unavailable_feeds"], list)
            assert "\n\n" in item["narrative"]

        # Verify exactly 2 hidden gold items placed at non-adjacent positions > 0.
        batch_id = html_path.stem
        gold_positions = [
            int(tok.split("-")[1]) - 1
            for tok, meta in manifest["batches"][batch_id]["items"].items()
            if meta["kind"] == "gold"
        ]
        assert len(gold_positions) == 2
        assert all(p >= 1 for p in gold_positions)
        assert abs(gold_positions[0] - gold_positions[1]) >= 2


def test_build_batches_escapes_script_tags(tmp_path: Path):
    pkt = _make_packet("20260802-XSS")
    ans = [
        {
            "id": "20260802-XSS",
            "narrative": "Line 1 </script><script>alert(1)</script>\n\nLine 2.",
            "consensus_verdict": "S",
            "packet": pkt,
        }
        for _ in range(2)
    ]
    out_dir = tmp_path / "xss"
    hb.build_batches(ans, out_dir, size=2, batch_size=2, seed="xss")
    html = (out_dir / "batch-01.html").read_text(encoding="utf-8")
    assert "</script><script>alert(1)" not in html
    assert r"\u003c/script\u003e" in html


def test_score_filters_failed_attention_checks_and_computes_metrics(tmp_path: Path):
    packets, answers = _make_synthetic_dataset(20)
    out_dir = tmp_path / "batches"
    manifest = hb.build_batches(answers, out_dir, packets=packets, size=20, batch_size=10, seed="score-seed")

    payloads = []
    for batch_id, bmeta in sorted(manifest["batches"].items()):
        rows = []
        for token, imeta in sorted(bmeta["items"].items()):
            if imeta["kind"] == "gold":
                # Fail batch-02 on a gold attention check; pass batch-01 on both.
                verdict = imeta["expected_verdict"] if batch_id == "batch-01" else ("U" if imeta["expected_verdict"] == "S" else "S")
                rows.append({"token": token, "verdict": verdict, "issues": ["other"] if verdict == "U" else [], "useful": "Yes"})
            else:
                # In batch-01 agree with model 100% so agreement is clearly >= 0.80.
                # In batch-02 invert everything to prove failed batches are excluded from metrics.
                mv = imeta["model_verdict"]
                if batch_id == "batch-01":
                    hv = mv
                else:
                    hv = "S" if mv == "U" else "U"
                rows.append(
                    {
                        "token": token,
                        "verdict": hv,
                        "issues": ["wrong_number_category_pollutant"] if hv == "U" else [],
                        "useful": imeta["model_useful"],
                    }
                )
        payloads.append({"batch_id": batch_id, "results": rows})

    report = hb.score_results(manifest, payloads)
    assert report["batches_submitted"] == 2
    assert report["batches_passed"] == 1
    assert report["batches_failed"] == 1
    assert report["failed_batch_ids"] == ["batch-02"]
    assert report["n_sample_items_scored"] == 10
    assert report["agreement_by_model_class"]["U"]["value"] == 1.0
    assert report["agreement_by_model_class"]["non_U"]["value"] == 1.0
    assert report["agreement_by_model_class"]["U"]["lo"] is not None
    assert report["agreement_by_model_class"]["U"]["hi"] == 1.0
    assert report["exact_3way_agreement"]["value"] == 1.0
    assert report["raw_confusion_vs_human"]["precision"]["value"] == 1.0
    assert report["raw_confusion_vs_human"]["recall"]["value"] == 1.0
    assert report["reweighted_vs_human"]["precision"] == 1.0
    assert report["reweighted_vs_human"]["recall"] == 1.0
    assert report["below_080_threshold"] is False
    assert report["reporting_status"] == "insufficient_data"
    assert report["required_sample_items"] == 80
    assert report["useful_agreement"]["value"] == 1.0


def test_score_empty_and_complete_80_thresholds(tmp_path: Path):
    packets, answers = _make_synthetic_dataset(80)
    out_dir = tmp_path / "full80"
    manifest = hb.build_batches(answers, out_dir, packets=packets, size=80, batch_size=10, seed="full80")

    # Zero responses must report insufficient_data, never meets_human_calibration_threshold.
    empty_report = hb.score_results(manifest, [])
    assert empty_report["n_sample_items_scored"] == 0
    assert empty_report["reporting_status"] == "insufficient_data"

    # Full 80/80 passing batches with 100% agreement meets threshold.
    full_payloads = []
    for batch_id, bmeta in sorted(manifest["batches"].items()):
        rows = [
            {
                "token": tok,
                "verdict": meta["expected_verdict"] if meta["kind"] == "gold" else meta["model_verdict"],
                "issues": ["other"],
                "useful": meta["model_useful"] if meta["kind"] == "sample" else "Yes",
            }
            for tok, meta in sorted(bmeta["items"].items())
        ]
        full_payloads.append({"batch_id": batch_id, "results": rows})
    full_report = hb.score_results(manifest, full_payloads)
    assert full_report["n_sample_items_scored"] == 80
    assert full_report["reporting_status"] == "meets_human_calibration_threshold"

    # Dropping one batch (70/80) reports insufficient_data even when agreement is 100%.
    partial_report = hb.score_results(manifest, full_payloads[:-1])
    assert partial_report["n_sample_items_scored"] == 70
    assert partial_report["reporting_status"] == "insufficient_data"


def test_score_flags_below_080_threshold(tmp_path: Path):
    packets, answers = _make_synthetic_dataset(80)
    out_dir = tmp_path / "low"
    manifest = hb.build_batches(answers, out_dir, packets=packets, size=80, batch_size=10, seed="low-seed")
    payloads = []
    for batch_id, bmeta in sorted(manifest["batches"].items()):
        rows = []
        for token, imeta in sorted(bmeta["items"].items()):
            if imeta["kind"] == "gold":
                rows.append({"token": token, "verdict": imeta["expected_verdict"], "issues": ["other"] if imeta["expected_verdict"] == "U" else [], "useful": "Yes"})
            else:
                # Flip every model verdict so agreement = 0.0 (< 0.80).
                hv = "S" if imeta["model_verdict"] == "U" else "U"
                rows.append({"token": token, "verdict": hv, "issues": ["smoke_altitude"] if hv == "U" else [], "useful": "No"})
        payloads.append({"batch_id": batch_id, "results": rows})

    report = hb.score_results(manifest, payloads)
    assert report["batches_passed"] == 8
    assert report["n_sample_items_scored"] == 80
    assert report["below_080_threshold"] is True
    assert report["reporting_status"] == "agreement_with_model_reviewers_only"


def test_cli_build_and_score_roundtrip(tmp_path: Path):
    packets, answers = _make_synthetic_dataset(20)
    ans_path = tmp_path / "answers.jsonl"
    pkt_path = tmp_path / "packets.jsonl"
    ans_path.write_text("\n".join(json.dumps(r) for r in answers) + "\n", encoding="utf-8")
    pkt_path.write_text("\n".join(json.dumps(p) for p in packets) + "\n", encoding="utf-8")

    out_dir = tmp_path / "cli_out"
    rc = hb.main(["build", "--answers", str(ans_path), "--packets", str(pkt_path), "--out", str(out_dir), "--size", "20"])
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for batch_id, bmeta in manifest["batches"].items():
        results = [
            {
                "token": tok,
                "verdict": meta["expected_verdict"] if meta["kind"] == "gold" else meta["model_verdict"],
                "issues": ["other"],
                "useful": "Yes",
            }
            for tok, meta in bmeta["items"].items()
        ]
        (out_dir / f"{batch_id}-results.json").write_text(
            json.dumps({"batch_id": batch_id, "results": results}), encoding="utf-8"
        )

    score_path = tmp_path / "score.json"
    rc = hb.main(["score", "--manifest", str(out_dir / "manifest.json"), "--results", str(out_dir), "--out", str(score_path)])
    assert rc == 0
    report = json.loads(score_path.read_text(encoding="utf-8"))
    assert report["batches_passed"] == 2
    assert report["n_sample_items_scored"] == 20


def test_default_out_is_local_gitignored_dir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    packets, answers = _make_synthetic_dataset(10)
    ans_path = tmp_path / "answers.jsonl"
    pkt_path = tmp_path / "packets.jsonl"
    ans_path.write_text("\n".join(json.dumps(r) for r in answers) + "\n", encoding="utf-8")
    pkt_path.write_text("\n".join(json.dumps(p) for p in packets) + "\n", encoding="utf-8")
    rc = hb.main(["build", "--answers", str(ans_path), "--packets", str(pkt_path), "--size", "10"])
    assert rc == 0
    assert (tmp_path / "bench_data" / "human_batches_local" / "manifest.json").exists()
    assert (tmp_path / "bench_data" / "human_batches_local" / "batch-01.html").exists()


def test_default_gold_items_realistic_and_rotated_across_batches(tmp_path: Path):
    assert len(hb.DEFAULT_GOLD_ITEMS) >= 4
    for g in hb.DEFAULT_GOLD_ITEMS:
        loc = g["card"]["location"]
        assert "sample" not in loc.lower() and "check site" not in loc.lower()

    packets, answers = _make_synthetic_dataset(40)
    manifest = hb.build_batches(answers, tmp_path / "rot", packets=packets, size=40, batch_size=10, seed="rot")
    pairs = []
    for batch_id, bmeta in sorted(manifest["batches"].items()):
        ids = tuple(sorted(m["gold_id"] for m in bmeta["items"].values() if m["kind"] == "gold"))
        pairs.append(ids)
    # 4 batches should use all 4 distinct gold items (not the same pair every batch).
    assert len(set(pairs)) >= 2
    assert len({gid for pair in pairs for gid in pair}) >= 4


def test_reweight_uses_scored_counts_not_planned_counts():
    # Planned sample had 10 agreed_S and 10 agreed_U, but only 2 agreed_S and 1 agreed_U were actually scored.
    # Population: 100 agreed_S (100/2 = 50 weight each), 20 agreed_U (20/1 = 20 weight each).
    manifest = {
        "sample_size": 80,
        "population_stratum_counts": {"agreed_S": 100, "agreed_U": 20},
        "sample_stratum_counts": {"agreed_S": 10, "agreed_U": 10},
        "batches": {
            "batch-01": {
                "items": {
                    "item-01": {"kind": "sample", "calibration_stratum": "agreed_S", "model_verdict": "S"},
                    "item-02": {"kind": "sample", "calibration_stratum": "agreed_S", "model_verdict": "S"},
                    "item-03": {"kind": "sample", "calibration_stratum": "agreed_U", "model_verdict": "U"},
                }
            }
        },
    }
    payload = [
        {
            "batch_id": "batch-01",
            "results": [
                {"token": "item-01", "verdict": "S", "useful": "Yes"},
                {"token": "item-02", "verdict": "U", "useful": "No"},  # FN with weight 50
                {"token": "item-03", "verdict": "U", "useful": "No"},  # TP with weight 20
            ],
        }
    ]
    report = hb.score_results(manifest, payload)
    assert report["scored_stratum_counts"] == {"agreed_S": 2, "agreed_U": 1}
    rw = report["reweighted_vs_human"]
    assert rw["effective_weight_total"] == pytest.approx(120.0)
    assert rw["precision"] == pytest.approx(1.0)
    assert rw["recall"] == pytest.approx(20.0 / 70.0)


def test_score_rejects_repeated_batch_id(tmp_path: Path):
    packets, answers = _make_synthetic_dataset(80)
    manifest = hb.build_batches(answers, tmp_path / "dup", packets=packets, size=80, batch_size=10, seed="dup")
    b1 = manifest["batches"]["batch-01"]
    payload = {
        "batch_id": "batch-01",
        "results": [
            {
                "token": tok,
                "verdict": meta["expected_verdict"] if meta["kind"] == "gold" else meta["model_verdict"],
                "issues": ["other"],
                "useful": "Yes",
            }
            for tok, meta in b1["items"].items()
        ],
    }
    with pytest.raises(ValueError, match="Duplicate batch_id"):
        hb.score_results(manifest, [payload] * 8)


def test_trial2_sheet_draw_blinding_and_score(tmp_path: Path):
    rows = hb.load_trial2_rows(hb.DEFAULT_TRIAL2_DIR)
    assert len(rows) == 260

    out_dir = tmp_path / "sheet"
    key = hb.build_trial2_sheet(rows, out_dir, size=80, max_disagreed=30, seed="test-t2-seed")
    assert key["sample_size"] == 80
    assert key["sample_stratum_counts"] == {"agreed_S": 25, "agreed_U": 25, "disagreed": 30}
    assert len(key["items"]) == 80

    html = (out_dir / "sheet.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "Rubric v2" in html
    assert "r1_label" not in html and "r2_label" not in html
    assert "model_disagreed" not in html and "gemini-3.5-flash" not in html and "gpt-oss" not in html
    assert "Download JSON" in html and "Copy JSON" in html
    items = _extract_embedded_json(html, "ITEMS")
    key_hash = _extract_embedded_json(html, "KEY_HASH")
    import hashlib
    expected_hash = hashlib.sha256((out_dir / "key.json").read_bytes()).hexdigest()
    assert key_hash == expected_hash
    assert "key_hash:KEY_HASH" in html
    assert len(items) == 80
    for it in items:
        assert set(it.keys()) == {"row_id", "card", "narrative"}
        assert "arm" not in it and "blind" not in it and "signals" not in it["card"]

    # Score full 80 matching agreed labels / r1 on disagreements.
    results = [
        {
            "row_id": rid,
            "label": meta["r1_label"],
            "issues": ["other"] if meta["r1_label"] == "U" else [],
            "useful": "Yes" if meta["r1_useful"] else "No",
        }
        for rid, meta in sorted(key["items"].items())
    ]
    with pytest.raises(ValueError, match="key_hash mismatch"):
        hb.score_trial2_sheet(key, {"results": results})
    with pytest.raises(ValueError, match="key_hash mismatch"):
        hb.score_trial2_sheet(key, {"key_hash": "0" * 64, "results": results})

    report = hb.score_trial2_sheet(key, {"key_hash": key_hash, "results": results})
    assert report["n_scored"] == 80
    assert report["agreed_class_agreement"]["U"]["value"] == 1.0
    assert report["agreed_class_agreement"]["U"]["lo"] is not None
    assert report["agreed_class_agreement"]["non_U_from_S"]["value"] == 1.0
    assert report["agreed_class_agreement"]["non_U_from_S"]["lo"] is not None
    assert report["per_reviewer"]["r1"]["exact_3way"]["value"] == 1.0
    assert report["per_reviewer"]["r2"]["reweighted_vs_human"]["precision"] is not None
    assert report["reporting_status"] == "meets_human_calibration_threshold"

    # Partial submission reports insufficient_data.
    partial = hb.score_trial2_sheet(key, {"key_hash": key_hash, "results": results[:40]})
    assert partial["reporting_status"] == "insufficient_data"

    # Duplicate row_id is rejected.
    with pytest.raises(ValueError, match="Duplicate row_id"):
        hb.score_trial2_sheet(key, {"key_hash": key_hash, "results": [results[0], results[0]]})
