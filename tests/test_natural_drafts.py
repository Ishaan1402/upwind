from backend.bench.natural import report


def test_claim_gate_has_no_false_alarms_on_reviewed_drafts():
    result = report()
    for labels in ("first", "second"):
        gate = result["verifiers"]["claim gate"][labels]
        assert gate["fp"] == 0 and gate["tp"] >= 20, labels
