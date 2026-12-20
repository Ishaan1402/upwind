"""Unit tests for the behavior lock's comparison and normalization (the full snapshot runs outside pytest)."""

import datetime as dt

from backend.bench import behavior


def _lock(items, values=None):
    return {"sections": {"s": {"digest": behavior.digest(items), "items": items, "values": values or {}}}}


def test_identical_locks_have_no_differences():
    lock = _lock({"a": "1", "b": "2"})
    assert behavior.compare(lock, lock, []) == ([], [])


def test_allow_removed_only_excuses_removals():
    old = _lock({"keep": "1", "gone": "2", "edit": "3"})
    new = _lock({"keep": "1", "edit": "4", "new": "5"})
    blocking, allowed = behavior.compare(old, new, ["s/*"])
    assert allowed == ["s / gone: removed"]
    assert sorted(blocking) == ["s / edit: changed", "s / new: added"]


def test_unlisted_removal_blocks():
    blocking, allowed = behavior.compare(_lock({"x": "1"}), _lock({}), ["other/*"])
    assert blocking == ["s / x: removed"] and allowed == []


def test_mode_suffix_matches_bare_section_name():
    old = {"sections": {"files[blank]": {"digest": "a", "items": {"p/q.json": "1"}, "values": {}}}}
    new = {"sections": {"files[blank]": {"digest": "b", "items": {}, "values": {}}}}
    _, allowed = behavior.compare(old, new, ["files/p/*"])
    assert allowed == ["files[blank] / p/q.json: removed"]


def test_changed_item_shows_before_and_after():
    old = _lock({"x": "1"}, {"x": "old text"})
    new = _lock({"x": "2"}, {"x": "new text"})
    blocking, _ = behavior.compare(old, new, ["s/*"])
    assert "before: \"old text\"" in blocking[0] and "after:  \"new text\"" in blocking[0]


def test_normalizer_strips_timings_today_and_paths():
    norm = behavior.Normalizer(tmp="/tmp/xyz")
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    out = norm({"total_ms": 12.3, "duration_ms": 1, "ms": 4, "as_of": "x", "aqi": 132,
                "note": f"made {today}T10:11:12.5+00:00 in /tmp/xyz/a", "old": "2020-01-02T03:04:05"})
    assert out["total_ms"] == out["duration_ms"] == out["ms"] == out["as_of"] == "<volatile>"
    assert out["aqi"] == 132
    assert out["note"] == "made <now> in <tmp>/a"
    assert out["old"] == "2020-01-02T03:04:05"


def test_sse_events_parse_json_data():
    text = 'event: tool_start\ndata: {"step": "x", "ms": 3}\n\nevent: token\ndata: hello\n\n'
    assert behavior.sse_events(text) == [["tool_start", {"step": "x", "ms": 3}], ["token", "hello"]]


def test_fake_reply_is_fixed_per_prompt():
    reviewer = "REVIEWER PROMPT"
    judge = {"response_format": {"type": "json_object"}, "messages": [{"role": "system", "content": "other"}]}
    review = {"response_format": {"type": "json_object"}, "messages": [{"role": "system", "content": reviewer}]}
    writer = {"messages": [{"role": "user", "content": "evidence"}]}
    assert '"verdict": "pass"' in behavior._fake_reply(judge, reviewer)
    assert '"label": "S"' in behavior._fake_reply(review, reviewer)
    assert behavior._fake_reply(writer, reviewer) == behavior._fake_reply(writer, reviewer)


def test_import_closure_covers_app_and_workflow_entry_points():
    closure = behavior.import_closure()
    for mod in ("backend.main", "backend.routers.why", "backend.llm", "backend.llm_judge",
                "backend.release_eval", "backend.bench.weekly", "backend.bench.confirm",
                "backend.evidence_run"):  # run by scripts/publish_evidence.sh, not a workflow line
        assert mod in closure


def test_packet_and_draft_sources_find_frozen_trials():
    packets = behavior.packet_sources()
    sources = {src for src, _, _ in packets}
    assert {"confirmation-2", "trial-20261218", "live-20261218.jsonl.gz"} <= sources
    drafts = behavior.draft_sources({(s, c): p for s, c, p in packets})
    trial2 = [d for d in drafts if d[0] == "confirmation-2"]
    assert len(trial2) == 520  # 260 drafts, raw and served text each


def test_api_surface_records_constants_and_signatures():
    from backend.bench.weekly import WEEKLY_CAP_USD

    surface = behavior.api_surface("backend.bench.weekly")
    assert surface["const WEEKLY_CAP_USD"] == repr(WEEKLY_CAP_USD)
    assert surface["def compare_weekly"].startswith("current_verdicts")


def test_documented_glob_shape_matches_removed_pytest_and_cli_items():
    old = {"sections": {
        "pytest": {"digest": "a", "items": {"test tests/test_accuracy_aqs.py::test_x": "1", "all passed": "t"}, "values": {}},
        "cli_help[blank]": {"digest": "b", "items": {"backend.eval.accuracy": "2", "backend.bench": "3"}, "values": {}},
    }}
    new = {"sections": {
        "pytest": {"digest": "c", "items": {"all passed": "t"}, "values": {}},
        "cli_help[blank]": {"digest": "d", "items": {"backend.bench": "4"}, "values": {}},
    }}
    blocking, allowed = behavior.compare(old, new, ["pytest/test tests/test_accuracy_*", "cli_help/backend.eval.accuracy*"])
    assert len(allowed) == 2
    assert blocking == ["cli_help[blank] / backend.bench: changed"]  # a changed item fails under any glob
    blocking, _ = behavior.compare(old, new, ["*"])
    assert blocking == ["cli_help[blank] / backend.bench: changed"]


def test_pattern_without_wildcards_is_a_prefix_for_removals_only():
    old = _lock({"test tests/test_accuracy_aqs.py::a": "1", "test tests/test_tune.py::b": "2", "keep": "3"})
    new = _lock({"keep": "4"})
    blocking, allowed = behavior.compare(old, new, ["s/test tests/test_accuracy_", "s/test tests/test_tune.py::"])
    assert len(allowed) == 2
    assert blocking == ["s / keep: changed"]
    blocking, _ = behavior.compare(old, new, ["s/"])  # even a prefix of everything never excuses a change
    assert blocking == ["s / keep: changed"]
