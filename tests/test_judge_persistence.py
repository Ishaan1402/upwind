"""Judge outcomes describe the served text. Replacements only affect future requests."""

import asyncio
import json
import sqlite3
from unittest.mock import AsyncMock

import pytest

from backend import db, metrics
from backend.llm_judge import JudgeResult
from backend.routers import why


@pytest.mark.parametrize(
    "verdict,newer", [("pass", False), ("fail", False), ("fail", True)]
)
def test_judge_cannot_replace_a_different_answer(tmp_path, monkeypatch, verdict, newer):
    path = str(tmp_path / "metrics.db")
    db.init_db(path)
    monkeypatch.setattr(db, "DB_PATH", path)
    update = metrics.update_why_verdict
    monkeypatch.setattr(
        why, "update_why_verdict", lambda *a, **kw: update(*a, **kw, db_path=path)
    )
    judge = AsyncMock(return_value=JudgeResult(verdict))
    monkeypatch.setattr(why, "judge_narrative", judge)
    monkeypatch.setattr(why, "generate_fallback_narrative", lambda *args: "fallback")
    evidence = dict(
        location={}, observation={}, signals=[], hypotheses=[], open_questions=[]
    )
    db.set_cached_narrative("k", "new" if newer else "original", evidence)
    event = metrics.record_why(
        "/api/why/stream", completion_ms=450, first_text_ms=123, db_path=path
    )
    asyncio.run(why._async_judge_streamed_narrative(evidence, "original", "k", event))
    judge.assert_awaited_once()
    replaced = verdict == "fail" and not newer
    expected = "new" if newer else ("fallback" if replaced else "original")
    assert db.get_cached_narrative("k", with_origin=True) == (expected, replaced)
    with sqlite3.connect(path) as conn:
        saved = conn.execute(
            "SELECT judge_verdict_json FROM narrative_cache"
        ).fetchone()[0]
        assert (json.loads(saved)["verdict"] if saved else None) == (
            None if newer else verdict
        )
        assert conn.execute(
            "SELECT judge_verdict, cache_replaced, fallback_used FROM why_events"
        ).fetchone() == (verdict, replaced, 0)
    metrics.record_why(
        "/api/why/stream",
        cache_hit=True,
        fallback_used=replaced,
        first_text_ms=10,
        completion_ms=15,
        db_path=path,
    )
    metrics.record_why("/api/why/stream", total_ms=99999, db_path=path)
    stats = metrics.report(30, path)["delivery"]["endpoints"]["/api/why/stream"]
    assert stats["completed"] == 2 and stats["completion_p95_ms"] == 450
    assert stats["first_text_p95_ms"] == 123
    assert (
        stats["posthoc_cache_replacements"]
        == stats["cached_fallback_served"]
        == int(replaced)
    )
    assert stats["fallback_rate"] == (0.5 if replaced else 0)
