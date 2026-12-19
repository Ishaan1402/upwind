"""Public, aggregate-only observability. No locations, request bodies or live text."""

from collections import Counter
from datetime import datetime, timezone, timedelta
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from backend import db, metrics
from backend.engine.signals import TOOL_STEPS

router = APIRouter()
BASE = Path(__file__).parent / "evidence_assets"
ARCHIVE = Path(os.environ.get("UPWIND_EVIDENCE_DIR", Path.home() / "upwind-evidence"))
STREAM = "/api/why/stream"
CACHE = {}


def latency(values):
    samples = sorted(v for v in values if v is not None and v >= 0)
    n = len(samples)
    return dict(
        n=n,
        p50=round(statistics.median(samples)) if n else None,
        p95=round(samples[math.ceil(0.95 * n) - 1]) if n >= 200 else None,
    )


def cohort(conn, cutoff, endpoint):
    rows = conn.execute(
        """SELECT substr(ts,1,10) day, cache_hit, fallback_used, cache_replaced,
      first_text_ms, completion_ms, llm_generated, llm_input_tokens, llm_output_tokens,
      judge_verdict FROM why_events WHERE ts>=? AND endpoint=? AND completion_ms IS NOT NULL""",
        (cutoff, endpoint),
    ).fetchall()
    attempts = conn.execute(
        """SELECT count(*),sum(status>=400),sum(status=429) FROM request_events
      WHERE ts>=? AND endpoint=? AND method='GET'""",
        (cutoff, endpoint),
    ).fetchone()
    feeds = []
    for s in conn.execute(
        """SELECT step,count(*) n,sum(status='warning') unavailable,
         sum(status='absent') empty FROM signal_events WHERE ts>=? AND endpoint=? GROUP BY step""",
        (cutoff, endpoint),
    ):
        if s["step"] in TOOL_STEPS and s["step"] != "score_hypotheses":
            feeds.append(dict(s))
    latency_for = lambda items: latency(r["completion_ms"] for r in items)
    generated = [
        r
        for r in rows
        if r["llm_generated"] and not r["cache_hit"] and not r["fallback_used"]
    ]
    judged = Counter(r["judge_verdict"] for r in generated)
    priced = [r for r in generated if r["llm_input_tokens"] and r["llm_output_tokens"]]
    cost = sum(
        metrics._token_cost(
            r["llm_input_tokens"],
            r["llm_output_tokens"],
            metrics.LLM_INPUT_PRICE_PER_1M,
            metrics.LLM_OUTPUT_PRICE_PER_1M,
        )
        for r in priced
    )
    days = sorted(
        {r["day"] for r in rows if re.fullmatch(r"\d{4}-\d\d-\d\d", r["day"])}
    )
    daily = []
    for day in days:
        batch = [r for r in rows if r["day"] == day]
        daily.append(
            dict(
                day=day,
                n=len(batch),
                p50=latency_for(batch)["p50"],
                fallback=sum(r["fallback_used"] for r in batch),
            )
        )
    return dict(
        requests=attempts[0],
        http_errors=attempts[1] or 0,
        limited=attempts[2] or 0,
        completed=len(rows),
        first=latency(r["first_text_ms"] for r in rows),
        complete=latency_for(rows),
        cached=latency_for(r for r in rows if r["cache_hit"]),
        uncached=latency_for(r for r in rows if not r["cache_hit"]),
        fallback=sum(r["fallback_used"] for r in rows),
        replaced=sum(bool(r["cache_replaced"]) for r in rows),
        generated=len(generated),
        judged=judged["pass"] + judged["fail"],
        flagged=judged["fail"],
        priced=len(priced),
        writer_usd=round(cost / len(priced), 7) if priced else None,
        daily=daily,
        feeds=sorted(feeds, key=lambda item: -item["unavailable"]),
    )


def history():
    records = {}
    for root in (BASE / "history", ARCHIVE):
        paths = sorted(
            (p for p in root.glob("*.json") if re.fullmatch(r"\d+-\d+.json", p.name)),
            reverse=True,
        )
        for path in paths[:75]:
            try:
                record = json.loads(path.read_text())
                if record["schema"] != 1 or record["key"] + ".json" != path.name:
                    continue
                records[path.name] = record
            except (ValueError, TypeError, KeyError, OSError):
                continue
    return sorted(records.values(), key=lambda item: item["at"], reverse=True)


def snapshot(days):
    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=days)).isoformat(timespec="seconds")
    with db._conn() as conn:
        conn.row_factory = sqlite3.Row
        result = {
            name: cohort(conn, cutoff, endpoint)
            for name, endpoint in (
                ("traffic", STREAM),
                ("probes", "synthetic:" + STREAM),
            )
        }
    from backend.main import _release

    trial2_path = BASE.parent / "bench" / "data" / "confirmation-2" / "results.json"
    try:
        trial2 = json.loads(trial2_path.read_text()) if trial2_path.exists() else None
    except (ValueError, OSError):
        trial2 = None
    return dict(
        schema=1,
        as_of=now.isoformat(),
        days=days,
        revision=_release,
        **result,
        runs=[{k: v for k, v in run.items() if k != "cases"} for run in history()[:60]],
        trial2=trial2,
        trial=json.loads((BASE / "trial.json").read_text()),
        study=json.loads((BASE / "benchmark.json").read_text()),
    )


@router.get("/evidence", include_in_schema=False)
@router.get("/evidence/", include_in_schema=False)
def page():
    return FileResponse(
        BASE / "index.html",
        headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/api/evidence")
def dashboard(days: int = 7):
    if days not in (1, 7, 30, 90):
        raise HTTPException(400, "Choose 1, 7, 30 or 90 days")
    now = time.monotonic()
    if days not in CACHE or now - CACHE[days][0] > 45:
        try:
            CACHE[days] = (now, snapshot(days))
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "Evidence temporarily unavailable") from exc
    return JSONResponse(CACHE[days][1], headers={"Cache-Control": "no-store"})


@router.get("/api/evidence/run/{key}")
def inspect_run(key: str):
    if re.fullmatch(r"\d+-\d+", key):
        for record in history():
            if record["key"] == key:
                return record
    raise HTTPException(404, "Unknown evaluation")
