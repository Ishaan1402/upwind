"""Live, fail-closed candidate evaluation. No customer records or production DB."""

import asyncio
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.engine.score import score_hypotheses
from backend.eval_corpus import CORPUS
from backend.llm import StreamMeta, generate_narrative_briefing_stream
from backend.llm_judge import DEFAULT_JUDGE_MODEL, judge_narrative

SCENARIOS = {
    "wildfire_smoke",
    "ozone_episode",
    "windblown_dust",
    "winter_stagnation",
    "urban_pm",
    "good_aqi",
    "openaq_conflict",
    "hms_smoke_without_firms",
    "wfigs_incident_only",
    "rural_unexplained_pm",
}
KINDS = {"attribution", "neighbors", "scope", "trend", "value", "map"}
# Calibrated 2026-12-19 on the checked judge (gpt-oss-120b + backend/bench/reviewer.txt), 3 runs saved in
# backend/bench/data/release-calibration.json.gz. The writer's answers to these 10 scenarios were judged unsupported
# 8 of 30 times (26.7%). At that rate a healthy writer gets >= 5 of 10 grounded 97% of the time; 9 of 10
# would fail a healthy writer 79% of the time. With only 10 answers the bar is weak: it blocks reliably
# (>= 85%) only when 70% or more of answers are unsupported, so the weekly paired eval is the regression check.
MIN_GROUNDED = 5
# Pairs the judge got right on both sides in all 3 calibration runs. trend's clean answer came back once as
# {"final": "<review as a string>"}; parse_review now reads that shape and gives the right label (S).
# scope passed its planted error in run 1, so it is reported but does not block.
BLOCKING_KINDS = frozenset({"attribution", "map", "neighbors", "trend", "value"})
REPORT_ONLY_KINDS = KINDS - BLOCKING_KINDS
MIN_PAIRS = len(BLOCKING_KINDS)


def select_pairs(day):
    """One paired challenge per error type per UTC day, full rotation in six days."""
    cases = json.loads(Path(__file__).with_name("release_pairs.json").read_text())
    if len(cases) != 72 or len({r["id"] for r in cases}) != 72:
        raise ValueError("expected 72 unique challenges")
    groups = {}
    for r in cases:
        key = r["facts"]["site"]
        fingerprint = hashlib.sha256(
            (json.dumps(r["facts"], sort_keys=True) + r["text"]).encode()
        ).hexdigest()[:16]
        if r["id"] != fingerprint:
            raise ValueError("modified challenge")
        groups.setdefault(key, []).append(r)
    chosen = []
    if len(groups) != 36:
        raise ValueError("expected 36 sites")
    for kind in sorted(KINDS):
        pairs = [
            rows for site, rows in sorted(groups.items()) if rows[0]["kind"] == kind
        ]
        if len(pairs) != 6:
            raise ValueError("unbalanced challenges")
        for rows in pairs:
            if (
                len(rows) != 2
                or rows[0]["facts"] != rows[1]["facts"]
                or rows[1]["kind"] != kind
                or {r["expected"] for r in rows} != {"pass", "fail"}
            ):
                raise ValueError("invalid pair")
        chosen.extend(pairs[day % 6])
    return chosen


def evaluate(rows, challenges, selection):
    reasons = []

    def judged(item):
        v = item["verdict"]
        return (
            type(v.get("grounded")) is bool
            and v.get("verdict") in ("pass", "fail")
            and bool(v.get("judge_model"))
        )

    if len(rows) != 10 or {r["scenario"] for r in rows} != SCENARIOS:
        reasons.append("incomplete or duplicate scenario set")
    if any(r["fallback"] or not r["narrative"].strip() or not judged(r) for r in rows):
        reasons.append("empty, fallback or unjudged generation")
    grounded = sum(r["verdict"].get("grounded") is True for r in rows)
    if grounded < MIN_GROUNDED:
        reasons.append(f"fewer than {MIN_GROUNDED} grounded generations")
    judges = {r["verdict"].get("judge_model") for r in [*rows, *challenges]}
    if judges != {DEFAULT_JUDGE_MODEL}:
        reasons.append("unexpected or mixed release judge")
    results = {r["id"]: r for r in challenges}
    if (
        len(challenges) != 12
        or set(results) != {r["id"] for r in selection}
        or not all(map(judged, challenges))
    ):
        reasons.append("incomplete or unjudged controls")
    correct = {kind: True for kind in KINDS}
    for row in selection:
        answer = results.get(row["id"], {}).get("verdict", {})
        if answer.get("grounded") is not (row["expected"] == "pass"):
            correct[row["kind"]] = False
    blocking_correct = sum(correct[kind] for kind in BLOCKING_KINDS)
    if blocking_correct < MIN_PAIRS:
        wrong = sorted(kind for kind in BLOCKING_KINDS if not correct[kind])
        reasons.append("blocking control pair judged wrong: " + ", ".join(wrong))
    return {
        "passed": not reasons,
        "errors": reasons,
        "grounded": grounded,
        "pairs_correct": sum(correct.values()),
        "blocking_pairs_correct": blocking_correct,
        "pair_results": correct,
        "report_only_pairs": sorted(REPORT_ONLY_KINDS),
        "overall_passes": sum(r["verdict"].get("verdict") == "pass" for r in rows),
    }


# The gate used to pause 20-62 s after every judge call for the old Groq account's 1,000 output
# tokens/minute quota. OpenRouter has no such limit, so calls now run side by side and only a
# rate-limit reply (429) waits, briefly, before asking again.
CONCURRENCY = int(os.getenv("RELEASE_CONCURRENCY", "6"))
QUOTA_BACKOFF_S = (2, 5, 10)


async def _rate_aware_judge(payload, text):
    """Retry only a transport quota failure. Never reroll a judgment."""
    verdict = await judge_narrative(payload, text, checked=True)
    for wait in QUOTA_BACKOFF_S:
        if not (verdict.verdict == "unknown" and "429" in verdict.reasoning):
            break
        await asyncio.sleep(wait)
        verdict = await judge_narrative(payload, text, checked=True)
    return verdict


def _judge_record(verdict):
    """The verdict plus what is needed to read a failure and price the run afterwards."""
    return {
        **verdict.to_dict(),
        "judge_tokens": [verdict.judge_input_tokens, verdict.judge_output_tokens],
        "format_retries": verdict.format_retries,
        "raw_reply": verdict.raw_reply,
        "rejected_replies": verdict.rejected_replies,
    }


def fixed_pairs():
    # Anchor once to the last deployed suite. Do not reselect on the wall clock.
    return select_pairs(datetime(2026, 12, 17).toordinal())


async def _generate_with_retry(loc, obs, signals, hypotheses, questions, *, pause_s=2.0):
    """Retry generation once on a provider error/fallback before counting it as failed."""
    text, meta, writer_ms = "", StreamMeta(), 0
    for attempt in range(2):
        meta = StreamMeta()
        started = time.perf_counter()
        text = "".join(
            [
                chunk
                async for chunk in generate_narrative_briefing_stream(
                    loc, obs, signals, hypotheses, questions, stream_meta=meta
                )
            ]
        )
        writer_ms = round((time.perf_counter() - started) * 1000)
        if not meta.fell_back and text.strip():
            return text, meta, writer_ms
        if attempt == 0 and pause_s > 0:
            await asyncio.sleep(pause_s)
    return text, meta, writer_ms


async def run():
    day = datetime.now(timezone.utc).date()
    selection = fixed_pairs()
    limit = asyncio.Semaphore(max(1, CONCURRENCY))

    async def answer(case):
        loc, obs, signals = case["location"], case["observation"], case["signals"]
        hypotheses, questions = score_hypotheses(obs, signals)
        async with limit:
            text, meta, writer_ms = await _generate_with_retry(loc, obs, signals, hypotheses, questions)
        payload = {
            "location": loc,
            "observation": obs,
            "signals": signals,
            "hypotheses": hypotheses,
            "open_questions": questions,
        }
        async with limit:
            verdict = await _rate_aware_judge(payload, text)
        return {
            "scenario": case["name"],
            "writer_ms": writer_ms,
            "evidence": payload,
            "narrative": text,
            "fallback": meta.fell_back,
            "top_hypothesis": hypotheses[0]["id"] if hypotheses else "unknown",
            "writer_tokens": [meta.input_tokens, meta.output_tokens],
            "verdict": _judge_record(verdict),
        }

    async def control(c):
        async with limit:
            result = await _rate_aware_judge({"signals": c["facts"]}, c["text"])
        return {"id": c["id"], "kind": c["kind"], "expected": c["expected"], "verdict": _judge_record(result)}

    # gather keeps input order, so the outputs read the same whatever finishes first.
    rows, controls = await asyncio.gather(
        asyncio.gather(*(answer(case) for case in CORPUS)),
        asyncio.gather(*(control(c) for c in selection)),
    )
    rows, controls = list(rows), list(controls)
    Path("corpus.json").write_text(json.dumps(rows, indent=2))
    Path("controls.json").write_text(json.dumps(controls, indent=2))
    summary = evaluate(rows, controls, selection)
    summary.update(
        judge=DEFAULT_JUDGE_MODEL, sha=os.getenv("GITHUB_SHA"), day=day.isoformat()
    )
    Path("quality.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            print(
                f"## Grounding gate {'PASS' if summary['passed'] else 'FAIL'}\n"
                f"{summary['grounded']}/10 grounded (need {MIN_GROUNDED}) · "
                f"{summary['blocking_pairs_correct']}/{MIN_PAIRS} blocking pairs correct "
                f"({summary['pairs_correct']}/6 incl. report-only) · "
                f"{summary['overall_passes']}/10 overall verdict passes (diagnostic)\n"
                + "\n".join(summary["errors"]),
                file=f,
            )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run()))
