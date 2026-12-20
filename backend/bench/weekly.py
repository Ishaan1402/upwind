"""Weekly 30-answer benchmark comparison against the previous week's archived run.

    python -m backend.bench.weekly compare \
        --current weekly-verdicts.jsonl \
        --drafts drafts.jsonl \
        --previous prev-verdicts.jsonl \
        --out weekly-summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend.bench.cases import append_jsonl, load_cases, read_jsonl
from backend.bench.confirm import parse_review
from backend.bench.stats import mcnemar, rate
from backend.llm import text_evidence

SAMPLE_SIZE = 30
WEEKLY_CAP_USD = 0.07
WRITER_MODEL = "deepseek-v4-flash"
WRITER_MAX_TOKENS = 280
REVIEWER_PROMPT_PATH = Path(__file__).with_name("reviewer.txt")
GRADER_BASE_URL = "https://openrouter.ai/api/v1"
GRADER_MODEL = "openai/gpt-oss-120b"
GRADER_MAX_TOKENS = 3000
GRADER_EXTRA_BODY = {"reasoning": {"effort": "medium", "exclude": True}}

# Conservative peak USD per 1M tokens (input, output).
PRICES_PER_M: Dict[str, Tuple[float, float]] = {
    WRITER_MODEL: (0.30, 1.20),
    GRADER_MODEL: (0.15, 0.60),
}


def estimate_cost(model: str, tokens_in: float, tokens_out: float) -> float:
    rate_in, rate_out = PRICES_PER_M[model]
    return (tokens_in * rate_in + tokens_out * rate_out) / 1_000_000.0


def max_call_cost(model: str, text: str, max_tokens: int) -> float:
    """Worst-case per-call cost (~3 chars/token input + full max_tokens output)."""
    return estimate_cost(model, len(text) / 3.0 + 250.0, max_tokens)


class SpendGuard:
    """Shared async USD cap across rewrites and grading.

    Stops starting new calls once spent >= cap - concurrency * per_call_cost.
    Failed calls are charged at full max_tokens worst-case cost.
    """

    def __init__(self, cap_usd: float, concurrency: int):
        self.cap_usd = cap_usd
        self.concurrency = max(1, concurrency)
        self.spent_usd = 0.0
        self._lock = asyncio.Lock()

    async def can_start(self, per_call_cost: float) -> bool:
        async with self._lock:
            return self.spent_usd < (self.cap_usd - self.concurrency * per_call_cost)

    async def record(self, amount_usd: float) -> float:
        async with self._lock:
            self.spent_usd += amount_usd
            return self.spent_usd


async def _call_openrouter_grader(
    prompt: str,
    user_content: str,
    api_key: str,
) -> Tuple[str, int, int]:
    from openai import AsyncOpenAI

    async with AsyncOpenAI(
        base_url=GRADER_BASE_URL,
        api_key=api_key,
        timeout=90,
        max_retries=1,
    ) as client:
        resp = await client.chat.completions.create(
            model=GRADER_MODEL,
            temperature=0.0,
            max_tokens=GRADER_MAX_TOKENS,
            response_format={"type": "json_object"},
            extra_body=GRADER_EXTRA_BODY,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_content},
            ],
        )
    usage = getattr(resp, "usage", None)
    return (
        resp.choices[0].message.content or "",
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


async def grade_weekly(
    drafts: Sequence[Dict[str, Any]],
    packets: Dict[str, Dict[str, Any]],
    out_path: Path,
    *,
    concurrency: int = 1,
    cap_usd: float = WEEKLY_CAP_USD,
    guard: Optional[SpendGuard] = None,
    call_fn: Optional[Callable[[str, str, str], Any]] = None,
) -> Dict[str, Any]:
    """Grade weekly drafts using reviewer.txt, confirm.parse_review, and medium reasoning on OpenRouter."""
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if call_fn is None and not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing")
    caller = call_fn or _call_openrouter_grader
    prompt = REVIEWER_PROMPT_PATH.read_text(encoding="utf-8")
    spend = guard or SpendGuard(cap_usd=cap_usd, concurrency=concurrency)
    sem = asyncio.Semaphore(max(1, concurrency))
    stats: Dict[str, Any] = {"graded": 0, "errors": 0, "skipped_cap": 0}

    async def one(draft: Dict[str, Any]) -> None:
        async with sem:
            cid = str(draft["case"])
            packet = packets[cid]
            evidence = text_evidence(
                {k: packet[k] for k in ("location", "observation", "signals") if k in packet}
            )
            request = json.dumps(
                {"evidence": evidence, "answer": draft.get("served", draft.get("draft", ""))},
                ensure_ascii=False,
            )
            worst_cost = max_call_cost(GRADER_MODEL, prompt + request, GRADER_MAX_TOKENS)
            if not await spend.can_start(worst_cost):
                stats["skipped_cap"] += 1
                return
            record: Dict[str, Any] = {
                "case": cid,
                "model": GRADER_MODEL,
                "label": None,
                "issues": [],
                "useful": None,
                "error": None,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
            }
            try:
                raw, tin, tout = await caller(prompt, request, api_key)
                record["tokens_in"] = tin
                record["tokens_out"] = tout
                record.update(parse_review(raw))
                record["cost_usd"] = estimate_cost(GRADER_MODEL, tin, tout)
                stats["graded"] += 1
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
                # Charge failed calls at full max_tokens worst-case cost.
                record["cost_usd"] = worst_cost
                stats["errors"] += 1
            await spend.record(record["cost_usd"])
            append_jsonl(out_path, record)

    await asyncio.gather(*(one(d) for d in drafts))
    stats["spent_usd"] = round(spend.spent_usd, 6)
    return stats


async def run_weekly(
    cases: Sequence[Dict[str, Any]],
    drafts_path: Path,
    verdicts_path: Path,
    *,
    limit: int = SAMPLE_SIZE,
    concurrency: int = 1,
    cap_usd: float = WEEKLY_CAP_USD,
    write_fn: Optional[Callable[[Dict[str, Any]], Any]] = None,
    grade_fn: Optional[Callable[[str, str, str], Any]] = None,
) -> Dict[str, Any]:
    """Run DeepSeek rewrites + claim gate + OpenRouter grading under one shared weekly USD cap."""
    from backend.llm import (
        SYSTEM_PROMPT,
        StreamMeta,
        generate_fallback_narrative,
        generate_narrative_briefing_stream,
    )
    from backend.llm_judge import blocked_claims

    sample = list(cases)[:limit]
    spend = SpendGuard(cap_usd=cap_usd, concurrency=concurrency)
    drafts: List[Dict[str, Any]] = []
    write_stats: Dict[str, Any] = {"written": 0, "errors": 0, "skipped_cap": 0, "gated": 0}
    packets = {c["id"]: c["packet"] for c in sample}

    for c in sample:
        p = c["packet"]
        payload_text = SYSTEM_PROMPT + json.dumps(text_evidence(p), ensure_ascii=False)
        worst_cost = max_call_cost(WRITER_MODEL, payload_text, WRITER_MAX_TOKENS)
        if not await spend.can_start(worst_cost):
            write_stats["skipped_cap"] += 1
            continue
        text, fell_back, errored = "", False, False
        tokens_in, tokens_out = 0, 0
        try:
            if write_fn is not None:
                res = await write_fn(c)
                if len(res) == 4:
                    text, fell_back, tokens_in, tokens_out = res
                else:
                    text, fell_back = res
            else:
                meta = StreamMeta()
                chunks = [
                    ch
                    async for ch in generate_narrative_briefing_stream(
                        p["location"], p["observation"], p["signals"],
                        p["hypotheses"], p["open_questions"], stream_meta=meta,
                    )
                ]
                text = "".join(chunks)
                tokens_in = int(getattr(meta, "input_tokens", 0) or 0)
                tokens_out = int(getattr(meta, "output_tokens", 0) or 0)
                fell_back = bool(meta.fell_back or not text.strip())
        except Exception:
            fell_back = True
            errored = True
        if errored or fell_back or not (tokens_in or tokens_out):
            cost = worst_cost
        else:
            cost = estimate_cost(WRITER_MODEL, tokens_in, tokens_out)
        await spend.record(cost)
        gate = [] if fell_back else blocked_claims(p, text)
        if gate:
            write_stats["gated"] += 1
            served = generate_fallback_narrative(
                p["location"], p["observation"], p["signals"], p["hypotheses"], p["open_questions"]
            )
        else:
            served = text
        row = {
            "case": c["id"],
            "raw": text,
            "draft": served,
            "served": served,
            "gate": gate,
            "writer_fallback": fell_back,
            "fallback": bool(fell_back or gate),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": round(cost, 6),
        }
        append_jsonl(drafts_path, row)
        drafts.append(row)
        write_stats["errors" if errored else "written"] += 1

    grade_stats = await grade_weekly(
        drafts, packets, verdicts_path,
        concurrency=concurrency, cap_usd=cap_usd, guard=spend, call_fn=grade_fn,
    )
    return {"write": write_stats, "grade": grade_stats, "spent_usd": round(spend.spent_usd, 6), "cap_usd": cap_usd}


def _index_graded(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        cid = str(r.get("case") or r.get("item") or "")
        if not cid:
            continue
        if r.get("error") or r.get("label") not in ("S", "M", "U") or type(r.get("useful")) is not bool:
            continue
        out[cid] = r
    return out


def compare_weekly(
    current_verdicts: Sequence[Dict[str, Any]],
    drafts: Sequence[Dict[str, Any]],
    previous_verdicts: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    required_n: int = SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Compare current weekly 30-case sample against the previous week's same 30 cases.

    Requires all ``required_n`` cases graded with valid labels. When
    ``previous_verdicts`` is None/empty (first run), records a baseline and passes.
    """
    draft_map = {str(d["case"]): d for d in drafts if d.get("case")}
    cur = _index_graded(current_verdicts)
    if len(cur) < required_n:
        raise ValueError(f"Expected all {required_n} weekly answers graded, got {len(cur)}")

    case_ids = sorted(cur)[:required_n]
    n = len(case_ids)
    cur_u = sum(cur[c]["label"] == "U" for c in case_ids)
    cur_m = sum(cur[c]["label"] == "M" for c in case_ids)
    cur_useful = sum(bool(cur[c]["useful"]) for c in case_ids)
    cur_fb = sum(bool(draft_map.get(c, {}).get("fallback")) for c in case_ids)
    current_summary = {
        "n": n,
        "unsupported": rate(cur_u, n),
        "minor": rate(cur_m, n),
        "useful": rate(cur_useful, n),
        "fallback": rate(cur_fb, n),
    }

    if not previous_verdicts:
        return {
            "schema": 1,
            "status": "baseline_recorded",
            "regressed": False,
            "current": current_summary,
            "previous": None,
            "paired": None,
        }

    prev = _index_graded(previous_verdicts)
    shared = [c for c in case_ids if c in prev]
    if len(shared) < required_n:
        raise ValueError(
            f"Previous weekly archive only covers {len(shared)}/{required_n} of the same sample cases"
        )

    u_worse = sum(cur[c]["label"] == "U" and prev[c]["label"] != "U" for c in shared)
    u_better = sum(cur[c]["label"] != "U" and prev[c]["label"] == "U" for c in shared)
    u_p = mcnemar(u_worse, u_better)
    u_regressed = u_worse > u_better and u_p < 0.05

    useful_worse = sum((not cur[c]["useful"]) and prev[c]["useful"] for c in shared)
    useful_better = sum(cur[c]["useful"] and (not prev[c]["useful"]) for c in shared)
    useful_p = mcnemar(useful_worse, useful_better)
    useful_regressed = useful_worse > useful_better and useful_p < 0.05

    prev_u = sum(prev[c]["label"] == "U" for c in shared)
    prev_m = sum(prev[c]["label"] == "M" for c in shared)
    prev_useful = sum(bool(prev[c]["useful"]) for c in shared)

    regressed = bool(u_regressed or useful_regressed)
    return {
        "schema": 1,
        "status": "regressed" if regressed else "passed",
        "regressed": regressed,
        "current": current_summary,
        "previous": {
            "n": len(shared),
            "unsupported": rate(prev_u, len(shared)),
            "minor": rate(prev_m, len(shared)),
            "useful": rate(prev_useful, len(shared)),
        },
        "paired": {
            "unsupported": {"worse": u_worse, "better": u_better, "mcnemar_p": u_p, "regressed": u_regressed},
            "useful": {"worse": useful_worse, "better": useful_better, "mcnemar_p": useful_p, "regressed": useful_regressed},
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Rewrite and grade weekly 30-answer sample under one shared USD cap")
    p_run.add_argument("--cases", default=str(Path(__file__).with_name("data") / "live-20261218.jsonl.gz"))
    p_run.add_argument("--limit", type=int, default=SAMPLE_SIZE)
    p_run.add_argument("--concurrency", type=int, default=1)
    p_run.add_argument("--cap-usd", type=float, default=WEEKLY_CAP_USD)
    p_run.add_argument("--drafts", required=True)
    p_run.add_argument("--out", required=True)

    p_grade = sub.add_parser("grade", help="Grade weekly drafts using reviewer.txt and confirm.parse_review")
    p_grade.add_argument("--cases", default=str(Path(__file__).with_name("data") / "live-20261218.jsonl.gz"))
    p_grade.add_argument("--drafts", required=True, help="Drafts JSONL")
    p_grade.add_argument("--out", required=True, help="Output verdicts JSONL")
    p_grade.add_argument("--concurrency", type=int, default=1)
    p_grade.add_argument("--cap-usd", type=float, default=WEEKLY_CAP_USD)

    p_cmp = sub.add_parser("compare", help="Compare weekly 30-case verdicts against previous week")
    p_cmp.add_argument("--current", required=True, help="Current week verdicts JSONL")
    p_cmp.add_argument("--drafts", required=True, help="Current week drafts JSONL")
    p_cmp.add_argument("--previous", help="Previous week verdicts JSONL (required unless --allow-baseline)")
    p_cmp.add_argument("--allow-baseline", action="store_true", help="Allow recording a first-run baseline when --previous is absent")
    p_cmp.add_argument("--out", required=True, help="Output summary JSON")
    p_cmp.add_argument("--required", type=int, default=SAMPLE_SIZE)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        cases = load_cases(Path(args.cases))
        stats = asyncio.run(
            run_weekly(
                cases, Path(args.drafts), Path(args.out),
                limit=args.limit, concurrency=args.concurrency, cap_usd=args.cap_usd,
            )
        )
        print(json.dumps(stats))
        return 0 if stats["grade"]["errors"] == 0 and stats["grade"]["skipped_cap"] == 0 else 1
    if args.cmd == "grade":
        cases = {c["id"]: c["packet"] for c in load_cases(Path(args.cases))}
        drafts = read_jsonl(Path(args.drafts))
        stats = asyncio.run(
            grade_weekly(drafts, cases, Path(args.out), concurrency=args.concurrency, cap_usd=args.cap_usd)
        )
        print(json.dumps(stats))
        return 0 if stats["errors"] == 0 and stats["skipped_cap"] == 0 else 1
    current = read_jsonl(Path(args.current))
    drafts = read_jsonl(Path(args.drafts))
    prev_rows: Optional[List[Dict[str, Any]]] = None
    if args.previous and Path(args.previous).exists():
        prev_rows = read_jsonl(Path(args.previous))
    elif not args.allow_baseline:
        raise FileNotFoundError(
            f"Previous weekly verdicts not found at {args.previous!r}; pass --allow-baseline only for the first run"
        )
    summary = compare_weekly(current, drafts, prev_rows, required_n=args.required)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "n": summary["current"]["n"], "regressed": summary["regressed"]}))
    return 1 if summary["regressed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
