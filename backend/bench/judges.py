"""Verifier arms. ``rules`` is offline; the others call a hosted judge model."""

import asyncio
import hashlib
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List

from backend.bench import facts
from backend.bench.cases import append_jsonl, read_jsonl

# name -> (base url, key env var, model)
ARMS = {
    "groq-gpt-oss-120b": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "groq-gpt-oss-20b": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-20b"),
    "groq-qwen3.8-27b": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "qwen/qwen3.8-27b"),
    "deepseek-v4-flash": ("https://api.deepseek.com", "DEEPSEEK_API_KEY", "deepseek-v4-flash"),
}


def prompt_version() -> str:
    from backend.llm_judge import JUDGE_SYSTEM_PROMPT

    return hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode()).hexdigest()[:12]


def rules_verdict(text: str, packet: Dict[str, Any]) -> Dict[str, Any]:
    found = facts.check(text, packet)
    return {"grounded": not found, "findings": found}


@contextmanager
def _arm(name: str):
    import backend.llm_judge as lj

    base, key_env, model = ARMS[name]
    saved = (lj.JUDGE_BASE_URL, lj.GROQ_API_KEY, lj.DEFAULT_JUDGE_MODEL, lj.FALLBACK_JUDGE_MODEL)
    lj.JUDGE_BASE_URL, lj.GROQ_API_KEY = base, os.getenv(key_env, "")
    lj.DEFAULT_JUDGE_MODEL, lj.FALLBACK_JUDGE_MODEL = model, ""
    try:
        yield lj
    finally:
        lj.JUDGE_BASE_URL, lj.GROQ_API_KEY, lj.DEFAULT_JUDGE_MODEL, lj.FALLBACK_JUDGE_MODEL = saved


async def run_judge(arm: str, items: List[Dict[str, Any]], packets: Dict[str, Dict[str, Any]], out,
                    token_budget: int = 150_000, pause_s: float = 2.0, repeat: bool = False) -> Dict[str, int]:
    """Judge items not yet in ``out`` for this arm and prompt. Resumable; stops at the budget
    or a daily quota. A quota error is retried once, a judgment is never rerolled."""
    version = prompt_version()
    done = {(r["item"], r.get("run", 0)) for r in read_jsonl(out) if r["arm"] == arm and r["prompt"] == version}
    run = 1 if repeat else 0
    todo = [it for it in items if (it["id"], run) not in done]
    used = judged = unavailable = 0
    with _arm(arm) as lj:
        for it in todo:
            if used >= token_budget:
                break
            started = time.monotonic()
            v = await lj.judge_narrative(packets[it["case"]], it["text"])
            if v.verdict == "unknown" and "429" in v.reasoning:
                await asyncio.sleep(65)
                v = await lj.judge_narrative(packets[it["case"]], it["text"])
            used += v.judge_input_tokens + v.judge_output_tokens
            ok = v.verdict in ("pass", "fail") and type(v.grounded) is bool
            judged += ok
            unavailable += not ok
            append_jsonl(out, {
                "item": it["id"], "arm": arm, "prompt": version, "run": run,
                "model": v.judge_model, "grounded": v.grounded if ok else None, "verdict": v.verdict,
                "hallucinations": v.hallucinations, "reasoning": v.reasoning[:300],
                "tokens": v.judge_input_tokens + v.judge_output_tokens,
                "ms": round(1000 * (time.monotonic() - started)),
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            print(f"{arm} {judged + unavailable}/{len(todo)} tokens={used} grounded={v.grounded}", flush=True)
            if not ok and "429" in v.reasoning:
                break
            await asyncio.sleep(pause_s)
    return {"judged": judged, "unavailable": unavailable, "tokens": used, "remaining": len(todo) - judged - unavailable}
