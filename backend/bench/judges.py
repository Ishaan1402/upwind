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
# Longer claim lists than the Groq models: 2,048 tokens cut the JSON off.
MAX_TOKENS = {"deepseek-v4-flash": 6000}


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
    saved_tokens = os.environ.get("JUDGE_MAX_TOKENS")
    if name in MAX_TOKENS:
        os.environ["JUDGE_MAX_TOKENS"] = str(MAX_TOKENS[name])
    try:
        yield lj
    finally:
        if saved_tokens is None:
            os.environ.pop("JUDGE_MAX_TOKENS", None)
        else:
            os.environ["JUDGE_MAX_TOKENS"] = saved_tokens
        lj.JUDGE_BASE_URL, lj.GROQ_API_KEY, lj.DEFAULT_JUDGE_MODEL, lj.FALLBACK_JUDGE_MODEL = saved


async def run_judge(arm: str, items: List[Dict[str, Any]], packets: Dict[str, Dict[str, Any]], out,
                    token_budget: int = 150_000, pause_s: float = 2.0, repeat: bool = False,
                    concurrency: int = 1, recover: bool = False) -> Dict[str, int]:
    """Judge items not yet in ``out`` for this arm and prompt. Resumable; stops at the budget
    or a daily quota. A quota error is retried once, a judgment is never rerolled."""
    version = prompt_version()
    done = {(r["item"], r.get("run", 0)) for r in read_jsonl(out) if r["arm"] == arm and r["prompt"] == version}
    run = 1 if repeat else 0
    queue = [it for it in items if (it["id"], run) not in done]
    total = len(queue)
    state = {"used": 0, "judged": 0, "unavailable": 0, "stop": False}

    async def judge_one(lj, it):
        packet = it.get("packet") or packets[it["case"]]
        started = time.monotonic()
        failures = []
        while True:
            v = await lj.judge_narrative(packet, it["text"])
            if v.verdict != "unknown" or v.grounded is not None:
                break
            if "429" in v.reasoning and not failures:
                failures.append("quota")
                await asyncio.sleep(65)
            elif recover and len(failures) < 2 and state["used"] < token_budget and v.reasoning.startswith((
                "Judge unavailable: JSONDecodeError", "Judge unavailable: APITimeoutError",
                "Judge unavailable: ValueError  Could not parse JSON",
            )):
                failures.append("timeout" if "APITimeoutError" in v.reasoning else "parse")
            else:
                break
        ok = v.verdict in ("pass", "fail") and type(v.grounded) is bool
        state["used"] += v.judge_input_tokens + v.judge_output_tokens
        state["judged" if ok else "unavailable"] += 1
        append_jsonl(out, {
            "retry_reasons": failures, "item": it["id"], "arm": arm, "prompt": version, "run": run,
            "model": v.judge_model, "grounded": v.grounded if ok else None, "verdict": v.verdict,
            "hallucinations": v.hallucinations, "reasoning": v.reasoning[:300], "error": None if ok else v.reasoning[:300],
            "failed_checks": [c for c in v.checks if not c.get("supported") or str(c.get("evidence", "")).strip().lower() == "missing"],
            "tokens": v.judge_input_tokens + v.judge_output_tokens,
            "ms": round(1000 * (time.monotonic() - started)),
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        print(f"{arm} {state['judged'] + state['unavailable']}/{total} tokens={state['used']} grounded={v.grounded}", flush=True)
        if not ok and "429" in v.reasoning:
            state["stop"] = True

    async def worker(lj):
        while queue and not state["stop"] and state["used"] < token_budget:
            await judge_one(lj, queue.pop(0))
            await asyncio.sleep(pause_s)

    with _arm(arm) as lj:
        await asyncio.gather(*(worker(lj) for _ in range(max(1, concurrency))))
    return {"judged": state["judged"], "unavailable": state["unavailable"], "tokens": state["used"], "remaining": len(queue)}
