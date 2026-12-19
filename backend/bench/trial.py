"""Matched, blinded writer comparison. No API requests during scoring or locking."""

import argparse
import asyncio
import hashlib
import json
import random
import secrets
import time
from pathlib import Path

from backend import llm
from backend.bench.cases import append_jsonl, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT.parents[1] / "docs" / "holdout.md"
ARMS = ("baseline", "candidate")
INPUTS = ("location", "observation", "signals", "hypotheses", "open_questions")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def design(cases):
    prompts = {
        "baseline": llm.SYSTEM_PROMPT,
        "candidate": (ROOT / "candidate.txt").read_text(),
    }
    return {
        "schema": 1,
        "model": llm.WRITER_MODEL,
        "prompts": prompts,
        "critic": (ROOT / "critic.txt").read_text(),
        "protocol": digest(PROTOCOL.read_text()),
        "code": {
            f.name: digest(f.read_text())
            for f in (ROOT / "guard.py", ROOT / "facts.py", ROOT.parent / "llm.py")
        },
        "cases": {c["id"]: digest(c) for c in cases},
    }


def load(folder):
    rows = read_jsonl(folder / "packets.jsonl.gz")
    locked = json.loads((folder / "lock.json").read_text())
    if len(rows) != len(locked["cases"]) or locked["cases"] != {
        r["id"]: digest(r) for r in rows
    }:
        raise ValueError("missing, duplicate or changed cases")
    return rows, locked


def freeze(folder, paths):
    cases = [r for path in paths for r in read_jsonl(path)]
    if not cases or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("expected distinct case ids")
    for r in cases:
        if not set(INPUTS) <= r["packet"].keys() or "draft" in r:
            raise ValueError("expected evidence only")
    folder.mkdir(parents=True, exist_ok=False)
    write_jsonl(folder / "packets.jsonl.gz", cases)
    lock = design(cases)
    (folder / "lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    print("Frozen", len(cases), digest(lock))


def plan(folder, rows):
    path = folder / "order.json"
    if path.exists():
        return json.loads(path.read_text())
    entries = []
    for r in rows:
        for arm in ARMS:
            entries.append({"id": r["id"], "arm": arm, "blind": secrets.token_hex(6)})
    random.SystemRandom().shuffle(entries)
    path.write_text(json.dumps(entries))
    return entries


def indexed(folder, name):
    rows = read_jsonl(folder / name)
    table = {r["blind"]: r for r in rows}
    if len(table) != len(rows):
        raise ValueError("duplicate trial record")
    return table


def request_limit(job, packet, prompt):
    # Input byte bound with margin for request framing. Includes full output allowance.
    n = len(json.dumps(packet, indent=2).encode()) + len(prompt.encode()) + 800
    return (n * 0.30 + (280 if job == "generate" else 240) * 1.20) / 1000000


async def run(folder, job, cap, concurrency, offpeak=False):
    cases, locked = load(folder)
    if design(cases) != locked:
        raise ValueError("design changed; lock a fresh trial")
    if not llm.DEEPSEEK_API_KEY:
        raise ValueError("missing key")
    packets = {c["id"]: c["packet"] for c in cases}
    filename = "drafts.jsonl" if job == "generate" else "critics.jsonl"
    drafts = indexed(folder, "drafts.jsonl")
    if job == "critic" and len(drafts) != 2 * len(cases):
        raise ValueError("incomplete generation")
    done = indexed(folder, filename)
    todo = [x for x in plan(folder, cases) if x["blind"] not in done]
    if offpeak:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        if not 10 <= now.hour < 22:
            raise ValueError("outside conservative off-peak UTC window")

    def bound(x):
        p = (
            locked["prompts"][x["arm"]]
            if job == "generate"
            else locked["critic"] + drafts[x["blind"]]["text"]
        )
        return request_limit(job, packets[x["id"]], p) * (0.5 if offpeak else 1)

    reserve = sum(bound(x) for x in todo)
    print("reserve", reserve, flush=True)
    if not 1 <= concurrency <= 12 or not 0 <= reserve <= cap < float("inf"):
        raise ValueError("increase explicit cap or reduce scope before freezing")
    sem = asyncio.Semaphore(concurrency)

    async def one(x):
        async with sem:
            p = packets[x["id"]]
            token = x["blind"]
            started = time.perf_counter()
            if job == "generate":
                meta = llm.StreamMeta()
                chunks = [
                    s
                    async for s in llm.generate_narrative_briefing_stream(
                        *(p[k] for k in INPUTS),
                        stream_meta=meta,
                        system_prompt=locked["prompts"][x["arm"]],
                    )
                ]
                text = "".join(chunks).strip()
                result = {"text": text, "fallback": meta.fell_back or not text}
            else:
                result = await critic(locked, p, drafts[token])
            append_jsonl(
                folder / filename,
                {
                    "blind": token,
                    "ms": round(1000 * (time.perf_counter() - started)),
                    "reserved_usd": bound(x),
                    **result,
                },
            )

    await asyncio.gather(*(one(x) for x in todo))


async def critic(lock, packet, draft):
    from openai import AsyncOpenAI

    if draft["fallback"]:
        return {"unsupported": None, "error": "fallback"}
    try:
        async with AsyncOpenAI(
            base_url="https://api.deepseek.com",
            api_key=llm.DEEPSEEK_API_KEY,
            timeout=30,
            max_retries=0,
        ) as client:
            response = await client.chat.completions.create(
                model=lock["model"],
                max_tokens=240,
                temperature=0,
                extra_body={"thinking": {"type": "disabled"}},
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": lock["critic"]},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"evidence": packet, "draft": draft["text"]},
                            ensure_ascii=False,
                        ),
                    },
                ],
            )
            answer = json.loads(response.choices[0].message.content)
            if (
                type(answer["unsupported"]) is not bool
                or response.choices[0].finish_reason != "stop"
            ):
                raise ValueError("invalid or incomplete verdict")
            return {k: answer[k] for k in ("unsupported", "quote", "field")} | {
                "tokens": response.usage.total_tokens
            }
    except Exception as exc:
        return {"unsupported": None, "error": type(exc).__name__}


def matched(folder):
    cases, _ = load(folder)
    order = json.loads((folder / "order.json").read_text())
    drafts = indexed(folder, "drafts.jsonl")
    if (
        len(order) != len(cases) * 2
        or set(drafts) != {r["blind"] for r in order}
        or len(drafts) != len(order)
        or {(r["id"], r["arm"]) for r in order}
        != {(r["id"], arm) for r in cases for arm in ARMS}
    ):
        raise ValueError("incomplete or duplicated trial")
    return cases, {(x["id"], x["arm"]): drafts[x["blind"]] for x in order}


def blind(folder):
    cases, d = matched(folder)
    rows = []
    for c in cases:
        opts = sorted((d[c["id"], arm] for arm in ARMS), key=lambda x: x["blind"])
        rows.append(
            {**c, "options": [{k: r[k] for k in ("blind", "text")} for r in opts]}
        )
    write_jsonl(folder / "review.jsonl", rows)
    print("Blind file hash", digest(rows))


def compare(folder):
    """Run the normal offline writer checks, without substituting a judge."""
    from backend.bench import score

    cases, drafts = matched(folder)

    def arm_report(arm):
        rows = []
        for case in cases:
            draft = drafts[case["id"], arm]
            rows.append(
                {
                    **case,
                    "ok": True,
                    "draft": draft["text"],
                    "fallback": draft["fallback"],
                }
            )
        return score.report(rows, [], [])

    result = score.compare(*(arm_report(a) for a in ARMS))
    result["rows"] = [
        r
        for r in result["rows"]
        if r["metric"]
        in (
            "AirNow labeled modeled",
            "answers with a wrong checked claim",
            "fallback rate",
        )
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["freeze", "generate", "critic", "blind", "score", "compare"]
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("sources", nargs="*", type=Path)
    parser.add_argument("--cap-usd", type=float, default=0)
    parser.add_argument("--offpeak", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.folder, a.sources)
    elif a.command == "blind":
        blind(a.folder)
    elif a.command == "compare":
        result = compare(a.folder)
        print(json.dumps(result, indent=2))
        raise SystemExit(1 if result["regressed"] else 0)
    elif a.command == "score":
        from backend.bench.trial_report import report

        print(json.dumps(report(a.folder), indent=2))
    else:
        asyncio.run(run(a.folder, a.command, a.cap_usd, a.concurrency, a.offpeak))
