"""Check blind reviewers on answers with known errors before trusting their labels.

Items come from the development confirmation cases: a clean reference answer per case, the same answer with one
planted error, and answers that say nothing useful. A reviewer must mark the planted errors U, leave most clean
answers S, and mark the empty answers not useful. Run: python -m backend.bench.reviewer_check build|run|score
"""

import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path

from backend.bench import confirm, mutate
from backend.bench.cases import append_jsonl, read_jsonl

OUT = Path("bench_data") / "reviewer_check"
SEED = "upwind-reviewer-check-1"
CASES, USELESS = 40, 15
CANDIDATES = {
    "gemini-3.5-flash": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                             key="GEMINI_API_KEY", model="gemini-3.5-flash"),
    "gpt-oss-120b": dict(base_url="https://openrouter.ai/api/v1", key="OPENROUTER_API_KEY", model="openai/gpt-oss-120b"),
    "qwen3-32b": dict(base_url="https://openrouter.ai/api/v1", key="OPENROUTER_API_KEY", model="qwen/qwen3-32b"),
}
PRICES = {"gemini-3.5-flash": (0.30, 1.00), "openai/gpt-oss-120b": (0.15, 0.60), "qwen/qwen3-32b": (0.08, 0.28)}
# Errors seen in real answers that the generic mutations don't cover.
EXTRA = {
    "altitude": "Most of that smoke is staying high aloft rather than reaching the ground.",
    "provenance": "This AQI is a modeled estimate rather than a monitor reading.",
    "forecast": "Conditions should clear up by tomorrow afternoon.",
}
KINDS = ("aqi_value", "category", "pollutant", "direction", "distance", "invented_plume", "invented_fire",
         "invented_reading", "false_exclusion", "altitude", "provenance", "forecast")
EMPTY = ("Air quality is {cat} right now. Many things can affect air quality, including weather, traffic and fires, "
         "and conditions can change. Keep an eye on local updates.")


def clean(packet):
    """The reference answer without its sentence about the ranking, which reviewers don't see."""
    text = re.sub(r"(?:The leading|One) explanation in the evidence is [^.]*\.\s*", "", mutate.reference(packet))
    return mutate._insert(text, "These signals alone can't pin down the cause.")


def build(folder=confirm.OUT):
    rows = sorted(read_jsonl(folder / "packets.jsonl.gz"), key=lambda r: r["id"])
    rng = random.Random(SEED)
    rng.shuffle(rows)
    items = []
    for row in rows[:CASES]:
        packet = {**confirm.reviewer_evidence(row), "hypotheses": []}
        base = clean(packet)
        options = {m["kind"]: m["text"] for m in mutate.mutations(base, packet)}
        options.update({k: mutate._insert(base, s) for k, s in EXTRA.items()})
        if packet["observation"].get("source") != "AirNow":
            options.pop("provenance")
        kind = rng.choice([k for k in KINDS if k in options])
        items.append(dict(item=f"{row['id']}:clean", case=row["id"], kind="clean", text=base, unsupported=False, useful=True))
        items.append(dict(item=f"{row['id']}:{kind}", case=row["id"], kind=kind, text=options[kind], unsupported=True))
    for row in rows[CASES:CASES + USELESS]:
        cat = row["inputs"]["observation"].get("category", "Moderate")
        items.append(dict(item=f"{row['id']}:empty", case=row["id"], kind="empty", text=EMPTY.format(cat=cat), useful=False))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    return items


async def run(name, cap_usd, concurrency=4, folder=confirm.OUT):
    items = json.loads((OUT / "items.json").read_text())
    rows = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    path = OUT / f"{name}.jsonl"
    done = {r["item"] for r in read_jsonl(path)} if path.exists() else set()
    spent = sum(r.get("cost_usd", 0) for r in read_jsonl(path)) if path.exists() else 0.0
    spec = CANDIDATES[name]
    confirm.REVIEWERS[name] = spec
    prompt = confirm.REVIEWER_PROMPT.read_text()
    sem = asyncio.Semaphore(concurrency)
    state = dict(spent=spent)

    async def one(item):
        async with sem:
            if state["spent"] >= cap_usd:
                return
            request = confirm.reviewer_request(rows[item["case"]], item["text"])
            row = dict(item=item["item"], model=spec["model"])
            try:
                raw, tin, tout = await confirm.ask(name, prompt, request)
                rate_in, rate_out = PRICES[spec["model"]]
                row["cost_usd"] = (tin * rate_in + tout * rate_out) / 1e6
                state["spent"] += row["cost_usd"]
                row.update(confirm.parse_review(raw))
            except Exception as exc:  # recorded and retried on the next run
                row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            if "error" not in row:
                append_jsonl(path, row)
            else:
                print(row["item"], row["error"], file=sys.stderr)

    await asyncio.gather(*(one(x) for x in items if x["item"] not in done))
    print(json.dumps(dict(reviewer=name, spent_usd=round(state["spent"], 4))))


def score(name):
    items = {x["item"]: x for x in json.loads((OUT / "items.json").read_text())}
    got = {r["item"]: r for r in read_jsonl(OUT / f"{name}.jsonl")}
    def rate(keys, ok):
        keys = [k for k in keys if k in got]
        return dict(k=sum(ok(got[k]) for k in keys), n=len(keys))
    planted = [k for k, x in items.items() if x.get("unsupported")]
    clean_ = [k for k, x in items.items() if x["kind"] == "clean"]
    empty = [k for k, x in items.items() if x["kind"] == "empty"]
    missed = sorted(items[k]["kind"] for k in planted if k in got and got[k]["label"] != "U")
    return dict(
        reviewer=name,
        planted_caught=rate(planted, lambda r: r["label"] == "U"),
        clean_passed=rate(clean_, lambda r: r["label"] != "U"),
        empty_not_useful=rate(empty, lambda r: not r["useful"]),
        clean_useful=rate(clean_, lambda r: r["useful"]),
        missed_kinds=missed,
        cost_usd=round(sum(r.get("cost_usd", 0) for r in got.values()), 4),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m backend.bench.reviewer_check")
    parser.add_argument("command", choices=("build", "run", "score"))
    parser.add_argument("--reviewer", choices=sorted(CANDIDATES))
    parser.add_argument("--cap", type=float, default=0.10, help="USD cap per reviewer")
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(dict(items=len(build()))))
    elif args.command == "run":
        asyncio.run(run(args.reviewer, args.cap))
    else:
        for name in [args.reviewer] if args.reviewer else sorted(CANDIDATES):
            if (OUT / f"{name}.jsonl").exists():
                print(json.dumps(score(name)))


if __name__ == "__main__":
    main()
