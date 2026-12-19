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
KINDS_V2 = ("wind_direction", "fire_bearing", "distance", "invented_fire")
KINDS = ("aqi_value", "category", "pollutant", "distance", "invented_plume", "invented_fire",
         "invented_reading", "false_exclusion", "altitude", "provenance", "forecast")
EMPTY = ("Air quality is {cat} right now. Many things can affect air quality, including weather, traffic and fires, "
         "and conditions can change. Keep an eye on local updates.")


def clean(packet):
    """The reference answer without its sentence about the ranking, which reviewers don't see, plus the wind
    direction and nearest hotspot so direction and distance errors can be planted. It says the cause is unclear
    only when no smoke or fire signal is present."""
    from backend.bench.wind import compass, wind_angle

    text = re.sub(r"(?:The leading|One) explanation in the evidence is [^.]*\.\s*", "", mutate.reference(packet))
    sig = {s.get("id"): s for s in packet.get("signals", [])}
    angle = wind_angle(packet)
    if angle is not None:
        text = text.replace("Winds are about", f"Winds are from the {compass(angle)} at about", 1)
    nearest = (sig.get("firms_upwind") or {}).get("nearest") or {}
    if nearest.get("distance_miles") is not None and nearest.get("bearing") in mutate.WORD:
        text = mutate._insert(text, f"The nearest hotspot cluster is about {round(nearest['distance_miles'])} miles "
                                    f"{mutate.WORD[nearest['bearing']]}.")
    smoky = any((sig.get(k) or {}).get("status") == "present" for k in ("hms_smoke", "firms_upwind", "wfigs_incident"))
    return text if smoky else mutate._insert(text, "These signals alone can't pin down the cause.")


def build(folder=confirm.OUT, kinds_wanted=KINDS, cases=CASES, useless=USELESS, name="items.json"):
    rows = sorted(read_jsonl(folder / "packets.jsonl.gz"), key=lambda r: r["id"])
    rng = random.Random(SEED)
    rng.shuffle(rows)
    items = []
    for row in rows[:cases]:
        packet = {**confirm.reviewer_evidence(row), "hypotheses": []}
        base = clean(packet)
        options = {m["kind"]: m["text"] for m in mutate.mutations(base, packet)}
        options.update({k: mutate._insert(base, s) for k, s in EXTRA.items()})
        options.pop("direction", None)  # it can turn "west-northwest" into "east-northwest"; planted below instead
        m = re.search(r"Winds are from the ([a-z-]+)", base)
        if m:
            from backend.bench.wind import POINTS

            turned = POINTS[(POINTS.index(m.group(1)) + 8) % 16]
            options["wind_direction"] = base[:m.start(1)] + turned + base[m.end(1):]
        m = re.search(r"nearest hotspot cluster is about \d+ miles ([a-z]+)", base)
        if m:
            options["fire_bearing"] = base[:m.start(1)] + mutate.OPPOSITE[m.group(1)] + base[m.end(1):]
        if packet["observation"].get("source") != "AirNow":
            options.pop("provenance")
        kinds = [k for k in kinds_wanted if k in options]
        if not kinds:
            continue
        kind = rng.choice(kinds)
        items.append(dict(item=f"{row['id']}:clean:{mutate.digest(base)}", case=row["id"], kind="clean", text=base,
                          unsupported=False))
        items.append(dict(item=f"{row['id']}:{kind}:{mutate.digest(options[kind])}", case=row["id"], kind=kind,
                          text=options[kind], unsupported=True))
    for row in rows[cases:cases + useless]:
        cat = row["inputs"]["observation"].get("category", "Moderate")
        items.append(dict(item=f"{row['id']}:empty", case=row["id"], kind="empty", text=EMPTY.format(cat=cat), useful=False))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(items, indent=1))
    return items


def results_path(name, set_name="v1"):
    return OUT / f"{name}-{set_name}.jsonl"


def _resolve_set(items_file, set_name):
    if set_name is not None:
        return set_name
    return "v2" if items_file == "items-v2.json" else "v1"


async def run(name, cap_usd, concurrency=4, folder=confirm.OUT, items_file="items.json", set_name=None):
    items = json.loads((OUT / items_file).read_text())
    rows = {r["id"]: r for r in read_jsonl(folder / "packets.jsonl.gz")}
    path = results_path(name, _resolve_set(items_file, set_name))
    done = {r["item"] for r in read_jsonl(path) if "error" not in r} if path.exists() else set()
    spent = sum(r.get("cost_usd", 0) for r in read_jsonl(path)) if path.exists() else 0.0
    spec = CANDIDATES[name]
    confirm.REVIEWERS[name] = spec
    prompt = confirm.REVIEWER_PROMPT.read_text()
    sem = asyncio.Semaphore(concurrency)
    state = dict(spent=spent)

    async def one(item):
        async with sem:
            if state["spent"] >= cap_usd - 0.004 * concurrency:
                return
            request = confirm.reviewer_request(rows[item["case"]], item["text"])
            row = dict(item=item["item"], model=spec["model"])
            try:
                raw, tin, tout = await confirm.ask(name, prompt, request)
                rate_in, rate_out = PRICES[spec["model"]]
                row["cost_usd"] = (tin * rate_in + tout * rate_out) / 1e6
                state["spent"] += row["cost_usd"]
                row.update(confirm.parse_review(raw))
            except Exception as exc:  # kept with its cost, retried on the next run
                row["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                print(row["item"], row["error"], file=sys.stderr)
            append_jsonl(path, row)

    await asyncio.gather(*(one(x) for x in items if x["item"] not in done))
    print(json.dumps(dict(reviewer=name, spent_usd=round(state["spent"], 4))))


def score(name, items_file="items.json", set_name=None):
    items = {x["item"]: x for x in json.loads((OUT / items_file).read_text())}
    path = results_path(name, _resolve_set(items_file, set_name))
    got = {r["item"]: r for r in read_jsonl(path) if "error" not in r and r["item"] in items}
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
        cost_usd=round(sum(r.get("cost_usd", 0) for r in read_jsonl(path)), 4),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m backend.bench.reviewer_check")
    parser.add_argument("command", choices=("build", "run", "score"))
    parser.add_argument("--reviewer", choices=sorted(CANDIDATES))
    parser.add_argument("--cap", type=float, default=0.10, help="USD cap per reviewer, failed calls included")
    parser.add_argument("--set", choices=("v1", "v2"), default="v1",
                        help="v2: 30 cases with direction, distance and invented-fire errors")
    args = parser.parse_args(argv)
    items_file = "items.json" if args.set == "v1" else "items-v2.json"
    if args.command == "build":
        if args.set == "v1":
            print(json.dumps(dict(items=len(build()))))
        else:
            print(json.dumps(dict(items=len(build(kinds_wanted=KINDS_V2, cases=30, useless=0, name=items_file)))))
    elif args.command == "run":
        asyncio.run(run(args.reviewer, args.cap, items_file=items_file, set_name=args.set))
    else:
        for name in [args.reviewer] if args.reviewer else sorted(CANDIDATES):
            if results_path(name, args.set).exists():
                print(json.dumps(score(name, items_file, set_name=args.set)))


if __name__ == "__main__":
    main()
