"""Report the predeclared endpoint and separate verifier diagnostics."""

import json
import re
from pathlib import Path

from backend.bench.cases import DATA, load_cases, read_jsonl
from backend.bench.guard import flags
from backend.bench.provenance import wrong_source
from backend.bench.stats import confusion, mcnemar, rate
from backend.bench.trial import ARMS, digest, indexed, load, matched


def matrix(pairs):
    counts = confusion(pairs)
    if not counts["tp"] + counts["fn"] or not counts["fp"] + counts["tn"]:
        counts.update(f1=None, precision=rate(0, 0), accuracy=rate(0, 0))
    return counts


def labels_for(folder, drafts):
    table = indexed(folder, "labels.jsonl")
    if set(table) != {draft["blind"] for draft in drafts.values()}:
        raise ValueError("review must cover every answer")
    for (case, arm), draft in drafts.items():
        row = table[draft["blind"]]
        if row["hash"] != digest([case, draft["text"]]):
            raise ValueError("stale labels")
        if row["support"] not in ("S", "U", "A") or not row["reason"]:
            raise ValueError("invalid review")
        if not all(type(row[k]) is bool for k in ("category", "lead", "context")):
            raise ValueError("incomplete review")
    return table


def paired(rows):
    n = len(rows)
    wins = sum(not before and after for before, after in rows)
    losses = sum(before and not after for before, after in rows)
    return dict(
        n=n,
        before=sum(b for b, a in rows),
        after=sum(a for b, a in rows),
        gained=wins,
        lost=losses,
        p=mcnemar(wins, losses) if n else None,
    )


def report(folder):
    folder = Path(folder)
    cases, drafts = matched(folder)
    _, locked = load(folder)
    labels = labels_for(folder, drafts)
    critics = indexed(folder, "critics.jsonl")
    if set(critics) != set(labels):
        raise ValueError("missing critic decisions")
    frozen = indexed(folder, "rule-flags.jsonl")
    if (folder / "rule-flags.jsonl").exists() and set(frozen) != set(labels):
        raise ValueError("incomplete rule decisions")
    if not frozen and any(
        digest((Path(__file__).parent / name).read_text()) != locked["code"][name]
        for name in ("guard.py", "facts.py")
    ):
        raise ValueError("rules changed since freeze")
    answers = []
    for case in cases:
        for arm in ARMS:
            d = drafts[case["id"], arm]
            label = labels[d["blind"]]
            critic = critics[d["blind"]]["unsupported"]
            if critic is not None and type(critic) is not bool:
                raise ValueError("invalid critic verdict")
            issues = (
                frozen[d["blind"]]["flags"]
                if frozen
                else flags(case["packet"], d["text"])
            )
            obs = case["packet"]["observation"]
            pattern = r"\b(?:aqi|air quality|index)(?: (?:in|at) [\w’'. -]{1,55}?(?= is ))?(?:(?:\s+(?:of|is|at|was))?\s*\**)(\d+)\b"
            mentions = re.findall(pattern, d["text"], re.I)
            error = label["support"] == "U"
            complete = all(label[k] for k in ("lead", "category", "context"))
            answers.append(
                dict(
                    id=case["id"],
                    group=case["group"],
                    aqi=obs["aqi"],
                    arm=arm,
                    passed=label["support"] == "S" and complete and not d["fallback"],
                    unsupported=error,
                    ambiguous=label["support"] == "A",
                    fallback=d["fallback"],
                    lead=label["lead"],
                    category=label["category"],
                    context=label["context"],
                    source_error=wrong_source(case["packet"], d["text"]),
                    numeric_aqi=bool(mentions)
                    and all(int(v) == obs["aqi"] for v in mentions),
                    words=len(d["text"].split()),
                    critic=critic,
                    rules=bool(issues),
                    hybrid=None if critic is None else critic or bool(issues),
                )
            )

    def summary(subset):
        return {
            key: paired([(b[key], a[key]) for b, a in zip(subset[::2], subset[1::2])])
            for key in (
                "passed",
                "unsupported",
                "ambiguous",
                "category",
                "lead",
                "context",
                "fallback",
                "numeric_aqi",
            )
        }

    groups = {
        "all": summary(answers),
        "archive": summary([r for r in answers if r["group"] != "live"]),
    }
    for group in sorted(set(r["group"] for r in answers)):
        groups[group] = summary([r for r in answers if r["group"] == group])
    # Exploratory breakdown chosen after review. These are disjoint strata.
    bands = {
        label: summary([r for r in answers if lo <= r["aqi"] <= hi])["passed"]
        for label, lo, hi in [
            ("0–50", 0, 50),
            ("51–100", 51, 100),
            ("101+", 101, float("inf")),
        ]
    }
    eligible = [r for r in answers if not r["ambiguous"] and not r["fallback"]]
    judged = [r for r in eligible if r["critic"] is not None]
    metrics = {
        k: matrix([(r["unsupported"], r[k]) for r in judged])
        for k in ("critic", "rules", "hybrid")
    }
    change = groups["all"]
    passes = (
        change["passed"]["p"] < 0.05
        and change["passed"]["after"] > change["passed"]["before"]
        and all(
            change[k]["after"] <= change[k]["before"]
            for k in ("unsupported", "fallback")
        )
        and change["context"]["after"] >= change["context"]["before"]
    )
    airnow = [
        (b["source_error"], a["source_error"])
        for c, b, a in zip(cases, answers[::2], answers[1::2])
        if c["packet"]["observation"]["source"] == "AirNow"
    ]
    return dict(
        exploratory_aqi=bands,
        airnow_as_modeled=paired(airnow),
        lock=digest(locked),
        groups=groups,
        eligible=len(eligible),
        judged=len(judged),
        agent_agreement=metrics,
        criterion_met=passes,
        mean_words={
            a: round(sum(r["words"] for r in answers if r["arm"] == a) / len(cases), 1)
            for a in ARMS
        },
        lost=[
            x["id"]
            for x, y in zip(answers[::2], answers[1::2])
            if x["passed"] and not y["passed"]
        ],
        gained=[
            x["id"]
            for x, y in zip(answers[::2], answers[1::2])
            if not x["passed"] and y["passed"]
        ],
    )


def controls(folder):
    items = read_jsonl(folder / "controls.jsonl")
    decisions = read_jsonl(folder / "verdicts.jsonl")
    flags = read_jsonl(folder / "control-flags.jsonl")
    rule = {x["item"]: x for x in flags}
    judged = {v["item"]: v["grounded"] for v in decisions}
    packets = {c["id"]: digest(c["packet"]) for c in load_cases()}
    if not (
        len(items) == len(decisions) == len(judged) == len(flags) == len(rule)
        and set(judged) == set(rule) == {x["id"] for x in items}
        and len({(v["arm"], v["prompt"]) for v in decisions}) == 1
        and all(rule[x["id"]]["packet_hash"] == packets[x["case"]] for x in items)
    ):
        raise ValueError("mismatched controls")
    out = {}
    for arm in ("rules", "judge", "hybrid"):
        by_case = {}
        pairs = []
        for x in items:
            key = x["id"]
            actual = x["label"] == "unsupported"
            if arm == "rules":
                pred = rule[key]["rules"]
            elif judged[key] is None:
                pred = None
            else:
                pred = not judged[key] or (arm == "hybrid" and rule[key]["guard"])
            if pred is not None:
                pairs.append((actual, pred))
            by_case.setdefault(x["case"], {})[actual] = pred == actual
        if len(by_case) * 2 != len(items) or any(
            set(r) != {True, False} for r in by_case.values()
        ):
            raise ValueError("unpaired controls")
        out[arm] = dict(
            **matrix(pairs),
            unavailable=len(items) - len(pairs),
            both=rate(sum(all(r.values()) for r in by_case.values()), len(by_case)),
        )
    return out


def snapshot():
    """Rebuild archived numbers without calling a model or substituting new verdicts."""
    import hashlib

    folder = DATA / "trial-20261218"
    for name, expected in json.loads((folder / "manifest.json").read_text()).items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError("changed trial artifact: " + name)
    result = report(folder)
    result["controls"] = controls(folder)
    cases, drafts = matched(folder)
    labels = labels_for(folder, drafts)
    selected = result["lost"] + result["gained"][:1]
    selected.extend(
        c["id"]
        for c in cases
        if c["group"] == "fine"
        and c["id"] in result["gained"]
        and c["id"] not in selected
    )
    result["examples"] = []
    for case_id in selected:
        c = next(c for c in cases if c["id"] == case_id)
        example = {
            "id": case_id,
            "packet": c["packet"],
            "change": "Loss" if case_id in result["lost"] else "Gain",
        }
        for arm in ARMS:
            draft = drafts[case_id, arm]
            label = labels[draft["blind"]]
            example[arm] = dict(text=draft["text"], reason=label["reason"])
        result["examples"].append(example)
    return result


if __name__ == "__main__":
    print(json.dumps(snapshot(), sort_keys=True, ensure_ascii=False))
