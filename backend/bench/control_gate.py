"""Compare a complete nightly panel to first-pass decisions on the same items."""

from backend.bench.cases import DATA, read_jsonl
from backend.bench.stats import mcnemar


def compare_controls(result, arm, prompt):
    folder = DATA / "trial-20261218"
    items = read_jsonl(folder / "controls.jsonl")
    ref = read_jsonl(folder / "verdicts.jsonl")
    ids = {x["id"] for x in items}
    errors = set(result["control_errors"])
    if (
        len(ids) != 150
        or ids != set(result["control_ids"])
        or not errors <= ids
        or ids != {x["item"] for x in ref}
        or any(x["arm"] != arm or x["prompt"] != prompt for x in ref)
    ):
        raise ValueError(
            "control panel or judge changed, re-establish a matched baseline"
        )
    known = {x["item"]: x["grounded"] for x in ref if x["grounded"] is not None}
    checks = []
    for label, metric in (("supported", "specificity"), ("unsupported", "recall")):
        shared = {x["id"] for x in items if x["label"] == label and x["id"] in known}
        missed = {key for key in shared if known[key] != (label == "supported")}
        current = errors & shared
        p = mcnemar(len(missed - current), len(current - missed))
        checks.append(
            dict(
                metric=f"Matched {metric} (n={len(shared)})",
                base=1 - len(missed) / len(shared),
                candidate=1 - len(current) / len(shared),
                delta=(len(missed) - len(current)) / len(shared),
                better="higher",
                p=p,
                regression=len(current) > len(missed) and p < 0.05,
            )
        )
    return checks
