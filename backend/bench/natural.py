"""Score every verifier on the December trial's natural drafts against both blind reviews. No API calls.

python -m backend.bench.natural
"""

import math

from backend.bench import wind
from backend.bench.cases import DATA, read_jsonl
from backend.bench.guard import flags
from backend.bench.mutate import digest, item_id
from backend.bench.provenance import wrong_source
from backend.bench.trial import ARMS, indexed, matched
from backend.llm_judge import CLAIM_GATE

TRIAL = DATA / "trial-20261218"


def matrix(pairs):
    tp = sum(y and f for y, f in pairs)
    fp = sum(f and not y for y, f in pairs)
    fn = sum(y and not f for y, f in pairs)
    tn = len(pairs) - tp - fp - fn
    div = lambda a, b: round(a / b, 3) if b else None
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return dict(n=len(pairs), tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r,
                specificity=div(tn, tn + fp), f1=div(2 * p * r, p + r) if p and r else None)


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report(folder=TRIAL):
    cases, drafts = matched(folder)
    review = {"first": indexed(folder, "labels.jsonl"), "second": indexed(folder, "review2/labels.jsonl")}

    def agreed(b):
        a, c = review["first"][b]["support"], review["second"][b]["support"]
        return a if a == c and a != "A" else "A"

    labels = {name: (lambda t: lambda b: t[b]["support"])(t) for name, t in review.items()}
    labels["agreed"] = agreed

    rows = []
    for case in cases:
        for arm in ARMS:
            d, p = drafts[case["id"], arm], case["packet"]
            found = set(flags(p, d["text"])) - {"direction"}
            if wind.check(d["text"], p):
                found.add("direction")
            if wrong_source(p, d["text"]):
                found.add("aqi_source")
            rows.append(dict(case=case, arm=arm, blind=d["blind"], flags=found,
                             item=item_id(d["blind"], digest(d["text"]), digest(p))))

    critic = indexed(folder, "critics.jsonl")
    verifiers = {
        "rules": lambda r: bool(r["flags"]),
        "claim gate": lambda r: bool(r["flags"] & set(CLAIM_GATE)),
        "short critic": lambda r: critic[r["blind"]].get("unsupported"),
    }
    for path in sorted((folder / "review2" / "judges").glob("*.jsonl")):
        v = {x["item"]: x for x in read_jsonl(path)}
        ok = lambda v, k: k in v and v[k]["verdict"] in ("pass", "fail") and type(v[k]["grounded"]) is bool
        verifiers[path.stem + " fail"] = (lambda v: lambda r: v[r["item"]]["verdict"] == "fail" if ok(v, r["item"]) else None)(v)
        verifiers[path.stem + " ungrounded"] = (lambda v: lambda r: v[r["item"]]["grounded"] is False if ok(v, r["item"]) else None)(v)

    out = {"verifiers": {}, "writer": {}}
    for vname, f in verifiers.items():
        for lname, lab in labels.items():
            pairs, missing = [], 0
            for r in rows:
                y = lab(r["blind"])
                if y == "A":
                    continue
                got = f(r)
                if got is None:
                    missing += 1
                else:
                    pairs.append((y == "U", bool(got)))
            out["verifiers"].setdefault(vname, {})[lname] = {**matrix(pairs), "unavailable": missing}
    for lname, lab in labels.items():
        for name, keep in (("all", lambda c: True), ("aqi 101+", lambda c: c["packet"]["observation"]["aqi"] >= 101)):
            b = c = both = pairs = 0
            for case in cases:
                if not keep(case):
                    continue
                lb, lc = (lab(drafts[case["id"], arm]["blind"]) for arm in ARMS)
                if lname == "agreed" and "A" in (lb, lc):
                    continue
                pairs += 1
                bad_b, bad_c = lb != "S", lc != "S"
                b += bad_b and not bad_c
                c += bad_c and not bad_b
                both += bad_b and bad_c
            out["writer"][f"{lname} / {name}"] = dict(pairs=pairs, baseline_bad=b + both, candidate_bad=c + both,
                                                    baseline_only=b, candidate_only=c, p=round(mcnemar(b, c), 4))
    return out


if __name__ == "__main__":
    result = report()
    for k, v in result["writer"].items():
        print(f"writer {k:22s} {v}")
    for vname, by in result["verifiers"].items():
        for lname, m in by.items():
            print(f"{vname:32s} {lname:7s} " + " ".join(f"{k}={m[k]}" for k in
                  ("n", "unavailable", "tp", "fp", "fn", "tn", "precision", "recall", "specificity", "f1")))
