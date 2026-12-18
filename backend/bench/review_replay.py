"""Replay current checks against archived drafts. Exploratory, not a new holdout."""

import json
from collections import Counter

from backend.bench import wind
from backend.bench.cases import DATA
from backend.bench.guard import flags
from backend.bench.provenance import wrong_source
from backend.bench.trial import ARMS, indexed, matched
from backend.bench.trial_report import labels_for, matrix


def replay(folder=DATA / "trial-20261218"):
    cases, drafts = matched(folder)
    labels = labels_for(folder, drafts)
    frozen = indexed(folder, "rule-flags.jsonl")
    rows = []
    for case in cases:
        for arm in ARMS:
            draft = drafts[case["id"], arm]
            key = draft["blind"]
            label = labels[key]
            if draft["fallback"] or label["support"] == "A":
                continue
            packet = case["packet"]
            now = [f for f in flags(packet, draft["text"]) if f != "direction"]
            if wind.check(draft["text"], packet):
                now.append("direction")
            if wrong_source(packet, draft["text"]):
                now.append("aqi_source")
            rows.append(
                dict(
                    case=case["id"],
                    arm=arm,
                    blind=key,
                    unsupported=label["support"] == "U",
                    archived=frozen[key]["flags"],
                    current=sorted(now),
                    reason=label["reason"],
                )
            )

    def counts(k):
        return matrix([(x["unsupported"], bool(x[k])) for x in rows])

    return dict(
        archived=counts("archived"),
        current=counts("current"),
        false_alarm_types=dict(
            Counter(
                check for x in rows if not x["unsupported"] for check in x["current"]
            )
        ),
        changes=[x for x in rows if x["archived"] != x["current"]],
        missed=[x["blind"] for x in rows if x["unsupported"] and not x["current"]],
        false_alarms=[
            x["blind"] for x in rows if not x["unsupported"] and x["current"]
        ],
    )


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
