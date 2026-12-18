# Benchmark

`python -m backend.bench` measures three things on fixed, real cases:

1. **Source**: does the reported AQI and primary pollutant match the provider's own sub-indices?
2. **Writer**: does an answer state a number, name, direction, category, pollutant or alert status that the evidence packet contradicts?
3. **Verifier**: how often does each verifier catch an unsupported answer, and how often does it reject a supported one?

## Cases

`backend/bench/data/live-20261218.jsonl.gz` has one live capture per ZIP from a seeded panel of 210 US ZIPs (4 per state, 10 large cities). Each case has the evidence packet the writer saw, the first answer, timing and provider status codes. Open-Meteo cases also have the provider's hourly sub-indices for the same hour, fetched separately.

## Labels without hand labeling

Verifier metrics use answers whose label is known by construction (`backend/bench/mutate.py`):

| Item | Label | How |
|---|---|---|
| reference | supported | Plain sentences that restate packet values only |
| reference or answer mutant | unsupported | One fact changed (AQI, category, pollutant, direction, distance, fire name, size, containment) or one claim added that the packet contradicts or cannot support (smoke plume, dust alert, nearby fires, monitor reading, trend, confirmed cause, ruled-out smoke) |
| neutral edit | same as the original answer | Advice removed or added. The decision should not change |
| natural answer | unknown | The captured answer. Reported as a flag rate and as agreement with a reference review |

Positive class is an unsupported answer. Precision, recall, specificity and F1 come from the labeled items. Intervals are Wilson 95% for rates and bootstrap 95% for F1.

Limits:

- Mutants are one-fact errors. Recall on them is an upper bound for subtle real errors.
- References are plainer than real answers, so specificity on references can be higher than on real answers. Neutral-edit invariance and repeat agreement give a second view of false alarms on real text.
- `review-20261218.tsv` is an agent review of 40 natural answers, not a human reference. Agreement with it is reported as agreement, not accuracy.

## Checks

`backend/bench/facts.py` checks every answer without a model. A finding is exact. No finding only means none of the checked claim types is wrong. The same checks run as the `rules` verifier arm, and `rules+<judge>` rejects an answer when either one does.

## Commands

```
python -m backend.bench score --out base.json        # offline, uses committed verdicts
python -m backend.bench write --out runs/drafts.jsonl  # DEEPSEEK_API_KEY
python -m backend.bench score --drafts runs/drafts.jsonl --out cand.json
python -m backend.bench compare base.json cand.json   # exit 1 on a regression
python -m backend.bench judge --arm groq-gpt-oss-120b --sample 150 --budget 150000
python -m backend.bench capture --out runs/capture.jsonl --limit 60   # live, all provider keys
```

Use `write` for prompt and model changes, `judge` for verifier changes and `capture` for data source or scoring changes. `compare` uses McNemar on paired answers where both reports cover the same cases, and otherwise counts a change only when the base value is outside the candidate's 95% interval.

Judge verdicts are cached by item, arm and judge prompt hash in `verdicts-v1.jsonl`, so a prompt change starts a new set. Groq free-tier quotas allow roughly 40 to 50 judgments a day per model, so a full judge pass on one arm is spread across nights.
