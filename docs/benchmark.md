# Explanation benchmark

Run these commands from the repository root. Both use local files only.

```
python -m backend.bench score --out baseline.json
python -m backend.bench.replay
```

The first report summarizes the saved answers and reruns the current rules. The second command runs the current source adapters on saved inputs, lists the ZIPs that changed and compares them with the selection logic from `0559323`. The two captures are different samples. Use the paired replay to assess a code change.

## Source checks

The original panel covers 210 US ZIPs, four per state plus ten cities. It has 134 Good, 74 Moderate and 2 Unhealthy for Sensitive Groups readings. It is one sampling window. Repeated runs on these packets measure regression, not geographic or seasonal generalization.

| Matched replay | Cases | Original findings | Revised findings |
|---|---:|---:|---:|
| AirNow internal map conflict | 36 | 12 | 0 |
| AirNow hourly file disagreement | 35 | 10 | 8 |
| Open-Meteo primary mismatch, initial panel | 82 | 27 | 0 |
| Open-Meteo primary mismatch, follow-up | 24 | 10 | 0 |

The 60-case follow-up retained raw AQI responses. The original 210 retained the normalized observations and separate Open-Meteo hourly indices. A map conflict means the headline AQI or lead pollutant conflicts with the largest reported component. Tied maxima are accepted. Open-Meteo publishes its [component AQIs](https://open-meteo.com/en/docs/air-quality-api).

AirNow hourly comparisons use the largest available component in the same box for the winning observation hour. Flag a different primary pollutant, a different AQI category or an index gap greater than ten. The threshold is an engineering choice. The [hourly files](https://files.airnowtech.org/) have fewer pollutants than the live API, and the app can combine different reporting hours. A discrepancy requires investigation. Reference coverage increased from 95 to 127 of 128 and from 7 to 35 of 36 after delayed files arrived. The internal map check remains separate. Neither check measures atmospheric attribution.

## Writer and judge

The 210 signed searches ran locally with live providers, an empty cache and background judging disabled. Client timings start at lookup. The writer produced 210 answers with no fallback. Failed searches remain in the completion denominator. The fallback denominator includes only completed streams.

Rules flag selected contradictions in numbers, names, directions, categories, pollutant names and alert status. They can miss claims that misassign a number, confuse a missing feed with a negative result or overstate a cause. Zero flags means no rule fired.

An agent reviewed 40 unedited drafts against the supplied packets before inspecting per-case verdicts. Six cases were ambiguous. The remaining labels cover 15 unsupported and 19 supported drafts. Report this as agreement with an agent. Do not interpret it as human accuracy. The rubric allows qualified hypotheses supplied by the packet, treats categorical exclusions without evidence as unsupported, and ignores style and advice. The packet itself may contain bad inferences.

The controlled suite uses generated reference sentences, altered claims and edited evidence. The positive class is an unsupported draft. The dashboard suppresses precision and F1 for single-class samples. Its rates are conditional on available decisions. Wilson intervals and item-level bootstrap intervals are descriptive because several variants can share a ZIP. The controlled class mix does not estimate production prevalence. For stability, add advice without removing any original claims.

## Iteration

Use a new output directory for each run. Network commands need the relevant provider keys. A fresh capture may require waiting for hourly AirNow files. Attach them with `backend.bench.source.attach_airnow_references` before publishing reference comparisons.

```
python -m backend.bench capture --out runs/live.jsonl --limit 60
python -m backend.bench score --cases runs/live.jsonl --out live.json
python -m backend.bench write --out runs/drafts.jsonl
python -m backend.bench judge --arm deepseek-v4-flash --drafts runs/drafts.jsonl --out runs/verdicts.jsonl --budget 4000000
python -m backend.bench judge --arm deepseek-v4-flash --paired --sample 150 --out runs/verdicts.jsonl --budget 1000000
python -m backend.bench score --drafts runs/drafts.jsonl --verdicts runs/verdicts.jsonl --out candidate.json
python -m backend.bench compare baseline.json candidate.json --require-judge deepseek-v4-flash --require-controls 150
```

Nightly runs rewrite the 210 answers and judge 75 matched pairs from 75 distinct ZIPs. Deploy checks run the writer comparison and a separate grounding gate. The paid benchmark uses DeepSeek as both writer and judge. The streaming service uses Groq. Keep these results separate.

The comparison requires matching packets and complete answers. Paired writer rates and McNemar tests use the same shared cases. CI also requires judge coverage. A prompt change requires rescoring the baseline. Missing or mismatched control sets cannot establish a change in recall. A passing comparison means no detected regression under these checks. It does not establish equivalence or a better user experience.

For changes to ranking or feeds, regenerate upstream evidence separately and inspect the changed cases. Replaying a writer on frozen hypotheses cannot measure the quality of a new ranking. Keep a new blind sample for confirmation once a development set has guided changes.

## Paired writer and verifier checks

Read the [December results](paired-results.md) and the [frozen protocol](holdout.md). Start offline.

```
python -m backend.bench.trial_report > /tmp/upwind-snapshot.json
python -m backend.bench.review_replay > /tmp/upwind-rules.json
python -m pytest tests/test_paired_trial.py -q
```

The snapshot checks hashes and reproduces the archived decisions in /evidence. The replay reruns the current checks on the same drafts, lists changed decisions, false alarms and misses by blind ID, and excludes ambiguous labels. Look up an ID in drafts.jsonl and order.json to find the text and packet. Inspect both gains and losses. A correct flag for the wrong reason is still a bug.

Nightly and release comparisons fail on new explicit AirNow-as-modeled flags. The nightly run additionally requires all 150 decisions on the fixed control panel and tests for declines in matched recall and specificity against the frozen first pass. It excludes the five unavailable baseline decisions only from the paired tests. A different control panel or judge prompt needs a new reference run. The workflow option `--recover` retries parse failures or timeouts up to twice and records retry reasons. A valid verdict is final. Unresolved calls still fail coverage. The archived first-pass results have no recovery.

To reproduce the release check on the two saved sets of answers, run `python -m backend.bench.trial compare backend/bench/data/trial-20261218`. Expect exit 1 with eight source conflicts. This is a local rejection on the saved outputs. The deployment workflow runs its own fresh 210-case comparison on main.

For a new prompt, change candidate.txt and prepare new evidence-only rows with id, group, at and packet fields. Use distinct dates and locations outside development data. Record the sampling plan, expected failure modes and promotion criteria before generating. Use a fresh directory.

```
python -m backend.bench.trial freeze runs/test runs/inputs.jsonl
python -m backend.bench.trial generate runs/test --cap-usd 0
python -m backend.bench.trial blind runs/test
python -m backend.bench.trial critic runs/test --cap-usd 0
python -m backend.bench.trial score runs/test
```

Zero is a dry budget check that stops before sending requests. Use only explicitly approved amounts for each paid phase after checking current rates. The estimate is per invocation. Run one process per directory. Give the reviewer only review.jsonl and the rubric. Record one labels.jsonl row per draft with blind, hash (trial.digest of [case ID, exact text]), support (S, U or A), reason and boolean category, lead and context. Freeze labels before revealing order or critic results. Archive the inputs and outputs together. Never call a retest on these 60 cases a new holdout.
