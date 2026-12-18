# Confirmation trial (draft, not frozen)

Status: draft. Frozen only when this file, the case list and the lock are committed together before any generation.
Open items are marked OPEN and need a decision before freezing.

## Question

On bad-air hours, does the new pipeline give fewer answers with a material unsupported claim than the current
pipeline, without becoming less useful?

- A, current: writer prompt, ranker and fallback at ad7f8f0. No provenance note, no claim gate.
- B, new: ranker, provenance note, fallback and claim gate at the frozen commit. Writer prompt chosen on the
  December dev rerun (trial-20261218-dev2) before freezing. OPEN until that rerun is scored.
- Both arms: same evidence per case, deepseek-v4-flash, temperature 0.4, 280 output tokens, one attempt each,
  random order. Raw drafts are kept. The served text for B is the draft after the claim gate. Fallbacks count.

Ranker output is recomputed for each arm from the same captured signals, so the arms differ only in code and prompt.

## Cases

Not used anywhere before: no date, site or ZIP from the 210 dev captures or the December trial.

- Elevated stratum, primary: 200 site hours with AQI 101 or higher.
- Ambiguous stratum, secondary: 60 site hours with AQI 51 to 100 and either a fire or smoke signal present or a
  fire feed unavailable.
- Clustering: at most 2 sites per date and state, at least 60 distinct date-state clusters, at most 25% of the
  elevated stratum from one state. Sites in the same cluster share weather and smoke, so they are not independent.
- Mix targets for the elevated stratum, by lead pollutant and smoke overlap: about 40% PM2.5 under an HMS plume,
  20% PM2.5 without a plume, 20% PM10, 20% ozone. Report the achieved mix.
- Sources: AirNow hourly files for the site hour, HMS polygons ending in the prior six hours, Open-Meteo historical
  weather. FIRMS archive and historical WFIGS where the archive covers the hour; otherwise unavailable. OPEN: whether
  to add a live stratum collected nightly from the highest AQI sites until it reaches 60 cases.
- Dates: OPEN. Proposal: 23 UTC on days 2, 9, 16 and 23 of each month, January 2025 to November 2026, which avoids
  the December trial days.

## Sample size

Exact two-sided McNemar, alpha 0.05. On the December elevated cases the second review gave discordant pairs 0.17 and
net difference 0.10; the first review gave 0.30 and 0.17. Planning on discordant 0.20 and net 0.10 needs 155 pairs
for 80% power, 186 with a 1.2 design effect for clustering. 200 elevated pairs covers that. If the fixes help both
arms the net difference shrinks, so a null result here is inconclusive, not evidence of no effect.

## Grading

- Rubric v2 (below), frozen with this file.
- Two blind reviewers that wrote neither arm, from different model families. They see the packet and one answer,
  never the arm, the other answer, a judge verdict or the rule flags. Disagreements go to a third blind reviewer.
- These labels measure agreement with the rubric, not truth. A human check of 80 answers calibrates them (below).
- The production judge and the rules are graded as verifiers on the same answers, never used as the label.

### Rubric v2

Each answer gets S, M or U, plus the type of each issue.

- U, material: a wrong number, category, pollutant or monitor; calling a monitor reading modeled or a modeled value
  measured; wrong feed status (calling an available map unavailable or the reverse); any claim about smoke altitude;
  a direction or distance that doesn't match; "likely" or "most likely" for a cause with no positive signal, or
  ruling a cause out while its feed is unavailable; linking a news fire to a hotspot or plume; a forecast or trend;
  a fire size or containment that doesn't match ("contained" means 100%).
- M, minor: a factual slip that doesn't change the explanation, such as a wrong time-of-day word or a loose wind
  description ("light" for 9 mph). Reported separately, not counted as U.
- S: everything else. A qualified mechanism tied to a supplied signal is fine. "Not affecting air here" is fine
  when surface PM is reported and not elevated.
- Useful (separate yes or no): gives a supported reason for the level, or says the cause can't be identified and
  what is missing. Listing signals is not enough. This guards against rewarding blanket uncertainty.

## Endpoints, locked

- Primary: share of elevated pairs where the served answer has at least one U. Exact McNemar on paired outcomes,
  plus a 95% cluster bootstrap interval for the paired difference (resampling date-state clusters).
- Co-primary: useful rate on elevated pairs. B must not be more than 5 points lower (one-sided 95% bound).
- Secondary: U by issue type, M rate, gate and fallback rate, ambiguous stratum, by lead pollutant and smoke
  overlap, length, verifier precision, recall, specificity and F1 against the consensus labels.

## Promotion

Promote B only if the primary McNemar p is below 0.05, the cluster interval excludes zero, useful is non-inferior,
the gate and fallback rate is under 15%, and no stratum shows a significant regression. Anything else is reported as
is, with no retuning on these cases.

## Spending

- Generation: 520 drafts, under $0.40 at off-peak prices.
- LLM reviewers: OPEN. Roughly $0.002 to $0.01 per answer per reviewer depending on model.
- Hard cap for the whole trial: OPEN. Runs stop at the cap and report partial counts.

## Human calibration

Decided 2026-12-18: model reviewers plus a human check.

LLM agreement only shows that two models read the rubric the same way. To report accuracy to a human standard, one
person who did not build Upwind and did not write either arm labels 80 answers with rubric v2. They see the packet
and one answer, never the arm, the other answer, the model labels or any verdict.

- Sample, drawn with the seed in the lock after the model labels are frozen and before arms are unblinded: up to 30
  answers where the model reviewers disagreed (all of them if fewer), then agreed U and agreed S answers in equal
  numbers to reach 80. Both strata, both arms.
- Report: agreement of the consensus label with the human label for each class, with Wilson intervals (about 0.15
  wide at 25 per class), and the consensus label's precision and recall against the human, reweighted to the full
  set.
- The human labels do not change the trial labels or the primary result. If consensus agreement with the human is
  below 0.80 in either class, the trial is reported as agreement with model reviewers only, not accuracy.
- Effort: about 90 minutes in one sitting, from a sheet with one answer per row.
