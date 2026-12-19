# Confirmation trial 2

Trial 2 is finished: `generate` and `review` now refuse to run because the code has moved on from the frozen lock, and `python -m backend.bench.confirm replay --trial 2` is how it is checked from here.

Frozen by `python -m backend.bench.confirm freeze --trial 2`. That writes backend/bench/data/confirmation-2/lock.json
with the digest of this file, the cases, both arms' code and prompts, the reviewer prompt and models, and the cap.
Generation and review refuse to run if any of those change.

## Why a second trial

Trial 1 (docs/confirmation.md) can't count. Arm B's claim gate replaced 151 of 260 answers for wind direction, and
none of those directions were wrong. The gate was then changed and re-run on the same answers. Its 260 cases are
development data now, and so are its answers and labels. What was fixed using them, before this freeze:

- Wind direction check: phrases are found by context, with half a sector of slack, and the writer gets the
  direction as a name (7c55915).
- Fallback: urban sources and medium-confidence causes are no longer stated as findings (4e23ff0).
- Reviewers: trial 1's tie-breaker called every empty answer useful. Both reviewers below were checked on answers
  with planted errors first (backend/bench/reviewer_check.py). Gemini 3.5 Flash caught 55 of 55 and gpt-oss-120b
  65 of 65. Neither marked a clean answer U, except where the clean answer was itself wrong, and both marked every
  empty answer not useful. The planted errors are easy, so this shows they check claims against the evidence, not
  that they catch subtle mistakes.

## Question

On bad-air hours, does the new pipeline give fewer answers with a material unsupported claim than the current
pipeline, without becoming less useful?

- A, current: writer prompt, ranker and fallback at ad7f8f0. No provenance note, no claim gate.
- B, new: ranker, provenance note, fallback and claim gate at the frozen commit, writer prompt
  backend/bench/candidate.txt (unchanged since trial 1).
- Both arms: same evidence per case, deepseek-v4-flash, temperature 0.4, 280 output tokens, one attempt each,
  random order, through the production streaming path. The served text for B is the draft after the claim gate.
  Fallbacks count.

## Cases

- 130 elevated site-hours (AQI 101+) from AirNow hourly files at 23 UTC on days 7, 14, 21 and 28 of each month,
  January 2025 to November 2026. These days are clear of trial 1 (2, 9, 16, 23) and the December trial (5, 12, 19,
  26 of 2026).
- Target quotas were smoke over PM2.5 52, other PM2.5 26, PM10 26, ozone 26, filled in order and topped up from any
  cell. At most 2 per date and state, at most 25% from one state. Sites from the dev captures, the December trial
  and trial 1 are excluded, with anything within 0.25 deg.
- The pool was smaller than planned: 206 elevated site-hours (smoke 48, other PM2.5 81, ozone 65, PM10 12). After
  the caps the built cases are smoke 26, other PM2.5 56, ozone 40, PM10 8, in 100 clusters. Seen before freezing,
  before any generation. The primary endpoint pools all 130, so the smoke and PM10 cells are descriptive only.
- No ambiguous stratum. The money left buys 130 pairs, and they go to the primary endpoint.
- Evidence is rebuilt from archives as in trial 1: AirNow, NOAA HMS, FIRMS from all three satellites (detections
  after the hour dropped), Open-Meteo weather and AOD. Built by `python -m backend.bench.confirm build --trial 2`,
  reproducible with `check --trial 2`.

## Sample size

Exact two-sided McNemar, alpha 0.05. In trial 1 the discordant share was about 0.36 and the net difference 0.165,
which needs about 105 pairs for 80% power. 130 pairs gives about 90% at that effect, and about 70% at a net 0.12.
B has to win under each reviewer separately, which costs some power. A null result is inconclusive.

## Grading

- Rubric v2, as in docs/confirmation.md and backend/bench/reviewer.txt.
- r1 gemini-3.5-flash (Gemini API, thinking off), r2 openai/gpt-oss-120b (OpenRouter, medium reasoning). Neither
  is from the DeepSeek family. No third reviewer.
- Each sees one served answer and the evidence (location, observation with its measured or modeled note, signals),
  never the arm, the ranking, the other answer or any flag.
- A call that fails or doesn't parse is retried on the next run. Pairs still missing a label are reported, and the
  trial doesn't pass with any missing.

## Endpoints, locked

For each reviewer on its own:

- Primary: share of pairs where the served answer is U. Exact McNemar, and a 95% cluster bootstrap interval for B
  minus A, resampling date-state clusters.
- Co-primary: useful rate. B may not be more than 5 points lower (one-sided 95% bound).
- Secondary: U where both reviewers say U, U by cell, gate and fallback rate in B, kappa between reviewers.

## Promotion

Promote B only if, under both reviewers, the primary p is below 0.05 with the interval below zero, useful is
non-inferior and no cell is significantly worse; and B's gate plus fallback rate is under 15%; and no labels are
missing. Anything else is reported as is, with no retuning on these cases. `python -m backend.bench.confirm score
--trial 2` computes all of it into results.json.

## Spending

- Spent before this trial, of the $3 approved: about $1.56 on trial 1 and $0.33 on the reviewer check.
- Hard cap for this trial: $0.95, including failed calls. Each job refuses to start if what is spent plus its
  estimate passes the cap.
- Expected: generation about $0.30, r1 about $0.35, r2 about $0.25.

## Human calibration

As in docs/confirmation.md: one person outside the project labels 80 answers, drawn after the model labels are
frozen and before unblinding: up to 30 where the reviewers disagree, then agreed U and agreed S in equal numbers.
Until that is done, results are reported as agreement with model reviewers, not accuracy.
