# Confirmation trial

Frozen by `python -m backend.bench.confirm freeze`, which writes backend/bench/data/confirmation/lock.json with the
digest of this file, the cases, both arms' code and prompts, the reviewer prompt and models, and the spend cap.
Generation and review refuse to run if any of those change.

Status: retired before generation. In a separate run on these cases, arm B's claim gate replaced 151 of 260 answers
for wind direction, and none of those were wrong directions (fixed in wind.py). The gate was then changed on the
same answers, so these 260 cases are development data now. A new trial needs new dates and a new freeze.

## Question

On bad-air hours, does the new pipeline give fewer answers with a material unsupported claim than the current
pipeline, without becoming less useful?

- A, current: writer prompt, ranker and fallback at ad7f8f0. No provenance note, no claim gate.
- B, new: ranker, provenance note, fallback and claim gate at the frozen commit, with the writer prompt in
  backend/bench/candidate.txt. It was chosen on the December dev rerun, where it had 2 claim-gate flags and 6
  drafts with any rule flag against 3 and 13 for the current prompt.
- Both arms: same evidence per case, deepseek-v4-flash, temperature 0.4, 280 output tokens, one attempt each,
  random order. Raw drafts are kept. The served text for B is the draft after the claim gate. Fallbacks count.

Ranker output is recomputed for each arm from the same captured signals, so the arms differ only in code and prompt.

## Cases

Built by `python -m backend.bench.confirm build` from public archives, with no model calls. `check` rebuilds them
and compares every input hash and case.

- Dates: 23 UTC on days 2, 9, 16 and 23 of each month, January 2025 to November 2026 (92 hours). None is a December
  trial day. Dates with no FIRMS archive for that day and the day before are dropped and listed.
- Sites: US AirNow sites with a state, excluding every December trial site and anything within 0.25 degrees of a
  December trial site or one of the 210 dev captures.
- Elevated stratum, primary: 200 site hours with AQI 101 or higher. Cells filled in turn from a seeded shuffle:
  80 PM2.5 under an HMS plume, 40 PM2.5 without one, 40 PM10, 40 ozone. Unfilled places are topped up from any
  cell in the same shuffled order. The achieved mix is reported, not forced.
- Ambiguous stratum, secondary: 60 site hours with AQI 51 to 100 where the smoke map, the particle column or the
  hotspot feed shows something or is down, taken in seeded order.
- Clustering: at most 2 sites per date and state in each stratum, at most 25% of the elevated stratum from one
  state, each site once. Sites in the same cluster share weather and smoke, so they are not independent.
- Evidence: AirNow hourly file for the site hour, HMS polygons ending in the six hours before, Open-Meteo
  historical weather, Open-Meteo hourly aerosol optical depth, and VIIRS hotspots from the FIRMS archive for the
  48 hours before the hour. Like live, it uses all three VIIRS satellites, each from its near-real-time product
  when the archive still has the day, otherwise standard processing. Detections after the hour are dropped.
  Local monitors, WFIGS, alerts and news are unavailable.
- Many HMS shapes are stored as interior rings only. The build re-checks every case's plume status and density with
  an even-odd test over all rings and lists any case where the two disagree.
- Each case stores the evidence once and both rankings: arm A from score.py at ad7f8f0, arm B from the build
  commit. Each arm's own llm module turns that into writer input at generation.
- Feeds matter here. The December historical packets had FIRMS and the particle column unavailable, so every one
  was an outage case. On 300 elevated pool cases with those two feeds down, the two rankings disagree on the top
  cause or its confidence in 153; with all feeds up and quiet they agree in all 300.
- As built at 619dcf3 ([selection.json](../backend/bench/data/confirmation/selection.json)): 200 elevated cases in 144
  date-state clusters (74 PM2.5 under a plume, 40 PM2.5 without, 52 ozone, 34 PM10; CA 43, TX 13, AZ 12) and 60
  ambiguous cases in 58 clusters. PM10 fell short of 40 because only 81 PM10 site hours qualified. Hotspot data
  came from three satellites in 258 cases and two in 2. The ring check found no disagreement. The AirNow files
  match an independent download, and both rankings reproduce from the stored evidence.
- What the arms differ on, measured before any generation: with full feeds the top cause and its confidence are
  the same in 259 of 260 cases, but the ranking text differs in 209. Arm A's ranking says smoke is aloft in 61
  cases and arm B's in none. So this trial mostly tests the ranking text, provenance note, fallback and gate, not
  a change of cause.
- Live stratum: not part of this trial. Live cases can be added later as a separate, separately reported trial.

## Sample size

Exact two-sided McNemar, alpha 0.05. On the December elevated cases the second review gave discordant pairs 0.17 and
net difference 0.10; the first review gave 0.30 and 0.17. Planning on discordant 0.20 and net 0.10 needs 155 pairs
for 80% power, 186 with a 1.2 design effect for clustering. 200 elevated pairs covers that. If the fixes help both
arms the net difference shrinks, so a null result here is inconclusive, not evidence of no effect.

## Grading

- Rubric v2 (below), frozen with this file.
- Reviewers, none of which wrote either arm: r1 gpt-oss-120b on Groq, r2 deepseek-v4-flash with thinking off, and
  r3 Qwen 3.8 27B on Groq for answers where r1 and r2 disagree on U or on useful, or where one failed twice.
  r2 is the writer model for both arms, so any preference for its own text applies to both.
- Prompt: backend/bench/reviewer.txt, which states rubric v2. Each reviewer sees one served answer and the
  evidence: location, observation with its measured or modeled note, and signals. No ranking, so both arms'
  answers are judged against the same evidence. Never the arm, the other answer, a judge verdict or the rule flags.
- Consensus: r1 and r2 when they agree, otherwise the majority of all three. An answer still unresolved drops its
  pair from the primary analysis, and the count is reported.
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

- Hard cap: $3 for all generation and review, approved 2026-12-18. Each record keeps its cost; review costs come
  from returned token counts, generation from a size estimate at DeepSeek's peak price.
- Each job refuses to start if what is spent plus its own estimate passes the cap. Order: generation, r1, r2, r3,
  then the production judge as a verifier on the served answers if the cap still covers it.
- Expected: generation about $0.40, r1 about $0.80, r2 about $0.50, r3 about $0.70.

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
