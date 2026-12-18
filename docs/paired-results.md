# Paired explanation results · December 18, 2026

**Keep the current writer.** The candidate improved the main outcome and introduced a source error in 8 of 50 AirNow cases. Neither the candidate nor the experimental critic is enabled for users.

The [protocol](holdout.md) was frozen locally before generation. Both prompts used the streaming writer from `6094b7c` with a prompt override, one generation per packet and random order. The model alias was `deepseek-v4-flash`. Hosted aliases can change. The saved responses are the record of this run.

## Writer

A pass requires a supported answer with the right category, leading pollutant and a specific local detail. The reviewer saw paired drafts in randomized order alongside selected packet fields, with version names and critic outputs hidden. The agent that wrote the candidate also reviewed the drafts. Style could reveal the version. No human calibration or independent adjudication has taken place.

| Cases | Current | Candidate | Gained | Lost |
|---|---:|---:|---:|---:|
| All 60 | 21 | 39 | 22 | 4 |
| 28 fresh ZIPs | 4 | 16 | 14 | 2 |
| 32 historical sites | 17 | 23 | 8 | 2 |
| PM2.5 with mapped smoke, 8 | 6 | 7 | 1 | 0 |
| PM10, 8 | 7 | 7 | 1 | 1 |
| Ozone, 8 | 3 | 7 | 4 | 0 |
| Other PM2.5, 8 | 1 | 2 | 2 | 1 |

The difference was 30 percentage points (exact two-sided McNemar p = 0.00053). The historical subset alone was inconclusive (p = 0.109). These tests treat cases as independent. Shared weather, fire events, reviewer preferences and one draw per arm limit inference. Subgroups are descriptive.

### How much changed on bad air days?

This split was chosen after review. Eleven of the 18 net gains came on Good days. For readings over 100, the candidate improved seven answers and lost two. That result is inconclusive (p = 0.18). Every reading above 100 came from the historical replay, so severity and feed availability are intertwined.

| AQI | Current | Candidate |
|---|---:|---:|
| 0–50 | 3/24 | 14/24 |
| 51–100 | 2/6 | 4/6 |
| 101+ | 16/30 | 21/30 |

In Ashland, Alabama (AQI 144), the original draft named urban or industrial particles as the likely cause. The candidate cited the light wind and missing fire and dust feeds, leaving the source unresolved. Neither packet nor draft establishes a cause.

### Other outcomes

Unsupported answers fell from 28 to 14. Ambiguous answers fell from 11 to 7. Both versions included a category, lead and local detail in 60/60 with zero writer fallbacks. The index value appeared correctly in 4 versus 60 drafts. Mean length grew from 94.5 to 97.7 words. This does not measure reader comprehension, causal attribution or the accuracy of the underlying packet.

The candidate often stopped claiming that smoke was aloft because surface particles were low. It sometimes confused a modeled atmospheric column with the source of an AQI reading. At Virgin Valley it wrote “That reading is modeled, not from a local monitor” for an AirNow monitor index of 125. The mechanism behind the error is uncertain. The source check was added **after** review. It catches selected explicit phrases and cannot verify omitted or paraphrased provenance.

## Verifier

The long DeepSeek judge saw 75 supported references and one edited claim for each. These are development cases. A positive is an unsupported answer.

| Check | TP | FN | FP | TN | Unavailable | Both right |
|---|---:|---:|---:|---:|---:|---:|
| Original rules | 39 | 36 | 0 | 75 | 0 | 39/75 |
| DeepSeek | 73 | 0 | 1 | 71 | 5 | 69/75 |
| DeepSeek with extended rules | 73 | 0 | 1 | 71 | 5 | 69/75 |

Of 145 decisions, 144 matched the constructed label. Precision was 73/74, recall 73/73, specificity 71/72 and F1 0.993. Counting four parse failures and one timeout as unsuccessful gives 144/150. The one disputed reference quoted a low-confidence smoke ranking despite negative smoke signals. It matched the ranking field but could mislead a reader. These labels test a narrow contract.

On 120 unedited drafts the separate short DeepSeek critic and rules were compared with the agent labels. Eighteen ambiguous labels were excluded. The two drafts for a case share evidence. Different prompts and targets prevent a direct estimate of the long judge's performance on these drafts.

| Check | TP | FN | FP | TN | F1 |
|---|---:|---:|---:|---:|---:|
| Short critic | 18 | 24 | 0 | 60 | 0.600 |
| Extended rules | 26 | 16 | 27 | 33 | 0.547 |
| Either flags | 28 | 14 | 27 | 33 | 0.577 |

Post-review, comparing wind text to degrees separately from fire bearings and checking source phrases changed rule detection from 26/42 to 24/42 and false alarms from 27/60 to 5/60. Some original detections flagged the wrong fact. This is a development replay. Keep these rules offline. Production uses a separate Groq judge.

## Second blind review

A second reviewer (Claude, which wrote neither prompt, the critic nor the first labels) labeled all 120 drafts from a fresh shuffle, seeing only the packet and one draft. The labels were committed in `5e4b052` before the first labels, arm order or any verdict were opened. Thirteen drafts had been seen in earlier replay output; without them agreement is similar (kappa 0.55). [Rubric and amendment](../backend/bench/data/trial-20261218/review2/rubric.md).

Agreement on supported versus not was 78% (kappa 0.57). Most disagreements were about materiality rather than facts: the first review counted time-of-day slips and loose wording as unsupported, the second counted "most likely urban" during a fire-feed outage and "contained" for a 67% contained fire. Both caught real errors the other missed.

| Labels | Current not supported | Candidate not supported | Current only | Candidate only | McNemar p |
|---|---:|---:|---:|---:|---:|
| First review | 39 | 21 | 22 | 4 | 0.0005 |
| Second review | 24 | 14 | 16 | 6 | 0.052 |
| Both agree, 35 pairs | 16 | 7 | 11 | 2 | 0.022 |
| Second review, AQI 101+ | 7 | 4 | 4 | 1 | 0.375 |

The candidate also gave a supported reason for the reading more often (44 vs 33, 13 gained, 2 lost), so the drop in errors is not from saying less. The effect is smaller under the reviewer who did not write the candidate, and neither review shows a clear difference on bad-air days.

### Where the errors came from

Under the second review every current-prompt error was one of three types: smoke altitude (14), urban or local cause by elimination (7) and news links (3). Thirteen of the 14 altitude errors were on packets where the ranker itself wrote "smoke is likely aloft", and 6 of the 7 overclaims were on packets where the ranker rated urban "high" while fire feeds were down. The writer was repeating the ranker. Every candidate error but three was calling an AirNow monitor reading modeled (9).

Fixed after review, on all 330 stored packets: no ranker or fallback text claims an altitude (was 145 ranker and 174 fallback), outages no longer count as clean readings (16 packets said "clear column" with the column unavailable), urban and stagnation can't be rated high by elimination while a fire feed is down (7), and news mentions no longer count as fire evidence. The top hypothesis changed in 3 of 330 packets. The writer and judge now get a plain measured or modeled note for the AQI. These are development fixes and need the confirmation trial.

The four rule checks with no false alarms here under either review (altitude, AQI source, wind direction, smoke-map status) now run on every answer before it is final. On these drafts they caught 21 of 36 second-review errors with no false alarms. They were written after seeing these drafts, so expect lower precision on new data.

### Verifiers on the same drafts

`python -m backend.bench.natural` reproduces this. Positive means unsupported. Ambiguous labels are left out. The full judge is the production prompt (`88397656250f`) run on DeepSeek; Groq stopped at its daily quota after 34 and 28 drafts, too few to compare.

| Verifier | Second review P / R / spec / F1 | Both reviews agree P / R / spec / F1 | Unavailable |
|---|---|---|---:|
| Current rules | 0.77 / 0.64 / 0.92 / 0.70 | 0.82 / 0.74 / 0.91 / 0.78 | 0 |
| Claim gate (4 rules) | 1.00 / 0.58 / 1.00 / 0.74 | 1.00 / 0.68 / 1.00 / 0.81 | 0 |
| Short critic | 0.89 / 0.47 / 0.98 / 0.62 | 1.00 / 0.55 / 1.00 / 0.71 | 0 |
| Full judge, any fail | 0.36 / 0.36 / 0.72 / 0.36 | 0.41 / 0.39 / 0.71 / 0.40 | 1 |
| Full judge, grounding fail only | 0.63 / 0.28 / 0.93 / 0.39 | 0.75 / 0.29 / 0.95 / 0.42 | 1 |

The full judge's 0.993 F1 on edited references does not carry over to natural drafts, where it is close to chance (kappa 0.08 against either review). Two reasons:

- 20 of its 37 fails were style only: the draft named PM2.5, PM10, µg/m³ or AirNow, which the writer prompt allows. Production replaced those supported answers with the fallback. Since `99258da` only a grounding failure or the claim gate replaces an answer.
- It caught 9 of 14 errors the writer made on its own and 1 of 22 errors copied from ranker text. The judge checks claims against the packet, and the packet said smoke was likely aloft or that urban sources were the likely cause. A grounding judge can't catch an error that is in its evidence, so those had to be fixed in the ranker.

### Dev rerun with the fixed ranker

Same 60 cases and prompts, ranker and provenance note at `fff5a3a`, one new draft per arm ([trial-20261218-dev2](../backend/bench/data/trial-20261218-dev2)). Only deterministic checks so far, because the reviewer wrote the fixes.

| | Current prompt before | after | Candidate before | after |
|---|---:|---:|---:|---:|
| Mentions smoke aloft | 15 | 0 | 2 | 0 |
| Claim gate flags | 13 | 3 | 8 | 2 |
| AirNow reading called modeled | 0 | 0 | 8 | 0 |
| Any rule flag | 18 | 13 | 12 | 6 |

Every candidate answer on an AirNow case now says it is a measured monitor reading. The current prompt still calls urban sources "most likely" in 7 drafts when urban ranks first at medium. `0903ece` drops urban to low when two fire feeds are down and no tracer gas supports it; those packets have not been regenerated.

## Data and reproduction

The 28 public ZIPs were sampled from the US pgeocode index with seed 419765, choosing one distant ZIP from each selected state and favoring cities with more ZIPs. All returned evidence, 24 Good and 4 Moderate. Ten used Open-Meteo. Thirty of the 32 historical cases exceeded Moderate. These deliberately selected monitor hours have fewer feeds than a live request. The sample has no traffic weighting.

The [trial directory](../backend/bench/data/trial-20261218) includes packet hashes, prompts, blind IDs, decisions, labels, source URLs and SHA-256 hashes. The archived [AirNow hourly files](https://files.airnowtech.org/), [NOAA smoke polygons](https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/Shapefile/) and [Open-Meteo weather](https://open-meteo.com/en/docs/historical-weather-api) reproduced 32/32 packets locally. Some polygon rings triggered orientation warnings. A separate ring parity check agreed on status and density at all selected sites. Archive revisions can break byte matching.

Run `python -m backend.bench.trial_report` for the saved dashboard results. Use `python -m backend.bench.review_replay` to inspect new rule decisions. Optional archive reconstruction uses pyshp 3.0.3 and `python -m backend.bench.archive_replay --download`. The latter fetches public data into `bench_data/` and rejects changed files. No model calls are needed.

The account balance decreased by about $0.29 over the experiment, covering 150 control requests, 120 writer requests and 120 critic requests. Balance deltas are approximate. The dollar reserve is a conservative estimate based on the rates used for this run. It is separate from production cost per explanation.

For a confirmation trial, use new dates and sites. Keep the same paired protocol, require correct provenance on both modeled and observed readings, and obtain a second blind review of ambiguous and disputed cases. This set is now available for regression testing only.
