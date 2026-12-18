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

## Data and reproduction

The 28 public ZIPs were sampled from the US pgeocode index with seed 419765, choosing one distant ZIP from each selected state and favoring cities with more ZIPs. All returned evidence, 24 Good and 4 Moderate. Ten used Open-Meteo. Thirty of the 32 historical cases exceeded Moderate. These deliberately selected monitor hours have fewer feeds than a live request. The sample has no traffic weighting.

The [trial directory](../backend/bench/data/trial-20261218) includes packet hashes, prompts, blind IDs, decisions, labels, source URLs and SHA-256 hashes. The archived [AirNow hourly files](https://files.airnowtech.org/), [NOAA smoke polygons](https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/Shapefile/) and [Open-Meteo weather](https://open-meteo.com/en/docs/historical-weather-api) reproduced 32/32 packets locally. Some polygon rings triggered orientation warnings. A separate ring parity check agreed on status and density at all selected sites. Archive revisions can break byte matching.

Run `python -m backend.bench.trial_report` for the saved dashboard results. Use `python -m backend.bench.review_replay` to inspect new rule decisions. Optional archive reconstruction uses pyshp 3.0.3 and `python -m backend.bench.archive_replay --download`. The latter fetches public data into `bench_data/` and rejects changed files. No model calls are needed.

The account balance decreased by about $0.29 over the experiment, covering 150 control requests, 120 writer requests and 120 critic requests. Balance deltas are approximate. The dollar reserve is a conservative estimate based on the rates used for this run. It is separate from production cost per explanation.

For a confirmation trial, use new dates and sites. Keep the same paired protocol, require correct provenance on both modeled and observed readings, and obtain a second blind review of ambiguous and disputed cases. This set is now available for regression testing only.
