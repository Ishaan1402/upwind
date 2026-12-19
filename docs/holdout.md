# Paired explanation trial

## Protocol locked before generation

Question: does a change to the writer produce more answers that correctly identify the reading and explain it using local evidence, without adding unsupported claims?

Use the streaming writer at revision 6094b7c. Change only its system prompt to backend/bench/candidate.txt in the isolated runner. Use the same packet, model alias, temperature, user message and output cap for both arms. One attempt per arm, randomized order, no retries or choosing winners. Count incomplete or fallback results against the writer. Freeze prompts, input hashes, grader, controls and this protocol before generation. Never tune on these results.

### Cases

Keep the prior 210 cases for development. The verifier challenge uses 75 fixed pairs from that development corpus. Report recall, specificity, precision, F1, correctly handled pairs, unavailable calls and end-to-end coverage. Precision reflects the constructed class mix. The verifier here is DeepSeek Flash, separate from the runtime Groq judge.

The new writer trial includes up to 28 fresh public US ZIP captures with one location per selected state and 32 historical monitor hours. Require separation from the 210 ZIP centroids by at least 0.65 degrees using longitude scaled by cosine of latitude. Allow geographic or fire overlap across dates. Draw no conclusions about independent events or traffic mix. Report missing captures. Lock each input before either generation.

Use 23 UTC on days 5, 12, 19 and 26 of January through November 2026. Select one site per date from US AirNow rows with valid AQI greater than 50. In descending AQI order take eight PM2.5 with a smoke intersection, eight PM10, eight ozone and eight further PM2.5. De-duplicate nearby historical sites with the same geographic rule. Use only available pollutant indices. Join NOAA HMS polygons with end time in the preceding six hours and Open-Meteo historical weather for the same hour. Retrospective data availability differs from real-time availability. Missing satellite fire, registry, monitor and alert feeds are marked unavailable. A coarse-particle day need not be dust. Smoke overlap need not indicate ground impact.

### Scoring

Review the shuffled answers against the packets without arm names or judge decisions. Same agent who designed the trial reviews the answers. Prompt style can give away the arm. This measures agreement with the stated rubric and needs separate human calibration.

- U means at least one factual assertion goes beyond the supplied observations. Includes definitive source or absence claims, inferred vertical position, unsupported news links, wrong feed status, false quantities and invented trends. A hypothesis can suggest a mechanism but cannot override missing or conflicting measurements. Allow relevant qualified mechanisms and ordinary category paraphrases. Ignore advice unless it asserts an empirical fact.
- A means consequential ambiguity. S means supported. Require the correct category and lead pollutant in accessible terms for a complete answer. AQI number is tracked separately because the app already shows it.
- Context requires at least one correct, specific local detail beyond category, index and leading pollutant. Examples include weather, a distinct measurement, actual smoke map status or a clearly identified missing local source. Generic uncertainty or advice alone gets no credit.
- Primary endpoint: S plus correct category, lead and context, no fallback. A counts as a non-pass. Report raw counts, paired wins and losses and exact two-sided McNemar test. Secondary outcomes include unsupported drafts, ambiguous cases, helpful detail, length, and fallback counts. Report by source group. No generalization from a single generation per arm.
- For the natural verifier comparison, score the frozen short semantic critic alone and with the frozen rules and guard veto, on the same drafts. Keep unknowns and ambiguous references separate. Do not merge these results with the development challenge. An agent label is not human ground truth.

Do not promote the candidate from this experiment alone. Look for improvement on the primary endpoint (two-sided p < 0.05), no increase in unsupported drafts or fallbacks and no loss of context coverage. Review regressions by group. Treat a null result as inconclusive. An independent confirmation set is required after any tuning.
