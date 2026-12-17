# Releasing Upwind

Every push to main must pass the Python suite, browser transport tests, frontend build and a live evaluation of the same SHA before the deployment job can start. The nightly run repeats the evaluation independently. A previous green night cannot qualify a new SHA. The dashboard job never updates application code.

## Decision rule

Run `python -m backend.release_eval` in a scratch directory with this revision on PYTHONPATH and the configured DeepSeek and Groq keys. This consumes provider tokens. It writes corpus.json, controls.json and quality.json. The live check uses the same streaming generator as the site with fixed evidence. It does not call the full public endpoint.

- All ten fixed scenarios must return complete model text with a binary judge response and grounding field. A generation fallback, missing case, duplicate or unavailable rating blocks release. At least nine of the ten must be grounded.
- Six historical station-days rotate daily, one per error type. The judge sees both a supported candidate and one altered claim in independent requests. Both judgments must be correct in at least five pairs. All twelve ratings must be present. The full set rotates over six UTC days. The broad writing-style verdict is diagnostic and has its own count.
- These are initial engineering thresholds. They tolerate one error per group and are not statistical estimates of accuracy. Inspect the failed cases and provider status before retrying. Never lower a threshold to ship a particular build. The release workflows reserve Qwen 3.8 27B on Groq for this check, separate from the GPT-OSS runtime judges. A single candidate run must use the configured judge throughout. A rate limit can retry an unavailable call once, but never rerolls an unfavorable rating. To switch the release judge, change JUDGE_MODEL for both workflows and rerun the whole gate. Keep model-specific scores separate.

The 36 paired inputs in backend/release_pairs.json come from the December Upwind retrospective. EPA AQS hourly 88101 records from 2023–25 were averaged at noon, 1 and 2 pm local standard time, with at least two reporting neighbors within 100 km. NOAA HMS smoke overlaps used polygons ending 3–24 hours before the 4 pm assessment. The packet dates and sites are distinct. The answers are controlled text with one changed claim about a number, trend, cause, neighboring monitors, plume map or geographic scope. Labels describe fidelity to the packet, not cause or human agreement. These cases are regression tests after development, not a holdout.

## Delivery measurements

Use `python -m backend.metrics report --days 30 --out metrics.json`. The delivery section separates POST and streaming. Its p95s are nearest-rank across completed responses with new telemetry in the retained window. The clock starts at server-side evidence collection, after request validation. First text is first nonempty output, completion is the final server answer before serialization. Neither includes browser rendering or the later judge. The original total_ms field measures collection and scoring only. Failed requests and abandoned streams are outside the completion denominator.

Fallback delivered counts final replacement text, including later cache hits. A post-stream judge rejection can update the cache only if its original text is still current. That replacement is counted separately and never recorded as a fallback served to the original reader. An interrupted generation is replaced by a complete fallback and is never cached. The browser discards partial text on a broken connection and offers retry.

After release, check /health for the expected revision, then use a live ZIP search and open the briefing. A successful workflow proves the checks ran. It cannot guarantee provider uptime.
