# Notes for agents

Before and after a change to data sources, scoring, the writer prompt or the judge, run the benchmark and compare. See `docs/benchmark.md`.

```
python -m backend.bench score --out /tmp/base.json
# make the change
python -m backend.bench score --out /tmp/cand.json        # add --drafts after `write` for writer changes
python -m backend.bench compare /tmp/base.json /tmp/cand.json
```

A non-zero exit from `compare` means a metric got worse beyond its uncertainty. Do not edit `backend/bench/data/` to make a comparison pass. Add new cases with `capture` and rebuild the suite with `suite` in a separate commit.

Tests: `pytest -q`. Network calls need keys in `.env` (see `.env.example`).
