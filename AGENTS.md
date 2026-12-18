# Benchmark checks

Read [docs/benchmark.md](docs/benchmark.md) before changing a feed, ranking, writer or verifier.

- Run `python -m backend.bench.replay` for source selection changes.
- Run `python -m backend.bench score --out base.json` before editing rules and repeat with a new output file afterwards.
- Use fresh drafts for writer changes, fresh verdicts for judge changes and fresh evidence for ranking changes. Keep frozen inputs unchanged during a comparison.
- Compare reports with `python -m backend.bench compare base.json candidate.json`. Incomplete or mismatched inputs can also cause a nonzero exit.
- Run `python -m pytest tests/ -q` before submitting.

Network benchmarks consume provider quota. Keep credentials and all live user data out of fixtures.
