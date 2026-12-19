"""Create public CI records from fixed fixtures only. Never export live narratives."""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from backend.engine.score import score_hypotheses
from backend.eval_corpus import CORPUS
from backend.llm import SYSTEM_PROMPT, WRITER_MODEL
from backend.llm_judge import JUDGE_SYSTEM_PROMPT
from backend.release_eval import BLOCKING_KINDS, MIN_GROUNDED, MIN_PAIRS, fixed_pairs


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def load(path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def bench_summary(root):
    """Headline benchmark numbers for the run history. None when the job did not run."""
    weekly = load(root / "weekly-summary.json", None)
    if weekly:
        current = weekly["current"]
        n = current["n"]
        if weekly["schema"] != 1 or not isinstance(n, int) or n <= 0:
            raise ValueError("invalid weekly summary")
        rates = {}
        for key in ("unsupported", "useful", "fallback"):
            value = current[key]
            if value["n"] != n or not isinstance(value["k"], int) or not 0 <= value["k"] <= n:
                raise ValueError("inconsistent weekly counts")
            rates[key] = {"k": value["k"], "n": n}
        return dict(answers=n, weekly=rates, regressions=[
            k for k in ("unsupported", "useful") if (weekly.get("paired") or {}).get(k, {}).get("regressed")
        ])
    cand = load(root / "candidate.json", None)
    if not cand:
        return None
    from backend.bench.score import compare

    base = load(root / "base.json", None)
    w = cand["writer"]
    judged = {a: j["flagged"] for a, j in w.get("judged", {}).items()}
    arms = {a: dict(n=m["n"], recall=m["recall"]["value"], specificity=m["specificity"]["value"], f1=m["f1"])
            for a, m in cand["verifier"].items() if m["n"] and a != "rules"}
    return dict(
        answers=w["answers"],
        fallback=w["fallback"]["value"],
        wrong_claims=w["checked_claim_errors"],
        flagged=judged,
        verifier=arms,
        writer=cand["meta"].get("writer"),
        judge_prompt=cand["meta"].get("judge_prompt"),
        regressions=[r["metric"] for r in compare(base, cand)["rows"] if r["regression"]] if base else None,
    )


def make(root, run_id, attempt, sha, kind, status, at):
    if not re.fullmatch(r"\d+-\d+", f"{run_id}-{attempt}") or not re.fullmatch(
        "[0-9a-f]{40}", sha
    ):
        raise ValueError("bad workflow identity")
    rows = load(root / "corpus.json", [])
    controls = load(root / "controls.json", [])
    summary = load(root / "quality.json", {})
    if summary and summary["sha"] != sha:
        raise ValueError("artifact revision mismatch")
    evidence = {}
    for c in CORPUS:
        h, q = score_hypotheses(c["observation"], c["signals"])
        evidence[c["name"]] = {
            k: c[k] for k in ("location", "observation", "signals")
        } | dict(hypotheses=h, open_questions=q)
    selection = fixed_pairs()
    pairs = {c["id"]: c for c in selection}
    cases = []
    for r in rows + controls:
        v = r["verdict"]
        rating = v.get("grounded") if v.get("verdict") in ("pass", "fail") else None
        if "scenario" in r:
            name = r["scenario"]
            packet = evidence[name]
            if r.get("evidence", packet) != packet:
                raise ValueError("unexpected evidence")
            text = r["narrative"]
            expected = True
            fallback = r["fallback"]
        else:
            c = pairs[r["id"]]
            name = (
                c["kind"]
                + " · "
                + ("supported" if c["expected"] == "pass" else "altered")
            )
            text, packet = c["text"], {"signals": c["facts"]}
            expected = c["expected"] == "pass"
            fallback = False
        issue = (
            "fallback"
            if fallback
            else "unjudged"
            if type(rating) != bool
            else "unexpected verdict"
            if rating != expected
            else None
        )
        cases.append(
            dict(
                name=name,
                issue=issue,
                text=text,
                evidence=packet,
                expected=expected,
                grounded=rating,
                judge=v.get("judge_model"),
                writer_ms=r.get("writer_ms"),
                checks=[
                    dict(
                        claim=x.get("claim"),
                        evidence=x.get("evidence"),
                        supported=x.get("supported"),
                    )
                    for x in v.get("checks", [])
                    if isinstance(x, dict)
                ],
            )
        )
    complete = bool(
        summary
        and len(rows) == len(evidence) == len({x["scenario"] for x in rows})
        and len(controls) == len(pairs) == len({x["id"] for x in controls})
    )
    # Recompute both halves of each control pair from the archived verdicts.
    decisions = {r["id"]: r["verdict"].get("grounded") for r in controls}
    correct_pairs = sum(
        all(
            decisions.get(c["id"]) is (c["expected"] == "pass")
            for c in selection
            if c["kind"] == kind
        )
        for kind in {c["kind"] for c in selection} & BLOCKING_KINDS
    )
    passed = (
        complete
        and status == "success"
        and summary.get("passed") is True
        and all(c["issue"] not in ("unjudged", "fallback") for c in cases)
        and len({c["judge"] for c in cases}) == 1
        and all(c["judge"] for c in cases)
        and summary.get("grounded") == sum(c["grounded"] is True for c in cases[:10])
        and summary["grounded"] >= MIN_GROUNDED
        and summary.get("blocking_pairs_correct") == correct_pairs >= MIN_PAIRS
    )
    durations = [
        r["writer_ms"]
        for r in rows
        if r.get("writer_ms") is not None and not r["fallback"]
    ]
    return dict(
        schema=1,
        key=f"{run_id}-{attempt}",
        kind=kind,
        sha=sha,
        at=at,
        result="passed"
        if passed
        else "incomplete"
        if not complete or any(c["issue"] == "unjudged" for c in cases)
        else "failed",
        errors=(summary.get("errors", []) + (["Benchmark " + os.environ["BENCH_STATUS"]]
                if os.getenv("BENCH_STATUS") not in (None, "success") else []))
        or ([] if passed else ["Workflow or artifact incomplete"]),
        grounded=summary.get("grounded"),
        pairs=correct_pairs if complete else None,
        thresholds=dict(grounded=MIN_GROUNDED, pairs=MIN_PAIRS, pair_count=len(BLOCKING_KINDS)),
        judged=sum(c["grounded"] is not None for c in cases),
        suite=fingerprint([evidence, selection]),
        writer=WRITER_MODEL,
        prompt=fingerprint(SYSTEM_PROMPT),
        judge=", ".join(sorted({c["judge"] for c in cases if c["judge"]})) or None,
        judge_prompt=fingerprint(JUDGE_SYSTEM_PROMPT),
        writer_ms=median(durations) if durations else None,
        cases=cases,
        probes=load(root / "probes.json", []),
        bench=bench_summary(root),
    )


if __name__ == "__main__":
    env = os.environ
    record = make(
        Path("eval-results"),
        env["GITHUB_RUN_ID"],
        env["GITHUB_RUN_ATTEMPT"],
        env["GITHUB_SHA"],
        env["RUN_KIND"],
        env["GATE_STATUS"],
        datetime.now(timezone.utc).isoformat(),
    )
    Path(record["key"] + ".json").write_text(json.dumps(record, indent=2) + "\n")
