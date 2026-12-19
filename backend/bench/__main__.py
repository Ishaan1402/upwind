"""Benchmark command line. Run from the repo root: python -m backend.bench <command>.

Typical loop for a change to the app:

  python -m backend.bench score --out base.json            # current build, offline
  (make the change)
  python -m backend.bench write --out runs/cand-drafts.jsonl   # needs DEEPSEEK_API_KEY
  python -m backend.bench score --drafts runs/cand-drafts.jsonl --out cand.json
  python -m backend.bench compare base.json cand.json      # exit 1 on a regression
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from backend.bench import cases as cs
from backend.bench import mutate, score

DATA = cs.DATA
SUITE = DATA / "suite-v1.jsonl.gz"
VERDICTS = DATA / "verdicts-v1.jsonl"
REVIEW = DATA / "review-20261218.tsv"


def _env():
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def load_suite(cases):
    """The suite is rebuilt from the cases every time. Ids hash the text and
    evidence, so verdicts only count for the exact item they were given on."""
    return mutate.build_suite([{"id": c["id"], "packet": c["packet"], "draft": None if c.get("fallback") else c.get("draft")} for c in cases])


def load_review():
    if not REVIEW.exists():
        return None
    out = {}
    for line in REVIEW.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            case, label = line.split("\t")[:2]
            out[case] = label
    return out


def cmd_suite(a):
    cases = cs.load_cases(Path(a.cases))
    items = mutate.build_suite([{"id": c["id"], "packet": c["packet"], "draft": None if c.get("fallback") else c.get("draft")} for c in cases])
    cs.write_jsonl(Path(a.out), items)
    print(f"{len(items)} items -> {a.out}")


def valid_drafts(path, packets):
    rows = {}
    for d in cs.read_jsonl(Path(path)):
        cid = d["case"]
        if cid in rows or cid not in packets or d.get("packet_hash") != mutate.digest(packets[cid]):
            raise ValueError("duplicate, unknown or stale draft for " + cid)
        if not d.get("draft", "").strip() or type(d.get("fallback")) is not bool:
            raise ValueError("missing draft or fallback status")
        rows[cid] = d
    if not rows or len({r["writer"] for r in rows.values()}) != 1:
        raise ValueError("missing drafts or mixed writers")
    return rows


def cmd_score(a):
    attempts = cs.load_cases(Path(a.cases), usable_only=False)
    cases = [c for c in attempts if c.get("ok") and c.get("packet")]
    drafts = None
    if a.drafts:
        drafts = valid_drafts(a.drafts, {c["id"]: c["packet"] for c in cases})
    items = load_suite(cases)
    verdicts = [v for f in (a.verdicts or [str(VERDICTS)]) for v in cs.read_jsonl(Path(f))]
    from backend.bench.judges import prompt_version
    # The saved answers retain their original prompt identity across releases.
    writer = "unknown"
    if Path(a.cases).resolve() == cs.DEFAULT_CASES.resolve():
        import hashlib
        lock = json.loads((DATA / "trial-20261218" / "lock.json").read_text())
        prompt = lock["prompts"]["baseline"]
        writer = lock["model"] + ":" + hashlib.sha256(prompt.encode()).hexdigest()[:12]

    meta = {"cases": str(a.cases), "drafts": a.drafts or "captured", "judge_prompt": prompt_version(), "writer": writer}
    verdicts = [v for v in verdicts if v.get("prompt") == meta["judge_prompt"]] if not a.any_prompt else verdicts
    if drafts:
        meta["writer"] = next(iter(drafts.values()))["writer"]
    # The review is tied to the exact original text and packet, never just a ZIP.
    original = {mutate.draft_id(c["id"], c["draft"], c["packet"]) for c in cs.load_cases()}
    reviewed = load_review() or {}
    matched = {it["case"]: reviewed[it["case"]] for it in items
               if it["id"] in original and it["case"] in reviewed}
    r = score.report(attempts, items, verdicts, drafts, matched, meta)
    Path(a.out).write_text(json.dumps(r, indent=1, sort_keys=True))
    print(summary(r))


def summary(r):
    w, s = r["writer"], r["source"]["by_source"]
    lines = [f"answers {w['answers']}  fallback {_pct(w['fallback'])}  rule flags {_pct(w['checked_claim_errors'])}"]
    for arm, j in sorted(w.get("judged", {}).items()):
        lines.append(f"answers flagged by {arm}: {_pct(j['flagged'])}")
    for src, row in sorted(s.items()):
        lines.append(f"source {src}: {row.get('disagreements',0)}/{row['referenced']} reference disagreements "
                     f"{row['fields'].get('pollutant_map',0)}/{row.get('maps_checked',0)} map inconsistencies")
    for arm, m in sorted(r["verifier"].items()):
        if m["n"]:
            lines.append(f"verifier {arm}: n={m['n']} tp={m['tp']} fn={m['fn']} fp={m['fp']} tn={m['tn']} "
                         f"recall={_pct(m['recall'])} specificity={_pct(m['specificity'])} f1={m['f1'] if m['f1'] is None else round(m['f1'], 3)}")
    return "\n".join(lines)


def _pct(m):
    if not m or m.get("value") is None:
        return "n/a"
    return f"{100 * m['value']:.1f}% [{100 * m['lo']:.1f}, {100 * m['hi']:.1f}] ({m['k']}/{m['n']})"


def cmd_publish(a):
    """Public summary for /evidence. ``--after`` adds source rows from a later capture."""
    r = json.loads(Path(a.report).read_text())
    cases = {c["id"]: c for c in cs.load_cases(Path(r["meta"]["cases"]))}
    items = {it["id"]: it for it in load_suite(list(cases.values()))}
    sources = []
    for label, rep in (("captured", r), ("follow-up", json.loads(Path(a.after).read_text()) if a.after else None)):
        if not rep:
            continue
        for src, row in sorted(rep["source"]["by_source"].items()):
            sources.append({"source": src, "build": label, "checked": row["checked"], "wrong": row["wrong"],
                            "error_rate": row["error_rate"], "fields": row["fields"],
                            "referenced": row.get("referenced"), "disagreements": row.get("disagreements", 0),
                            "maps_checked": row.get("maps_checked", 0), "median_aqi_gap": row.get("median_aqi_gap")})
    examples = []
    for ex in r["source"]["examples"][:12]:
        c = cases[ex["id"]]
        examples.append({"id": c.get("zip", ex["id"]), "kind": "source", "result": "; ".join(
            f"{f['field']} {f['reported']} (expected {f['expected']})" for f in ex["findings"]),
            "evidence": {"observation": c["packet"]["observation"], "reference": c.get("source_reference")}})
    misses = [v for v in score.first_attempts(cs.read_jsonl(VERDICTS)) if v.get("prompt") == r["meta"]["judge_prompt"] and v["item"] in items
              and items[v["item"]]["label"] in ("supported", "unsupported")
              and v["grounded"] is not None and (items[v["item"]]["label"] == "unsupported") == v["grounded"]]
    for v in misses[:30]:
        it = items[v["item"]]
        examples.append({"id": cases[it["case"]].get("zip", it["case"]), "kind": f"{v['arm']} · {it['kind']} · {it['label']}",
                         "result": "passed" if v["grounded"] else "flagged", "text": it["text"],
                         "evidence": it.get("packet") or cases[it["case"]]["packet"]})
    writer = {k: v for k, v in r["writer"].items() if not k.startswith("_")}
    writer["judged"] = {a: {"flagged": j["flagged"]} for a, j in writer.get("judged", {}).items()}
    out = {"schema": 2, "captured": a.captured, "meta": r["meta"], "delivery": r["delivery"], "sources": sources,
           "writer": writer, "verifier": r["verifier"], "agreement": r.get("agreement"), "cases": examples}
    out["meta"] = {**r["meta"], "cases": Path(r["meta"]["cases"]).name}
    for arm in out["verifier"].values():
        arm.pop("control_ids", None)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"wrote {a.out}")


def cmd_compare(a):
    base, cand = json.loads(Path(a.base).read_text()), json.loads(Path(a.candidate).read_text())
    res = score.compare(base, cand)
    if a.require_judge:
        judge = a.require_judge
        for name, report in (("baseline",base),("candidate",cand)):
            w = report["writer"]
            flags = w["judged"].get(judge, {}).get("_flags", {})
            # Require the original set of nearly 200 paired decisions and
            # full coverage on fresh drafts. Missing responses cannot pass.
            ids = set(w["_flags"])
            if not flags or (name == "candidate" and set(flags) != ids) or len(flags) < .9 * report["delivery"]["cases"]:
                res["errors"].append(f"{name} missing {judge} decisions")
        if a.require_controls:
            v = cand["verifier"].get(judge, {})
            if (v.get("n") != a.require_controls or v.get("unavailable") or
                    v.get("tn", 0) + v.get("fp", 0) != a.require_controls // 2):
                res["errors"].append("missing or unbalanced control decisions")
            elif a.require_controls == 150:
                from backend.bench.control_gate import compare_controls
                try:
                    checks = compare_controls(v, judge, cand["meta"]["judge_prompt"])
                except ValueError as exc:
                    res["errors"].append(str(exc))
                    checks = []
                res["rows"].extend(checks)
                res["regressed"] |= any(check["regression"] for check in checks)
    for error in res["errors"]:
        print("INCOMPLETE", error)
    for row in res["rows"]:
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        flag = "REGRESSION" if row["regression"] else ""
        p = "" if row["p"] is None else f" p={row['p']:.3f}"
        if row.get("new"):
            print("New cases", ", ".join(row["new"]))
        print(f"{row['metric']:<48} {fmt(row['base']):>7} -> {fmt(row['candidate']):>7}{p} {flag}")
    sys.exit(1 if res["regressed"] or res["errors"] else 0)


def cmd_judge(a):
    _env()
    from backend.bench.judges import run_judge

    if a.trial:
        from backend.bench.mutate import digest, item_id
        from backend.bench.trial import matched

        trial_cases, drafts = matched(Path(a.trial))
        packets = {c["id"]: c["packet"] for c in trial_cases}
        items = [{"id": item_id(d["blind"], digest(d["text"]), digest(packets[case])), "case": case, "blind": d["blind"],
                  "label": "natural", "text": d["text"]}
                 for (case, _), d in sorted(drafts.items(), key=lambda kv: kv[1]["blind"]) if not d["fallback"]]
        print(json.dumps(asyncio.run(run_judge(a.arm, items, packets, Path(a.out), a.budget, a.pause, False, a.concurrency, a.recover, a.cap_usd))))
        return
    cases = {c["id"]: c["packet"] for c in cs.load_cases(Path(a.cases))}
    if a.drafts:
        from backend.bench.score import answer_id

        items = [{"id": answer_id(d["case"], d, cases[d["case"]]), "case": d["case"], "base": "draft", "kind": "rewrite",
                  "label": "natural", "text": d["draft"]}
                 for d in valid_drafts(a.drafts, cases).values() if not d["fallback"]]
        print(json.dumps(asyncio.run(run_judge(a.arm, items, cases, Path(a.out), a.budget, a.pause, False, a.concurrency, a.recover, a.cap_usd))))
        return
    items = load_suite(list(cs.load_cases(Path(a.cases))))
    if a.label:
        items = [it for it in items if it["label"] in a.label]
    if a.paired:
        items = score.paired_controls(items, a.sample)
    elif a.sample:
        items = score.stratified(items, a.sample)
    # A neutral edit is only scored next to the original answer, so judge both.
    natural = {it["case"]: it for it in load_suite(list(cs.load_cases(Path(a.cases)))) if it["label"] == "natural"}
    chosen = {it["id"] for it in items}
    for it in list(items):
        if it["label"] == "same_as_draft" and natural.get(it["case"]) and natural[it["case"]]["id"] not in chosen:
            items.append(natural[it["case"]])
            chosen.add(natural[it["case"]]["id"])
    res = asyncio.run(run_judge(a.arm, items, cases, Path(a.out), a.budget, a.pause, a.repeat, a.concurrency, a.recover, a.cap_usd))
    print(json.dumps(res))


def cmd_write(a):
    _env()
    from backend.bench.writer import run_writer

    print(json.dumps(asyncio.run(run_writer(cs.load_cases(Path(a.cases)), Path(a.out), a.limit, a.concurrency))))


def cmd_capture(a):
    _env()
    from backend.bench.capture import capture, panel

    zips = panel()[: a.limit or None]
    asyncio.run(capture(Path(a.out), zips))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m backend.bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="offline report: source, writer checks, verifier metrics")
    s.add_argument("--cases", default=str(cs.DEFAULT_CASES))
    s.add_argument("--drafts", help="answers from `write`; default is the captured answers")
    s.add_argument("--verdicts", nargs="*")
    s.add_argument("--any-prompt", action="store_true", help="keep verdicts from other judge prompt versions")
    s.add_argument("--out", default="bench-report.json")
    s.set_defaults(fn=cmd_score)
    s = sub.add_parser("compare", help="compare two reports; exit 1 on a regression")
    s.add_argument("base")
    s.add_argument("candidate")
    s.add_argument("--require-judge")
    s.add_argument("--require-controls", type=int, default=0)
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("judge", help="run a judge arm on the labeled suite (network, resumable)")
    s.add_argument("--arm", required=True)
    s.add_argument("--cases", default=str(cs.DEFAULT_CASES))
    s.add_argument("--recover", action="store_true", help="retry missing responses (parse/timeout only), at most twice")
    s.add_argument("--paired", action="store_true", help="matched supported references and controlled edits")
    s.add_argument("--sample", type=int, default=0, help="stratified sample size")
    s.add_argument("--label", nargs="*", help="only these labels, e.g. supported unsupported natural")
    s.add_argument("--budget", type=int, default=150_000, help="token budget for this run")
    s.add_argument("--cap-usd", type=float, default=0.0, help="hard USD cap for this run (0 = disabled)")
    s.add_argument("--pause", type=float, default=2.0)
    s.add_argument("--repeat", action="store_true", help="second pass for repeat agreement")
    s.add_argument("--drafts", help="judge answers from `write` instead of the suite")
    s.add_argument("--trial", help="judge the saved drafts of a paired trial directory instead of the suite")
    s.add_argument("--concurrency", type=int, default=1)
    s.add_argument("--out", default=str(VERDICTS))
    s.set_defaults(fn=cmd_judge)
    s = sub.add_parser("write", help="regenerate answers from frozen packets (network)")
    s.add_argument("--cases", default=str(cs.DEFAULT_CASES))
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--concurrency", type=int, default=1)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_write)
    s = sub.add_parser("capture", help="live capture against a local server (network, keys)")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_capture)
    s = sub.add_parser("publish", help="write the /evidence benchmark summary from a report")
    s.add_argument("report")
    s.add_argument("--after", help="report from a capture on the current build")
    s.add_argument("--captured", default="2026-12-18")
    s.add_argument("--out", default="backend/evidence_assets/benchmark.json")
    s.set_defaults(fn=cmd_publish)
    s = sub.add_parser("suite", help="rebuild the labeled verifier suite from cases")
    s.add_argument("--cases", default=str(cs.DEFAULT_CASES))
    s.add_argument("--out", default=str(SUITE))
    s.set_defaults(fn=cmd_suite)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
