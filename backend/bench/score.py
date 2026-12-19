"""Turn cases, answers and verdicts into one report, and compare two reports."""

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.bench import facts, source, wind
from backend.bench.provenance import wrong_source
from backend.bench.stats import bootstrap_f1, confusion, kappa, mcnemar, percentile, rate

POSITIVE = "unsupported"


def stratified(items: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Deterministic sample, balanced over (base, kind)."""
    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for it in sorted(items, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest()):
        groups[(it["base"], it["kind"])].append(it)
    out: List[Dict[str, Any]] = []
    keys = sorted(groups)
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop(0))
    return out


def paired_controls(items, n):
    """Choose one supported reference and one controlled edit per distinct case."""
    if n < 2 or n % 2:
        raise ValueError("expected an even control count")
    refs = {it["case"]: it for it in items if it["label"] == "supported"}
    edits = [it for it in items if it["base"] == "reference" and it["label"] == POSITIVE]
    selected = []
    used = set()
    for it in stratified(edits, len(edits)):
        key = it["case"]
        if key in used or key not in refs:
            continue
        selected.extend([refs[key], it])
        used.add(key)
        if len(selected) == n:
            return sorted(selected, key=lambda x: x["id"])
    raise ValueError("not enough distinct cases for matched controls")


def delivery(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    completed = [c for c in cases if c.get("ok")]
    total = [c["timing"]["total_ms"] for c in completed if c.get("timing", {}).get("total_ms")]
    first = [c["timing"]["first_ms"] for c in completed if c.get("timing", {}).get("first_ms")]
    return {
        "cases": len(cases),
        "completed": rate(sum(bool(c.get("ok")) for c in cases), len(cases)),
        "fallback": rate(sum(bool(c.get("fallback")) for c in completed), len(completed)),
        "first_text_ms": {"p50": percentile(first, 0.5), "p95": percentile(first, 0.95), "n": len(first)},
        "complete_ms": {"p50": percentile(total, 0.5), "p95": percentile(total, 0.95), "n": len(total)},
    }


def answer_id(case_id: str, draft: Dict[str, Any], packet: Dict[str, Any]) -> str:
    """Suite id of a captured answer, or of a rewritten one keyed by writer version."""
    from backend.bench.mutate import draft_id

    return draft_id(case_id, draft["draft"], packet, draft.get("writer"))


def writer(cases: List[Dict[str, Any]], drafts: Optional[Dict[str, Dict[str, Any]]] = None,
           verdicts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Exact checks on every answer, plus judge flags where verdicts exist.
    ``drafts`` replaces the captured answers."""
    rows = []
    for c in cases:
        d = (drafts or {}).get(c["id"]) if drafts is not None else {"draft": c.get("draft"), "fallback": c.get("fallback")}
        if not d or not d.get("draft"):
            continue
        found = [f for f in facts.check(d["draft"], c["packet"]) if f["check"] != "direction"]
        found.extend(wind.check(d["draft"], c["packet"]))
        if wrong_source(c["packet"], d["draft"]):
            found.append({"check": "aqi_source", "claim": "AirNow called modeled", "context": d["draft"][:240]})
        rows.append({"id": c["id"], "item": answer_id(c["id"], d, c["packet"]), "fallback": bool(d.get("fallback")),
                     "findings": found, "words": len(d["draft"].split())})
    llm = [r for r in rows if not r["fallback"]]
    by_check: Dict[str, int] = defaultdict(int)
    for r in llm:
        for f in {x["check"] for x in r["findings"]}:
            by_check[f] += 1
    judged = {}
    by_item = {r["item"]: r["id"] for r in llm}
    for arm in sorted({v["arm"] for v in verdicts or []}):
        flags = {by_item[v["item"]]: v["grounded"] is False for v in verdicts
                 if v["arm"] == arm and not v.get("run") and v["item"] in by_item and v["grounded"] is not None}
        if flags:
            judged[arm] = {"flagged": rate(sum(flags.values()), len(flags)), "_flags": flags}
    return {
        "judged": judged,
        "answers": len(rows),
        "source_conflicts": sorted(r["id"] for r in rows if any(f["check"] == "aqi_source" for f in r["findings"])),
        "fallback": rate(sum(r["fallback"] for r in rows), len(rows)),
        "checked_claim_errors": rate(sum(bool(r["findings"]) for r in llm), len(llm)),
        "by_check": {k: rate(v, len(llm)) for k, v in sorted(by_check.items())},
        "median_words": percentile([r["words"] for r in llm], 0.5),
        "examples": [{"id": r["id"], "findings": r["findings"][:3]} for r in llm if r["findings"]][:20],
        "_flags": {r["id"]: bool(r["findings"]) for r in llm},
    }


def verifier(items: List[Dict[str, Any]], verdicts: List[Dict[str, Any]], packets: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Confusion counts per arm on items whose label is known by construction."""
    from backend.bench.judges import rules_verdict

    by_arm: Dict[str, Dict[str, Optional[bool]]] = defaultdict(dict)
    repeats: Dict[str, Dict[str, Optional[bool]]] = defaultdict(dict)
    for v in verdicts:
        (repeats if v.get("run") else by_arm)[v["arm"]][v["item"]] = v["grounded"]
    by_id = {it["id"]: it for it in items}
    rules = {it["id"]: rules_verdict(it["text"], it.get("packet") or packets[it["case"]])["grounded"] for it in items}
    arms = {"rules": rules}
    for arm, got in by_arm.items():
        got = {i: g for i, g in got.items() if i in by_id}  # verdicts on retired items stay in the file only
        arms[arm] = got
        arms[f"rules+{arm}"] = {i: (None if g is None else (g and rules[i])) for i, g in got.items()}
    out = {}
    for arm, got in arms.items():
        labeled = [(by_id[i]["label"] == POSITIVE, g is False) for i, g in got.items()
                   if i in by_id and g is not None and by_id[i]["label"] in (POSITIVE, "supported")]
        attempted = [i for i in got if i in by_id and by_id[i]["label"] in (POSITIVE, "supported")]
        kinds: Dict[str, List[bool]] = defaultdict(list)
        for i, g in got.items():
            if i in by_id and by_id[i]["label"] == POSITIVE and g is not None:
                kinds[by_id[i]["kind"]].append(g is False)
        # Neutral edits: decision should match the decision on the original answer.
        orig = {by_id[i]["case"]: g for i, g in got.items() if i in by_id and by_id[i]["label"] == "natural"}
        same = [g == orig[by_id[i]["case"]] for i, g in got.items()
                if i in by_id and by_id[i]["label"] == "same_as_draft" and g is not None and orig.get(by_id[i]["case"]) is not None]
        stab = [g == got.get(i) for i, g in repeats.get(arm, {}).items() if g is not None and got.get(i) is not None]
        m = confusion(labeled)
        # A positive-only sample cannot quantify false alarms.
        if not (m["tp"] + m["fn"] and m["fp"] + m["tn"]):
            m.update(f1=None, accuracy=rate(0, 0), precision=rate(0, 0))
        m["f1_ci"] = bootstrap_f1(labeled) if m["f1"] is not None else None
        m["control_ids"] = sorted(i for i in attempted if got[i] is not None)
        m["control_errors"] = sorted(i for i in m["control_ids"]
                                     if (by_id[i]["label"] == POSITIVE) == got[i])
        m["unavailable"] = len(attempted) - len(labeled)
        m["recall_by_kind"] = {k: rate(sum(v), len(v)) for k, v in sorted(kinds.items())}
        m["invariance"] = rate(sum(same), len(same))
        m["repeat_agreement"] = rate(sum(stab), len(stab))
        natural = [g is False for i, g in got.items() if i in by_id and by_id[i]["label"] == "natural" and g is not None]
        m["natural_flag_rate"] = rate(sum(natural), len(natural))
        out[arm] = m
    return out


def agreement(items: List[Dict[str, Any]], verdicts: List[Dict[str, Any]], reference: Dict[str, str]) -> Dict[str, Any]:
    """Agreement with a reference review on natural answers. Not accuracy unless the reference is human."""
    natural = {it["case"]: it["id"] for it in items if it["label"] == "natural"}
    out = {}
    for arm in sorted({v["arm"] for v in verdicts}):
        got = {v["item"]: v["grounded"] for v in verdicts if v["arm"] == arm and not v.get("run")}
        pairs = [(reference[c] == "U", got[natural[c]] is False) for c in reference
                 if reference[c] in "SU" and natural.get(c) in got and got[natural[c]] is not None]
        m = confusion(pairs)
        m["kappa"] = kappa(pairs)
        out[arm] = m
    return out


def first_attempts(verdicts):
    """Use the earliest recorded attempt for each trial, including unavailable decisions."""
    first = {}
    for v in sorted(verdicts, key=lambda row: row.get("at", "")):
        key = (v["item"], v["arm"], v.get("prompt"), v.get("run", 0))
        first.setdefault(key, v)
    return list(first.values())


def report(cases, items, verdicts, drafts=None, reference=None, meta=None) -> Dict[str, Any]:
    verdicts = first_attempts(verdicts)
    all_cases = cases
    cases = [c for c in cases if c.get("ok", True) and c.get("packet")]
    packets = {c["id"]: c["packet"] for c in cases}
    if not packets or len(packets) != len(cases):
        raise ValueError("empty or duplicate benchmark case set")
    r = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": meta or {},
        "delivery": delivery(all_cases),
        "packet_ids": {cid: hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
                       for cid, p in packets.items()},
        "source": source.summarize(cases),
        "writer": writer(cases, drafts, verdicts),
        "verifier": verifier(items, verdicts, packets),
    }
    if reference:
        r["agreement"] = agreement(items, verdicts, reference)
    return r


def _value(m):
    return m.get("value") if isinstance(m, dict) else m


def compare(base: Dict[str, Any], cand: Dict[str, Any], arm: str = "rules") -> Dict[str, Any]:
    """Paired comparison. Lower is better for error rates, higher for recall."""
    rows = []
    errors = []
    if base.get("packet_ids") != cand.get("packet_ids"):
        errors.append("different evidence packets; use separate descriptive reports")
    for name, report_data in (("baseline", base), ("candidate", cand)):
        if "packet_ids" in report_data:
            n = len(report_data["packet_ids"])
            if not n or report_data["writer"]["answers"] != n or report_data["delivery"]["cases"] != n:
                errors.append(f"{name} has missing answers or failed captures")
    if base.get("meta", {}).get("judge_prompt") != cand.get("meta", {}).get("judge_prompt"):
        errors.append("judge prompt changed; rescore the baseline")
    def add(name, b, c, better, p=None):
        bv, cv = _value(b), _value(c)
        delta = None if bv is None or cv is None else cv - bv
        worse = delta is not None and ((delta > 0) if better == "lower" else (delta < 0))
        if worse and p is None and isinstance(c, dict) and c.get("lo") is not None:
            # No paired test: count it only when the base value is outside the candidate's 95% interval.
            worse = not (c["lo"] <= bv <= c["hi"])
        elif worse and p is not None:
            worse = p < 0.05
        rows.append({"metric": name, "base": bv, "candidate": cv, "delta": delta, "better": better,
                     "p": p, "regression": bool(worse)})

    before = base["writer"].get("source_conflicts", [])
    after = cand["writer"].get("source_conflicts", [])
    if "source_conflicts" in base["writer"] and "source_conflicts" not in cand["writer"]:
        errors.append("missing AQI source checks")
    rows.append({"metric": "AirNow labeled modeled", "base": len(before), "candidate": len(after),
                 "delta": len(after)-len(before), "better": "lower", "p": None,
                 "regression": bool(set(after)-set(before)), "new": sorted(set(after)-set(before))})
    bf, cf = base["writer"].get("_flags", {}), cand["writer"].get("_flags", {})
    shared = set(bf) & set(cf)
    if not shared:
        errors.append("no paired non-fallback answers")
    b_only = sum(bf[i] and not cf[i] for i in shared)
    c_only = sum(cf[i] and not bf[i] for i in shared)
    def paired(flags, ids):
        return rate(sum(flags[i] for i in ids), len(ids))
    add("answers with a wrong checked claim", paired(bf, shared), paired(cf, shared),
        "lower", mcnemar(b_only, c_only) if shared else None)
    for a in sorted(set(base["writer"].get("judged", {})) & set(cand["writer"].get("judged", {}))):
        bj, cj = base["writer"]["judged"][a], cand["writer"]["judged"][a]
        both = set(bj["_flags"]) & set(cj["_flags"])
        if not both:
            errors.append(f"no matched decisions from {a}")
            continue
        add(f"answers flagged by {a}", paired(bj["_flags"], both), paired(cj["_flags"], both), "lower",
            mcnemar(sum(bj["_flags"][i] and not cj["_flags"][i] for i in both),
                    sum(cj["_flags"][i] and not bj["_flags"][i] for i in both)) if both else None)
    add("fallback rate", base["writer"]["fallback"], cand["writer"]["fallback"], "lower", None)
    for src in sorted(set(base["source"]["by_source"]) | set(cand["source"]["by_source"])):
        add(f"source errors ({src})", base["source"]["by_source"].get(src, {}).get("error_rate"),
            cand["source"]["by_source"].get(src, {}).get("error_rate"), "lower", None)
    for a in sorted(set(base["verifier"]) & set(cand["verifier"])):
        # A sample of new challenges cannot be compared to all historical challenges.
        if base["verifier"][a].get("control_ids") != cand["verifier"][a].get("control_ids"):
            continue
        add(f"{a} recall", base["verifier"][a]["recall"], cand["verifier"][a]["recall"], "higher", None)
        add(f"{a} specificity", base["verifier"][a]["specificity"], cand["verifier"][a]["specificity"], "higher", None)
    return {"rows": rows, "errors": errors, "regressed": bool(errors) or any(r["regression"] for r in rows)}
