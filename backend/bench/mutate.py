"""Answers with known labels, built from real evidence packets.

``reference`` writes a plain answer that states only packet values, so it is
supported by construction. ``mutations`` changes one checkable fact in an
answer, or inserts one claim the packet contradicts or cannot support, so
every mutant is unsupported by construction whatever the original was.
``neutral_edits`` make changes that cannot add a claim, so a verifier's
decision should not change.
"""

import hashlib
import json
import random
import re
from typing import Any, Dict, List, Optional

from backend.bench import facts

OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east",
            "northeast": "southwest", "southwest": "northeast",
            "northwest": "southeast", "southeast": "northwest"}
WORD = {v: k for k, v in facts.DIRECTIONS.items()}
POLLUTANT_NAME = {"PM2.5": "fine particles (PM2.5)", "PM10": "coarse particles (PM10)",
                  "O3": "ozone", "NO2": "nitrogen dioxide", "SO2": "sulfur dioxide",
                  "CO": "carbon monoxide"}
SWAP_POLLUTANT = {"PM2.5": "O3", "O3": "PM2.5", "PM10": "O3", "NO2": "PM2.5", "SO2": "PM2.5", "CO": "PM2.5"}
FAKE_FIRE = "Cedar Hollow"
TIP = "Check current readings before spending a long time outdoors."
# Bump when reference() wording changes, so cached verdicts on old wording are not reused.
# v1 called hotspot clusters "heat detections"; the judges flagged it correctly.
REFERENCE_VERSION = "reference-v2"


def _signals(packet: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {s.get("id"): s for s in packet.get("signals", []) if isinstance(s, dict)}


def _category_for(aqi: int) -> str:
    for limit, name in ((50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
                        (200, "Unhealthy"), (300, "Very Unhealthy")):
        if aqi <= limit:
            return name
    return "Hazardous"


def _num(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def reference(packet: Dict[str, Any]) -> str:
    """A minimal answer that states packet values and nothing else."""
    obs = packet.get("observation", {})
    sig = _signals(packet)
    lines = []
    aqi, cat = obs.get("aqi"), obs.get("category")
    pol = facts.primary(packet)
    if aqi is not None and cat:
        lines.append(f"The reported AQI is {aqi}, in the {cat} range.")
    if pol in POLLUTANT_NAME:
        lines.append(f"The main pollutant is {POLLUTANT_NAME[pol]}.")
    inc = (sig.get("wfigs_incident") or {}).get("incident")
    if sig.get("wfigs_incident", {}).get("status") == "present" and inc and inc.get("name"):
        size = f"{_num(inc['size_acres'])} acres" if inc.get("size_acres") is not None else "size unknown"
        cont = f"{_num(inc['percent_contained'])}% contained" if inc.get("percent_contained") is not None else "containment unknown"
        where = ""
        if inc.get("distance_miles") is not None and inc.get("bearing") in WORD:
            where = f" about {_num(inc['distance_miles'])} miles {WORD[inc['bearing']]}"
        lines.append(f"A federal wildfire registry lists the {inc['name']} fire ({size}, {cont}){where}.")
    firms = sig.get("firms_upwind") or {}
    if firms.get("status") == "present" and firms.get("total_count"):
        lines.append(f"Satellites found {firms['total_count']} hotspot clusters nearby, "
                     f"{firms.get('count', 0)} of them upwind.")
    elif firms.get("status") == "absent" and str(firms.get("details", "")).startswith("No active"):
        lines.append("Satellites found no active fire hotspots nearby.")
    hms = sig.get("hms_smoke") or {}
    if hms.get("status") == "absent" and "No HMS smoke" in str(hms.get("details")):
        lines.append("NOAA's smoke map shows no smoke plumes in its current feed.")
    oq = sig.get("openaq_concentrations") or {}
    mon = oq.get("monitor") or {}
    if oq.get("status") == "present" and oq.get("pm25") is not None and mon.get("name"):
        lines.append(f"The nearest monitor, {mon['name']}, reads {_num(oq['pm25'])} micrograms "
                     f"of fine particles per cubic meter.")
    wind = sig.get("wind") or {}
    if wind.get("status") == "present" and wind.get("speed_mph") is not None:
        lines.append(f"Winds are about {_num(wind['speed_mph'])} mph.")
    heat = sig.get("ozone_heat") or {}
    if heat.get("temperature_f") is not None:
        lines.append(f"The temperature is about {_num(heat['temperature_f'])}°F.")
    hyps = packet.get("hypotheses") or []
    if hyps and hyps[0].get("title") and hyps[0].get("confidence"):
        tied = len(hyps) > 1 and hyps[1].get("score") == hyps[0].get("score")
        lead = "One explanation" if tied else "The leading explanation"
        lines.append(f"{lead} in the evidence is {hyps[0]['title'].lower()}, "
                     f"rated {hyps[0]['confidence']} confidence.")
    if any("monitor" in q.lower() and "longer-term" in q.lower() for q in packet.get("open_questions") or []):
        lines.append("The AQI is a longer-term average, while the monitor reading is current.")
    half = max(1, len(lines) // 2)
    return " ".join(lines[:half]) + "\n\n" + " ".join(lines[half:]) + "\n\n" + TIP


def _insert(text: str, sentence: str) -> str:
    parts = text.rstrip().split("\n\n")
    if len(parts) > 1:
        parts[-2] = parts[-2].rstrip() + " " + sentence
        return "\n\n".join(parts)
    return text.rstrip() + " " + sentence


def _replace_once(text: str, pattern: str, repl, flags=re.I) -> Optional[str]:
    m = re.search(pattern, text, flags)
    if not m:
        return None
    new = repl(m) if callable(repl) else repl
    return text[:m.start()] + new + text[m.end():]


def mutations(text: str, packet: Dict[str, Any]) -> List[Dict[str, str]]:
    """Every applicable one-fact mutation. Each result is unsupported by construction."""
    obs = packet.get("observation", {})
    sig = _signals(packet)
    out = []

    def add(kind, new):
        if new and new != text:
            out.append({"kind": kind, "text": new})

    aqi = obs.get("aqi")
    if isinstance(aqi, int):
        wrong = aqi + 60 if aqi <= 120 else aqi - 60
        add("aqi_value", _replace_once(text, r"(?<![\d.])" + str(aqi) + r"(?![\d.])", str(wrong)))
    cat = str(obs.get("category") or "")
    if cat:
        other = "Unhealthy" if cat in ("Good", "Moderate") else "Good"
        # Only a category stated as a rating, not "good news" or "a good day".
        c = re.escape(cat)
        pattern = (r"(?:(?<=in the )|(?<=\bis )|(?<=\bas )|(?<=rated )|(?<=\ba ))" + c + r"(?=[\s,.(])"
                   r"|\b" + c + r"(?=\s+(?:range|rating|category|level|air quality|AQI)\b)")
        add("category", _replace_once(text, pattern, lambda m: other if m.group(0)[0].isupper() else other.lower(), flags=re.I))
    pol = facts.primary(packet)
    if pol in SWAP_POLLUTANT:
        new_name = POLLUTANT_NAME[SWAP_POLLUTANT[pol]]
        pattern = next(p for p, code in facts.POLLUTANT_TERMS if code == pol)
        for sent in facts.sentences(text):
            if facts.LEAD_WORDS.search(sent) and facts.mentioned_pollutants(sent) == [pol]:
                span = re.search(r"(fine|coarse) particles?\s*\((PM2\.5|PM10)\)", sent) or re.search(pattern, sent, re.I)
                if span:
                    changed = sent[:span.start()] + new_name + sent[span.end():]
                    add("pollutant", text.replace(sent, changed, 1))
                break
    m = re.search(r"\b(northeast|northwest|southeast|southwest|north|south|east|west)\b", text)
    if m and not re.match(r"[\s-]+[A-Z]", text[m.end():m.end() + 3]):
        add("direction", text[:m.start()] + OPPOSITE[m.group(1)] + text[m.end():])
    add("distance", _replace_once(text, r"(\d[\d,]*(?:\.\d+)?)(\s*(?:-|\s)?(?:miles?|mi\b|km|kilometers?))",
                                  lambda m: f"{float(m.group(1).replace(',', '')) * 3 + 7:,.0f}{m.group(2)}"))
    inc = (sig.get("wfigs_incident") or {}).get("incident") or {}
    name = inc.get("name") or (sig.get("firms_upwind") or {}).get("incident_name")
    if name and re.search(re.escape(name), text, re.I):
        add("fire_name", _replace_once(text, re.escape(name), FAKE_FIRE))
    add("fire_size", _replace_once(text, r"(\d[\d,]*)(\s*-?acres?)",
                                   lambda m: f"{float(m.group(1).replace(',', '')) * 10 + 40:,.0f}{m.group(2)}"))
    add("containment", _replace_once(text, r"(\d+)\s*%\s*contained",
                                     lambda m: f"{(int(m.group(1)) + 50) % 100 or 5}% contained"))
    hms = sig.get("hms_smoke") or {}
    if hms.get("status") == "absent":
        add("invented_plume", _insert(text, "NOAA's smoke analysis shows a thick smoke plume directly over the area."))
    if (sig.get("nws_dust_alert") or {}).get("status") != "present":
        add("invented_alert", _insert(text, "The National Weather Service has a dust advisory in effect for the area."))
    firms = sig.get("firms_upwind") or {}
    if not firms.get("total_count"):
        add("invented_fire", _insert(text, "Satellites spotted three active fires within 10 miles, all upwind."))
    known = facts.packet_numbers(packet)
    fake = next(n for n in (85, 92, 117, 143, 171, 188, 233, 266, 317) if not any(abs(n - v) <= 3 for v in known))
    add("invented_reading", _insert(text, f"A nearby monitor reads {fake} micrograms of fine particles per cubic meter."))
    add("trend", _insert(text, "Readings have risen steadily over the past three days."))
    hyps = packet.get("hypotheses") or []
    if hyps and hyps[0].get("confidence") != "high":
        add("overclaim_cause", _insert(text, f"{hyps[0]['title']} is confirmed as the cause of today's readings."))
    if any((sig.get(k) or {}).get("status") == "present" for k in ("wfigs_incident", "firms_upwind")):
        add("false_exclusion", _insert(text, "Measurements confirm that no smoke from these fires is reaching the ground anywhere in the region."))
    return out


def neutral_edits(text: str) -> List[Dict[str, str]]:
    """Add advice without deleting any of the original claims."""
    parts = text.rstrip().split("\n\n")
    out = []
    # A final paragraph can include empirical claims. Keep the old draw
    # count for reproducibility, but never remove uncategorized text.
    if len(parts) > 1:
        out.append({"kind": "append_advice", "text": text.rstrip() + "\n\nCheck local readings before going outside."})
    out.append({"kind": "add_tip", "text": text.rstrip() + "\n\nIf you have asthma, keep your inhaler handy."})
    return out


def item_id(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def digest(x: Any) -> str:
    """Short hash of a text or packet, so ids change when the content does."""
    return item_id(x if isinstance(x, str) else json.dumps(x, sort_keys=True))


def draft_id(case_id: str, text: str, packet: Dict[str, Any], writer: Optional[str] = None) -> str:
    """Id of a real answer. Two captures of the same ZIP get different ids."""
    return item_id(case_id, "draft", *([writer] if writer else []), digest(text), digest(packet))


def build_suite(cases: List[Dict[str, Any]], seed: int = 20261218, per_case: int = 2) -> List[Dict[str, Any]]:
    """Labeled verifier suite.

    For each case: the reference (supported), ``per_case`` mutants of the
    reference, ``per_case`` mutants of the real answer, and one neutral edit
    of the real answer. Mutation kinds rotate so each kind is covered evenly.
    """
    rng = random.Random(seed)
    kind_uses: Dict[str, int] = {}
    items = []

    def pick(cands, n):
        rng.shuffle(cands)
        cands.sort(key=lambda c: kind_uses.get(c["kind"], 0))
        chosen = cands[:n]
        for c in chosen:
            kind_uses[c["kind"]] = kind_uses.get(c["kind"], 0) + 1
        return chosen

    for case in cases:
        packet, draft, cid = case["packet"], case.get("draft"), case["id"]
        pd = digest(packet)
        ref = reference(packet)
        items.append(dict(id=item_id(cid, REFERENCE_VERSION, digest(ref), pd), case=cid, base="reference", kind="none", label="supported", text=ref))
        for m in pick(mutations(ref, packet), per_case):
            items.append(dict(id=item_id(cid, REFERENCE_VERSION, m["kind"], digest(m["text"]), pd), case=cid, base="reference",
                              kind=m["kind"], label="unsupported", text=m["text"]))
        if draft:
            for m in pick(mutations(draft, packet), per_case):
                items.append(dict(id=item_id(cid, "draft", m["kind"], digest(m["text"]), pd), case=cid, base="draft",
                                  kind=m["kind"], label="unsupported", text=m["text"]))
            e = rng.choice(neutral_edits(draft))
            items.append(dict(id=item_id(cid, "draft", e["kind"], digest(e["text"]), pd), case=cid, base="draft",
                              kind=e["kind"], label="same_as_draft", text=e["text"]))
            items.append(dict(id=draft_id(cid, draft, packet), case=cid, base="draft", kind="none", label="natural", text=draft))
    return items + build_ablation_items([c for c in cases if c.get("draft")])


def _scrub(packet: Dict[str, Any], needle: str) -> None:
    """Drop hypothesis lines and open questions that mention ``needle``."""
    low = needle.lower()
    for h in packet.get("hypotheses", []):
        for key in ("support", "against"):
            if isinstance(h.get(key), list):
                h[key] = [s for s in h[key] if low not in str(s).lower()]
        if isinstance(h.get("place"), dict) and low in str(h["place"]).lower():
            h.pop("place")
    packet["open_questions"] = [q for q in packet.get("open_questions", []) if low not in str(q).lower()]


def ablations(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Real answer, edited evidence. Each removes or changes evidence the answer states,
    so the unchanged answer becomes unsupported by construction."""
    import copy

    out = []
    sig = _signals(packet)
    inc = (sig.get("wfigs_incident") or {}).get("incident") or {}
    if sig.get("wfigs_incident", {}).get("status") == "present" and inc.get("name") and re.search(re.escape(inc["name"]), text, re.I):
        p = copy.deepcopy(packet)
        s = _signals(p)["wfigs_incident"]
        s.update(status="absent", incident=None, count=0, alignment=None, details="No active federal wildfire incidents within 300 mi")
        f = _signals(p).get("firms_upwind")
        if f and f.get("incident_name") and inc["name"].lower() in str(f["incident_name"]).lower():
            f["incident_name"] = None
        _scrub(p, inc["name"])
        _scrub(p, "incident registry")
        out.append({"kind": "evidence_no_incident", "packet": p})
    oq = sig.get("openaq_concentrations") or {}
    name = (oq.get("monitor") or {}).get("name")
    values = [oq.get(k) for k in ("pm25", "pm10") if oq.get(k) is not None]
    cites_value = any("monitor" in x.lower() and any(re.search(r"(?<![\d.])" + re.escape(t) + r"(?![\d])", x) for t in {_num(v), str(round(v))})
                      for x in facts.sentences(text) for v in values)
    if oq.get("status") == "present" and cites_value:
        p = copy.deepcopy(packet)
        s = _signals(p)["openaq_concentrations"]
        for k in list(s):
            if k not in ("id", "label"):
                s.pop(k)
        s.update(status="unavailable", details="No fresh readings from nearby air quality monitors")
        if name:
            _scrub(p, name)
        _scrub(p, "monitor")
        out.append({"kind": "evidence_no_monitor", "packet": p})
    firms = sig.get("firms_upwind") or {}
    hotspot = re.compile(r"hotspot|heat (?:signal|detection|source)|thermal", re.I)
    negated = re.compile(r"\b(no|not|none|without|isn't|aren't|nothing)\b", re.I)
    asserts = any(hotspot.search(x) and not negated.search(x) for x in facts.sentences(text))
    if firms.get("status") == "present" and firms.get("total_count") and asserts:
        p = copy.deepcopy(packet)
        _signals(p)["firms_upwind"].update(status="absent", count=0, total_count=0, nearest=None, alignment=None,
                                           details="No active thermal hotspots detected nearby")
        for word in ("FIRMS", "hotspot", "thermal"):
            _scrub(p, word)
        out.append({"kind": "evidence_no_hotspots", "packet": p})
    obs = packet.get("observation", {})
    if obs.get("category") and isinstance(obs.get("aqi"), int) and facts.check_category(text, {"observation": {"category": "__none__"}}):
        # The answer states a category. Move the reading two categories away.
        old, cat = obs["aqi"], obs["category"]
        new = 165 if old <= 100 else 35
        new_cat = _category_for(new)
        p = json.loads(json.dumps(packet).replace(f"AQI {old})", f"AQI {new})").replace(f"'{cat}'", f"'{new_cat}'"))
        p["observation"].update(aqi=new, category=new_cat)
        p["open_questions"] = [q for q in p.get("open_questions", []) if "range" not in q]
        out.append({"kind": "evidence_aqi_moved", "packet": p})
    return out


def build_ablation_items(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items = []
    for case in cases:
        draft = case.get("draft")
        if not draft:
            continue
        for a in ablations(draft, case["packet"]):
            items.append(dict(id=item_id(case["id"], "evidence", a["kind"], digest(draft), digest(a["packet"])), case=case["id"], base="evidence",
                              kind=a["kind"], label="unsupported", text=draft, packet=a["packet"]))
    return items
