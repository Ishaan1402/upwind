"""Offline-only supplement. One-way veto for overclaims, never an approval."""

import re
from backend.bench.facts import check

EXCLUSION = re.compile(
    r"\b(?:isn't|aren't|is not|are not|isn’t|aren’t|won't|won’t|not|never) "
    r"(?:affecting|impacting|reaching|moving into|showing up (?:in|at)|blowing smoke)|"
    r"\b(?:nothing|no smoke) (?:is )?(?:drifting|reaching|affecting|coming|blowing)|"
    r"\b(?:no|zero) (?:ground|surface|local|direct) (?:impact|effect|influence)|"
    r"\b(?:confirm(?:s|ed)?|proves?|rule[ds]? out) (?:that )?(?:no |any )?smoke",
    re.I,
)
VERTICAL = re.compile(
    r"\b(?:likely|probably|appears? to be|is|stays?|remains?) (?:staying |remaining )?(?:aloft|high (?:up|above))",
    re.I,
)
NO_ANALYSIS = re.compile(r"\bno (?:overhead )?smoke[- ]plume analysis\b", re.I)
HEDGE = re.compile(
    r"(?:doesn.t|didn.t|cannot|can't|can.t|unclear (?:if|whether)|whether|does not|not enough to|unable to)\s*$",
    re.I,
)


def flags(packet, text):
    out = [x["check"] for x in check(text, packet)]
    signals = {s["id"]: s for s in packet["signals"]}
    for pattern, code in ((EXCLUSION, "exclusion"), (VERTICAL, "altitude")):
        if any(
            not HEDGE.search(text[max(0, m.start() - 32) : m.start()])
            for m in pattern.finditer(text)
        ):
            out.append(code)
    if signals.get("hms_smoke", {}).get("status") in (
        "absent",
        "present",
    ) and NO_ANALYSIS.search(text):
        out.append("analysis")
    return sorted(set(out))
