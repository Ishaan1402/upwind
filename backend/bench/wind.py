"""Match explicit wind directions against weather, separately from fire bearings."""

import re

from backend.bench.facts import check_directions

POINTS = (
    "north north-northeast northeast east-northeast east east-southeast southeast "
    "south-southeast south south-southwest southwest west-southwest west west-northwest "
    "northwest north-northwest"
).split()
NAMES = "|".join(sorted(POINTS, key=len, reverse=True))
# The writer turns degrees into a name itself, so allow half a sixteenth past the named sector.
# Anything 45 degrees or more off is still caught.
SLACK = 11.25

# "Winds were light, from the south", "the wind (4.4 mph) blows from the north", "12 mph out of the west".
FROM = re.compile(r"\b(?:from|out of)\s+(?:the\s+)?(" + NAMES + r")\b(?!-)", re.I)
WIND = re.compile(r"\b(?:winds?|breezes?|gusts?|blow(?:s|ing)?|mph)\b", re.I)
OTHER = re.compile(r"\b(?:smoke|fires?|hotspots?|plumes?|clusters?|detections?|haze|dust|miles?|km)\b", re.I)
AFTER = re.compile(r"\s+at\s+(?:about\s+|around\s+)?\d+(?:\.\d+)?\s*mph\b", re.I)
# "southwest winds", "a light south-southeast breeze", "westerly winds", "winds are west-northwesterly".
ADJ = re.compile(
    r"\b(" + NAMES + r")(?:erly)?(?=[\s-]+(?:(?:light|gentle|steady|strong|brisk|moderate|gusty|surface|"
    r"shifting|calm|weak|dry|warm|cool)\s+){0,2}(?:winds?|breezes?|gusts?|flow)\b)|\b(" + NAMES + r")erly\b",
    re.I,
)
# "Winds are north-northeast at 11 mph", "winds were light and southwest".
IS = re.compile(
    r"\bwinds?\s+(?:are|were|is|was|turned|shifted)\s+(?:(?:light|gentle|steady|strong|brisk|moderate|gusty|calm)"
    r"\s+(?:and\s+)?)?(" + NAMES + r")\b(?!-)",
    re.I,
)
SENTENCE_END = re.compile(r"[.!?](?=\s|$)|[\n;]")


def compass(angle):
    """Sixteen-point name for a direction in degrees."""
    return POINTS[round(angle % 360 / 22.5) % 16]


def matches(name, angle):
    idx = POINTS.index(name.lower())
    half = 11.25 if idx % 2 else 22.5
    return abs((angle - idx * 22.5 + 180) % 360 - 180) <= half + SLACK


def phrases(text):
    """(start, end, name) of each compass name the text uses for the wind."""
    found = []
    for m in FROM.finditer(text):
        start = max((e.end() for e in SENTENCE_END.finditer(text, 0, m.start())), default=0)
        before = list(WIND.finditer(text, start, m.start()))
        gap = text[before[-1].end():m.start()] if before else ""
        if (before and len(gap) <= 45 and not OTHER.search(gap)) or AFTER.match(text, m.end()):
            found.append((m.start(1), m.end(1), m.group(1)))
    for m in IS.finditer(text):
        found.append((m.start(1), m.end(1), m.group(1)))
    for m in ADJ.finditer(text):
        found.append((m.start(), m.end(), m.group(1) or m.group(2)))
    return found


def wind_angle(packet):
    wind = next((s for s in packet.get("signals", []) if s.get("id") == "wind"), {}) or {}
    angle = wind.get("direction_deg")
    if wind.get("status") != "present" or isinstance(angle, bool) or not isinstance(angle, (float, int)):
        return None
    return angle if 0 <= angle <= 360 else None


def split(text, packet):
    """Issues for wind directions that disagree with the weather (or have none behind them), and the text
    with those directions blanked so the rest can be checked as fire bearings."""
    angle = wind_angle(packet)
    issues = []
    rest = list(text)
    for start, end, name in phrases(text):
        if angle is None or not matches(name, angle):
            issues.append(dict(check="direction", claim=name.lower(), context=text[max(0, start - 40):end + 10]))
        rest[start:end] = " " * (end - start)
    return issues, "".join(rest)


def check(text, packet):
    issues, rest = split(text, packet)
    return issues + check_directions(rest, packet)
