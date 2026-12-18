"""Match explicit wind directions against weather, separately from fire bearings."""

import re

from backend.bench.facts import check_directions

POINTS = (
    "north north-northeast northeast east-northeast east east-southeast southeast "
    "south-southeast south south-southwest southwest west-southwest west west-northwest "
    "northwest north-northwest"
).split()
FROM = re.compile(
    r"\b(?:mph|wind(?:s)?(?: (?:is|are|light|blowing|brisk)){0,3}|breeze) from (?:the )?"
    r"(" + "|".join(sorted(POINTS, key=len, reverse=True)) + r")\b(?!-)",
    re.I,
)


def check(text, packet):
    wind = next((s for s in packet["signals"] if s["id"] == "wind"), {})
    angle = wind.get("direction_deg")
    if (
        wind.get("status") != "present"
        or not isinstance(angle, (float, int))
        or not 0 <= angle <= 360
    ):
        return check_directions(text, packet)
    issues = []

    def validate(match):
        name = match.group(1).lower()
        idx = POINTS.index(name)
        # Accept either an eight-point or sixteen-point compass description.
        if abs((angle - idx * 22.5 + 180) % 360 - 180) > (11.25 if idx % 2 else 22.5):
            issues.append(dict(check="direction", claim=name, context=match.group()))
        return " "

    rest = FROM.sub(validate, text)
    return issues + check_directions(rest, packet)
