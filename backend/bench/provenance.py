"""High-specificity offline tripwire. A clean result does not verify provenance."""

import re

MODELED_INDEX = re.compile(
    r"\b(?:(?:that|this|it)(?:['’]s| is| was) (?:a )?modell?ed (?:index|reading|aqi)|"
    r"(?:that|this|the) (?:index|reading|aqi) (?:is|was) modell?ed)\b",
    re.I,
)


def wrong_source(packet, text):
    return packet["observation"].get("source") == "AirNow" and bool(
        MODELED_INDEX.search(text)
    )
