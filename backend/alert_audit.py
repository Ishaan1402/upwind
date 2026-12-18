"""Shadow veto only. Never approve a draft or infer factual support from silence."""

import re

ABSENCE = re.compile(
    r"\b(?:no (?:current |active |local |applicable |official |air[- ]quality |nws |smoke |dust )*(?:warnings?|alerts?|reports?|advisories|advisory|statements?) (?:apply|applies|are|is|were|was|have|has|exist|remain|cover|affect)|there (?:are|is|were) no (?:\w+ ){0,3}(?:alerts?|reports?|advisories)|(?:nws|weather service) (?:returned|reports?|shows?) no)\b"
)
OUTAGE = re.compile(
    r"\b(?:nws|alert|report|advisory|weather service)\b[^.!?;]{0,48}\b(?:unavailable|failed|could not be checked|couldn't be reached)\b"
)
NEGATION = re.compile(
    r"\b(?:doesn't|does not|don't|do not|not|cannot|can't|whether|if|unknown (?:if|whether))\b[^.!?;]{0,36}$"
)


def veto(status, text):
    if status not in ("unavailable", "empty", "data"):
        return None
    pattern = ABSENCE if status == "unavailable" else OUTAGE
    for sentence in re.split(r"(?<=[.!?;])\s+", text.lower().replace("’", "'")):
        for m in pattern.finditer(sentence):
            if NEGATION.search(sentence[: m.start()]):
                continue
            if pattern is OUTAGE and re.search(
                r"(?:not|never) (?:unavailable|failed)", m[0]
            ):
                continue
            return (
                "absence despite missing feed"
                if pattern is ABSENCE
                else "outage despite completed query"
            )
    return None
