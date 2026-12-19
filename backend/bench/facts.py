"""Deterministic checks of an answer against its evidence packet.

Rules flag selected mismatches in numbers, names, directions, category,
pollutant and alert status. They can miss incorrect relationships and
paraphrases. A clean result means only that no rule fired.
"""

import re
from typing import Any, Dict, Iterable, List

CATEGORIES = [
    "unhealthy for sensitive groups",
    "very unhealthy",
    "hazardous",
    "unhealthy",
    "moderate",
    "good",
]
DIRECTIONS = {
    "north": "N", "northeast": "NE", "east": "E", "southeast": "SE",
    "south": "S", "southwest": "SW", "west": "W", "northwest": "NW",
}
POLLUTANT_TERMS = [
    (r"\bfine[- ]particl\w*|\bpm\s?2\.5\b|\bsmall particl\w*", "PM2.5"),
    (r"\bcoarse[- ]particl\w*|\bpm\s?10\b|\bdust particl\w*", "PM10"),
    (r"\bozone\b|\bo3\b", "O3"),
    (r"\bnitrogen dioxide\b|\bno2\b", "NO2"),
    (r"\bsulfur dioxide\b|\bso2\b", "SO2"),
    (r"\bcarbon monoxide\b", "CO"),
]
LEAD_WORDS = re.compile(r"\b(main|primary|leading|lead|dominant|top|biggest|chief)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w.]*\d)")
# Words that start a capitalized run but are not names.
NOT_NAMES = {
    "the", "a", "an", "air", "aqi", "good", "moderate", "unhealthy", "very", "hazardous",
    "it", "its", "this", "that", "there", "today", "right", "now", "if", "since", "so",
    "noaa", "nasa", "pm2.5", "pm10", "pm", "epa", "airnow", "satellite", "satellites",
    "federal", "national", "weather", "service", "fire", "smoke", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "i", "you", "your", "we",
    "u.s", "us", "with", "and", "but", "for", "while", "though", "although", "because",
    "nearby", "local", "no", "one", "two", "three", "enjoy", "consider", "keep", "check",
    "great", "good news", "here", "fresh", "cool", "calm", "light", "overall", "meanwhile",
}
PRIMARY_ALIASES = {"OZONE": "O3", "PM25": "PM2.5"}
_STATE_NAMES = (
    "Alabama AL|Alaska AK|Arizona AZ|Arkansas AR|California CA|Colorado CO|Connecticut CT|"
    "Delaware DE|Florida FL|Georgia GA|Hawaii HI|Idaho ID|Illinois IL|Indiana IN|Iowa IA|"
    "Kansas KS|Kentucky KY|Louisiana LA|Maine ME|Maryland MD|Massachusetts MA|Michigan MI|"
    "Minnesota MN|Mississippi MS|Missouri MO|Montana MT|Nebraska NE|Nevada NV|New Hampshire NH|"
    "New Jersey NJ|New Mexico NM|New York NY|North Carolina NC|North Dakota ND|Ohio OH|"
    "Oklahoma OK|Oregon OR|Pennsylvania PA|Rhode Island RI|South Carolina SC|South Dakota SD|"
    "Tennessee TN|Texas TX|Utah UT|Vermont VT|Virginia VA|Washington WA|West Virginia WV|"
    "Wisconsin WI|Wyoming WY"
)
STATES = {name.lower(): code for name, code in (x.rsplit(" ", 1) for x in _STATE_NAMES.split("|"))}


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif value is not None:
        yield str(value)


def packet_text(packet: Dict[str, Any]) -> str:
    return " ".join(_strings(packet))


def packet_numbers(packet: Dict[str, Any]) -> List[float]:
    out = []
    for s in _strings(packet):
        for m in re.finditer(r"-?\d+(?:\.\d+)?", s.replace(",", "")):
            try:
                out.append(abs(float(m.group())))
            except ValueError:
                pass
    return out


def sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def primary(packet: Dict[str, Any]) -> str:
    p = str(packet.get("observation", {}).get("primary_pollutant") or "").upper().strip()
    return PRIMARY_ALIASES.get(p, p)


def _number_supported(n: float, known: List[float]) -> bool:
    for v in known:
        if abs(n - v) <= max(0.5, 0.05 * v):
            return True
        # Plain-English rounding: "about 200 miles" for 196.1.
        if n >= 10 and n % 5 == 0 and abs(n - v) <= max(5.0, 0.1 * v):
            return True
    return False


def check_numbers(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    known = packet_numbers(packet)
    found = []
    clean = re.sub(r"\b(pm\s?2\.5|pm\s?10|no2|so2|o3)\b", " ", text, flags=re.I)
    for m in NUMBER.finditer(clean):
        n = float(m.group(1).replace(",", ""))
        window = clean[max(0, m.start() - 12):m.end() + 14].lower()
        if re.search(r"\b(minutes?|hours?|days?|weeks?|sentence|step|times)\b", window):
            continue
        if n in (0, 1) and "%" not in window:
            continue
        if not _number_supported(n, known):
            found.append({"check": "number", "claim": m.group(1), "context": clean[max(0, m.start() - 40):m.end() + 30].strip()})
    return found


def check_names(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    haystack = packet_text(packet).lower()
    squashed = haystack.replace(" ", "")
    found = []
    for sent in sentences(text):
        for m in re.finditer(r"(?:(?<=\s)|(?<=^)|(?<=[(\"'“]))([A-Z][\w'’.-]*(?:\s+(?:[A-Z][\w'’.-]*|\d+))*)", sent):
            name = m.group(1).strip(".'’-")
            words = name.split()
            if m.start() == 0 and len(words) == 1:
                continue
            if m.start() == 0:
                words = words[1:] if words[0].lower() in NOT_NAMES else words
            words = [w for w in words if w.lower().strip(".") not in NOT_NAMES]
            if not words:
                continue
            candidate = " ".join(words)
            if (candidate.lower() in haystack or candidate.lower().replace(" ", "") in squashed
                    or all(re.sub(r"['’]s$", "", w.lower()) in haystack for w in words)):
                continue
            state = STATES.get(re.sub(r"['’]s$", "", candidate.lower()))
            if state and re.search(r"\b" + state + r"\b", packet_text(packet)):
                continue
            if re.sub(r"['’]s$", "", candidate.lower()) in DIRECTIONS:
                continue
            found.append({"check": "name", "claim": candidate, "context": sent})
    return found


def check_directions(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fire and place bearings not in the evidence. Wind directions are checked against the weather in wind.py."""
    from backend.bench.wind import split

    _, text = split(text, packet)
    known = set(re.findall(r"\b(N|NE|E|SE|S|SW|W|NW|NNE|ENE|ESE|SSE|SSW|WSW|WNW|NNW)\b", packet_text(packet)))
    known |= {k[-2:] if len(k) == 3 else k for k in known}
    found = []
    pattern = r"\b(north|south|east|west)-(north|south)(east|west)\b|\b(north|south)?-?(east|west)\b|\b(north|south)\b"
    for m in re.finditer(pattern, text, re.I):
        tail = text[m.end():m.end() + 12]
        if tail.lower().startswith((" coast", " side")):
            continue
        # Part of a name, such as East Lyme, North Dakota or Lawton North.
        if m.group(0)[0].isupper():
            before = text[max(0, m.start() - 30):m.start()]
            if re.match(r"[\s-]+[A-Z]", tail) or re.search(r"[A-Z][\w'’.-]*\s+$", before):
                continue
        if m.group(1):
            # A sixteen-point name is fine when it or either eight-point half of it is in the evidence.
            first, second = DIRECTIONS[m.group(1).lower()], DIRECTIONS[(m.group(2) + m.group(3)).lower()]
            ok = bool({first + second, first, second} & known)
        else:
            ok = DIRECTIONS[m.group(0).lower().replace("-", "")] in known
        if not ok:
            found.append({"check": "direction", "claim": m.group(0), "context": text[max(0, m.start() - 50):m.end() + 20]})
    return found


def check_category(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    actual = str(packet.get("observation", {}).get("category") or "").lower()
    found = []
    for sent in sentences(text):
        low = sent.lower()
        if not re.search(r"\b(aqi|air quality|index|rating|range|category|air in|air is|rated)\b", low):
            continue
        for cat in CATEGORIES:
            for m in re.finditer(r"\b" + cat + r"\b", low):
                after = low[m.end():m.end() + 20]
                before = low[max(0, m.start() - 12):m.start()]
                if cat == "good" and not (sent[m.start():m.start() + 1] == "G" or re.match(r"\s*(range|rating|category|level|aqi|air quality)", after) or "in the" in before):
                    continue
                if cat == "unhealthy" and re.match(r"\s+for sensitive", after):
                    continue
                if cat == "unhealthy" and before.endswith("very "):
                    continue
                if cat != actual:
                    found.append({"check": "category", "claim": sent[m.start():m.end()], "context": sent})
            low = re.sub(r"\b" + cat + r"\b", " ", low)
    return found


def mentioned_pollutants(sent: str) -> List[str]:
    return [code for pattern, code in POLLUTANT_TERMS if re.search(pattern, sent, re.I)]


def check_pollutant(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    actual = primary(packet)
    found = []
    for sent in sentences(text):
        if not LEAD_WORDS.search(sent):
            continue
        named = mentioned_pollutants(sent)
        if len(named) == 1 and named[0] != actual:
            found.append({"check": "pollutant", "claim": named[0], "context": sent})
    return found


def check_aqi(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    aqi = packet.get("observation", {}).get("aqi")
    found = []
    for m in re.finditer(r"\b(?:aqi|index|air quality index)(?:\s+(?:of|is|at|reading of|value of|reads|sits at|was))*\s+(?:about\s+)?(\d{1,3})\b|\b(\d{1,3})\s+on the (?:air quality )?index", text, re.I):
        n = int(m.group(1) or m.group(2))
        if aqi is not None and n != int(aqi):
            found.append({"check": "aqi", "claim": m.group(0), "context": m.group(0)})
    return found


def check_alert_status(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    """No-alert claims need a completed alert query. An outage claim needs a failed one."""
    from backend.alert_audit import veto

    status = (next((s for s in packet.get("signals", []) if s.get("id") == "nws_dust_alert"), {}) or {}).get("status")
    reason = veto({"unavailable": "unavailable", "absent": "data", "present": "data"}.get(status), text)
    return [{"check": "alert", "claim": reason, "context": ""}] if reason else []


CHECKS = (check_alert_status, check_aqi, check_category, check_pollutant, check_numbers, check_names, check_directions)


def check(text: str, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All deterministic findings. Empty means no checkable claim is wrong."""
    found: List[Dict[str, Any]] = []
    for fn in CHECKS:
        found.extend(fn(text, packet))
    return found
