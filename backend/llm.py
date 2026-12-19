import asyncio
import json
from dataclasses import dataclass
from typing import Dict, Any, List, AsyncGenerator, Optional
from backend.config import DEEPSEEK_API_KEY


@dataclass
class BriefingResult:
    """Structured result of a briefing generation.

    Carries the narrative plus real token usage from the API response and a
    ``fell_back`` flag set when the deterministic fallback was used.
    """
    narrative: str
    input_tokens: int = 0
    output_tokens: int = 0
    fell_back: bool = False


@dataclass
class StreamMeta:
    """Out-param for streamed briefings.

    A stream yields tokens, so it cannot return a value alongside them; this
    small typed out-param records ``fell_back`` and any reported token usage.
    """
    fell_back: bool = False
    input_tokens: int = 0
    output_tokens: int = 0

WRITER_MODEL = "deepseek-v4-flash"

SYSTEM_PROMPT = """You are a friendly, engaging air quality expert explaining air pollution evidence to an everyday user.

Use only evidence explicitly supplied. Give the reported category, pollutant
and one or two supported observations. If the cause is unknown say so. Keep
uncertain explanations conditional. Never infer a trend, personal sensitivity,
clear skies, regional conditions or an absence of pollution from missing data.
Do not infer a fire reached the ground from smoke overhead. Avoid adding
specific forecasts, geographic details or comparisons beyond the packet.
Use the listed supporting facts directly. Do not calculate wind alignment
or transport from bearings, headings, distances or raw wind measurements.
Omit unsupported detail rather than speculating about it.

Rules:
1. Tone: Light, clear, and human. Speak directly to the user.
2. Structure: 2 short, readable paragraphs. Total length MUST stay under ~110 words (roughly 2-4 sentences per paragraph) — a tight briefing, never an essay. Every sentence must earn its place.
3. NO HEADERS OR TITLES: Do NOT include titles, dates, or headers (no "**Briefing:**", no "# Titles").
4. NO JARGON OR INTERNAL SCORES: NEVER mention raw acronyms or backend numbers (no "hypothesis score of 90", no "AOD 0.68", no "FIRMS", no "photochemical ozone formation"). Translate technical data into plain English (e.g. "a thick layer of overhead smoke", "satellite fire trackers", "cool temperatures suppressing ozone").
5. Grounding: Ground every statement strictly in the provided signals[], hypotheses[], and open_questions[]. Never invent unlisted fires or industrial plants.
6. Actionable Takeaway: End with a warm, 1-sentence practical health tip tailored to the AQI category.
7. Good AQI Rule (AQI <= 50): When ground AQI is 50 or below, state clearly in your very first sentence that surface air is healthy and clean. Do NOT write as if there is elevated air pollution to explain. If satellite feeds or news mention distant fires or high-altitude smoke, describe only the reported regional evidence whose surface impact is uncertain.
8. Fire Name Corroboration: Only state that a named wildfire is affecting ground air if support lists nearby thermal hotspots, a NOAA smoke-plume analysis, or a federal incident registry listing. News or haze alone is not enough; overhead haze without verified fire evidence should be framed as regional/urban particles, not a confirmed distant wildfire.
9. No Invented Transport: Do NOT invent transport mechanisms (e.g. trapping by light winds or shallow boundary layer) unless those appear in the top hypothesis's support list.
10. Unverified News Handling: If open_questions mention an unverified news fire, treat it as uncertainty or distant context, not the primary cause.
11. Reading Conflicts: If open_questions mention a mismatch between the reported AQI and a monitor reading, acknowledge it in one plain sentence that explains the difference (the AQI is a longer-term average; the monitor reading is current), and do not present it as a reason to doubt the overall AQI verdict.
12. No Invented Fire Size: Never assign a size, acreage, or rank to a fire whose name is sourced only from news headlines. If a fire's size is unknown, say the size is unknown - do not invent one, and do not describe it as a cluster of smaller fires.
"""

READINGS = {
    "AirNow": (
        "This is a monitor reading from {area}.",
        "This is a measured reading: the hourly AQI from the {area} monitor, reported by AirNow. "
        "Pollutant values are AQI sub-indexes.",
    ),
    "Open-Meteo": (
        "This is a modeled estimate, not a monitor reading.",
        "This is a modeled estimate from the Open-Meteo air quality model for these coordinates, "
        "not a monitor reading. Pollutant values are modeled concentrations in micrograms per cubic meter.",
    ),
}


def reading_note(observation, short=False):
    """Plain statement of where the AQI came from, so nobody has to guess measured vs modeled."""
    pair = READINGS.get((observation or {}).get("source"))
    if not pair:
        return ""
    return pair[0 if short else 1].format(area=observation.get("reporting_area") or "the nearest site")


def text_evidence(payload):
    """Keep FIRMS counts and nearest-cluster evidence, omit the map overlay, name the wind direction, and state the AQI's provenance."""
    observation = payload.get("observation")
    if isinstance(observation, dict) and reading_note(observation):
        payload = {**payload, "observation": {**observation, "reading": reading_note(observation)}}
    signals = payload.get("signals")
    if not isinstance(signals, list):
        return payload
    return {**payload, "signals": [_text_signal(item) for item in signals]}


def _text_signal(item):
    if not isinstance(item, dict):
        return item
    if item.get("id") == "firms_upwind":
        return {k: v for k, v in item.items() if k != "hotspots"}
    if item.get("id") == "wind":
        from backend.bench.wind import compass, wind_angle

        angle = wind_angle({"signals": [item]})
        if angle is not None:
            # Name the direction here so the writer doesn't convert degrees itself.
            return {**item, "from_direction": compass(angle)}
    return item


FALLBACK_CAUSES = {
    "wildfire_smoke": "wildfire smoke",
    "ozone_episode": "ozone forming in heat and sunlight",
    "windblown_dust": "windblown dust",
    "winter_stagnation": "pollution trapped near the ground by calm, cold air",
}


def generate_fallback_narrative(
    location: Dict[str, Any],
    observation: Dict[str, Any],
    signals: List[Dict[str, Any]],
    hypotheses: List[Dict[str, Any]],
    open_questions: List[str]
) -> str:
    loc_name = location.get("name", "this location")
    aqi_val = observation.get("aqi", 0)
    category = observation.get("category", "Good")
    pollutant = observation.get("primary_pollutant", "PM2.5")

    reading = reading_note(observation, short=True)
    if aqi_val <= 50:
        text = f"Air quality in {loc_name} is currently Good (AQI {aqi_val}). Breathing air at the ground level is clean and healthy. {reading} "
        fire_feeds = ("aerosol_plume", "firms_upwind", "hms_smoke", "wfigs_incident")
        if any(s.get("status") == "present" for s in signals if s.get("id") in fire_feeds):
            text += "Some fire or smoke activity is reported in the region, but surface readings here are not elevated. "
        text += "\n\nIt's a good day to be outside."
        return text

    top_h = hypotheses[0] if hypotheses else None
    pollutant_desc = "coarse particles (PM10)" if pollutant == "PM10" else ("fine particles (PM2.5)" if "PM" in pollutant else pollutant)
    text = f"Air quality in {loc_name} is currently {category} (AQI {aqi_val}), with {pollutant_desc} as the primary reporting pollutant. {reading} "

    if top_h and top_h.get("confidence") == "low":
        top_h = None
        text += "The available data can't pin down the cause. "
    elif top_h and top_h.get("id") == "urban_industrial_pm":
        # Ranked first by elimination, not by a signal of its own.
        text += "No fire, dust or stagnation signal explains it, so local or regional sources are a guess rather than a finding. "
    elif top_h:
        cause = FALLBACK_CAUSES.get(top_h.get("id"), top_h["title"].lower())
        if top_h["confidence"] == "high":
            text += f"The evidence points to {cause}. "
        else:
            text += f"{cause[0].upper() + cause[1:]} is possible but not confirmed. "
        support = [
            s.replace("Dense atmospheric column particle plume detected", "Thick overhead smoke plume detected")
             .replace("AOD", "particle density")
             .replace("NASA FIRMS", "satellite fire tracking")
             .replace("FIRMS", "satellite fire tracking")
            for s in top_h["support"]
            if not s.startswith("Surface PM")
        ]
        if support:
            text += "Key observations: " + "; ".join(support) + ". "
    elif not hypotheses:
        text += "No strong attribution signals were identified. "

    if open_questions:
        text += "\n\n" + " ".join(open_questions)

    if aqi_val > 100:
        text += "\n\nIf you have sensitive lungs or asthma, consider keeping windows closed and taking it easy outdoors today."
    else:
        text += "\n\nIt is a good day to monitor local air trends if you are sensitive to air pollution."

    return text

async def generate_narrative_briefing(
    location: Dict[str, Any],
    observation: Dict[str, Any],
    signals: List[Dict[str, Any]],
    hypotheses: List[Dict[str, Any]],
    open_questions: List[str],
) -> BriefingResult:
    """Generate a briefing and return a ``BriefingResult`` carrying the
    narrative, real token usage from the API response, and a ``fell_back``
    flag when the deterministic fallback was used — lets the caller record
    honest cost without mutating an out-param."""
    if not DEEPSEEK_API_KEY:
        return BriefingResult(
            narrative=generate_fallback_narrative(location, observation, signals, hypotheses, open_questions),
            fell_back=True,
        )

    evidence_payload = {
        "location": location,
        "observation": observation,
        "signals": signals,
        "hypotheses": hypotheses,
        "open_questions": open_questions
    }

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(base_url="https://api.deepseek.com", api_key=DEEPSEEK_API_KEY)
        
        response = await client.chat.completions.create(
            model=WRITER_MODEL,
            extra_body={"thinking": {"type": "disabled"}},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Brief the user on this evidence package in a warm, light, conversational voice without headers or internal scores:\n{json.dumps(text_evidence(evidence_payload), indent=2)}"}
            ],
            max_tokens=280,
            temperature=0.4
        )
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        narrative = response.choices[0].message.content.strip()
        if narrative.startswith("**Briefing") or narrative.startswith("#"):
            lines = narrative.split("\n")
            narrative = "\n".join([l for l in lines if not l.startswith("**Briefing") and not l.startswith("#")]).strip()
        if not narrative:
            return BriefingResult(
                narrative=generate_fallback_narrative(location, observation, signals, hypotheses, open_questions),
                fell_back=True,
            )
        return BriefingResult(
            narrative=narrative,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    except Exception as e:
        print(f"[LLM Generation Warning]: {e}", flush=True)
        return BriefingResult(
            narrative=generate_fallback_narrative(location, observation, signals, hypotheses, open_questions),
            fell_back=True,
        )

async def generate_narrative_briefing_stream(
    location: Dict[str, Any],
    observation: Dict[str, Any],
    signals: List[Dict[str, Any]],
    hypotheses: List[Dict[str, Any]],
    open_questions: List[str],
    stream_meta: Optional[StreamMeta] = None,
    *, system_prompt: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Stream narrative briefing tokens in real-time from DeepSeek API (stream=True).
    Yields string tokens directly. ``stream_meta`` (optional ``StreamMeta``
    out-param) has ``fell_back`` set when the deterministic fallback was used,
    plus ``input_tokens`` / ``output_tokens`` when the provider includes a usage
    chunk. Note: a stream cannot return a value alongside the yielded tokens, so
    the small typed out-param is unavoidable.
    """
    if not DEEPSEEK_API_KEY:
        if stream_meta is not None:
            stream_meta.fell_back = True
        fallback = generate_fallback_narrative(location, observation, signals, hypotheses, open_questions)
        words = fallback.split(" ")
        for w in words:
            yield w + " "
        return

    evidence_payload = {
        "location": location,
        "observation": observation,
        "signals": signals,
        "hypotheses": hypotheses,
        "open_questions": open_questions
    }

    emitted_any = False
    finished = False
    try:
        from openai import AsyncOpenAI
        async with AsyncOpenAI(base_url="https://api.deepseek.com", api_key=DEEPSEEK_API_KEY,
                               timeout=8, max_retries=0) as client:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 16
            stream_response = await asyncio.wait_for(client.chat.completions.create(
                model=WRITER_MODEL,
                extra_body={"thinking": {"type": "disabled"}},
                messages=[
                    {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
                    {"role": "user", "content": f"Brief the user on this evidence package in a warm, light, conversational voice without headers or internal scores:\n{json.dumps(text_evidence(evidence_payload), indent=2)}"}
                ],
                max_tokens=280,
                temperature=0.4,
                stream=True,
                stream_options={"include_usage": True},
            ), timeout=10)

            try:
                async for chunk in _bounded_chunks(stream_response, deadline):
                    usage = getattr(chunk, "usage", None)
                    if usage is not None and stream_meta is not None:
                        stream_meta.input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                        stream_meta.output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    if finished:
                        if stream_meta is None or stream_meta.input_tokens or stream_meta.output_tokens:
                            break
                        continue
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.delta and choice.delta.content:
                        emitted_any = True
                        yield choice.delta.content
                    if choice.finish_reason is not None:
                        finished = choice.finish_reason == "stop"
                        if not finished or stream_meta is None or stream_meta.input_tokens or stream_meta.output_tokens:
                            break
            finally:
                # Stopping early leaves the HTTP stream open; close it here rather than at garbage collection.
                await _close_stream(stream_response)
            if not (emitted_any and finished):
                raise ValueError("empty or incomplete model response")
    except Exception as exc:
        if emitted_any and finished:
            # The model already finished cleanly; a timeout or error while waiting for the
            # trailing usage chunk must never downgrade a good answer to the fallback.
            print(f"[LLM Stream Usage Warning]: {type(exc).__name__}", flush=True)
            return
        print(f"[LLM Stream Warning]: {type(exc).__name__}", flush=True)
        if stream_meta is not None:
            stream_meta.fell_back = True
        # After partial output the route sends an authoritative replacement.
        if not emitted_any:
            yield generate_fallback_narrative(location, observation, signals, hypotheses, open_questions)


async def _close_stream(stream):
    close = getattr(stream, "close", None)
    if close is None:
        return
    try:
        result = close()
        if hasattr(result, "__await__"):
            await result
    except Exception:
        pass


async def _bounded_chunks(stream, deadline):
    iterator = aiter(stream)
    while True:
        try:
            chunk = await asyncio.wait_for(anext(iterator), deadline - asyncio.get_running_loop().time())
        except StopAsyncIteration:
            return
        yield chunk
