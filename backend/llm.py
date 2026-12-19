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

SYSTEM_PROMPT = """You write a short local air-quality explanation for someone asking "Why is the AQI like this here?" Use only the supplied data. Answer in two short paragraphs, at most 100 words. No headings, technical feed names, scores, or invented details.

Start with the reported AQI number and category. Name the main pollutant in plain language. If the value is modeled, say so. Explain what is driving the index before discussing where pollution might come from. For Good air, avoid implying an incident needs explaining.

Use one or two concrete local details that help explain this reading. Prefer a relevant measurement, wind or temperature, or what a smoke map actually showed. State a possible mechanism only when a supplied signal supports it. Explain uncertainty in plain language. If the cause can't be narrowed down, say so and say why. The ranking and generated explanations are suggestions, not observations. Ignore inferences in them that exceed the underlying signals.

Never turn a missing feed into a negative report or a negative report into certainty. A clear map does not rule out ground smoke. Smoke overhead, a hotspot or an incident cannot establish the source, altitude, movement or surface impact. Do not attach a fire name to a hotspot. Do not generalize one cluster's direction or distance to a group. Omit unverified news. Don't assume that a monitor exists, is absent or measured a pollutant unless shown. For a reported discrepancy explain that an index can average over a longer period than a recent monitor measurement. Give one brief practical suggestion appropriate to the category without claiming the air is safe for everyone or giving medical advice.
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
