"""Regenerate answers from frozen packets with the current writer prompt and model."""

import hashlib
import time
from typing import Any, Dict, List

from backend.bench.cases import append_jsonl, read_jsonl


def writer_version() -> str:
    from backend.llm import SYSTEM_PROMPT, WRITER_MODEL

    return f"{WRITER_MODEL}:{hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]}"


async def run_writer(cases: List[Dict[str, Any]], out, limit: int = 0) -> Dict[str, int]:
    from backend.llm import StreamMeta, generate_narrative_briefing_stream

    version = writer_version()
    done = {r["case"] for r in read_jsonl(out) if r["writer"] == version}
    todo = [c for c in cases if c["id"] not in done][: limit or None]
    for i, c in enumerate(todo, 1):
        p = c["packet"]
        meta = StreamMeta()
        started = time.monotonic()
        first = None
        chunks = []
        async for chunk in generate_narrative_briefing_stream(
            p["location"], p["observation"], p["signals"], p["hypotheses"], p["open_questions"], stream_meta=meta
        ):
            if first is None and chunk.strip():
                first = time.monotonic()
            chunks.append(chunk)
        append_jsonl(out, {
            "case": c["id"], "writer": version, "draft": "".join(chunks), "fallback": meta.fell_back,
            "first_ms": round(1000 * (first - started)) if first else None,
            "total_ms": round(1000 * (time.monotonic() - started)),
        })
        print(f"writer {i}/{len(todo)} fallback={meta.fell_back}", flush=True)
    return {"written": len(todo)}
