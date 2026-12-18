"""Regenerate answers from frozen packets with the current writer prompt and model."""

import asyncio
import hashlib
import time
from typing import Any, Dict, List

from backend.bench.cases import append_jsonl, read_jsonl


def writer_version() -> str:
    from backend.llm import SYSTEM_PROMPT, WRITER_MODEL

    return f"{WRITER_MODEL}:{hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12]}"


async def run_writer(cases: List[Dict[str, Any]], out, limit: int = 0, concurrency: int = 1) -> Dict[str, int]:
    from backend.llm import StreamMeta, generate_narrative_briefing_stream

    version = writer_version()
    done = {r["case"] for r in read_jsonl(out) if r["writer"] == version}
    todo = [c for c in cases if c["id"] not in done][: limit or None]
    queue = list(todo)
    count = [0]

    async def one(c):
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
        count[0] += 1
        print(f"writer {count[0]}/{len(todo)} fallback={meta.fell_back}", flush=True)

    async def worker():
        while queue:
            await one(queue.pop(0))

    await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    return {"written": len(todo)}
