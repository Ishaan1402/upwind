"""Live capture: one signed lookup and one stream per ZIP against a local server.

Runs the real app in-process with live feeds and the configured writer. Keeps
the first answer, the evidence packet the writer saw, timing, provider status
codes and the raw AQI provider responses so source logic can be replayed.
Needs the API keys in the environment. Do not point it at production.
"""

import asyncio
import csv
import json
import os
import random
import secrets
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.bench.cases import append_jsonl, read_jsonl

STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
          "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split()
CITIES = "10001 60601 90012 94103 77002 80202 85004 30303 98101 27601".split()


def panel(seed: int = 1201826, per_state: int = 4) -> List[List[str]]:
    """Seeded ZIP panel: 10 large cities, then ``per_state`` distinct places and counties per state."""
    import pgeocode  # noqa: F401  (ensures the postal index is cached)

    index = Path.home() / ".cache/pgeocode/US-index.txt"
    rows = list(csv.DictReader(open(index)))
    rng = random.Random(seed)
    selected = [next(x for x in rows if x["postal_code"] == z) for z in CITIES]
    for st in STATES:
        pool = [r for r in rows if r["state_code"] == st and r["county_name"] and r["latitude"] and r["longitude"]]
        rng.shuffle(pool)
        counts = Counter(r["place_name"] for r in pool)
        chosen: List[Dict[str, str]] = []
        for r in sorted(pool, key=lambda x: -counts[x["place_name"]])[:1] + pool:
            if any(x["state_code"] == st and (x["place_name"] == r["place_name"] or (x["county_name"] == r["county_name"] and st != "DE"))
                   for x in selected + chosen):
                continue
            chosen.append(r)
            if len(chosen) == per_state:
                break
        selected += chosen
    rng.shuffle(selected)
    return [[r["postal_code"], r["state_code"]] for r in selected]


async def _one(client, z: str, st: str, text_evidence) -> Dict[str, Any]:
    r: Dict[str, Any] = {"zip": z, "state": st, "id": z, "at": datetime.now(timezone.utc).isoformat(), "ok": False, "stage": "lookup", "timing": {}}
    start = time.monotonic()

    def ms():
        return round(1000 * (time.monotonic() - start))

    try:
        async with asyncio.timeout(47):
            a = await client.get("/api/aqi", params={"zip": z})
            a.raise_for_status()
            d = a.json()
            loc, obs = d["location"], d["observation"]
            if loc.get("zip_code") != z or not d.get("observation_token"):
                return r
            r["stage"] = "stream"
            r["timing"]["lookup_ms"] = ms()
            params = {k: loc[k] for k in ("lat", "lon", "zip_code")}
            params.update({k: obs[k] for k in ("aqi", "primary_pollutant", "category")})
            params["observation_token"] = d["observation_token"]
            event = None
            async with client.stream("GET", "/api/why/stream", params=params) as stream:
                stream.raise_for_status()
                async for line in stream.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    if not line.startswith("data: "):
                        continue
                    frame = json.loads(line[6:])
                    if event == "signals_ready" and frame.get("coverage") == d.get("coverage"):
                        r["packet"] = text_evidence(dict(location=loc, observation=obs, **{k: frame[k] for k in ("signals", "hypotheses", "open_questions")}))
                    if event == "llm_token" and frame.get("token", "").strip():
                        r["timing"].setdefault("first_ms", ms())
                    if event == "error":
                        return r
                    if event == "complete":
                        if "packet" not in r or not frame.get("narrative", "").strip() or type(frame.get("fallback_used")) is not bool:
                            return r
                        r.update(ok=True, stage="complete", fallback=bool(frame.get("fallback_used")), draft=frame["narrative"])
                        r["timing"].update(total_ms=ms(), server_ms=frame.get("completion_ms"))
                        return r
    except Exception as exc:
        r["error"] = type(exc).__name__
    return r


async def capture(out: Path, zips: List[List[str]], port: int = 18785, openaq_per_min: int = 36) -> None:
    import httpx
    import uvicorn

    os.environ.setdefault("RATE_LIMIT_WHY_PER_HOUR", "100000")
    os.environ.setdefault("OBSERVATION_TOKEN_SECRET", secrets.token_hex(32))
    os.environ["GROQ_API_KEY"] = ""  # no background judging during capture
    # Use a fresh local cache for each CLI invocation, never a developer's DB.
    import tempfile
    from backend import db
    run_dir = tempfile.TemporaryDirectory(prefix="upwind-capture-")
    previous_db = db.DB_PATH
    db.DB_PATH = str(Path(run_dir.name) / "capture.db")
    from backend.llm import text_evidence
    from backend.main import app

    calls: deque = deque()
    status: Counter = Counter()
    raw: Dict[str, Any] = {}
    stop_until = [0.0]
    send = httpx.AsyncClient.send

    async def counted(self, request, *a, **kw):
        host = request.url.host
        if host == "api.openaq.org":
            calls.append(time.monotonic())
        resp = await send(self, request, *a, **kw)
        status[f"{host}/{resp.status_code}"] += 1
        if host in ("www.airnowapi.org", "air-quality-api.open-meteo.com") and resp.status_code == 200:
            try:
                await resp.aread()
                raw.setdefault(host + request.url.path, resp.json())
            except Exception:
                pass
        if resp.status_code == 429:
            delay = resp.headers.get("Retry-After", "65")
            stop_until[0] = max(stop_until[0], time.monotonic() + max(65, int(delay) if delay.isdigit() else 65))
        return resp

    httpx.AsyncClient.send = counted
    done = {r["zip"] for r in read_jsonl(out)}
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, log_level="critical"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            await task
        await asyncio.sleep(0.05)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers={"X-Upwind-Probe": "scheduled-v1"}, timeout=38) as c:
            for i, (z, st) in enumerate(zips, 1):
                if z in done:
                    continue
                while True:
                    now = time.monotonic()
                    while calls and calls[0] < now - 61:
                        calls.popleft()
                    if now >= stop_until[0] and len(calls) < openaq_per_min:
                        break
                    await asyncio.sleep(1)
                status.clear()
                raw.clear()
                r = await _one(c, z, st, text_evidence)
                r["http"] = dict(status)
                r["raw"] = dict(raw)
                append_jsonl(out, r)
                print(i, st, r["ok"], r.get("fallback"), r["timing"].get("total_ms"), flush=True)
                if any(k.endswith("/429") for k in status if "airnow" in k or "deepseek" in k):
                    print("provider quota reached; rerun later to resume", flush=True)
                    break
                await asyncio.sleep(0.15)
    finally:
        server.should_exit = True
        await task
        httpx.AsyncClient.send = send
        db.DB_PATH = previous_db
        run_dir.cleanup()
