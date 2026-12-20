"""Five signed public journeys. Never store coordinates, tokens, or answer text."""

import asyncio
import json
import time
from pathlib import Path
import httpx

# Raleigh, Chicago, Houston, Denver and Seattle. Keep locations fixed across runs.
ZIPS = ("27601", "60601", "77002", "80202", "98101")


async def journey(client, z):
    start = time.monotonic()

    def ms():
        return round((time.monotonic() - start) * 1000)

    row = {"zip": z, "stage": "health", "ok": False}
    try:
        async with asyncio.timeout(45):
            health = await client.get("/health")
            health.raise_for_status()
            row["revision"] = health.json()["revision"]
            row["stage"] = "lookup"
            start = time.monotonic()
            res = await client.get("/api/aqi", params={"zip": z})
            res.raise_for_status()
            d = res.json()
            loc, o = d["location"], d["observation"]
            if (
                loc.get("zip_code") != z
                or not d["observation_token"]
                or o.get("aqi") is None
            ):
                return row
            row.update(lookup_ms=ms(), stage="stream")
            params = {k: loc[k] for k in ("lat", "lon", "zip_code")}
            params.update({k: o[k] for k in ("aqi", "primary_pollutant", "category")})
            params["observation_token"] = d["observation_token"]
            event = None
            signals = False
            async with client.stream(
                "GET", "/api/why/stream", params=params
            ) as response:
                response.raise_for_status()
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    return row
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    if event == "signals_ready":
                        signals = (
                            isinstance(data.get("signals"), list)
                            and data.get("coverage") == d["coverage"]
                        )
                    if event == "llm_token" and data.get("token", "").strip():
                        row.setdefault("first_ms", ms())
                    if event == "error":
                        return row
                    if event == "complete":
                        if (
                            not signals
                            or not data.get("narrative", "").strip()
                            or type(data.get("fallback_used")) != bool
                        ):
                            return row
                        row.update(
                            stage="complete",
                            ok=True,
                            total_ms=ms(),
                            fallback=data["fallback_used"],
                        )
                        return row
    except httpx.HTTPStatusError as exc:
        row["http"] = exc.response.status_code
    except (
        httpx.HTTPError,
        TimeoutError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
    ) as exc:
        row["error"] = type(exc).__name__
    return row


async def main():
    rows = []
    async with httpx.AsyncClient(
        base_url="https://getupwind.me",
        timeout=36,
        headers={"X-Upwind-Probe": "scheduled-v1"},
    ) as client:
        for z in ZIPS:
            rows.append(await journey(client, z))
            Path("probes.json").write_text(json.dumps(rows, indent=2))
            if rows[-1].get("http") == 429:
                break
    return 0 if len(rows) == len(ZIPS) and all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
