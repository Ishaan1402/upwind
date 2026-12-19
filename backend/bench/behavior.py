"""Behavior lock: a fingerprint of everything the app, the gates and the CLIs do.

Take one before a cleanup and check it after every commit. Any change in what
the code does shows up as a changed digest with the first differing item.

    python -m backend.bench.behavior snapshot          # writes backend/bench/data/behavior-lock.json.gz (gzipped: about 8,500 digests, nobody reads it by hand)
    python -m backend.bench.behavior check             # exit 1 and a report if anything changed
    python -m backend.bench.behavior check --allow-removed 'files/backend/bench/data/trial-20261218-dev2/*'

Everything runs offline. Collectors run in a child process with every API key
blank (mode "blank") or set to a dummy value with the OpenAI client replaced by
a fake that returns fixed replies (mode "fake"). Sockets are blocked, httpx
gets a transport that answers 503 and records each request, and the SQLite
cache, evidence archive and HOME point at a temporary folder.

Normalized before hashing (nothing else is):
- millisecond timings (keys ending in "ms" such as total_ms, writer_ms, duration_ms)
- "now" timestamps: any date within two days of today (YYYY-MM-DD, YYYYMMDD) and
  the time that follows it, plus the keys as_of, generated_at, exported_at, day
- the temporary folder path and the repository path inside strings
- response headers date, etag, last-modified, x-request-id, content-length (the body is hashed itself)
- asyncio.wait_for timeouts are rounded up to the next 0.5 s, because the
  streaming code passes "deadline minus now"
Run snapshot and check with the same Python and the same installed packages;
check refuses if they differ, because argparse help and the OpenAPI schema
change with them.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import copy
import datetime as _dt
import fnmatch
import gzip
import hashlib
import io
import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "backend" / "bench" / "data"
LOCK = DATA / "behavior-lock.json.gz"
SCHEMA = 1
APP_PACKETS = 30
KEY_VARS = (
    "AIRNOW_KEY", "OPENAQ_API_KEY", "FIRMS_MAP_KEY", "CENSUS_API_KEY", "DEEPSEEK_API_KEY",
    "GROQ_API_KEY", "OPENROUTER_API_KEY", "JUDGE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY",
    "OBSERVATION_TOKEN_SECRET",
)
PACKAGES = ("fastapi", "starlette", "pydantic", "httpx", "openai", "pytest")
VOLATILE_KEYS = {"as_of", "generated_at", "exported_at", "day"}
DROP_HEADERS = {"date", "etag", "last-modified", "x-request-id", "content-length"}
FAKE_SHA = "0" * 40


# ----------------------------------------------------------------- helpers

def canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(canon(value).encode("utf-8")).hexdigest()


def short(value: Any) -> str:
    return digest(value)[:12]


# Sections whose short values are stored so a failed check can print before/after.
SHOW_VALUES = ("app", "cli", "cli_help", "config", "api_surface", "import_closure", "claim_gate", "pytest")


def read_rows(path: Path) -> List[Dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO).as_posix()


class Normalizer:
    """Removes run-dependent values: timings, today's timestamps, temp and repo paths."""

    def __init__(self, tmp: Optional[str] = None):
        today = _dt.datetime.now(_dt.timezone.utc).date()
        days = {today + _dt.timedelta(days=d) for d in range(-2, 3)}
        local = _dt.date.today()
        days |= {local + _dt.timedelta(days=d) for d in range(-2, 3)}
        tokens = sorted({d.isoformat() for d in days} | {d.strftime("%Y%m%d") for d in days}, key=len, reverse=True)
        time = r"(?:[T _]\d{2}(?::?\d{2}(?::?\d{2}(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
        self.now_re = re.compile("(?:" + "|".join(map(re.escape, tokens)) + ")" + time)
        self.paths = [p for p in (tmp, str(REPO)) if p]

    def text(self, s: str) -> str:
        for p in self.paths:
            s = s.replace(p, "<tmp>" if p != str(REPO) else "<repo>")
        return self.now_re.sub("<now>", s)

    def __call__(self, value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                ks = str(k)
                if ks in VOLATILE_KEYS or ks == "ms" or ks.endswith("_ms"):
                    out[ks] = "<volatile>"
                else:
                    out[self.text(ks)] = self(v)
            return out
        if isinstance(value, (list, tuple)):
            return [self(v) for v in value]
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value


# ------------------------------------------------------- offline sandbox

class Recorder:
    def __init__(self):
        self.calls: Dict[str, List[Any]] = {"httpx": [], "openai": [], "wait_for": [], "sleep": [], "blocked": []}

    def add(self, kind: str, item: Any) -> None:
        # Only the app's own calls: framework internals (anyio, starlette) vary between runs and versions.
        if kind in ("wait_for", "sleep", "blocked") and "<outside backend>" in canon(item):
            return
        self.calls[kind].append(item)

    def take(self) -> Dict[str, List[str]]:
        out = {k: sorted(canon(v) for v in vals) for k, vals in self.calls.items()}
        for vals in self.calls.values():
            vals.clear()
        return out


def _caller(skip_files: Tuple[str, ...] = ()) -> str:
    frame = sys._getframe(2)
    while frame is not None:
        f = frame.f_code.co_filename
        if f.startswith(str(REPO / "backend")) and not f.endswith("behavior.py") and f not in skip_files:
            return f"{Path(f).resolve().relative_to(REPO).as_posix()}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "<outside backend>"


FAKE_REVIEW = '{"label": "S", "issues": [], "useful": true}'
FAKE_VERDICT = ('{"verdict": "pass", "grounded": true, "checks": [], "reasoning": "fixed offline reply",'
                ' "hallucinations": [], "leaked_jargon": []}')
FAKE_CLEAN = "Fixed offline reply. The reported air quality reading is the main thing to watch today."
FAKE_RISKY = ("Fixed offline reply. Smoke from a large wildfire 12 miles upwind is driving this, "
              "and winds from the north are carrying it straight here.")


def _fake_reply(kwargs: Dict[str, Any], reviewer_prompt: str) -> str:
    messages = kwargs.get("messages") or []
    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    if (kwargs.get("response_format") or {}).get("type") == "json_object":
        return FAKE_REVIEW if system.strip() == reviewer_prompt.strip() else FAKE_VERDICT
    user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    return FAKE_RISKY if int(hashlib.sha256(user.encode()).hexdigest(), 16) % 2 else FAKE_CLEAN


def _contract(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in kwargs.items() if k != "messages"}
    out["messages"] = [{"role": m.get("role"), "content": short(m.get("content"))} for m in kwargs.get("messages") or []]
    return out


def install_fakes(rec: Recorder, tmp: str) -> None:
    """Block the network, fake httpx and the OpenAI client, record timeouts and sleeps."""
    import socket

    def blocked(*a, **k):
        rec.add("blocked", _caller())
        raise OSError("network blocked by behavior check")

    socket.socket.connect = blocked  # type: ignore[assignment]
    socket.socket.connect_ex = blocked  # type: ignore[assignment]
    socket.create_connection = blocked  # type: ignore[assignment]
    socket.getaddrinfo = blocked  # type: ignore[assignment]

    real_wait_for, real_sleep = asyncio.wait_for, asyncio.sleep

    async def wait_for(aw, timeout=None, **kw):
        t = None if timeout is None else math.ceil(float(timeout) * 2) / 2
        rec.add("wait_for", [_caller(), t])
        return await real_wait_for(aw, timeout, **kw)

    async def sleep(delay=0, result=None):
        rec.add("sleep", [_caller(), round(float(delay), 3)])
        return await real_sleep(0, result)

    asyncio.wait_for = wait_for  # type: ignore[assignment]
    asyncio.sleep = sleep  # type: ignore[assignment]

    import httpx

    norm = Normalizer(tmp)

    def handler(request: "httpx.Request") -> "httpx.Response":
        url = request.url
        rec.add("httpx", [request.method, url.host, norm.text(url.path), sorted(set(url.params.keys()))])
        return httpx.Response(503, text="offline")

    real_async_init, real_sync_init = httpx.AsyncClient.__init__, httpx.Client.__init__

    def async_init(self, *a, **kw):
        if "transport" not in kw:  # the app's own outbound clients; the TestClient brings its transport
            rec.add("httpx", ["AsyncClient", _caller(), repr(kw.get("timeout")), sorted(kw)])
            kw["transport"] = httpx.MockTransport(handler)
        real_async_init(self, *a, **kw)

    def sync_init(self, *a, **kw):
        if "transport" not in kw:  # the app's own outbound clients; the TestClient brings its transport
            rec.add("httpx", ["Client", _caller(), repr(kw.get("timeout")), sorted(kw)])
            kw["transport"] = httpx.MockTransport(handler)
        real_sync_init(self, *a, **kw)

    httpx.AsyncClient.__init__ = async_init  # type: ignore[assignment]
    httpx.Client.__init__ = sync_init  # type: ignore[assignment]

    import openai

    reviewer_prompt = (REPO / "backend" / "bench" / "reviewer.txt").read_text(encoding="utf-8")

    class _Stream:
        def __init__(self, text: str):
            words = text.split(" ")
            third = max(1, len(words) // 3)
            parts = [" ".join(words[:third]) + " ", " ".join(words[third:2 * third]) + " ", " ".join(words[2 * third:])]
            chunk = lambda content, finish: SimpleNamespace(  # noqa: E731
                choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)], usage=None)
            self.items = [chunk(p, None) for p in parts[:-1]] + [chunk(parts[-1], "stop")]
            self.items.append(SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=400, completion_tokens=60)))

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.items:
                raise StopAsyncIteration
            return self.items.pop(0)

    class _Completions:
        def __init__(self, init: Dict[str, Any]):
            self.init = init

        async def create(self, **kwargs):
            rec.add("openai", [self.init, _caller(), _contract(kwargs)])
            text = _fake_reply(kwargs, reviewer_prompt)
            if kwargs.get("stream"):
                return _Stream(text)
            return SimpleNamespace(
                model=kwargs.get("model"),
                choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=400, completion_tokens=120),
            )

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            init = {k: v for k, v in kwargs.items() if k != "api_key"}
            init["api_key_set"] = bool(kwargs.get("api_key"))
            self.chat = SimpleNamespace(completions=_Completions(init))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def close(self):
            return None

    openai.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[assignment]


def child_env(mode: str, tmp: str) -> Dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(Path(tmp) / "home"),
        "PYTHONPATH": str(REPO),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "COLUMNS": "100",
        "TZ": "UTC",
        "LANG": "C.UTF-8",
        "UPWIND_EVIDENCE_DIR": str(Path(tmp) / "archive"),
        "RATE_LIMIT_AQI_PER_MIN": "1000000",
        "RATE_LIMIT_WHY_PER_HOUR": "1000000",
        "RATE_LIMIT_EVENTS_PER_MIN": "1000000",
        "BEHAVIOR_TMP": tmp,
        # The US postal index the app geocodes with; read only, never downloaded here.
        "PGEOCODE_DATA_DIR": os.environ.get("PGEOCODE_DATA_DIR", str(Path.home() / ".cache" / "pgeocode")),
    }
    for key in KEY_VARS:
        env[key] = "offline-fake-key" if mode == "fake" and key not in ("OBSERVATION_TOKEN_SECRET",) else ""
    return env


# ---------------------------------------------------------- data sources

def packet_sources() -> List[Tuple[str, str, Dict[str, Any]]]:
    """(source, case id, packet) for every stored packet: live captures, trials, confirmations."""
    out = []
    for path in sorted(DATA.rglob("*.jsonl.gz")):
        try:
            rows = read_rows(path)
        except (OSError, ValueError):
            continue
        src = rel(path.parent if path.name == "packets.jsonl.gz" else path).replace("backend/bench/data/", "")
        for i, r in enumerate(rows):
            cid = str(r.get("id") or r.get("zip") or i)
            if isinstance(r.get("packet"), dict) and r["packet"].get("observation") is not None:
                out.append((src, cid, r["packet"]))
            elif isinstance(r.get("inputs"), dict) and isinstance(r.get("arms"), dict):
                for arm in sorted(r["arms"]):
                    out.append((src, f"{cid}/{arm}", dict(**r["inputs"], **r["arms"][arm])))
    return out


def draft_sources(packets: Dict[Tuple[str, str], Dict[str, Any]]) -> List[Tuple[str, str, Dict[str, Any], str, bool]]:
    """(source, item id, packet, text, writer_fallback) for every frozen draft with its packet."""
    out = []
    for path in sorted(DATA.rglob("*.jsonl.gz")):
        if path.name == "packets.jsonl.gz":
            continue
        src = rel(path).replace("backend/bench/data/", "")
        for i, r in enumerate(read_rows(path)):
            if not isinstance(r.get("packet"), dict):
                continue
            cid = str(r.get("id") or r.get("zip") or i)
            for field in ("draft", "raw"):
                if isinstance(r.get(field), str) and r[field].strip():
                    out.append((src, f"{cid}/{field}", r["packet"], r[field], bool(r.get("fallback") and field == "draft")))
    for order_path in sorted(DATA.rglob("order.json")):
        folder = order_path.parent
        drafts_path = folder / "drafts.jsonl"
        if not drafts_path.exists() or not (folder / "packets.jsonl.gz").exists():
            continue
        src = rel(folder).replace("backend/bench/data/", "")
        order = {x["blind"]: x for x in json.loads(order_path.read_text())}
        for d in read_rows(drafts_path):
            o = order.get(d.get("blind"))
            if not o:
                continue
            packet = packets.get((src, f"{o['id']}/{o['arm']}")) or packets.get((src, str(o["id"])))
            if packet is None:
                continue
            for field in ("text", "raw", "served"):
                if isinstance(d.get(field), str):
                    out.append((src, f"{d['blind']}/{field}", packet, d[field], bool(d.get("writer_fallback")) and field == "raw"))
    return out


def app_packets() -> List[Tuple[str, Dict[str, Any]]]:
    """The first APP_PACKETS usable live packets, in file order, for the app routes."""
    rows = read_rows(DATA / "live-20261218.jsonl.gz")
    picked = [(str(r.get("id") or r.get("zip")), r["packet"]) for r in rows if r.get("ok") and r.get("packet")]
    return picked[:APP_PACKETS]


# --------------------------------------------------- collector (child)

def collect(mode: str) -> Dict[str, Dict[str, Any]]:
    tmp = os.environ["BEHAVIOR_TMP"]
    Path(tmp, "home").mkdir(parents=True, exist_ok=True)
    Path(tmp, "archive").mkdir(parents=True, exist_ok=True)
    import dotenv

    dotenv.load_dotenv = lambda *a, **k: False  # never read a developer's .env
    import backend.db as db

    db.DB_PATH = str(Path(tmp) / f"cache-{mode}.db")
    rec = Recorder()
    install_fakes(rec, tmp)
    norm = Normalizer(tmp)
    sections: Dict[str, Dict[str, Any]] = {}

    def put(section: str, item: str, value: Any) -> None:
        sections.setdefault(f"{section}[{mode}]", {})[item] = norm(value)

    def calls(section: str, item: str) -> None:
        for kind, vals in rec.take().items():
            if vals:
                put(section, f"{item}/{kind}", vals)

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        _collect_app(mode, put, calls, db)
        _collect_cli_outputs(mode, put, calls, tmp)
        if mode == "blank":
            _collect_logic(put)
            _collect_help(put)
    return sections


def _collect_app(mode, put, calls, db) -> None:
    from fastapi.testclient import TestClient

    import backend.main as main
    import backend.routers.why as why

    app = main.app
    routes = flat_routes(app.routes)
    put("app", "routes", routes)
    for r in routes:
        put("app", f"route {' '.join(r[1])} {r[0]}", r)
    put("app", "openapi", app.openapi())
    put("app", "middleware", [m.cls.__name__ for m in app.user_middleware])

    def response(r) -> Dict[str, Any]:
        headers = {k: v for k, v in sorted(r.headers.items()) if k.lower() not in DROP_HEADERS}
        ctype = r.headers.get("content-type", "")
        try:
            body = r.json() if "json" in ctype else r.text
        except ValueError:
            body = r.text
        if "text/event-stream" in ctype:
            body = sse_events(r.text)
        return {"status": r.status_code, "headers": headers, "body": body}

    def drain():
        tasks = getattr(why, "_background_tasks", None)
        for _ in range(200):
            if not tasks:
                break
            client.portal.call(asyncio.sleep, 0)

    def clear_cache():
        with db._conn() as conn:
            conn.execute("DELETE FROM narrative_cache")

    with TestClient(app) as client:
        for path in ("/health", "/evidence", "/evidence/", "/api/evidence", "/api/evidence?days=30",
                     "/api/evidence?days=2", "/api/evidence/run/1-1", "/api/evidence/run/nope",
                     "/api/does-not-exist", "/.env", "/backend/metrics.py"):
            put("app", f"GET {path}", response(client.get(path)))
            calls("app", f"GET {path}")
        put("app", "POST /api/events", response(client.post("/api/events", json={"event": "page_view", "detail": "behavior"})))
        put("app", "POST /api/events bad", response(client.post("/api/events", json={"event": ""})))
        for query in ("zip=10001", "lat=40.7&lon=-74.0", ""):
            put("app", f"GET /api/aqi?{query}", response(client.get(f"/api/aqi?{query}")))
            calls("app", f"GET /api/aqi?{query}")
        # Real evidence pipeline with every provider answering 503.
        live = {"lat": 34.05, "lon": -118.24, "zip_code": "90012", "city": "Los Angeles", "state": "CA",
                "name": "Los Angeles, CA", "country_code": "US"}
        obs = {"source": "AirNow", "aqi": 132, "category": "Unhealthy for Sensitive Groups",
               "primary_pollutant": "PM2.5", "pollutants": {}}
        clear_cache()
        put("app", "POST /api/why live-pipeline", response(client.post("/api/why", json={"location": live, "observation": obs})))
        drain()
        calls("app", "POST /api/why live-pipeline")
        clear_cache()
        put("app", "GET /api/why/stream live-pipeline", response(client.get(
            "/api/why/stream", params={"lat": 34.05, "lon": -118.24, "zip_code": "90012", "aqi": 132,
                                       "primary_pollutant": "PM2.5", "category": "Unhealthy for Sensitive Groups"})))
        drain()
        calls("app", "GET /api/why/stream live-pipeline")
        put("app", "GET /api/why/stream no-aqi", response(client.get("/api/why/stream", params={"lat": 34.05, "lon": -118.24})))
        calls("app", "GET /api/why/stream no-aqi")

        # Stored packets: evidence fixed to the packet's signals, LLM fake or blank.
        real_assemble, real_iter = why.assemble_evidence_signals, why.iter_evidence_signals
        for cid, packet in app_packets():
            signals = copy.deepcopy(packet["signals"])

            async def assemble(location, observation, _s=signals):
                return copy.deepcopy(_s), [why.create_trace_step("fixed_packet", 0.0, "done")]

            async def iterate(location, observation, _s=signals):
                yield "tool_start", {"step": "fixed_packet", "label": "fixed packet"}
                yield "tool_done", why.create_trace_step("fixed_packet", 0.0, "done")
                yield "signals", copy.deepcopy(_s)

            why.assemble_evidence_signals, why.iter_evidence_signals = assemble, iterate
            try:
                loc, ob = packet["location"], packet["observation"]
                clear_cache()
                put("why", f"POST /api/why {cid}", response(client.post("/api/why", json={"location": loc, "observation": ob})))
                drain()
                calls("why", f"POST /api/why {cid}")
                clear_cache()
                params = {k: loc.get(k) for k in ("lat", "lon", "zip_code", "city", "state", "name", "country_code") if loc.get(k) is not None}
                params.update(aqi=ob.get("aqi"), primary_pollutant=ob.get("primary_pollutant"), category=ob.get("category"))
                params = {k: v for k, v in params.items() if v is not None}
                put("why", f"GET /api/why/stream {cid}", response(client.get("/api/why/stream", params=params)))
                drain()
                calls("why", f"GET /api/why/stream {cid}")
            finally:
                why.assemble_evidence_signals, why.iter_evidence_signals = real_assemble, real_iter


def flat_routes(routes) -> List[List[Any]]:
    """[path, methods, endpoint name, in schema] for every route, also inside included routers and mounts."""
    out = []
    for r in routes:
        if hasattr(r, "effective_candidates"):  # FastAPI >= 0.140 wraps included routers
            out += flat_routes(r.effective_candidates())
        elif getattr(r, "routes", None) and not getattr(r, "methods", None):
            out += flat_routes(r.routes)
        else:
            out.append([getattr(r, "path", ""), sorted(getattr(r, "methods", None) or []),
                        getattr(r, "name", ""), bool(getattr(r, "include_in_schema", True))])
    if not out and routes:
        raise RuntimeError("could not read the app's routes")
    return sorted(out)


def sse_events(text: str) -> List[Any]:
    """Server-sent events as [event, data], with JSON data parsed so timings can be normalized."""
    events = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        kind, data = None, []
        for line in block.splitlines():
            if line.startswith("event:"):
                kind = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        raw = "\n".join(data)
        try:
            events.append([kind, json.loads(raw)])
        except ValueError:
            events.append([kind, raw])
    return events


def _run_module(module: str, argv: List[str], cwd: Optional[Path] = None) -> Dict[str, Any]:
    out, err = io.StringIO(), io.StringIO()
    old_argv, old_cwd = sys.argv, os.getcwd()
    code: Any = 0
    sys.argv = [module, *argv]
    try:
        if cwd:
            os.chdir(cwd)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                runpy.run_module(module, run_name="__main__", alter_sys=True)
            except SystemExit as exc:
                code = exc.code
            except Exception as exc:  # recorded, not raised: a crash is behavior too
                code = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    return {"exit": code, "stdout": out.getvalue(), "stderr_lines": len(err.getvalue().splitlines())}


def _collect_cli_outputs(mode, put, calls, tmp) -> None:
    work = Path(tmp) / f"work-{mode}"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["GITHUB_SHA"] = FAKE_SHA

    # Release grounding gate (LLM fake or blank), then the evidence record built from it.
    res = _run_module("backend.release_eval", [], cwd=work)
    put("cli", "release_eval", res)
    for name in ("corpus.json", "controls.json", "quality.json"):
        p = work / name
        put("cli", f"release_eval/{name}", json.loads(p.read_text()) if p.exists() else None)
    calls("cli", "release_eval")
    results = work / "eval-results"
    results.mkdir(exist_ok=True)
    for name in ("corpus.json", "controls.json", "quality.json"):
        if (work / name).exists():
            shutil.copy(work / name, results / name)
    from backend import evidence_run

    try:
        record = evidence_run.make(results, "1", "1", FAKE_SHA, "nightly", "success", "2026-01-01T00:00:00+00:00")
    except Exception as exc:
        record = f"{type(exc).__name__}: {exc}"
    put("cli", "evidence_run.make", record)

    if mode != "blank":
        return
    # Offline gates exactly as the workflows run them.
    res = _run_module("backend.bench", ["score", "--out", str(work / "candidate-report.json")])
    put("cli", "bench score", res)
    cand_path = work / "candidate-report.json"
    if cand_path.exists():
        def strip(d):
            d = dict(d)
            d.pop("generated_at", None)
            m = dict(d.get("meta", {}))
            if "cases" in m and "backend/" in str(m["cases"]):
                m["cases"] = "backend/" + str(m["cases"]).split("backend/", 1)[1]
            d["meta"] = m
            return d
        cand = strip(json.loads(cand_path.read_text()))
        base = strip(json.loads((DATA / "base-report.json").read_text()))
        put("cli", "bench score/report", cand)
        put("cli", "bench score/matches base-report.json", cand == base)
    put("cli", "confirm replay --trial 2", _run_module("backend.bench.confirm", ["replay", "--trial", "2"]))
    calls("cli", "bench gates")

    from backend.bench import weekly

    def verdicts(n, bad=()):
        return [{"case": f"c{i:02d}", "label": "U" if i in bad else "S", "useful": i not in bad, "issues": [], "error": None}
                for i in range(n)]
    drafts = [{"case": f"c{i:02d}", "fallback": i % 7 == 0} for i in range(30)]
    for name, cur, prev in (("baseline", verdicts(30), None), ("stable", verdicts(30, (1,)), verdicts(30)),
                            ("regressed", verdicts(30, tuple(range(9))), verdicts(30))):
        try:
            put("cli", f"weekly compare/{name}", weekly.compare_weekly(cur, drafts, prev))
        except Exception as exc:
            put("cli", f"weekly compare/{name}", f"{type(exc).__name__}: {exc}")
    try:
        weekly.compare_weekly(verdicts(29), drafts, None)
        put("cli", "weekly compare/29 graded", "no error")
    except Exception as exc:
        put("cli", "weekly compare/29 graded", f"{type(exc).__name__}: {exc}")
    # Private report commands, on a fresh empty database (the app requests above wrote timings).
    import backend.db as db

    empty = str(work / "empty.db")
    db.init_db(empty)
    for module, argv in (("backend.eval", ["--db", empty, "stats", "--out", str(work / "stats.json")]),
                         ("backend.eval", ["--db", empty, "rule-judge", "--out", str(work / "rules.json")]),
                         ("backend.metrics", ["--db", empty, "report", "--days", "30", "--out", str(work / "metrics.json")]),
                         ("backend.eval", ["--db", empty, "render-dashboard", "--corpus", str(results / "corpus.json"),
                                           "--stats", str(work / "stats.json"), "--rule-hits", str(work / "rules.json"),
                                           "--metrics", str(work / "metrics.json"), "--out", str(work / "index.html")])):
        res = _run_module(module, argv)
        out_file = Path(argv[argv.index("--out") + 1])
        res["file"] = out_file.read_text() if out_file.exists() else None
        put("cli", f"{module} {argv[2]}", res)
    calls("cli", "private report")


def _collect_fake_weekly(put, calls, tmp) -> None:
    from backend.bench import weekly
    from backend.bench.cases import load_cases

    work = Path(tmp) / "work-fake"
    cases = load_cases(DATA / "live-20261218.jsonl.gz")
    stats = asyncio.run(weekly.run_weekly(cases, work / "weekly-drafts.jsonl", work / "weekly-verdicts.jsonl", limit=30))
    put("cli", "weekly run", stats)
    for name in ("weekly-drafts.jsonl", "weekly-verdicts.jsonl"):
        p = work / name
        put("cli", f"weekly run/{name}", read_rows(p) if p.exists() else None)
    calls("cli", "weekly run")


def _collect_logic(put) -> None:
    from backend.engine.score import score_hypotheses
    from backend.llm import generate_fallback_narrative, text_evidence
    from backend.llm_judge import blocked_claims

    packets = packet_sources()
    index = {(src, cid): p for src, cid, p in packets}
    seen = set()
    for src, cid, p in packets:
        base_id = cid.split("/")[0]
        if (src, base_id) not in seen:
            seen.add((src, base_id))
            try:
                ranked = score_hypotheses(copy.deepcopy(p["observation"]), copy.deepcopy(p["signals"]))
            except Exception as exc:
                ranked = f"{type(exc).__name__}: {exc}"
            put("ranker", f"{src}/{base_id}", ranked)
        try:
            fb = generate_fallback_narrative(p["location"], p["observation"], p["signals"],
                                             p.get("hypotheses") or [], p.get("open_questions") or [])
        except Exception as exc:
            fb = f"{type(exc).__name__}: {exc}"
        put("fallback", f"{src}/{cid}", fb)
        put("text_evidence", f"{src}/{cid}", text_evidence(p))
    for src, item, p, text, fell_back in draft_sources(index):
        put("claim_gate", f"{src}/{item}", [] if fell_back else blocked_claims(p, text))


def _help_targets() -> List[str]:
    texts = []
    for path in [*(REPO / ".github" / "workflows").glob("*.yml"), *(REPO / "scripts").glob("*"),
                 *(REPO / "docs").glob("*.md"), REPO / "AGENTS.md", REPO / "README.md"]:
        if path.is_file():
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
    mods = set(re.findall(r"python3? -m (backend(?:\.[a-z_]+)*)", "\n".join(texts)))
    return sorted(mods)


def _collect_help(put) -> None:
    for module in _help_targets():
        if not _uses_argparse(module):
            put("cli_help", module, "no argparse: covered by the import closure and api surface")
            continue
        res = _run_module(module, ["--help"])
        put("cli_help", module, res)
        for sub in _subcommands(res["stdout"]):
            put("cli_help", f"{module} {sub}", _run_module(module, [sub, "--help"]))


def _uses_argparse(module: str) -> bool:
    path = REPO / Path(*module.split("."))
    files = [path / "__main__.py", path / "__init__.py"] if path.is_dir() else [path.with_suffix(".py")]
    return any(f.exists() and "argparse" in f.read_text(encoding="utf-8") for f in files)


def _subcommands(help_text: str) -> List[str]:
    match = re.search(r"\{([a-z0-9_,-]+)\}", help_text)
    return match.group(1).split(",") if match else []


# ------------------------------------------------- static (parent process)

def workflow_modules() -> List[str]:
    paths = [*(REPO / ".github" / "workflows").glob("*.yml"), *(REPO / "scripts").glob("*.sh")]
    text = "\n".join(p.read_text() for p in paths)
    return sorted(set(re.findall(r"python3? -m (backend(?:\.[a-z_]+)*)", text)))


def import_closure() -> List[str]:
    """Every backend module reachable by static imports from the app and the workflow entry points."""
    roots = ["backend.main", *workflow_modules()]
    seen, todo = set(), list(roots)
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        path = _module_file(mod)
        if path is None:
            continue
        seen.add(mod)
        if path.name == "__init__.py" and (path.parent / "__main__.py").exists() and mod in roots:
            todo.append(mod + ".__main__")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        pkg = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = pkg.split(".")
                    base = ".".join(parts[: len(parts) - node.level + 1] + ([base] if base else []))
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            else:
                continue
            for name in names:
                if name.startswith("backend"):
                    parts = name.split(".")
                    for i in range(1, len(parts) + 1):
                        if _module_file(".".join(parts[:i])):
                            todo.append(".".join(parts[:i]))
    return sorted(seen)


def _module_file(mod: str) -> Optional[Path]:
    base = REPO / Path(*mod.split("."))
    if (base / "__init__.py").exists():
        return base / "__init__.py"
    if base.with_suffix(".py").exists():
        return base.with_suffix(".py")
    return None


def api_surface(mod: str) -> Dict[str, Any]:
    """Top-level functions, classes and UPPER_CASE constants of a module, with signatures and literal values."""
    path = _module_file(mod)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}

    def sig(fn) -> str:
        return ast.unparse(fn.args)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[f"def {node.name}"] = sig(node)
        elif isinstance(node, ast.ClassDef):
            out[f"class {node.name}"] = sorted(
                f"{n.name}({sig(n)})" if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                else ast.unparse(n) for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign, ast.Assign)))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper() and node.value is not None:
                    out[f"const {t.id}"] = ast.unparse(node.value)
    return out


def env_names() -> List[str]:
    names = set()
    pattern = re.compile(r"""(?:getenv|environ\.get|environ\[|environ\.setdefault)\(?\s*["']([A-Z][A-Z0-9_]+)["']""")
    for path in (REPO / "backend").rglob("*.py"):
        if path.name == "behavior.py":
            continue
        names |= set(pattern.findall(path.read_text(encoding="utf-8")))
    for path in (REPO / "scripts").glob("*.sh"):
        names |= set(re.findall(r"\$\{?([A-Z][A-Z0-9_]+)", path.read_text(encoding="utf-8")))
    return sorted(names)


def tracked(paths: Iterable[str]) -> List[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", *paths], cwd=REPO, capture_output=True, check=True).stdout
        files = [REPO / p for p in out.decode().split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        files = [p for d in paths for p in (REPO / d).rglob("*") if p.is_file()]
    return sorted(p for p in files if p.exists() and p.resolve() != LOCK.resolve())


def workflow_items() -> Dict[str, Any]:
    out = {}
    for path in sorted((REPO / ".github" / "workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        out[f"{path.name}/file"] = hashlib.sha256(text.encode()).hexdigest()
        out[f"{path.name}/jobs"] = re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", text, flags=re.M)
        out[f"{path.name}/needs"] = re.findall(r"^\s+needs:\s*(.+)$", text, flags=re.M)
        out[f"{path.name}/cron"] = re.findall(r"cron:\s*'([^']+)'", text)
        out[f"{path.name}/commands"] = sorted(set(re.findall(r"(python3? -m [^\n\"']+|bash scripts/[^\s]+)", text)))
    return out


def static_sections() -> Dict[str, Dict[str, Any]]:
    sections: Dict[str, Dict[str, Any]] = {}
    closure = import_closure()
    sections["import_closure"] = {m: True for m in closure}
    sections["api_surface"] = {f"{m} {name}": v for m in closure for name, v in api_surface(m).items()}
    sections["config"] = {
        **{f"env {name}": True for name in env_names()},
        **{f"file {p}": hashlib.sha256((REPO / p).read_bytes()).hexdigest()
           for p in ("backend/requirements.txt", ".gitignore", ".env.example", "pytest.ini") if (REPO / p).exists()},
        **workflow_items(),
    }
    sections["files"] = {rel(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in tracked(["backend/bench/data", "backend/evidence_assets"])}
    return sections


def pytest_section(python: str) -> Dict[str, Any]:
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    for key in KEY_VARS:
        env[key] = ""
    collect_out = subprocess.run([python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests/"],
                                 cwd=REPO, env=env, capture_output=True, text=True)
    # The check's own tests are left out: adding one must not look like a change in the app.
    ids = sorted(line for line in collect_out.stdout.splitlines()
                 if "::" in line and not line.startswith("tests/test_behavior.py"))
    run = subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/"],
                         cwd=REPO, env=env, capture_output=True, text=True)
    tail = (run.stdout.strip().splitlines() or [""])[-1]
    summary = re.sub(r" in [0-9.]+s.*$", "", tail)
    out: Dict[str, Any] = {"all passed": run.returncode == 0}
    print(f"pytest: {summary}", file=sys.stderr)
    for node in ids:
        out[f"test {node}"] = True
    return out


# -------------------------------------------------------- snapshot/check

def environment() -> Dict[str, Any]:
    from importlib import metadata

    pkgs = {}
    for name in PACKAGES:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    # A built frontend adds the single-page-app catch-all route, so it is part of the environment.
    return {"python": "%d.%d" % sys.version_info[:2], "packages": pkgs,
            "frontend_dist": (REPO / "frontend" / "dist").is_dir()}


def run_children(python: str) -> Dict[str, Dict[str, Any]]:
    sections: Dict[str, Dict[str, Any]] = {}
    for mode in ("blank", "fake"):
        with tempfile.TemporaryDirectory(prefix="behavior-") as tmp:
            out_file = Path(tmp) / "out.json"
            proc = subprocess.run([python, "-m", "backend.bench.behavior", "_collect", "--mode", mode, "--out", str(out_file)],
                                  cwd=REPO, env=child_env(mode, tmp), capture_output=True, text=True)
            if proc.returncode != 0 or not out_file.exists():
                raise RuntimeError(f"collector ({mode}) failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
            sections.update(json.loads(out_file.read_text()))
    return sections


def build(python: str, with_pytest: bool = True) -> Dict[str, Any]:
    sections = run_children(python)
    sections.update(static_sections())
    if with_pytest:
        sections["pytest"] = pytest_section(python)
    return {
        "schema": SCHEMA,
        "environment": environment(),
        "sections": {
            name: {"digest": digest(items), "items": {k: short(v) for k, v in sorted(items.items())},
                   "values": {k: v for k, v in sorted(items.items())
                              if name.split("[")[0] in SHOW_VALUES and len(canon(v)) <= 300}}
            for name, items in sorted(sections.items())
        },
    }


def write_lock(lock: Dict[str, Any], path: Path) -> None:
    lines = ["{", f'"schema": {lock["schema"]},', f'"environment": {canon(lock["environment"])},', '"sections": {']
    names = list(lock["sections"])
    for i, name in enumerate(names):
        sec = lock["sections"][name]
        lines.append(f"{json.dumps(name)}: {{\"digest\": {json.dumps(sec['digest'])}, \"items\": {{")
        items = list(sec["items"].items())
        lines += [f"  {json.dumps(k)}: {json.dumps(v)}{',' if j < len(items) - 1 else ''}" for j, (k, v) in enumerate(items)]
        lines.append(f"}}, \"values\": {canon(sec['values'])}}}{',' if i < len(names) - 1 else ''}")
    lines += ["}", "}"]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path = Path(path)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(data, mtime=0))
    else:
        path.write_bytes(data)


def read_lock(path: Path) -> Dict[str, Any]:
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def compare(old: Dict[str, Any], new: Dict[str, Any], allow: List[str]) -> Tuple[List[str], List[str]]:
    """Return (blocking differences, allowed differences) as readable lines."""
    blocking, allowed = [], []
    old_s, new_s = old["sections"], new["sections"]
    for name in sorted(set(old_s) | set(new_s)):
        a, b = old_s.get(name), new_s.get(name)
        if a and b and a["digest"] == b["digest"]:
            continue
        ai, bi = (a or {}).get("items", {}), (b or {}).get("items", {})
        for item in sorted(set(ai) | set(bi)):
            if ai.get(item) == bi.get(item):
                continue
            kind = "removed" if item not in bi else "added" if item not in ai else "changed"
            line = f"{name} / {item}: {kind}"
            if kind == "changed" and item in a.get("values", {}) and item in b.get("values", {}):
                line += f"\n      before: {canon(a['values'][item])[:300]}\n      after:  {canon(b['values'][item])[:300]}"
            (allowed if kind == "removed" and _allowed(name, item, allow) else blocking).append(line)
    return blocking, allowed


def _allowed(section: str, item: str, allow: List[str]) -> bool:
    """A pattern with * ? or [ is a glob; one without is a prefix. Prefixes exist because chat and markdown
    tools often eat the * characters out of pasted commands."""
    bare = re.sub(r"\[.*\]$", "", section)
    targets = (f"{bare}/{item}", f"{section}/{item}")
    for pat in allow:
        if any(ch in pat for ch in "*?["):
            if any(fnmatch.fnmatchcase(t, pat) for t in targets):
                return True
        elif any(t.startswith(pat) for t in targets):
            return True
    return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_snap = sub.add_parser("snapshot", help="write the behavior lock")
    p_snap.add_argument("--out", default=str(LOCK))
    p_snap.add_argument("--skip-pytest", action="store_true")
    p_check = sub.add_parser("check", help="compare the code now against the lock")
    p_check.add_argument("--lock", default=str(LOCK))
    p_check.add_argument("--allow-removed", action="append", default=[], metavar="GLOB",
                         help="'section/item' prefix (or glob) that may disappear, e.g. 'files/backend/bench/data/trial-20261218-dev2/'. "
                              "Only removals: a changed or added item always fails.")
    p_check.add_argument("--skip-pytest", action="store_true")
    p_check.add_argument("--save", help="also write the fresh snapshot here")
    p_col = sub.add_parser("_collect", help=argparse.SUPPRESS)
    p_col.add_argument("--mode", choices=["blank", "fake"], required=True)
    p_col.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "_collect":
        sections = collect(args.mode)
        if args.mode == "fake":
            rec_sections: Dict[str, Dict[str, Any]] = {}
            # weekly run needs the fakes already installed by collect(); run it last in the same process
            norm = Normalizer(os.environ["BEHAVIOR_TMP"])

            def put(section, item, value):
                rec_sections.setdefault(f"{section}[fake]", {})[item] = norm(value)

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                _collect_fake_weekly(put, lambda *a: None, os.environ["BEHAVIOR_TMP"])
            for k, v in rec_sections.items():
                sections.setdefault(k, {}).update(v)
        Path(args.out).write_text(canon(sections), encoding="utf-8")
        return 0

    python = sys.executable
    if args.cmd == "snapshot":
        lock = build(python, with_pytest=not args.skip_pytest)
        if not args.skip_pytest and not lock["sections"]["pytest"]["values"].get("all passed"):
            print("pytest is failing; fix it before taking a snapshot", file=sys.stderr)
            return 1
        write_lock(lock, Path(args.out))
        total = sum(len(s["items"]) for s in lock["sections"].values())
        print(f"wrote {args.out}: {len(lock['sections'])} sections, {total} items")
        return 0

    old = read_lock(Path(args.lock))
    env_now = environment()
    if old["environment"] != env_now:
        print(f"environment differs from the lock: lock {old['environment']} vs now {env_now}. "
              "Run check with the same Python and packages as the snapshot.", file=sys.stderr)
        return 2
    new = build(python, with_pytest=not args.skip_pytest)
    if args.skip_pytest:
        new["sections"]["pytest"] = old["sections"].get("pytest", new["sections"].get("pytest"))
    if args.save:
        write_lock(new, Path(args.save))
    blocking, allowed = compare(old, new, args.allow_removed)
    print(f"allow-removed patterns given: {args.allow_removed or 'none'}")
    for line in allowed:
        print("ALLOWED  " + line)
    for line in blocking[:60]:
        print("CHANGED  " + line)
    if len(blocking) > 60:
        print(f"... and {len(blocking) - 60} more")
    if blocking:
        print(f"FAILED: {len(blocking)} unexpected difference(s)")
        return 1
    print("IDENTICAL" if not allowed else f"IDENTICAL except {len(allowed)} allowed difference(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
