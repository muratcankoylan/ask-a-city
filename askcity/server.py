"""Local server: SSE query stream, place layout for the map, photos, and the static UI.

    uv run uvicorn askcity.server:app --port 8787
"""
from __future__ import annotations

import json
import statistics
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, settings
from .engine import Engine

engine: Engine | None = None
TRACES = ROOT / "bench" / "runs" / "traces"


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine
    engine = Engine()
    await engine.start()
    TRACES.mkdir(parents=True, exist_ok=True)
    yield
    if engine.client:
        await engine.client.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(engine.health())


@app.get("/api/places")
async def places() -> JSONResponse:
    return JSONResponse(engine.layout(), headers={"cache-control": "max-age=300"})


@app.get("/api/ask")
async def ask(q: str = Query(min_length=2, max_length=400), mode: str = "pruned") -> StreamingResponse:
    async def gen():
        events = []
        try:
            async for ev in engine.ask(q.strip(), mode):
                events.append(ev)
                yield f"data: {json.dumps(ev, separators=(',', ':'))}\n\n"
        except Exception as e:  # surface it to the UI instead of a silent hang
            err = {"type": "error", "message": f"{type(e).__name__}: {str(e)[:300]}"}
            events.append(err)
            yield f"data: {json.dumps(err)}\n\n"
        (TRACES / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl").write_text("\n".join(json.dumps(e) for e in events))

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"cache-control": "no-cache", "x-accel-buffering": "no"})


@app.get("/api/bench")
async def bench() -> JSONResponse:
    """Headline numbers for the front page: mean nDCG, median latency, mean cost. Read from the newest raw run in
    bench/runs/, or, in a checkout that has never run the benchmark, from the published summary in results/."""
    model = settings().decision_model  # a run with another decision model is not this server's benchmark

    def mine(pattern_dir: Path, pattern: str) -> list[dict]:
        docs = (json.loads(f.read_text()) for f in sorted(pattern_dir.glob(pattern)))
        return [d for d in docs if d.get("decision_model") == model]

    runs = mine(ROOT / "bench" / "runs", "bench-*.json")
    if not runs:
        published = mine(ROOT / "results", "benchmark-*.json")
        if not published:
            return JSONResponse({"n": 0, "systems": []})
        d = published[-1]
        systems = [{"id": name, "ndcg": round(v["ndcg"], 3), "ms": v["ms_p50"], "cents": round(v["cents_mean"], 3)} for name, v in d["overall"].items()]
        return JSONResponse({"n": d["queries"], "k": d["k"], "judge": d["judge"], "systems": systems})
    d = runs[-1]
    systems = []
    for name in d["systems"]:
        rows = [r["systems"][name] for r in d["rows"] if name in r["systems"]]
        if rows:
            systems.append({
                "id": name, "ndcg": round(sum(r["ndcg"] for r in rows) / len(rows), 3),
                "ms": round(statistics.median(r["ms"] for r in rows)), "cents": round(100 * sum(r["usd"] for r in rows) / len(rows), 3),
            })
    return JSONResponse({"n": len(d["rows"]), "k": d["k"], "judge": d["judge"], "systems": systems})


@app.get("/api/last")
async def last(mode: str = "", q: str = "") -> JSONResponse:
    """The most recent complete run (optionally of one mode, or of a question containing q), replayed without calling a model."""
    for f in sorted(TRACES.glob("*.jsonl"), reverse=True)[:80]:
        events = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        head = events[0] if events else {}
        if head.get("type") == "start" and events[-1].get("type") == "done" and mode in ("", head.get("mode")) and q.lower() in head.get("query", "").lower():
            return JSONResponse({"query": events[0].get("query", ""), "mode": events[0].get("mode", "pruned"), "events": events})
    return JSONResponse({"query": "", "mode": "pruned", "events": []})


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html", headers={"cache-control": "no-store"})


app.mount("/photos", StaticFiles(directory=settings().photos_dir, check_dir=False), name="photos")  # absent until `ingest --photos`
app.mount("/", StaticFiles(directory=ROOT / "web"), name="web")
