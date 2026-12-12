"""Benchmark: the same queries through every retrieval system, graded blind by a separate model.

    uv run python -m bench.run --per-class 3      # pilot: 12 queries
    uv run python -m bench.run                    # every query in bench/queries.json

Systems
  bm25            DuckDB full-text search over raw reviews, best five reviews per place summed
  dense           gemini-embedding-2 over each place's compiled card + dossier, exact cosine search
  hybrid          reciprocal-rank fusion of bm25 and dense
  hybrid+rerank   hybrid top 48 reranked by the decision model reading the place cards
  hybrid+verify   hybrid top 48 given to the engine as candidates: card scan, shortlist, verification, head-to-head
  ours-scan-only  the engine, following the table of contents, ranked by scan probability with no verification
  ours-pruned     the engine, following the table of contents
  ours-full       the engine, judging every place

hybrid+verify and ours-scan-only are ablations. With hybrid+rerank and ours-pruned they form a two-by-two:
candidates from a hybrid search or from the table of contents, ranked by the card scan alone or verified.

Each system returns five places. Per query, the union is graded 0-3 by GEN_MODEL, which is never
told which system returned what. Grades are cached, so a re-run only pays for new pairs.
Latency is time to the final ranked list (no write-up); cost is model spend per query.

The decision model is DECISION_MODEL (gemini-decision-1, or clef-2 / clef-flash on Cloudflare Workers AI).
To compare a second one on the same grades, run again with it set: grades are cached per place, so
only places no earlier run returned are judged.

    DECISION_MODEL=clef-flash uv run python -m bench.run --systems hybrid+rerank,hybrid+verify,ours-pruned
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

from askcity.config import PRICE_DECISION_IN, ROOT, settings
from askcity.engine import Engine
from askcity.gemini import Usage, noul

K = 5
EMB_MODEL, EMB_DIM, PRICE_EMB = "gemini-embedding-2", 768, 0.20
CACHE = ROOT / "data" / "bench"
RUNS = ROOT / "bench" / "runs"
SYSTEMS = ["bm25", "dense", "hybrid", "hybrid+rerank", "hybrid+verify", "ours-scan-only", "ours-pruned", "ours-full"]
CANDIDATES = 48  # how many hybrid results the reranker and the verification ablation start from
TPM_BUDGET = 2_000_000  # the Tier 1 cap on gemini-decision-1 is 3M input tokens a minute
# Decision requests one run can start at once, for providers that cap requests a minute (DECISION_RPM).
CALLS = {"hybrid+rerank": 4, "hybrid+verify": 40, "ours-scan-only": 110, "ours-pruned": 140, "ours-full": 130}
EXPECT = {"hybrid+rerank": 15_000, "hybrid+verify": 90_000, "ours-scan-only": 210_000, "ours-pruned": 280_000, "ours-full": 540_000}
JUDGE_SYSTEM = (
    "You grade how well places in New Orleans answer a request, using only the evidence shown for each place. "
    "3 = excellent: the evidence clearly supports every part of the request. 2 = good: supports the main parts, small gaps. "
    "1 = marginal: related, but misses a key requirement or the evidence is thin. 0 = wrong: does not fit, or breaks an explicit "
    "exclusion in the request. Grade each place on its own merits. Return JSON."
)
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"grades": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "grade": {"type": "integer"}, "why": {"type": "string"}},
        "required": ["id", "grade", "why"],
    }}},
    "required": ["grades"],
}


async def embed_batch(eng: Engine, texts: list[str]) -> list[list[float]]:
    body = {"requests": [{"model": f"models/{EMB_MODEL}", "content": {"parts": [{"text": t}]}, "output_dimensionality": EMB_DIM} for t in texts]}
    for attempt in range(12):
        r = await eng.client._http.post(f"/models/{EMB_MODEL}:batchEmbedContents", json=body, timeout=90)
        if r.status_code == 200:
            return [e["values"] for e in r.json()["embeddings"]]
        if r.status_code not in (408, 429, 500, 502, 503, 504):
            raise RuntimeError(f"embedding failed: HTTP {r.status_code} {r.text[:300]}")
        if attempt == 0:
            print(f"  rate-limited (HTTP {r.status_code}), backing off: {' '.join(r.text.split())[:220]}", flush=True)
        await asyncio.sleep(min(20 * (attempt + 1), 65))
    raise RuntimeError(f"embedding still rate-limited after retries: {r.text[:300]}")


def unit(vectors: list[list[float]]) -> np.ndarray:
    a = np.asarray(vectors, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


async def place_index(eng: Engine) -> tuple[list[str], np.ndarray]:
    """One vector per place over the same compiled text the engine reads. Built once, resumable, cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    ids_f, emb_f, part_f = CACHE / "place_ids.json", CACHE / f"place_emb_{EMB_DIM}.npy", CACHE / "place_emb_partial.json"
    if ids_f.exists() and emb_f.exists():
        ids = json.loads(ids_f.read_text())
        if set(ids) == set(eng.places):
            return ids, np.load(emb_f)
    dossier = dict(eng.con.cursor().execute("SELECT business_id, text FROM dossier").fetchall())
    ids = sorted(eng.places)
    done: dict[str, list[float]] = json.loads(part_f.read_text()) if part_f.exists() else {}
    todo = [b for b in ids if b not in done]
    doc = lambda b: f"title: {eng.places[b].name} | text: {eng.places[b].card}\n{dossier[b]}"[:4000]
    est = sum(len(doc(b)) for b in todo) / 4
    print(f"embedding {len(todo):,} place documents ({len(done):,} already done; ~{est / 1e6:.1f}M tokens, about ${est * PRICE_EMB / 1e6:.2f}) ...", flush=True)
    for i in range(0, len(todo), 20):
        batch = todo[i : i + 20]
        t0 = time.perf_counter()
        for b, v in zip(batch, await embed_batch(eng, [doc(b) for b in batch])):
            done[b] = v
        if (i // 20) % 10 == 9 or i + 20 >= len(todo):
            part_f.write_text(json.dumps(done))
            print(f"  embedded {len(done):,} of {len(ids):,}", flush=True)
        await asyncio.sleep(max(0.0, 1.5 - (time.perf_counter() - t0)))
    emb = unit([done[b] for b in ids])
    ids_f.write_text(json.dumps(ids))
    np.save(emb_f, emb)
    part_f.unlink(missing_ok=True)
    return ids, emb


class Bench:
    def __init__(self, eng: Engine, ids: list[str], emb: np.ndarray):
        self.eng, self.ids, self.emb = eng, ids, emb
        self.spent: list[tuple[float, float]] = []  # (time, decision tokens) for the per-minute cap

    async def pace(self, system: str) -> None:
        """Wait until this run fits under the per-minute token cap. Waiting is not counted as latency."""
        await self.eng.client.headroom(CALLS.get(system, 0))
        need = EXPECT.get(system, 0) if self.eng.s.decision_provider == "google" else 0
        while need:
            now = time.monotonic()
            self.spent = [(t, n) for t, n in self.spent if now - t < 62]
            if sum(n for _, n in self.spent) + need <= TPM_BUDGET:
                return
            await asyncio.sleep(2)

    async def bm25(self, q: str) -> tuple[list[str], float, float]:
        t = time.perf_counter()
        lex, _ = await asyncio.to_thread(self.eng._grep, q)
        return sorted(lex, key=lex.get, reverse=True)[:100], (time.perf_counter() - t) * 1000, 0.0

    async def dense(self, q: str) -> tuple[list[str], float, float]:
        t = time.perf_counter()
        qv = unit(await embed_batch(self.eng, [f"task: search result | query: {q}"]))
        order = np.argsort(-(self.emb @ qv[0]))[:100]
        return [self.ids[i] for i in order], (time.perf_counter() - t) * 1000, (len(q) / 4 + 8) * PRICE_EMB / 1e6

    async def hybrid(self, q: str) -> tuple[list[str], float, float]:
        t = time.perf_counter()
        (a, _, _), (b, _, usd) = await asyncio.gather(self.bm25(q), self.dense(q))
        rrf: dict[str, float] = {}
        for ranking in (a, b):
            for r, bid in enumerate(ranking):
                rrf[bid] = rrf.get(bid, 0.0) + 1.0 / (60 + r)
        return sorted(rrf, key=rrf.get, reverse=True)[:100], (time.perf_counter() - t) * 1000, usd

    async def rerank(self, q: str) -> tuple[list[str], float, float]:
        t = time.perf_counter()
        cands, _, usd = await self.hybrid(q)
        cands = cands[:CANDIDATES]

        async def one(batch: list[str]):
            body = f"REQUEST: {q}\n\nPLACES IN {self.eng.s.metro.upper()}:\n" + "\n".join(f"[{i}] {self.eng.places[b].card}" for i, b in enumerate(batch))
            d = await self.eng.client.decide(body, {f"p{i}": noul(f"Place [{i}] is a strong match for the request.") for i in range(len(batch))})
            return {b: d.p(f"p{i}") for i, b in enumerate(batch)}, d.input_tokens

        res = await asyncio.gather(*(one(cands[i : i + 16]) for i in range(0, len(cands), 16)))
        p = {b: v for scores, _ in res for b, v in scores.items()}
        usd += sum(tok for _, tok in res) * PRICE_DECISION_IN / 1e6
        return sorted(p, key=p.get, reverse=True), (time.perf_counter() - t) * 1000, usd

    async def verify(self, q: str) -> tuple[list[str], float, float]:
        """The reranker's candidates, then the engine from the card scan on. The clock runs through both."""
        cands, ms, usd = await self.hybrid(q)
        order, engine_ms, engine_usd = await self.ours(q, candidates=cands[:CANDIDATES])
        return order, ms + engine_ms, usd + engine_usd

    async def ours(self, q: str, mode: str = "pruned", **options) -> tuple[list[str], float, float]:
        order, ms, usd = [], 0.0, 0.0
        async for ev in self.eng.ask(q, mode, write=False, **options):
            if ev["type"] == "result":
                ms, usd = ev["t"], ev["meter"]["usd_decisions"]
            elif ev["type"] == "done":
                order = ev["ranking"]
            elif ev["type"] == "error":
                raise RuntimeError(ev["message"])
        return order, ms, usd

    async def run(self, system: str, q: str) -> tuple[list[str], float, float]:
        await self.pace(system)
        out = await self._run(system, q)
        if system in EXPECT:
            self.spent.append((time.monotonic(), out[2] / PRICE_DECISION_IN * 1e6))
        return out

    async def _run(self, system: str, q: str) -> tuple[list[str], float, float]:
        if system == "bm25":
            return await self.bm25(q)
        if system == "dense":
            return await self.dense(q)
        if system == "hybrid":
            return await self.hybrid(q)
        if system == "hybrid+rerank":
            return await self.rerank(q)
        if system == "hybrid+verify":
            return await self.verify(q)
        if system == "ours-scan-only":
            return await self.ours(q, "pruned", scan_only=True)
        return await self.ours(q, "pruned" if system == "ours-pruned" else "full")

    # ---- judging -----------------------------------------------------------

    def evidence(self, bid: str, dossier: dict[str, str], excerpts: dict[str, list[str]]) -> str:
        raw = "\n".join(f'- "{x}"' for x in excerpts.get(bid, []))
        return dossier[bid][:3500] + (f"\nReviews that share words with the request:\n{raw}" if raw else "")

    async def judge(self, q: str, bids: list[str], usage: Usage) -> dict[str, dict]:
        cur = self.eng.con.cursor()
        dossier = dict(cur.execute("SELECT business_id, text FROM dossier WHERE business_id IN (SELECT unnest(?::VARCHAR[]))", [bids]).fetchall())
        _, top_reviews = await asyncio.to_thread(self.eng._grep, q)
        want = {rid: b for b in bids for rid in top_reviews.get(b, [])[:3]}
        excerpts: dict[str, list[str]] = {}
        if want:
            for rid, text in cur.execute("SELECT review_id, text FROM review WHERE review_id IN (SELECT unnest(?::VARCHAR[]))", [list(want)]).fetchall():
                excerpts.setdefault(want[rid], []).append(text.replace("\n", " ")[:380])
        order = bids[:]
        random.Random(q).shuffle(order)
        out: dict[str, dict] = {}

        async def one(batch: list[str]) -> None:
            label = {f"P{i + 1}": b for i, b in enumerate(batch)}
            prompt = f"REQUEST: {q}\n\n" + "\n\n".join(f"=== {k} ===\n{self.evidence(b, dossier, excerpts)}" for k, b in label.items())
            for _ in range(3):
                text, u = await self.eng.client.generate(prompt, system=JUDGE_SYSTEM, schema=JUDGE_SCHEMA, thinking="low")
                usage.input_tokens += u.input_tokens; usage.output_tokens += u.output_tokens; usage.thought_tokens += u.thought_tokens
                try:
                    got = {g["id"].strip(): g for g in json.loads(text)["grades"]}
                except (ValueError, KeyError, TypeError):
                    continue
                if all(k in got for k in label):
                    for k, b in label.items():
                        out[b] = {"grade": max(0, min(3, int(got[k]["grade"]))), "why": got[k]["why"][:200]}
                    return
            raise RuntimeError(f"judge returned unusable output for {q!r}")

        await asyncio.gather(*(one(order[i : i + 6]) for i in range(0, len(order), 6)))
        return out


def ndcg(grades: list[int], pool: list[int], k: int = K) -> float:
    dcg = lambda gs: sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gs[:k]))
    ideal = dcg(sorted(pool, reverse=True))
    return dcg(grades) / ideal if ideal else 0.0


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=0, help="take the first N queries of each class (0 = all)")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    args = ap.parse_args()
    systems = [s for s in args.systems.split(",") if s in SYSTEMS]
    queries = json.loads((ROOT / "bench" / "queries.json").read_text())
    todo = [(c, q) for c, qs in queries.items() for q in (qs[: args.per_class] if args.per_class else qs)]

    eng = Engine()
    await eng.start()
    if eng.simulated:
        raise SystemExit(f"benchmark needs the real models: {eng.sim_reason}")
    ids, emb = await place_index(eng)
    b = Bench(eng, ids, emb)
    RUNS.mkdir(parents=True, exist_ok=True)
    cache_f = RUNS / "judgments.json"
    grades: dict[str, dict[str, dict]] = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    judge_usage = Usage()
    await b.ours("warm up the connection", "pruned")

    rows = []
    for n, (cls, q) in enumerate(todo, 1):
        per = {}
        for s in systems:
            order, ms, usd = await b.run(s, q)
            per[s] = {"top": order[:K], "ms": round(ms, 1), "usd": usd}
        pool = sorted({bid for v in per.values() for bid in v["top"]})
        have = grades.setdefault(q, {})
        missing = [bid for bid in pool if bid not in have]
        if missing:
            have.update(await b.judge(q, missing, judge_usage))
            cache_f.write_text(json.dumps(grades, indent=1))
        pool_g = [have[bid]["grade"] for bid in pool]
        for s in systems:
            g = [have[bid]["grade"] for bid in per[s]["top"]]
            per[s] |= {"grades": g, "ndcg": ndcg(g, pool_g), "p_at_k": sum(x >= 2 for x in g) / K, "top1": g[0] if g else 0}
        rows.append({"class": cls, "query": q, "pool": len(pool), "systems": per})
        line = "  ".join(f"{s} {per[s]['ndcg']:.2f}" for s in systems)
        print(f"[{n}/{len(todo)}] {cls:<9} {q[:52]:<52} {line}", flush=True)

    out = RUNS / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"k": K, "systems": systems, "decision_model": eng.s.decision_model, "judge": eng.s.gen_model, "rows": rows}, indent=1))

    def table(sub: list[dict], title: str) -> None:
        print(f"\n{title} ({len(sub)} queries)")
        print(f"  {'system':<15} {'nDCG@5':>7} {'P@5':>6} {'top-1 grade':>12} {'p50 ms':>8} {'p95 ms':>8} {'cents/query':>12}")
        for s in systems:
            v = [r["systems"][s] for r in sub]
            ms = sorted(x["ms"] for x in v)
            print(f"  {s:<15} {statistics.mean(x['ndcg'] for x in v):>7.3f} {statistics.mean(x['p_at_k'] for x in v):>6.2f} "
                  f"{statistics.mean(x['top1'] for x in v):>12.2f} {statistics.median(ms):>8.0f} {ms[min(len(ms) - 1, int(0.95 * len(ms)))]:>8.0f} "
                  f"{100 * statistics.mean(x['usd'] for x in v):>12.3f}")

    table(rows, "ALL")
    for cls in queries:
        sub = [r for r in rows if r["class"] == cls]
        if sub:
            table(sub, cls.upper())
    print(f"\njudge: {eng.s.gen_model}, {judge_usage.input_tokens:,} in / {judge_usage.output_tokens + judge_usage.thought_tokens:,} out+thinking, ${judge_usage.usd:.2f} this run")
    print(f"saved {out.relative_to(ROOT)}")
    await eng.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
