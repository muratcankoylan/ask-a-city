"""The query path. No vectors, no reranker, and no generated tokens until the final answer.

Every round is a burst of parallel decision calls; each call is one forward pass that answers
many typed questions about a shared input and returns probabilities instead of text.

  plan     1 call               reads the request and the city's table of contents: which topics
                                matter, and which sections of the city could hold a match
  scan     1 call per section   every place card in the opened sections judged yes/no
           (+ grep rescue)      full-text hits outside the opened sections get judged too
  verify   1 call per finalist  opens only the relevant sections of that place's review dossier:
                                per-topic fit scores and a yes/no on each evidence sentence
  clash    1 call, same round   the strongest candidates compared head to head
  answer   streamed generation  written only from the evidence the decisions selected

mode="pruned" follows the table of contents; mode="full" skips it and scans the whole city.
`ask()` is an async generator of plain-dict events: the server forwards them as SSE and the
benchmark records them. With DECIDER=simulated no model is called and every event says so.

Two options exist for the benchmark's ablations and are off by default:
  candidates=[ids]  the cards to scan are given by the caller (say, a vector search), so the
                    table of contents and the section scan are skipped; the rest is unchanged
  scan_only=True    stop after the scan and rank by scan probability: no topics call, no
                    verification, no head-to-head
"""
from __future__ import annotations

import asyncio
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import duckdb

from .aspects import ASPECTS, BY_ID, Aspect
from .config import PRICE_DECISION_IN, Settings, settings
from .gemini import Decision, GeminiClient, GeminiError, Meter, Usage, choice, noul, score

OPEN_MIN_P = 0.35  # a section is opened when the model gives it at least this chance of holding a match
OPEN_MIN, OPEN_MAX = 6, 30
RESCUE = 48  # full-text hits outside the opened sections that are judged anyway
SCAN_BATCH = 16  # cards per scan call when following the table of contents: small calls return sooner
TOC_CALLS = 4  # the table of contents is read by this many parallel calls
FINALISTS = 8
GIVEN = -2  # `shard` of the scan events when the caller supplied the candidates (-1 is the lexical rescue batch)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[a-z]{4,}")
BULLET = re.compile(r'^- \((\d{4}), (\d) stars\) "(.*)"$')
COMMON = set(
    "with that this from have want like some good great best nice love place where what which would could should about "
    "there their them they into over near around someone something anyone will just really very also need looking find "
    "somewhere after before were been being here when than then".split()
)
FIT_LEVELS = ["No evidence, or evidence it does not", "Weak or mixed evidence", "Good evidence", "Strong, consistent evidence"]
# Yelp categories that would normally signal a topic; used to surface finds the category labels miss.
CAT_HINT = {
    "live_music": ["Jazz & Blues", "Music Venues", "Piano Bars"], "cocktails": ["Cocktail Bars", "Lounges"],
    "brunch": ["Breakfast & Brunch"], "coffee_dessert": ["Coffee & Tea", "Desserts", "Bakeries", "Cafes"],
    "beer_wine": ["Wine Bars", "Beer Bar", "Breweries", "Pubs"], "late_night": ["Dive Bars", "Dance Clubs"],
}
PHOTO_PREF = {
    "cocktails": "drink", "beer_wine": "drink", "food": "food", "brunch": "food", "coffee_dessert": "food",
    "atmosphere": "inside", "romance": "inside", "live_music": "inside", "noise": "inside", "outdoor": "outside",
}


def stems(text: str) -> set[str]:
    return {w[:-1] if w.endswith("s") else w for w in WORD.findall(text.lower())} - COMMON


@dataclass
class Place:
    id: str
    name: str
    area: str
    cats: list[str]
    price: int | None
    stars: float
    n_reviews: int
    lat: float
    lon: float
    flags: list[str]
    shard: int
    idx: int
    card: str
    head: str = ""
    sections: dict[str, tuple[str, list[dict]]] = field(default_factory=dict)  # topic -> (heading, sentences)
    ledger: dict[str, dict] = field(default_factory=dict)
    photos: list[tuple[str, str, str | None]] = field(default_factory=list)

    def public(self) -> dict:
        return {
            "id": self.id, "name": self.name, "area": self.area, "cats": self.cats[:4], "price": self.price,
            "stars": self.stars, "n_reviews": self.n_reviews, "lat": self.lat, "lon": self.lon, "flags": self.flags,
        }


YEAR0, YEARS = 2005, 18  # the reviews run from 2005 to January 2022


def _cover(p: Place) -> str | None:
    """One photo to stand for the place on the map: a shot of the room, the food or a drink before a menu or the street."""
    if not p.photos:
        return None
    return next((ph[0] for ph in p.photos if ph[1] in ("inside", "food", "drink")), p.photos[0][0])


@dataclass
class Section:
    shard: int
    kind: str
    label: str
    areas: str
    n: int
    text: str


class SimDecider:
    """Stand-in for the decision model: answers from lexical hints, latency from a lognormal
    fitted to measured timings. For developing the UI without spending; never for results."""

    def __init__(self, median_ms: float = 380.0, sigma: float = 0.2):
        self.median_ms, self.sigma = median_ms, sigma

    async def decide(self, input: str, questions: dict[str, dict], hints: dict[str, float] | None = None) -> Decision:
        hints = hints or {}
        ms = self.median_ms * math.exp(random.gauss(0, self.sigma))
        await asyncio.sleep(ms / 1000)
        answers: dict[str, dict] = {}
        for k, q in questions.items():
            h = min(max(hints.get(k, 0.05) + random.gauss(0, 0.03), 0.01), 0.99)
            if q["type"] == "noul":
                answers[k] = {"type": "noul", "noul": round(h, 3), "confidence": round(max(h, 1 - h), 3)}
            elif q["type"] == "score":
                answers[k] = {"type": "score", "score": round(h * (len(q["criteria"]) - 1), 2), "confidence": 0.6}
            else:
                ids = list(q["criteria"])
                w = [math.exp(8 * hints.get(f"{k}:{i}", 0.0)) for i in ids]
                probs = {i: round(x / sum(w), 4) for i, x in zip(ids, w)}
                best = max(probs, key=probs.get)
                answers[k] = {"type": "choice", "choice": best, "probabilities": probs, "confidence": probs[best]}
        tokens = len(input) // 4 + 45 * len(questions)
        return Decision(answers=answers, input_tokens=tokens, ms=ms, questions=len(questions))


class Engine:
    def __init__(self, s: Settings | None = None):
        self.s = s or settings()
        self.con = duckdb.connect(str(self.s.db_path), read_only=True)
        self.con.execute("LOAD fts")
        self.client: GeminiClient | None = None
        self.sim = SimDecider()
        self.simulated = True
        self.sim_reason = "DECIDER=simulated"
        self._load()

    # ---- startup ---------------------------------------------------------

    def _load(self) -> None:
        cur = self.con.cursor()
        rows = cur.execute(
            """SELECT b.business_id, b.name, b.area, b.cats, b.price, b.stars, coalesce(rc.n, 0), b.lat, b.lon,
                      b.flags, c.shard, c.idx, c.text, d.text
               FROM business b JOIN card c USING (business_id) JOIN dossier d USING (business_id)
               LEFT JOIN (SELECT business_id, count(*) AS n FROM review GROUP BY 1) rc USING (business_id)
               WHERE b.in_scope AND b.is_open AND c.shard IS NOT NULL"""
        ).fetchall()
        self.places: dict[str, Place] = {}
        for r in rows:
            p = Place(*r[:13])
            p.head, p.sections = split_dossier(r[13])
            self.places[p.id] = p
        for bid, aspect, n, n_recent, avg, pos, neg, y0, y1 in cur.execute(
            "SELECT business_id, aspect, n, n_recent, avg_stars, n_pos, n_neg, y0, y1 FROM ledger"
        ).fetchall():
            if bid in self.places:
                self.places[bid].ledger[aspect] = {"n": n, "recent": n_recent, "avg": avg, "pos": pos, "neg": neg, "y0": y0, "y1": y1}
        for pid, bid, label, caption in cur.execute("SELECT photo_id, business_id, label, caption FROM photo").fetchall():
            if bid in self.places:
                self.places[bid].photos.append((pid, label, caption))
        self.sections = {r[0]: Section(*r) for r in cur.execute("SELECT shard, kind, label, areas, n, text FROM section").fetchall()}
        self.shards: dict[int, list[Place]] = {}
        for p in self.places.values():
            self.shards.setdefault(p.shard, []).append(p)
        for ps in self.shards.values():
            ps.sort(key=lambda p: p.idx)
        self.toc = "\n".join(f"[{k}] {self.sections[k].text}" for k in sorted(self.shards))
        self.n_reviews = sum(p.n_reviews for p in self.places.values())  # only the reviews of places that can be returned

    async def start(self) -> None:
        """Pick the decider. In auto mode a one-question probe decides whether Gemini is usable."""
        if not self.s.use_gemini:
            self.sim_reason = "DECIDER=simulated" if self.s.decider == "simulated" else "GEMINI_API_KEY is empty"
            return
        who = {"cloudflare": "Cloudflare", "selfhost": "The self-hosted model"}.get(self.s.decision_provider, "Google")
        try:
            self.client = GeminiClient(self.s)
        except RuntimeError as e:  # a key this DECISION_MODEL needs is missing
            self.sim_reason = str(e).removesuffix(" in .env")
            return
        try:
            await self.client.warm()
            await self.client.decide("ping", {"ok": noul("This text says ping.")}, hedge=False, max_attempts=1)
            self.simulated = False
        except GeminiError as e:
            self.sim_reason = f"{who} returned HTTP {e.status}: {_short(e.body)}"
        except Exception as e:  # network down, malformed key, ...
            self.sim_reason = f"{who} unreachable: {type(e).__name__}"

    def health(self) -> dict:
        return {
            "metro": self.s.metro, "places": len(self.places), "sections": len(self.shards), "reviews": self.n_reviews,
            "simulated": self.simulated, "sim_reason": self.sim_reason if self.simulated else None,
            "decision_model": self.s.decision_model, "gen_model": self.s.gen_model,
        }

    def layout(self) -> dict:
        """Everything the map needs: places, sections, and how many reviews each place got in each year."""
        if getattr(self, "_layout", None) is None:
            ids = list(self.places)
            pos = {bid: i for i, bid in enumerate(ids)}
            counts = [[0] * YEARS for _ in ids]
            for bid, year, n in self.con.cursor().execute("SELECT business_id, year(date)::INT, count(*) FROM review GROUP BY 1, 2").fetchall():
                if bid in pos and YEAR0 <= year < YEAR0 + YEARS:
                    counts[pos[bid]][year - YEAR0] = n
            self._layout = {
                "places": [[p.id, p.name, round(p.lat, 5), round(p.lon, 5), p.shard, p.area, _cover(p)] for p in self.places.values()],
                "sections": [{"shard": k, "kind": v.kind, "label": v.label, "areas": v.areas, "n": v.n} for k, v in sorted(self.sections.items())],
                "cloud": {"y0": YEAR0, "ny": YEARS, "counts": counts},
            }
        return self._layout

    async def _decide(self, input: str, questions: dict, hints: dict | None = None) -> Decision:
        if self.simulated:
            return await self.sim.decide(input, questions, hints)
        assert self.client is not None
        return await self.client.decide(input, questions)

    # ---- lexical side channel (grep, not vectors) --------------------------

    def _grep(self, query: str) -> tuple[dict[str, float], dict[str, list[str]]]:
        """BM25 over raw reviews: a lexical score per place and its three best-matching reviews.
        Aggregated in SQL so this thread does little Python work while requests are in flight."""
        try:
            rows = self.con.cursor().execute(
                """WITH s AS (SELECT review_id, business_id, fts_main_review_fts.match_bm25(review_id, ?) AS s FROM review_fts),
                        r AS (SELECT *, row_number() OVER (PARTITION BY business_id ORDER BY s DESC) AS rn FROM s WHERE s IS NOT NULL)
                   SELECT business_id, sum(s), list(review_id ORDER BY s DESC)[:3] FROM r WHERE rn <= 5 GROUP BY 1""",
                [query],
            ).fetchall()
        except duckdb.Error:
            return {}, {}
        lex = {bid: sc for bid, sc, _ in rows if bid in self.places}
        return lex, {bid: rids for bid, _, rids in rows if bid in self.places}

    def _sentences(self, query: str, bids: list[str], top_reviews: dict[str, list[str]]) -> dict[str, list[dict]]:
        """For the shortlisted places only: sentences of their best-matching reviews that share words with the request."""
        want = {rid: b for b in bids for rid in top_reviews.get(b, [])}
        q = stems(query)
        sents: dict[str, list[dict]] = {}
        if want and q:
            for rid, stars, year, text in self.con.cursor().execute(
                "SELECT review_id, stars, year(date), text FROM review WHERE review_id IN (SELECT unnest(?::VARCHAR[]))", [list(want)]
            ).fetchall():
                for sent in SENT_SPLIT.split(text.replace("\n", " ")):
                    sent = sent.strip()
                    if 35 <= len(sent) <= 240:
                        hit = len(q & stems(sent))
                        if hit:
                            sents.setdefault(want[rid], []).append({"text": sent, "stars": stars, "year": year, "hit": hit, "aspect": None})
        return {b: sorted(v, key=lambda x: -x["hit"])[:5] for b, v in sents.items()}

    # ---- prompts -----------------------------------------------------------

    def _verify_input(self, query: str, p: Place, aspects: list[Aspect], lex_sents: dict[str, list[dict]]) -> tuple[str, list[dict]]:
        """Open only the dossier sections the request cares about; number every sentence shown."""
        sents: list[dict] = []
        seen: set[str] = set()
        lines = [f"REQUEST: {query}", "", f"PLACE: {p.head}", "", "OPENED SECTIONS OF THIS PLACE'S REVIEW DOSSIER (counts are numbers of reviews):"]
        for a in aspects:
            if a.id not in p.sections:
                lines.append(f"## {a.label} - no reviews mention this")
                continue
            heading, bullets = p.sections[a.id]
            lines.append(f"## {heading}")
            for b in bullets[:3]:
                if b["text"] not in seen:
                    seen.add(b["text"])
                    lines.append(f"[{len(sents)}] ({b['year']}, {b['stars']} stars) {b['text']}")
                    sents.append({**b, "aspect": a.id})
        extra = [x for x in lex_sents.get(p.id, []) if x["text"] not in seen][:5]
        if extra:
            lines.append("REVIEW SENTENCES SHARING WORDS WITH THE REQUEST:")
            for x in extra:
                lines.append(f"[{len(sents)}] ({x['year']}, {x['stars']} stars) {x['text']}")
                sents.append(x)
        opened = {a.id for a in aspects}
        closed = [f"{h.split(' - ')[0]} {p.ledger[k]['n']}" for k, (h, _) in p.sections.items() if k not in opened and k in p.ledger]
        if closed:
            lines.append("SECTIONS LEFT CLOSED (reviews in each): " + ", ".join(closed))
        return "\n".join(lines), sents

    # ---- the query path ----------------------------------------------------

    async def ask(
        self, query: str, mode: str = "pruned", write: bool = True, *,
        candidates: list[str] | None = None, scan_only: bool = False,
    ) -> AsyncIterator[dict]:
        """`candidates`: scan these places' cards instead of choosing sections (`mode` is then ignored and
        reported as "candidates"). `scan_only`: end after the scan with places ranked by scan probability."""
        s = self.s
        mode = "full" if mode == "full" else "pruned"
        given: list[Place] | None = None
        if candidates is not None:
            mode = "candidates"
            given = [self.places[b] for b in dict.fromkeys(candidates) if b in self.places]
        options = ({"candidates": len(given)} if given is not None else {}) | ({"scan_only": True} if scan_only else {})
        t0 = time.perf_counter()
        meter = Meter()
        timings: dict[str, float] = {}
        loop = asyncio.get_running_loop()

        def now() -> float:
            return round((time.perf_counter() - t0) * 1000, 1)

        def ev(kind: str, **data: Any) -> dict:
            return {"type": kind, "t": now(), **data}

        yield ev(
            "start", query=query, mode=mode, places=len(self.places), sections=len(self.shards), reviews=self.n_reviews,
            simulated=self.simulated, sim_reason=self.sim_reason if self.simulated else None,
            decision_model=s.decision_model, gen_model=s.gen_model, **options,
        )
        if given is not None and not given:
            yield ev("error", message="none of the candidate ids is a known place")
            return
        grep_task = loop.run_in_executor(None, self._grep, query)
        lex: dict[str, float] = {}
        top_reviews: dict[str, list[str]] = {}
        sim_rank: dict[str, float] = {}
        if self.simulated:  # the stand-in needs something to answer from
            lex, top_reviews = await grep_task
            sim_rank = {b: 0.97 * math.exp(-i / 45) for i, b in enumerate(sorted(lex, key=lex.get, reverse=True))}

        # -- plan: topics, and (pruned mode) which sections of the city to open ----
        async def plan() -> tuple[list[Aspect], list[tuple[float, Aspect]], dict[int, float], list[Decision]]:
            async def topics() -> Decision:
                return await self._decide(
                    f"REQUEST: {query}",
                    {f"a_{a.id}": noul(f"The request cares about {a.question}.") for a in ASPECTS},
                    {f"a_{a.id}": (0.9 if re.search(a.pattern, query.lower()) else 0.06) for a in ASPECTS},
                )

            async def contents(keys: list[int]) -> Decision:
                body = (
                    f"REQUEST: {query}\n\nTABLE OF CONTENTS FOR {s.metro.upper()}. Each numbered section is one kind of place in one "
                    "part of town, with how many of its places have reviews backing up each topic:\n"
                    + "\n".join(f"[{k}] {self.sections[k].text}" for k in keys)
                )
                return await self._decide(
                    body,
                    {f"s{k}": noul(f"Section [{k}] is likely to contain a strong match for the request.") for k in keys},
                    {f"s{k}": min(0.95, 4 * sum(sim_rank.get(p.id, 0) for p in self.shards[k]) / len(self.shards[k])) for k in keys},
                )

            keys = sorted(self.shards)
            size = math.ceil(len(keys) / TOC_CALLS)
            n_topics = 0 if scan_only else 1  # topics only feed verification, which scan_only never reaches
            calls = ([topics()] if n_topics else []) + ([contents(keys[i : i + size]) for i in range(0, len(keys), size)] if mode == "pruned" else [])
            ds = await asyncio.gather(*calls)
            probs = sorted(((ds[0].p(f"a_{a.id}"), a) for a in ASPECTS), key=lambda x: -x[0]) if n_topics else []
            picked = [a for pr, a in probs if pr >= 0.5][:5] or [a for _, a in probs[:3]]
            sec_p = {int(k[1:]): float(v["noul"]) for d in ds[n_topics:] for k, v in d.answers.items()}
            return picked, probs, sec_p, list(ds)

        scan_raw: dict[str, float] = {}  # unrounded scan probabilities, so a scan_only ranking has few ties

        async def scan(key: int, places: list[Place]) -> dict:
            body = f"REQUEST: {query}\n\nPLACES IN {s.metro.upper()}:\n" + "\n".join(f"[{i}] {p.card}" for i, p in enumerate(places))
            qs = {f"p{i}": noul(f"Place [{i}] is a strong match for the request.") for i in range(len(places))}
            hints = {f"p{i}": 0.02 + sim_rank.get(p.id, 0.0) for i, p in enumerate(places)} if self.simulated else None
            try:
                d = await self._decide(body, qs, hints)
            except Exception as e:
                return ev("scan", shard=key, error=f"{type(e).__name__}: {_short(str(e))}", scores=[])
            meter.add(d)
            for i, p in enumerate(places):
                if f"p{i}" in d.answers:
                    scan_raw[p.id] = max(d.p(f"p{i}"), scan_raw.get(p.id, 0.0))
            return ev("scan", shard=key, ms=round(d.ms), hedged=d.hedged,
                      scores=[[p.id, round(d.p(f"p{i}"), 3)] for i, p in enumerate(places) if f"p{i}" in d.answers])

        def route_event(probs: list, picked: list[Aspect], ds: list[Decision]) -> dict:
            for d in ds:
                meter.add(d)
            timings["plan_ms"] = now()
            return ev("route", ms=round(max((d.ms for d in ds), default=0.0)), picked=[a.id for a in picked],
                      aspects=[{"id": a.id, "label": a.label, "p": round(pr, 3)} for pr, a in probs])

        batches: dict[int, list[Place]] = {}
        plan_task = asyncio.create_task(plan())
        if mode == "pruned":
            try:
                aspects, probs, sec_p, ds = await plan_task
            except Exception as e:
                yield ev("error", message=f"planning call failed: {type(e).__name__}: {_short(str(e))}")
                return
            yield route_event(probs, aspects, ds)
            by_p = sorted(sec_p, key=sec_p.get, reverse=True)
            opened = [k for k in by_p if sec_p[k] >= OPEN_MIN_P][:OPEN_MAX]
            opened = opened if len(opened) >= OPEN_MIN else by_p[:OPEN_MIN]
            batches = {k: self.shards[k] for k in opened}
            if not self.simulated:
                lex, top_reviews = await grep_task
            covered = set(opened)
            rescue = [self.places[b] for b in sorted(lex, key=lex.get, reverse=True)[:160] if self.places[b].shard not in covered][:RESCUE]
            if rescue:
                batches[-1] = rescue
            yield ev("toc", opened=opened, rescue=[p.id for p in rescue],
                     sections=[[k, round(sec_p[k], 3)] for k in by_p],
                     places_opened=sum(len(v) for v in batches.values()))
        elif given is not None:
            batches = {GIVEN: given}
        else:
            batches = dict(self.shards)

        # -- scan: every opened section in parallel ---------------------------------
        scan_p: dict[str, float] = {}
        failed = 0
        last_error = None
        per = s.scan_shard_size if mode == "full" else SCAN_BATCH
        tasks = [asyncio.create_task(scan(k, v[i : i + per])) for k, v in batches.items() for i in range(0, len(v), per)]
        route_sent = mode == "pruned"
        for fut in asyncio.as_completed(tasks):
            e = await fut
            if not route_sent and plan_task.done() and not plan_task.exception():
                route_sent = True
                aspects, probs, _, ds = plan_task.result()
                yield route_event(probs, aspects, ds)
            if e.get("error"):
                failed += 1
                last_error = e["error"]
            for bid, pr in e["scores"]:
                scan_p[bid] = max(pr, scan_p.get(bid, 0.0))
            yield e
        timings["scan_ms"] = now()
        if not scan_p:
            yield ev("error", message=f"every scan call failed: {last_error}")
            return
        if not route_sent:
            try:
                aspects, probs, _, ds = await plan_task
            except Exception as e:
                yield ev("error", message=f"routing call failed: {type(e).__name__}: {_short(str(e))}")
                return
            yield route_event(probs, aspects, ds)
        if scan_only:  # the ablation exit: what the scan alone would return
            order = sorted(scan_p, key=lambda b: (scan_raw.get(b, 0.0), scan_p[b]), reverse=True)[:FINALISTS]
            usd = 0.0 if self.simulated else round(meter.decision_tokens * PRICE_DECISION_IN / 1e6, 5)
            counts = {"decision_calls": meter.decision_calls, "questions": meter.questions, "decision_tokens": meter.decision_tokens,
                      "places_judged": len(scan_p), "usd_decisions": usd}
            timings["final_ms"] = now()
            yield ev("result", aspects=[], meter=counts, places=[
                {**self.places[b].public(), "rank": rank + 1, "scan": round(scan_p[b], 3), "section": self.sections[self.places[b].shard].label}
                for rank, b in enumerate(order[: s.final_top_k])
            ])
            timings["total_ms"] = now()
            yield ev("done", timings=timings, simulated=self.simulated, mode=mode, scan_only=True, ranking=order,
                     meter={**counts, "hedges": meter.hedges, "retries": meter.retries, "gen_in": 0, "gen_out": 0,
                            "gen_thought": 0, "usd_answer": 0.0, "usd": usd})
            return
        if not lex and not self.simulated:
            lex, top_reviews = await grep_task

        # -- shortlist: best of the scan, plus lexical recall insurance -----------------
        ranked = sorted(scan_p, key=scan_p.get, reverse=True)
        short = ranked[: s.verify_top_k]
        rescued = [b for b in sorted(lex, key=lex.get, reverse=True)[:40] if b in scan_p and b not in short and scan_p[b] >= 0.2][:4]
        short += rescued
        yield ev(
            "shortlist", ids=short, rescued=rescued, scanned=len(scan_p), failed=failed,
            above_half=sum(1 for v in scan_p.values() if v >= 0.5),
            places={b: {**self.places[b].public(), "scan": round(scan_p[b], 3)} for b in short},
        )

        lex_sents = await loop.run_in_executor(None, self._sentences, query, short, top_reviews)

        # -- verify: open the relevant dossier sections of each finalist ----------------
        q_stems = stems(query)

        async def verify(bid: str) -> dict | None:
            p = self.places[bid]
            body, sents = self._verify_input(query, p, aspects, lex_sents)
            qs = {"overall": noul("Based on this evidence, the place is a strong match for the whole request.")}
            hints = {"overall": min(0.98, scan_p[bid] * 0.9 + 0.08)}
            for a in aspects:
                qs[f"a_{a.id}"] = score(f"How well does the evidence show this place delivers on {a.question}, as the request needs it?", FIT_LEVELS)
                led = p.ledger.get(a.id)
                hints[f"a_{a.id}"] = min(0.97, 2.2 * led["n"] / max(p.n_reviews, 1)) * (0.5 + 0.5 * led["pos"] / max(led["n"], 1)) if led else 0.0
            for i, x in enumerate(sents):
                qs[f"e{i}"] = noul(f"Sentence [{i}] is specific, convincing evidence that this place suits the request.")
                hints[f"e{i}"] = min(0.95, 0.15 + 0.22 * len(q_stems & stems(x["text"])) + (0.12 if x["stars"] >= 4 else -0.08))
            try:
                d = await self._decide(body, qs, hints)
            except Exception:
                return None
            meter.add(d)
            overall = d.p("overall")
            per = {a.id: round(float(d.answers[f"a_{a.id}"]["score"]) / (len(FIT_LEVELS) - 1), 3) for a in aspects}
            mean = sum(per.values()) / len(per)
            fit = round(0.45 * overall + 0.35 * mean + 0.20 * min(per.values()), 4)
            quotes = sorted(({**x, "p": round(d.p(f"e{i}"), 3)} for i, x in enumerate(sents)), key=lambda x: -x["p"])
            quotes = [{k: q[k] for k in ("text", "stars", "year", "aspect", "p")} for q in quotes if q["p"] >= 0.5][:3]
            return ev("verify", id=bid, ms=round(d.ms), overall=round(overall, 3), aspects=per, fit=fit, quotes=quotes, sentences=len(sents))

        # -- clash: the strongest candidates head to head, in the same round as verification --
        contenders = ranked[:16]

        async def clash() -> tuple[dict[str, float], int | None]:
            lines = []
            for i, b in enumerate(contenders):
                p = self.places[b]
                facts = "; ".join(
                    f"{a.label}: {p.ledger[a.id]['n']} of {p.n_reviews} reviews ({p.ledger[a.id]['pos']} positive, {p.ledger[a.id]['neg']} negative)"
                    for a in aspects if a.id in p.ledger
                )
                sample = lex_sents.get(b, [{}])[0].get("text")
                lines.append(f"[c{i}] {p.head}\n     review counts: {facts or 'none'}" + (f"\n     a reviewer: {sample}" if sample else ""))
            try:
                d = await self._decide(
                    f"REQUEST: {query}\n\nCANDIDATES:\n" + "\n".join(lines),
                    {"winner": choice("Which candidate is the single best answer to the request?", {f"c{i}": self.places[b].name for i, b in enumerate(contenders)})},
                    {f"winner:c{i}": scan_p[b] for i, b in enumerate(contenders)},
                )
            except Exception:
                return {}, None
            meter.add(d)
            probs_c = d.answers["winner"]["probabilities"]
            return {b: float(probs_c.get(f"c{i}", 0.0)) for i, b in enumerate(contenders)}, round(d.ms)

        clash_task = asyncio.create_task(clash())
        detail: dict[str, dict] = {}
        for fut in asyncio.as_completed([asyncio.create_task(verify(b)) for b in short]):
            e = await fut
            if e is not None:
                detail[e["id"]] = e
                yield e
        timings["verify_ms"] = now()
        if not detail:
            yield ev("error", message="verification failed for every finalist")
            return
        fit = {b: d["fit"] for b, d in detail.items()}
        clash_p, clash_ms = await clash_task
        top_c = max(clash_p.values(), default=0.0) or 1.0
        # Verified fit gates the result; the clash can reorder verified places but cannot rescue an unverified one.
        final = {b: round(fit[b] * (0.6 + 0.4 * clash_p.get(b, 0.0) / top_c), 4) if clash_p else fit[b] for b in fit}
        order = sorted(final, key=final.get, reverse=True)[:FINALISTS]
        yield ev("clash", ms=clash_ms, contenders=len(contenders),
                 ranking=[{"id": b, "p": round(clash_p.get(b, 0.0), 4), "fit": fit[b], "final": final[b]} for b in order])

        results = []
        for rank, b in enumerate(order[: s.final_top_k]):
            p = self.places[b]
            d = detail[b]
            results.append({
                **p.public(), "rank": rank + 1, "scan": round(scan_p[b], 3), "overall": d["overall"], "aspects": d["aspects"],
                "fit": d["fit"], "clash": round(clash_p.get(b, 0.0), 4), "final": final[b], "section": self.sections[p.shard].label,
                "ledger": {a.id: {"label": a.label, **p.ledger[a.id]} for a in aspects if a.id in p.ledger},
                "quotes": d["quotes"], "photos": self._photos(p, aspects, q_stems, 4), "finding": self._finding(p, aspects),
            })
        timings["final_ms"] = now()
        yield ev(
            "result", aspects=[{"id": a.id, "label": a.label} for a in aspects], places=results,
            meter={"decision_calls": meter.decision_calls, "questions": meter.questions, "decision_tokens": meter.decision_tokens,
                   "places_judged": len(scan_p), "usd_decisions": 0.0 if self.simulated else round(meter.decision_tokens * PRICE_DECISION_IN / 1e6, 5)},
        )

        # -- answer: the only generated tokens in the whole path --------------------------
        usage = Usage()
        first: float | None = None
        try:
            if write:
                async for delta in self._answer(query, results, usage):
                    if first is None:
                        first = now()
                    yield ev("answer", delta=delta)
        except Exception as e:
            yield ev("answer_error", message=f"{type(e).__name__}: {_short(str(e))}")
        meter.gen = usage
        if first is not None:
            timings["answer_first_ms"] = first
        timings["total_ms"] = now()
        yield ev(
            "done", timings=timings, simulated=self.simulated, mode=mode, ranking=order,
            meter={
                "decision_calls": meter.decision_calls, "questions": meter.questions, "decision_tokens": meter.decision_tokens,
                "hedges": meter.hedges, "retries": meter.retries, "places_judged": len(scan_p),
                "gen_in": usage.input_tokens, "gen_out": usage.output_tokens, "gen_thought": usage.thought_tokens,
                "usd_decisions": 0.0 if self.simulated else round(meter.decision_tokens * PRICE_DECISION_IN / 1e6, 5),
                "usd_answer": round(usage.usd, 5), "usd": 0.0 if self.simulated else round(meter.usd, 5),
            },
        )

    def _finding(self, p: Place, aspects: list[Aspect]) -> str:
        """One line worth showing: evidence the category labels miss, else the strongest count."""
        for a in aspects:
            led = p.ledger.get(a.id)
            if led and a.id in CAT_HINT and led["n"] >= 15 and led["n"] >= 0.2 * p.n_reviews and not set(CAT_HINT[a.id]) & set(p.cats):
                return f"Yelp does not list it under {CAT_HINT[a.id][0]}, yet {led['n']} of {p.n_reviews} reviews talk about {a.label.lower()}."
        best = max((p.ledger[a.id] | {"label": a.label} for a in aspects if a.id in p.ledger), key=lambda x: x["n"], default=None)
        if best:
            return f"{best['pos']} of the {best['n']} reviews that mention {best['label'].lower()} are positive."
        return "Thin review evidence on these topics; ranked on the place card alone."

    def _photos(self, p: Place, aspects: list[Aspect], q_stems: set[str], k: int) -> list[dict]:
        """Photo choice from Yelp's label and caption: topic-matching labels first, then caption overlap."""
        want = [PHOTO_PREF[a.id] for a in aspects if a.id in PHOTO_PREF]

        def rank(ph: tuple[str, str, str | None]) -> float:
            _, label, cap = ph
            r = 3.0 - want.index(label) * 0.5 if label in want else 0.0
            return r + (0.5 + 0.8 * len(q_stems & stems(cap)) if cap else 0.0)

        chosen: list[dict] = []
        per_label: dict[str, int] = {}
        for ph in sorted(p.photos, key=rank, reverse=True):
            if per_label.get(ph[1], 0) >= 2:
                continue
            per_label[ph[1]] = per_label.get(ph[1], 0) + 1
            chosen.append({"id": ph[0], "label": ph[1], "caption": ph[2]})
            if len(chosen) == k:
                break
        return chosen

    async def _answer(self, query: str, results: list[dict], usage: Usage) -> AsyncIterator[str]:
        notes = []
        for r in results[:3]:
            led = "; ".join(f"{v['label']}: {v['n']} of {r['n_reviews']} reviews ({v['pos']} positive, {v['neg']} negative)" for v in r["ledger"].values())
            qts = " | ".join(f'"{q["text"]}" ({q["year"]})' for q in r["quotes"][:2])
            sup = ", ".join(f"{BY_ID[k].label.lower()} {v:.2f}" for k, v in r["aspects"].items() if k in BY_ID)
            notes.append(
                f"{r['rank']}. {r['name']} - {r['area']} - {', '.join(r['cats'][:3])} - {r['stars']} stars\n"
                f"   how well its reviews support each part of the request (0 to 1): {sup or 'not scored'}\n   counts: {led or 'none'}\n   quotes: {qts or 'none'}"
            )
        if self.simulated:
            text = "[Simulated run: no model was called] " + " ".join(n.split("\n")[0] for n in notes)
            for i in range(0, len(text), 16):
                await asyncio.sleep(0.02)
                yield text[i : i + 16]
            return
        assert self.client is not None
        system = (
            f"You write the answer shown at the end of a local search in {self.s.metro}. You get the request and the three best places, "
            "each with scores for how well its reviews support each part of the request, review counts and quotes. Write 50 to 70 words "
            "of plain prose. First sentence: name the top place and say how it answers the request, in the request's own terms. Then give "
            "one review count and one short quote as proof. If a part of the request scores under 0.6 for the top place, say in a few "
            "words that the evidence for that part is thinner. End with the two alternatives and what each is better for. Use only the "
            "evidence given and keep the ranking. No greeting, no exclamation marks, no markdown, no lists."
        )
        if results and results[0]["fit"] < 0.5:  # the UI flags the same thing: nothing in the city clearly matches
            system += " For this request no place clearly matches: say so plainly in the first sentence, then give the closest place and what its reviews do show."
        async for delta in self.client.stream(f"REQUEST: {query}\n\n" + "\n".join(notes), system=system, usage=usage):
            yield delta


def split_dossier(text: str) -> tuple[str, dict[str, tuple[str, list[dict]]]]:
    """A dossier is Markdown: one '# ' title line, then '## Topic [id] - counts' sections of quoted sentences."""
    parts = text.split("\n## ")
    sections: dict[str, tuple[str, list[dict]]] = {}
    for part in parts[1:]:
        lines = part.split("\n")
        m = re.search(r" \[(\w+)\]", lines[0])
        if not m:
            continue
        bullets = []
        for line in lines[1:]:
            b = BULLET.match(line)
            if b:
                bullets.append({"year": int(b.group(1)), "stars": int(b.group(2)), "text": b.group(3)})
        sections[m.group(1)] = (lines[0].replace(m.group(0), ""), bullets)
    return parts[0].lstrip("# ").strip(), sections


def _short(text: str, n: int = 160) -> str:
    m = re.search(r'"message"\s*:\s*"([^"]+)"', text)
    return (m.group(1) if m else text).strip()[:n]
