"""Thin async client for the two Google endpoints this project uses.

Decisions API   POST /v1beta/decisions      (gemini-decision-1: typed questions in, probabilities out)
Interactions    POST /v1beta/interactions   (gemini-4-hydrogen: streamed or structured text)

Shapes follow aistudio.google.com/docs/decisions-api and /docs/streaming as read on 2026-12-11.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

from .config import PRICE_DECISION_IN, PRICE_GEN_CACHED, PRICE_GEN_IN, PRICE_GEN_OUT, Settings, settings

API = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE = {408, 429, 500, 502, 503, 504}


class GeminiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:400]}")
        self.status = status
        self.body = body


@dataclass
class Decision:
    answers: dict[str, dict[str, Any]]
    input_tokens: int
    ms: float
    attempts: int = 1
    hedged: bool = False
    questions: int = 0

    def p(self, key: str) -> float:
        """P(true) for a noul question."""
        return float(self.answers[key]["noul"])

    @property
    def usd(self) -> float:
        return self.input_tokens * PRICE_DECISION_IN / 1e6


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0

    @property
    def usd(self) -> float:
        fresh = max(self.input_tokens - self.cached_tokens, 0)
        return (
            fresh * PRICE_GEN_IN
            + self.cached_tokens * PRICE_GEN_CACHED
            + (self.output_tokens + self.thought_tokens) * PRICE_GEN_OUT
        ) / 1e6


@dataclass
class Meter:
    """Running totals for one query or one batch job."""

    decision_calls: int = 0
    decision_tokens: int = 0
    questions: int = 0
    hedges: int = 0
    retries: int = 0
    gen: Usage = field(default_factory=Usage)

    @property
    def usd(self) -> float:
        return self.decision_tokens * PRICE_DECISION_IN / 1e6 + self.gen.usd

    def add(self, d: Decision) -> None:
        self.decision_calls += 1
        self.decision_tokens += d.input_tokens
        self.questions += d.questions
        self.hedges += int(d.hedged)
        self.retries += d.attempts - 1


def noul(instructions: str, true_desc: str | None = None, false_desc: str | None = None) -> dict:
    q: dict[str, Any] = {"type": "noul", "instructions": instructions}
    if true_desc or false_desc:
        q["criteria"] = {"true_description": true_desc or "", "false_description": false_desc or ""}
    return q


def choice(instructions: str, options: dict[str, str]) -> dict:
    return {"type": "choice", "instructions": instructions, "criteria": options}


def score(instructions: str, levels: list[str]) -> dict:
    return {"type": "score", "instructions": instructions, "criteria": levels}


class GeminiClient:
    def __init__(self, s: Settings | None = None):
        self.s = s or settings()
        if not self.s.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is empty in .env")
        self._http = httpx.AsyncClient(
            http2=True,
            base_url=API,
            headers={"x-goog-api-key": self.s.gemini_api_key, "content-type": "application/json"},
            timeout=httpx.Timeout(self.s.request_timeout_ms / 1000, connect=5.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=32, keepalive_expiry=120),
        )
        self._sem = asyncio.Semaphore(self.s.max_concurrency)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def warm(self, connections: int = 4) -> None:
        """Open TLS connections ahead of the first query so it does not pay the handshake."""
        async def ping() -> None:
            try:
                await self._http.get("/models", params={"pageSize": 1})
            except httpx.HTTPError:
                pass
        await asyncio.gather(*(ping() for _ in range(connections)))

    # ---- decisions -------------------------------------------------------

    async def _decide_once(self, body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        # Card batches compress about 3x, which matters when dozens of requests leave at once.
        r = await self._http.post(
            "/decisions", content=gzip.compress(json.dumps(body).encode(), 1), headers={"content-encoding": "gzip"}
        )
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise GeminiError(r.status_code, r.text)
        return r.json(), ms

    async def _decide_retrying(self, body: dict, max_attempts: int) -> tuple[dict, float, int]:
        last: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                data, ms = await self._decide_once(body)
                return data, ms, attempt
            except GeminiError as e:
                last = e
                if e.status not in RETRYABLE:
                    raise
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = e
            await asyncio.sleep(min(0.15 * 2 ** (attempt - 1), 2.0) * (0.5 + random.random()))
        assert last is not None
        raise last

    async def decide(
        self,
        input: str | list,
        questions: dict[str, dict],
        *,
        hedge: bool = True,
        max_attempts: int = 3,
        model: str | None = None,
    ) -> Decision:
        """One forward pass: shared input plus N typed questions, N probabilities back.

        With hedge=True a duplicate request is raced if the first has not answered after
        HEDGE_AFTER_MS, because with dozens of parallel calls the slowest one sets the latency.
        """
        body = {"model": model or self.s.decision_model, "input": input, "questions": questions}
        t0 = time.perf_counter()
        async with self._sem:
            first = asyncio.create_task(self._decide_retrying(body, max_attempts))
            hedged = False
            tasks = {first}
            if hedge and self.s.hedge_after_ms > 0:
                done, _ = await asyncio.wait(tasks, timeout=self.s.hedge_after_ms / 1000)
                if not done:
                    hedged = True
                    tasks.add(asyncio.create_task(self._decide_retrying(body, max_attempts)))
            result: tuple[dict, float, int] | None = None
            error: BaseException | None = None
            pending = tasks
            while pending and result is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t.exception() is None:
                        result = t.result()
                        break
                    error = t.exception()
            for t in pending:
                t.cancel()
            if result is None:
                assert error is not None
                raise error
        data, _, attempts = result
        answers = data.get("answers") or {}
        if not answers:
            raise GeminiError(200, f"no answers in response: {json.dumps(data)[:300]}")
        usage = data.get("usage") or {}
        return Decision(
            answers=answers,
            input_tokens=int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0),
            ms=(time.perf_counter() - t0) * 1000,
            attempts=attempts,
            hedged=hedged,
            questions=len(questions),
        )

    # ---- generation ------------------------------------------------------

    def _gen_body(self, prompt: str, system: str | None, thinking: str | None, schema: dict | None, stream: bool) -> dict:
        body: dict[str, Any] = {
            "model": self.s.gen_model,
            "input": prompt,
            "generation_config": {"thinking_level": thinking or self.s.gen_thinking_level},
            "store": False,
        }
        if system:
            body["system_instruction"] = system
        if schema:
            body["response_format"] = {"type": "text", "mime_type": "application/json", "schema": schema}
        if stream:
            body["stream"] = True
        return body

    async def stream(
        self, prompt: str, *, system: str | None = None, thinking: str | None = None, usage: Usage | None = None
    ) -> AsyncIterator[str]:
        """Yield text deltas. Thought steps are skipped. Fills `usage` when the stream completes."""
        body = self._gen_body(prompt, system, thinking, None, True)
        timeout = httpx.Timeout(120.0, connect=5.0)
        async with self._http.stream("POST", "/interactions", json=body, timeout=timeout) as r:
            if r.status_code != 200:
                raise GeminiError(r.status_code, (await r.aread()).decode("utf-8", "replace"))
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                ev = json.loads(payload)
                kind = ev.get("event_type")
                if kind == "step.delta":
                    delta = ev.get("delta") or {}
                    if delta.get("type") == "text" and delta.get("text"):
                        yield delta["text"]
                elif kind == "step.start":
                    step = ev.get("step") or {}
                    if step.get("type") == "model_output":
                        for part in step.get("content") or []:
                            if part.get("type") == "text" and part.get("text"):
                                yield part["text"]
                elif kind == "interaction.completed" and usage is not None:
                    _fill_usage(usage, (ev.get("interaction") or {}).get("usage") or {})
                elif kind == "error":
                    raise GeminiError(500, json.dumps(ev.get("error")))

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        thinking: str | None = None,
        schema: dict | None = None,
        max_attempts: int = 4,
    ) -> tuple[str, Usage]:
        """Non-streamed call. With `schema` the returned text is JSON matching it."""
        body = self._gen_body(prompt, system, thinking, schema, False)
        last: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                r = await self._http.post("/interactions", json=body, timeout=httpx.Timeout(180.0, connect=5.0))
                if r.status_code == 200:
                    data = r.json()
                    u = Usage()
                    _fill_usage(u, data.get("usage") or {})
                    return _output_text(data), u
                last = GeminiError(r.status_code, r.text)
                if r.status_code not in RETRYABLE:
                    raise last
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = e
            await asyncio.sleep(min(0.5 * 2 ** (attempt - 1), 8.0) * (0.5 + random.random()))
        assert last is not None
        raise last


def _fill_usage(u: Usage, raw: dict) -> None:
    u.input_tokens += int(raw.get("total_input_tokens") or 0)
    u.cached_tokens += int(raw.get("total_cached_tokens") or 0)
    u.output_tokens += int(raw.get("total_output_tokens") or 0)
    u.thought_tokens += int(raw.get("total_thought_tokens") or 0)


def _output_text(data: dict) -> str:
    """Collect model_output text from a completed interaction, tolerating either field name."""
    out: list[str] = []
    for step in data.get("steps") or data.get("outputs") or []:
        if step.get("type") in ("model_output", "text"):
            if isinstance(step.get("text"), str):
                out.append(step["text"])
            for part in step.get("content") or []:
                if part.get("type") == "text" and part.get("text"):
                    out.append(part["text"])
    return "".join(out)
