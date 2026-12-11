"""Live shape and latency check for both Google endpoints. Uses synthetic text only.

    uv run python -m bench.smoke
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time

from askcity.gemini import GeminiClient, Usage, choice, noul, score

CARDS = "\n".join(
    f"[{i}] {name} | {kind} | {note}"
    for i, (name, kind, note) in enumerate(
        [
            ("Blue Note Room", "cocktail bar, jazz club", "live trio nightly, dim and intimate, classic cocktails"),
            ("Big Al's Wings", "sports bar", "loud, 30 TVs, cheap pitchers"),
            ("Maison Verte", "french bistro", "quiet courtyard, wine list, no music"),
            ("The Brass Tap", "music venue", "brass bands, standing room, beer only"),
            ("Sunny Side Diner", "breakfast", "closes at 2pm, family friendly"),
        ]
    )
)
QUERY = "Date night with someone who loves jazz; we want good cocktails."


def shape(x, depth=0, max_depth=4):
    if isinstance(x, dict):
        return {k: shape(v, depth + 1, max_depth) for k, v in x.items()} if depth < max_depth else "{...}"
    if isinstance(x, list):
        return [shape(x[0], depth + 1, max_depth)] if x else []
    return type(x).__name__ if not isinstance(x, (int, float)) else x


async def main() -> None:
    g = GeminiClient()
    t0 = time.perf_counter()
    await g.warm()
    print(f"warm-up: {(time.perf_counter() - t0) * 1000:.0f} ms")

    questions = {f"m{i}": noul(f"Is place [{i}] a strong match for this request: {QUERY}") for i in range(5)}
    questions["best"] = choice(f"Which place best fits: {QUERY}", {f"p{i}": f"place [{i}]" for i in range(5)})
    questions["fit0"] = score(
        f"How well does place [0] fit: {QUERY}", ["does not fit", "partly fits", "fits well", "ideal"]
    )
    raw, ms = await g._decide_once({"model": g.s.decision_model, "input": CARDS, "questions": questions})
    print(f"\ndecision call: {ms:.0f} ms")
    print("raw shape:", json.dumps(shape(raw), indent=1)[:1500])
    for k in ("m0", "m1", "m2", "m3", "m4"):
        print(f"  {k}: P(true) = {raw['answers'][k].get('noul')}")
    print("  best:", raw["answers"]["best"].get("choice"), raw["answers"]["best"].get("probabilities"))
    print("  fit0:", raw["answers"]["fit0"].get("score"))

    for n in (8, 32):
        t0 = time.perf_counter()
        res = await asyncio.gather(*(g.decide(CARDS, questions, hedge=False) for _ in range(n)), return_exceptions=True)
        wall = (time.perf_counter() - t0) * 1000
        ok = [r.ms for r in res if not isinstance(r, Exception)]
        errs = [repr(r)[:160] for r in res if isinstance(r, Exception)]
        if ok:
            ok.sort()
            print(
                f"\nfan-out {n}: wall {wall:.0f} ms | p50 {statistics.median(ok):.0f} | "
                f"p95 {ok[int(len(ok) * 0.95) - 1]:.0f} | max {ok[-1]:.0f} | errors {len(errs)}"
            )
        for e in errs[:3]:
            print("  error:", e)

    print("\nhydrogen stream:")
    u = Usage()
    t0 = time.perf_counter()
    first = None
    chars = 0
    async for delta in g.stream(
        f"Places:\n{CARDS}\n\nRequest: {QUERY}\nRecommend one place in two sentences.",
        system="You are a concise local guide. Only use the listed places.",
        usage=u,
    ):
        if first is None:
            first = (time.perf_counter() - t0) * 1000
        chars += len(delta)
    total = (time.perf_counter() - t0) * 1000
    print(f"  first text: {first and round(first)} ms | total {total:.0f} ms | {chars} chars")
    print(f"  usage: in {u.input_tokens} cached {u.cached_tokens} out {u.output_tokens} thought {u.thought_tokens} | ${u.usd:.5f}")

    t0 = time.perf_counter()
    text, u2 = await g.generate(
        "Return a JSON object with a single key 'ok' set to true.",
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    )
    print(f"\nhydrogen structured: {(time.perf_counter() - t0) * 1000:.0f} ms | text = {text!r} | out {u2.output_tokens} thought {u2.thought_tokens}")
    await g.aclose()


if __name__ == "__main__":
    asyncio.run(main())
