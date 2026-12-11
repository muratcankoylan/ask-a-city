"""Run one query through the engine and print a compact trace.

    uv run python -m bench.ask "date night, she loves jazz, we want great cocktails"
    uv run python -m bench.ask --full "..."      # scan the whole city instead of following the table of contents
"""
from __future__ import annotations

import asyncio
import sys

from askcity.engine import Engine


async def main(query: str, mode: str) -> None:
    eng = Engine()
    await eng.start()
    h = eng.health()
    decider = f"SIMULATED ({h['sim_reason']})" if h["simulated"] else h["decision_model"]
    print(f"{h['metro']}: {h['places']:,} places in {h['sections']} sections | decider: {decider} | mode: {mode}")
    n_scan, answer = 0, []
    async for ev in eng.ask(query, mode):
        t = ev["type"]
        if t == "route":
            print(f"  {ev['t']:>7.0f} ms  topics -> {ev['picked']}")
        elif t == "toc":
            names = [f"{eng.sections[k].label.split(',')[0]} / {eng.sections[k].areas.split(',')[0]}" for k in ev["opened"][:6]]
            print(f"  {ev['t']:>7.0f} ms  opened {len(ev['opened'])} of {h['sections']} sections (+{len(ev['rescue'])} full-text rescues), {ev['places_opened']:,} places: {names} ...")
        elif t == "scan":
            n_scan += 1
            if ev.get("error"):
                print(f"  {ev['t']:>7.0f} ms  scan ERROR {ev['error']}")
        elif t == "shortlist":
            print(f"  {ev['t']:>7.0f} ms  scan done ({n_scan} calls): {ev['scanned']:,} places judged, {ev['above_half']} above 0.5, shortlist {len(ev['ids'])} ({len(ev['rescued'])} rescued)")
        elif t == "clash":
            print(f"  {ev['t']:>7.0f} ms  clash: " + ", ".join(f"{eng.places[r['id']].name} {r['p']:.2f}" for r in ev["ranking"][:4]))
        elif t == "result":
            for r in ev["places"]:
                print(f"      {r['rank']}. {r['name']} ({r['area']}; {r['section']}) scan {r['scan']:.2f} overall {r['overall']:.2f} fit {r['fit']:.2f} clash {r['clash']:.2f} | {r['aspects']} | {len(r['photos'])} photos")
                for q in r["quotes"][:2]:
                    print(f"         \"{q['text'][:120]}\" ({q['year']}, p={q['p']})")
        elif t == "answer":
            answer.append(ev["delta"])
        elif t in ("error", "answer_error"):
            print("  ERROR", ev)
        elif t == "done":
            print("  answer:", "".join(answer))
            print("  timings:", ev["timings"])
            print("  meter:", ev["meter"])
    if eng.client:
        await eng.client.aclose()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--full"]
    asyncio.run(main(" ".join(args) or "date night, she loves jazz, we want great cocktails", "full" if "--full" in sys.argv else "pruned"))
