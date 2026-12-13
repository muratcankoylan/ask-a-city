"""Score two raw runs against one pool, so runs with different decision models can be compared.

    uv run python -m bench.compare bench/runs/bench-A.json bench/runs/bench-B.json

nDCG is normalised by the best ordering of every place any system returned for the request. Two
runs have different pools, so their published nDCG values are not on the same scale. This takes the
union of both pools per request, re-scores every system from the cached grades, and writes numbers
only to results/comparison-<date>.json.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

from askcity.config import ROOT

from .export import BOOT, SEED, TIE

K = 5


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:K]))


def main() -> None:
    files = [Path(p) for p in sys.argv[1:3]]
    runs = [json.loads(f.read_text()) for f in files]
    grades = json.loads((ROOT / "bench" / "runs" / "judgments.json").read_text())
    rows = [{r["query"]: r for r in run["rows"]} for run in runs]
    queries = [q for q in rows[0] if q in rows[1]]
    names = [run["decision_model"] for run in runs]
    score: dict[str, dict[str, float]] = {}
    pools = []
    for q in queries:
        tops = {f"{name}:{s}": v["top"][:K] for name, by_q in zip(names, rows) for s, v in by_q[q]["systems"].items()}
        pool = {b for t in tops.values() for b in t}
        pools.append(len(pool))
        ideal = dcg(sorted((grades[q][b]["grade"] for b in pool), reverse=True))
        for key, t in tops.items():
            score.setdefault(key, {})[q] = dcg([grades[q][b]["grade"] for b in t]) / ideal if ideal else 0.0
    rng = random.Random(SEED)

    def paired(a: str, b: str) -> dict:
        d = [score[a][q] - score[b][q] for q in queries]
        boot = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(BOOT))
        return {
            "a": a, "b": b, "mean_diff": round(statistics.mean(d), 4),
            "ci95": [round(boot[int(0.025 * BOOT)], 4), round(boot[int(0.975 * BOOT)], 4)],
            "wins": sum(x > TIE for x in d), "level": sum(abs(x) <= TIE for x in d), "losses": sum(x < -TIE for x in d),
        }

    shared = [s for s in runs[0]["systems"] if s in runs[1]["systems"]]
    pairs = [paired(f"{names[1]}:{s}", f"{names[0]}:{s}") for s in shared]
    best = {n: max((k for k in score if k.startswith(n + ":")), key=lambda k: statistics.mean(score[k].values())) for n in names}
    pairs.append(paired(best[names[1]], best[names[0]]))
    doc = {
        "runs": [f.name for f in files], "decision_models": names, "queries": len(queries), "k": K,
        "pool_size_mean": round(statistics.mean(pools), 2),
        "ndcg": {k: round(statistics.mean(v.values()), 4) for k, v in sorted(score.items())},
        "paired": pairs,
    }
    stamp = files[1].stem.split("-")[1]
    out = ROOT / "results" / f"comparison-{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    for k, v in doc["ndcg"].items():
        print(f"  {k:<36} {v:.3f}")
    for p in pairs:
        print(f"  {p['a']} - {p['b']}: {p['mean_diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]  {p['wins']}/{p['level']}/{p['losses']}")
    print(f"wrote {out.relative_to(ROOT)}; pool {doc['pool_size_mean']} places per request")


if __name__ == "__main__":
    main()
