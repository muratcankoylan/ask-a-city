"""Turn a raw benchmark run into the publishable summary under results/.

    uv run python -m bench.export                                   # newest run in bench/runs/
    uv run python -m bench.export bench/runs/bench-20261211-020828.json

The raw run names the places each system returned, and the judgment cache quotes reviews. Both are
Yelp content and stay in bench/runs/, which is git-ignored. This writes only what can be shared:
the queries (written for this project), the grades as numbers, timings, costs and the statistics.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

from askcity.config import ROOT

RUNS = ROOT / "bench" / "runs"
OUT = ROOT / "results"
BOOT, SEED, TIE = 10_000, 7, 0.02  # bootstrap resamples; a query counts as level when nDCG differs by no more than TIE
BASELINES = ["bm25", "dense", "hybrid", "hybrid+rerank"]
# The ablation is a two-by-two: candidates from the hybrid search or from the table of contents,
# ranked by the card scan alone or verified against the dossier.
#                      scan alone        verified
#   hybrid top 48      hybrid+rerank     hybrid+verify
#   table of contents  ours-scan-only    ours-pruned
ABLATION = [
    ("ours-pruned", "hybrid+verify"),     # both verified: only the source of candidates differs
    ("ours-scan-only", "hybrid+rerank"),  # neither verified: only the source of candidates differs
    ("ours-pruned", "ours-scan-only"),    # table-of-contents candidates: verification added
    ("hybrid+verify", "hybrid+rerank"),   # hybrid candidates: verification added
]
EFFECTS = {  # contrasts over the four cells, as weights on each system's nDCG
    "verification": {"ours-pruned": 0.5, "hybrid+verify": 0.5, "ours-scan-only": -0.5, "hybrid+rerank": -0.5},
    "candidates": {"ours-pruned": 0.5, "ours-scan-only": 0.5, "hybrid+verify": -0.5, "hybrid+rerank": -0.5},
    "interaction": {"ours-pruned": 1.0, "hybrid+rerank": 1.0, "ours-scan-only": -1.0, "hybrid+verify": -1.0},
}


def paired(rows: list[dict], a: str, b: str, rng: random.Random) -> dict:
    """Mean nDCG difference a - b over the same queries, a percentile bootstrap interval, and a sign test."""
    d = [r["systems"][a]["ndcg"] - r["systems"][b]["ndcg"] for r in rows]
    means = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(BOOT))
    wins, losses = sum(x > TIE for x in d), sum(x < -TIE for x in d)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n if n else 1.0
    return {
        "a": a, "b": b, "mean_diff": round(statistics.mean(d), 6),
        "ci95": [round(means[int(0.025 * BOOT)], 6), round(means[int(0.975 * BOOT)], 6)],
        "wins": wins, "level": len(d) - n, "losses": losses, "sign_test_p": float(f"{min(1.0, 2 * tail):.2g}"),
    }


def contrast(rows: list[dict], weights: dict[str, float], rng: random.Random) -> dict:
    """A weighted sum of systems' nDCG per query, averaged, with the same bootstrap interval as `paired`."""
    d = [sum(w * r["systems"][s]["ndcg"] for s, w in weights.items()) for r in rows]
    means = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(BOOT))
    return {"weights": weights, "mean": round(statistics.mean(d), 6), "ci95": [round(means[int(0.025 * BOOT)], 6), round(means[int(0.975 * BOOT)], 6)]}


def summary(rows: list[dict], systems: list[str]) -> dict:
    out = {}
    for s in systems:
        v = [r["systems"][s] for r in rows]
        ms = sorted(x["ms"] for x in v)
        grades = [g for x in v for g in x["grades"]]
        out[s] = {
            "ndcg": round(statistics.mean(x["ndcg"] for x in v), 6),
            "p_at_k": round(statistics.mean(x["p_at_k"] for x in v), 6),
            "top1_grade": round(statistics.mean(x["top1"] for x in v), 3),
            "top1_is_3": round(sum(x["top1"] == 3 for x in v) / len(v), 3),
            "ms_p50": round(statistics.median(ms)), "ms_p95": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))]),
            "ms_min": round(ms[0]), "ms_max": round(ms[-1]),
            "cents_mean": round(100 * statistics.mean(x["usd"] for x in v), 6),
            "cents_min": round(100 * min(x["usd"] for x in v), 6), "cents_max": round(100 * max(x["usd"] for x in v), 6),
            "grade_share": {str(g): round(grades.count(g) / len(grades), 3) for g in (3, 2, 1, 0)},
        }
    return out


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RUNS.glob("bench-*.json"))[-1]
    raw = json.loads(src.read_text())
    rows, systems = raw["rows"], raw["systems"]
    stamp = src.stem.split("-")[1]
    date = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    rng = random.Random(SEED)
    pairs = [(a, b) for a in ("ours-pruned", "ours-full") for b in BASELINES] + [("ours-pruned", "ours-full")] + ABLATION
    pairs = [(a, b) for a, b in pairs if a in systems and b in systems]
    by_class = [(a, b) for a, b in pairs if b == "hybrid+rerank" or (a, b) in ABLATION]
    classes = list(dict.fromkeys(r["class"] for r in rows))
    doc = {
        "run": src.name, "date": date, "k": raw["k"], "queries": len(rows), "systems": systems,
        "decision_model": raw["decision_model"], "judge": raw["judge"],
        "pool_size_mean": round(statistics.mean(r["pool"] for r in rows), 2),
        "overall": summary(rows, systems),
        "by_class": {c: summary([r for r in rows if r["class"] == c], systems) for c in classes},
        "paired": [paired(rows, a, b, rng) for a, b in pairs],
        "paired_by_class": {c: [paired([r for r in rows if r["class"] == c], a, b, rng) for a, b in by_class] for c in classes},
        "per_query": [
            {"class": r["class"], "query": r["query"], "pool": r["pool"],
             "systems": {s: {"ndcg": round(v["ndcg"], 6), "p_at_k": v["p_at_k"], "grades": v["grades"], "ms": v["ms"], "cents": round(100 * v["usd"], 6)}
                         for s, v in r["systems"].items()}}
            for r in rows
        ],
    }
    if all(s in systems for pair in ABLATION for s in pair):
        doc["ablation"] = {name: contrast(rows, w, rng) for name, w in EFFECTS.items()}
    OUT.mkdir(exist_ok=True)
    if raw["decision_model"] != "gemini-decision-1":  # one file per decision model, so runs do not overwrite each other
        date = f"{date}-{raw['decision_model']}"
    (OUT / f"benchmark-{date}.json").write_text(json.dumps(doc, indent=1) + "\n")
    with (OUT / f"benchmark-{date}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "query"] + [f"ndcg {s}" for s in systems] + [f"ms {s}" for s in systems] + [f"cents {s}" for s in systems])
        for r in doc["per_query"]:
            v = r["systems"]
            w.writerow([r["class"], r["query"]] + [f"{v[s]['ndcg']:.3f}" for s in systems] + [round(v[s]["ms"]) for s in systems] + [f"{v[s]['cents']:.3f}" for s in systems])

    print(f"{src.name}: {len(rows)} queries, pool {doc['pool_size_mean']} places per query")
    for s, v in doc["overall"].items():
        print(f"  {s:<15} nDCG {v['ndcg']:.3f}  P@5 {v['p_at_k']:.2f}  top1=3 {v['top1_is_3']:.2f}  ms {v['ms_min']}/{v['ms_p50']}/{v['ms_p95']}/{v['ms_max']}  "
              f"cents {v['cents_min']:.2f}/{v['cents_mean']:.2f}/{v['cents_max']:.2f}  grades {v['grade_share']}")
    for p in doc["paired"]:
        print(f"  {p['a']} - {p['b']:<14} {p['mean_diff']:+.3f}  95% [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]  better {p['wins']}, level {p['level']}, worse {p['losses']}  sign p={p['sign_test_p']}")
    for c, ps in doc["paired_by_class"].items():
        for p in ps:
            print(f"  [{c}] {p['a']} - {p['b']} {p['mean_diff']:+.3f}  95% [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]  {p['wins']}/{p['level']}/{p['losses']}")
    for name, e in doc.get("ablation", {}).items():
        print(f"  ablation, {name:<12} {e['mean']:+.3f}  95% [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]")
    print(f"wrote results/benchmark-{date}.json and .csv")


if __name__ == "__main__":
    main()
