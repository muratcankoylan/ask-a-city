# Research notes

**Question.** Can a system that only reads (a table of contents, then short cards, then review
evidence, with a decision model answering yes or no at each step) find the right places in a city's
reviews as well as a retrieval stack built on embeddings, a vector search and a reranker?

**Short answer.** On one city and 40 hand-written requests, yes, and by a clear margin on quality.
It was about twice as slow and about 26 times as expensive per request as the strongest baseline,
and the benchmark has weaknesses that matter, set out under
[Threats to validity](#threats-to-validity). Read this as a first measurement, not a settled
result.

Everything here was run on 11 December 2026. The system is described in
[ARCHITECTURE.md](ARCHITECTURE.md). Per-request numbers are in
[`results/benchmark-2026-12-11.csv`](../results/benchmark-2026-12-11.csv) and
[`.json`](../results/benchmark-2026-12-11.json).

## The claim being tested

The project started from a claim: *vector databases and rerankers are mostly done; what you need
is progressive disclosure, a cache-friendly Markdown structure, decision models and fast language
models.* Taken apart:

| Part of the claim | Tested here | What this run shows |
|---|---|---|
| Retrieval quality does not need a vector index | Yes, one corpus | The reading pipeline scored higher than BM25, dense, hybrid, and hybrid with a decision-model reranker |
| It does not need a reranker | Partly | No separate reranking model is used, but scanning cards with a decision model is reranking by another name, and the strongest baseline uses that same model as its reranker |
| Progressive disclosure is enough | Yes | Reading the table of contents first matched reading every card, at a third of the cost |
| It is fast | Partly | About 1.2 s to a ranked result with evidence; the baseline takes about 0.5 s. The written answer adds about 5 s |
| It is cheap | No, relative to the baseline | 1.64 cents a request against 0.06 cents |
| A cache-friendly Markdown layout helps | Not tested | Prompts put the request first, so no prefix is shared between requests |
| It holds beyond one city and one kind of text | Not tested | |

## Setup

**Corpus.** Yelp Open Dataset, New Orleans metro: 3,685 open food, drink, nightlife and arts places
with 536,442 reviews written between March 2005 and January 2022. Compiled without model calls
into one-line cards, Markdown dossiers and an 82-section table of contents.

**Models.** `gemini-decision-1` for every decision. `gemini-4-hydrogen` as the judge.
`gemini-embedding-2` at 768 dimensions for the dense baseline.

**Machine.** One laptop on a home connection, a Tier 1 API key, requests run one after another
with connections already open.

## Systems compared

Each system returns five places for a request.

| Name | What it does |
|---|---|
| `bm25` | DuckDB full-text search over raw reviews. A place's score is the sum of its five best-matching reviews' BM25 scores |
| `dense` | One vector per place over its card plus its dossier, cut at 4,000 characters. The request is embedded with a search-query prefix. Exact cosine similarity in NumPy; no vector database was run |
| `hybrid` | Reciprocal-rank fusion (k = 60) of the top 100 from `bm25` and `dense` |
| `hybrid+rerank` | The top 48 from `hybrid`, reranked by `gemini-decision-1` reading the place cards 16 per call, with the question "Place [i] is a strong match for the request." |
| `ours-pruned` ("contents first") | The full query path, opening only the sections the table of contents points to |
| `ours-full` ("whole city") | The same, scanning the cards of all 3,685 places |

The reranking baseline uses the same decision model, the same cards and the same question as our
scan step. What differs is where its candidates come from (a hybrid search instead of the table of
contents) and that it stops there: it has no verification against the dossier and no head-to-head.

## Requests

Forty requests, ten in each of four classes, in [`bench/queries.json`](../bench/queries.json).

| Class | What it stresses | Example |
|---|---|---|
| single | one thing | "live jazz club" |
| multi | several constraints at once | "quiet courtyard brunch for eight with vegan options" |
| negation | an exclusion | "live music bar that is not loud or crowded" |
| evidence | what reviewers say, or how consistently | "bar where reviewers keep praising the bartenders" |

The requests were written by the author of the system. Three of the four classes are kinds of
request that keyword and vector search are known to handle badly, so the set is not a neutral
sample of what people ask.

## Judging

For each request, the five results of all six systems are pooled, giving 10 to 27 distinct places
(mean 16.9; 679 request-place pairs in all). `gemini-4-hydrogen` grades each place 0 to 3:

> 3 = excellent: the evidence clearly supports every part of the request. 2 = good: supports the
> main parts, small gaps. 1 = marginal: related, but misses a key requirement or the evidence is
> thin. 0 = wrong: does not fit, or breaks an explicit exclusion in the request.

- **Blind.** The judge is not told which system returned a place. Places are shuffled with a seed
  derived from the request and graded six per call.
- **Evidence shown to the judge.** The first 3,500 characters of the place's dossier, plus up to
  three excerpts (380 characters each) from that place's reviews that best match the request's
  words.
- **One grade per pair.** Grades are cached, so a place returned by several systems gets the same
  grade for all of them.

## Measures

- **nDCG@5.** Gain 2^grade - 1, logarithmic position discount, normalised by the best possible
  ordering of that request's pool. Because the ideal comes from the pool, a good place that no
  system returned is invisible to this measure.
- **P@5.** Share of the five results graded 2 or 3.
- **Top-1.** Mean grade of the first result, and how often it is a 3.
- **Latency.** Time until the final ranked list exists. For our systems that includes the evidence
  and scores; it excludes the written answer. Waiting for the rate limit is not counted.
- **Cost.** Model spend per request at list prices on the day: $0.10 per million input tokens for
  decisions, $0.20 per million for embeddings.

**Statistics.** Differences are means of per-request nDCG differences over the same 40 requests.
Intervals are percentile bootstrap, 10,000 resamples of requests, fixed seed. The sign test counts
a request as better or worse only when nDCG differs by more than 0.02, and is two-sided. Nine
comparisons are reported and none is corrected for multiple testing.
`uv run python -m bench.export` recomputes all of it from a raw run.

## Results

### Overall

| System | nDCG@5 | P@5 | Top-1 grade | Top-1 is a 3 | Median ms | 95th pct ms | Cents per request |
|---|---|---|---|---|---|---|---|
| BM25 | 0.605 | 0.68 | 1.98 | 48% | 102 | 187 | 0 |
| Dense | 0.632 | 0.73 | 2.25 | 50% | 243 | 350 | under 0.001 |
| Hybrid | 0.634 | 0.69 | 2.12 | 52% | 241 | 372 | under 0.001 |
| Hybrid + rerank | 0.792 | 0.88 | 2.65 | 72% | 525 | 710 | 0.062 |
| Contents first | **0.895** | 0.96 | 2.83 | 82% | 1,185 | 1,724 | 1.64 |
| Whole city | 0.873 | 0.93 | 2.83 | 85% | 1,114 | 1,873 | 4.86 |

Contents first had the best or joint-best list of the six systems on 25 of the 40 requests, whole
city on 22, `hybrid+rerank` on 9 and `bm25` on 7.

Our two modes never returned a place graded 0. `hybrid+rerank` did on 2 requests, `hybrid` on 10,
`bm25` on 12 and `dense` on 9. Contents first gave the best ordering its pool allowed (nDCG of 1)
on 16 of 40 requests; `hybrid+rerank` on 4. All five of its results were graded 2 or better on 34
requests; for `hybrid+rerank`, 22.

### By class

Mean nDCG@5, ten requests per class.

| Class | BM25 | Dense | Hybrid | Hybrid + rerank | Contents first | Whole city |
|---|---|---|---|---|---|---|
| single | 0.888 | 0.836 | 0.917 | 0.930 | 0.966 | 0.955 |
| multi | 0.515 | 0.625 | 0.591 | 0.710 | 0.847 | 0.834 |
| negation | 0.266 | 0.446 | 0.336 | 0.754 | 0.886 | 0.878 |
| evidence | 0.750 | 0.618 | 0.691 | 0.775 | 0.883 | 0.827 |

The gap is small where one keyword would do (single) and large where the request has several
parts, an exclusion, or asks what reviewers say. BM25 on negation is the clearest case: a search
for "not touristy" finds the reviews that say "touristy".

### Paired comparisons

| Comparison | Mean difference | 95% interval | Better / level / worse | Sign test p |
|---|---|---|---|---|
| Contents first minus BM25 | +0.290 | +0.203 to +0.382 | 31 / 5 / 4 | under 0.001 |
| Contents first minus Dense | +0.264 | +0.195 to +0.332 | 36 / 3 / 1 | under 0.001 |
| Contents first minus Hybrid | +0.261 | +0.186 to +0.340 | 31 / 5 / 4 | under 0.001 |
| Contents first minus Hybrid + rerank | +0.103 | +0.049 to +0.160 | 26 / 9 / 5 | under 0.001 |
| Whole city minus BM25 | +0.268 | +0.181 to +0.359 | 30 / 5 / 5 | under 0.001 |
| Whole city minus Dense | +0.242 | +0.178 to +0.305 | 35 / 1 / 4 | under 0.001 |
| Whole city minus Hybrid | +0.239 | +0.159 to +0.324 | 28 / 5 / 7 | under 0.001 |
| Whole city minus Hybrid + rerank | +0.081 | +0.029 to +0.132 | 23 / 7 / 10 | 0.035 |
| Contents first minus Whole city | +0.022 | -0.013 to +0.057 | 13 / 19 / 8 | 0.38 |

Against `hybrid+rerank`, by class (ten requests each, so the intervals are wide):

| Class | Contents first minus hybrid + rerank | 95% interval | Better / level / worse |
|---|---|---|---|
| single | +0.037 | -0.008 to +0.083 | 4 / 5 / 1 |
| multi | +0.138 | -0.005 to +0.260 | 7 / 2 / 1 |
| negation | +0.131 | +0.007 to +0.259 | 8 / 1 / 1 |
| evidence | +0.108 | +0.001 to +0.220 | 7 / 1 / 2 |

Only the pooled comparison is solid. With ten requests a class the intervals are wide: they exclude
zero for negation and, barely, for evidence, and cross it for single and multi.

### Where it lost

Contents first scored below `hybrid+rerank` on five requests.

| Request | Contents first | Hybrid + rerank | What happened |
|---|---|---|---|
| happy hour with cheap oysters and good cocktails in the Warehouse District | 0.47 | 0.81 | Three of its five carried the label of the neighbouring Central Business District. They matched every part of the request except where. (Area labels here are nearest-centre approximations, so some of this may be the labelling) |
| French Quarter restaurant that does not feel touristy | 0.60 | 0.87 | Its five included a 24-hour deli and convenience store and a cocktail bar: strong evidence of a local feel, but not restaurants |
| restaurant most praised for its bread pudding | 0.54 | 0.70 | Four of five were graded 2: praised, but by one or two reviewers. The baseline found places with repeated praise |
| restaurant with consistently excellent service even when it is busy | 0.80 | 0.93 | Ten places in the pool earned a 3. With that many good answers, order among them is mostly chance |
| rooftop bar with a view | 0.84 | 0.93 | It returned a rooftop bar and, separately, the hotel that houses it |

The first three share a cause. Verification scores a place against topics, and there are 18 of
them. Where a place is, what kind of place it is, and one particular dish are not topics. Those
parts of a request are checked only by the single `overall` question and by the card scan, while
55% of the fit score comes from topic scores that cannot see them. The reranking baseline reads
only the card, where area and category are the first things written, and kept to them better.

The bread pudding request also shows what the topic ledger cannot do. "Most praised" needs a count
of reviews praising that dish. The ledger counts reviews mentioning food.

### Where it won most

| Request | Contents first | Hybrid + rerank |
|---|---|---|
| brunch spot with no reservation needed and no long line | 0.92 | 0.34 |
| bar where reviewers keep praising the bartenders | 0.93 | 0.50 |
| romantic dinner in a courtyard with live piano | 0.77 | 0.35 |
| hidden gem for live music according to reviewers | 0.81 | 0.48 |
| coffee shop with great pastries, quiet enough to read, in Uptown | 0.84 | 0.55 |

Our reading is that these turn on a detail a one-line card does not carry (whether there is a
line, who the praise is for, whether the piano is live) and that the dossier's review sentences
do. That reading has not been tested by removing the verification step.

The baselines were not always behind. Plain BM25 produced the best list of all six systems on
three requests: "live jazz club", "rooftop bar with a view" and "hidden gem for live music
according to reviewers", where the request's own words appear in the reviews that matter.

### Table of contents or whole city

Reading the table of contents first scored 0.022 higher than scanning every card, with an interval
of -0.013 to +0.057: no measurable difference. It cost a third as much (1.64 against 4.86 cents)
and took about the same time (1,185 against 1,114 ms median), because the extra planning round is
offset by a narrower scan.

On single requests the two modes often differ a lot, in both directions (13 better, 19 level, 8
worse). Whole city found better answers for "seafood restaurant where the wait is not long" (0.93
against 0.62); contents first did for "brunch spot with no reservation needed and no long line"
(0.92 against 0.58). Seeing more places is not always better here, since both modes pass only the
24 best cards on to verification, and a wider scan puts more near-misses in competition for those
places. That explanation is a guess; it was not tested.

### Speed and cost

| | Hybrid + rerank | Contents first | Whole city |
|---|---|---|---|
| Median time to ranked result | 525 ms | 1,185 ms | 1,114 ms |
| 95th percentile | 710 ms | 1,724 ms | 1,873 ms |
| Cost per request | 0.062 cents | 1.64 cents | 4.86 cents |
| Decision input tokens per request | about 6,000 | about 164,000 | about 486,000 |

Contents first is 2.3 times slower and 26 times more expensive than `hybrid+rerank`. Its cost
ranged from 0.84 to 2.54 cents depending on how many sections the table of contents opened.

Preparing the corpus is not where the difference lies. Compiling cards and dossiers took about five
minutes and no model calls; embedding 3,685 place documents for the dense baseline cost about
$0.60 at list price (estimated from document length).

At the Tier 1 limit of 3 million decision tokens a minute, contents first sustains about 18
requests a minute. A vector search has no comparable ceiling.

### Repeatability

The first three requests of each class were run twice within the same hour: once as a pilot, once
in the full run. Grades were cached, so this measures the systems and not the judge. Mean nDCG on
those 12 moved by at most 0.004 for every system. The four baselines returned identical lists both
times. Contents first returned the same five places on 11 of the 12 requests, and in the same order
on 5. Whole city returned the same five on 10, and in the same order on 5. So the decision model's
answers shift a little between runs: enough to reorder close candidates, rarely enough to change
which places are returned. The other 28 requests were run once.

## What the results support

- A pipeline with no embeddings and no vector search can beat a standard hybrid search with a
  decision-model reranker on requests with several constraints, exclusions, or questions about
  what reviewers say, on this corpus.
- A table of contents built from keyword counts is a good enough guide that reading it first loses
  nothing measurable against reading everything.
- The pipeline's results are rarely wrong outright: no grade of 0 in 400 returned places across the
  two modes.

## What they do not support

- **That the vector index is the part to remove.** The comparison changes two things at once: where
  candidates come from, and whether they are verified against review evidence. The gain may come
  mostly from verification. Hybrid candidates followed by the same verification step might do as
  well for a fraction of the cost. That ablation is the most useful thing missing here.
- **That this is cheaper or faster.** It is neither.
- **That it scales.** Cost is linear in cards scanned. 3,685 places fit in one level of contents.
- **That it generalises** to other cities, other languages, or text that is not reviews.

## Threats to validity

In rough order of how much they could change the conclusion.

1. **The judge reads the same compiled evidence our system reads.** It sees the dossier and a few
   keyword-matched excerpts, not the full reviews. A system that picks places because their
   dossier supports the request will tend to be graded well by a judge reading that dossier. A
   place whose merit shows only in raw reviews is under-graded for every system.
2. **One judge, same vendor, no human check.** No second judge model, no human grades, no measure
   of agreement. The judge is lenient: half of all pooled places were graded 3 and three quarters
   were graded 2 or 3.
3. **Pooled grading.** Only places some system returned were graded. Recall is not measured, and
   nDCG is relative to the pool.
4. **The request set.** Forty requests by the system's author, weighted toward what the design is
   for. Five of them were also used as examples while building the system. Without those five the
   result is the same: 0.883 against 0.781, a difference of +0.102 (interval +0.041 to +0.165) over
   35 requests.
5. **Baselines.** The dense baseline embeds one document per place, not every review or passage.
   The fusion weights are untuned. The reranker is the decision model reading cards, not a
   purpose-built reranker and not reading dossiers. No vector database was run, so the "dense"
   latency is an embedding call plus a matrix product.
6. **One run.** See [Repeatability](#repeatability) for the little that is known about variation.
7. **Hand-set thresholds, no ablations.** The opening threshold, batch sizes, shortlist size, fit
   weights and head-to-head weight were set by eye. The contribution of each stage (table of
   contents, lexical rescue, verification, head-to-head) has not been isolated.
8. **One city, one domain.**
9. **Conditions.** One machine, one network, one afternoon's API latency and that day's prices.
10. **Multiple comparisons** are uncorrected.

## What to run next

1. Hybrid candidates into the same verification step, to separate candidate generation from
   verification.
2. A second judge from another vendor and a human-graded sample, with full reviews as evidence.
3. Location, kind of place and named dishes as checked constraints in verification, then the five
   lost requests again.
4. A model-compiled ledger (what a review says about a topic, not just that it mentions it) against
   the keyword ledger.
5. Stage ablations: no lexical rescue, no head-to-head, shortlist of 12 and 48.
6. A second city, and a corpus ten times the size with a two-level table of contents.
7. Stable text first in every prompt, and a check of whether repeated prefixes are discounted.

## Reproducing

```bash
uv sync
cp .env.example .env                         # add a paid-tier GEMINI_API_KEY
uv run python -m askcity.ingest              # needs the Yelp files; see the README
uv run python -m bench.run --per-class 3     # 12 requests
uv run python -m bench.run                   # all 40
uv run python -m bench.export                # writes results/benchmark-<date>.json and .csv
```

The full run spent $2.62 on retrieval calls ($0.03 for `hybrid+rerank`, $0.65 contents first, $1.94
whole city) and $1.77 on the judge. The pilot had already spent $0.43 grading its 12 requests, and
those grades were reused, so grading all 679 pairs cost about $2.20. Raw runs, including which places each system returned and the
judge's reasons, are written to `bench/runs/`. That folder holds Yelp content and is not in the
repository; the published results keep the requests, grades, timings and costs.

Grades will not reproduce exactly: the judge and the decision model are hosted models and both can
change.

## Every request

nDCG@5 per request. BM25, dense and hybrid are in the CSV.

| Class | Request | Hybrid + rerank | Contents first | Whole city |
|---|---|---|---|---|
| single | live jazz club | 0.92 | 0.92 | 0.93 |
| single | craft cocktail bar | 1.00 | 1.00 | 1.00 |
| single | best po-boys | 0.92 | 1.00 | 1.00 |
| single | vegan restaurant | 0.92 | 0.90 | 0.93 |
| single | rooftop bar with a view | 0.93 | 0.84 | 0.84 |
| single | oyster happy hour | 0.89 | 1.00 | 1.00 |
| single | late night food after midnight | 1.00 | 1.00 | 1.00 |
| single | kid friendly brunch | 0.82 | 1.00 | 1.00 |
| single | coffee shop that is good to work from | 0.92 | 1.00 | 0.85 |
| single | crawfish boil | 1.00 | 1.00 | 1.00 |
| multi | date night, she loves jazz, we want great cocktails † | 0.68 | 1.00 | 1.00 |
| multi | quiet courtyard brunch for eight with vegan options † | 0.91 | 0.90 | 0.66 |
| multi | dive bar with live brass bands and cheap beer † | 0.93 | 1.00 | 1.00 |
| multi | upscale Creole dinner for an anniversary with excellent service and a great wine list | 0.93 | 1.00 | 0.93 |
| multi | family friendly seafood restaurant with outdoor seating in Metairie | 0.60 | 0.87 | 0.74 |
| multi | brunch with bottomless mimosas and a patio where a big group can be loud | 0.63 | 0.90 | 0.92 |
| multi | coffee shop with great pastries, quiet enough to read, in Uptown | 0.55 | 0.84 | 0.88 |
| multi | happy hour with cheap oysters and good cocktails in the Warehouse District | 0.81 | 0.47 | 0.71 |
| multi | romantic dinner in a courtyard with live piano | 0.35 | 0.77 | 0.72 |
| multi | gluten-free friendly Italian for a quiet date | 0.71 | 0.71 | 0.78 |
| negation | best beignets that are not Cafe du Monde † | 1.00 | 1.00 | 1.00 |
| negation | live music bar that is not loud or crowded | 0.72 | 0.92 | 0.92 |
| negation | seafood restaurant where the wait is not long | 0.49 | 0.62 | 0.93 |
| negation | French Quarter restaurant that does not feel touristy | 0.87 | 0.60 | 0.54 |
| negation | cocktail bar without a pretentious attitude | 0.85 | 1.00 | 1.00 |
| negation | brunch spot with no reservation needed and no long line | 0.34 | 0.92 | 0.58 |
| negation | jazz club with no cover charge | 0.67 | 0.88 | 1.00 |
| negation | late night food that is not fast food or pizza | 0.93 | 1.00 | 1.00 |
| negation | cheap late-night po-boys near the French Quarter, not touristy † | 0.82 | 1.00 | 1.00 |
| negation | late night cocktails and dancing, not on Bourbon Street | 0.84 | 0.93 | 0.82 |
| evidence | the place locals most consistently recommend for gumbo | 0.87 | 0.92 | 1.00 |
| evidence | bar where reviewers keep praising the bartenders | 0.50 | 0.93 | 0.71 |
| evidence | restaurant most praised for its bread pudding | 0.70 | 0.54 | 0.55 |
| evidence | where people celebrate birthdays with large groups | 0.90 | 0.93 | 0.81 |
| evidence | hidden gem for live music according to reviewers | 0.48 | 0.81 | 0.72 |
| evidence | restaurant with consistently excellent service even when it is busy | 0.93 | 0.80 | 0.85 |
| evidence | place reviewers say has the best courtyard | 0.74 | 0.98 | 0.83 |
| evidence | music venue people say is worth the cover charge | 0.82 | 1.00 | 1.00 |
| evidence | where reviewers complain about the wait but say the food is worth it | 0.88 | 1.00 | 1.00 |
| evidence | most recommended first meal for a first-time visitor | 0.93 | 0.93 | 0.79 |

† also used as an example while building the system.

## Related reading

These informed the design. None of their experiments was repeated here, and the descriptions say
only what each is about.

- Google, [Gemini Decisions API](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api)
  and its [developer documentation](https://aistudio.google.com/docs/decisions-api): the decision
  model used here.
- [Retriever-Free Retrieval: Navigating Documents with Decision Models](https://arxiv.org/abs/2610.35868)
  (DecisionRAG): navigating documents with a decision model instead of a retriever.
- [Scan or Index?](https://arxiv.org/abs/2610.28957): the cost and coverage case against scanning.
  Worth reading as the counter-argument to this project.
- [A study of decision models as rerankers](https://arxiv.org/abs/2611.35121).
- [SID-2 technical report](https://www.sid.ai/research/sid-2-technical-report).
- Open-weight decision models: [Baseten's documentation](https://docs.baseten.co/inference/model-apis/decision-models)
  and [bison-1](https://huggingface.co/baselabs/bison-1).
- [Yelp Dataset Terms of Use](https://s3-media0.fl.yelpcdn.com/assets/srv0/engineering_pages/f64cb2d3efcc/assets/vendor/Dataset_User_Agreement.pdf).
