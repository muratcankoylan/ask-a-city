# Research notes

**Question.** Can a system that only reads (a table of contents, then short cards, then review
evidence, with a decision model answering yes or no at each step) find the right places in a city's
reviews as well as a retrieval stack built on embeddings, a vector search and a reranker?

**Short answer.** On one city and 40 hand-written requests it scored higher than a hybrid search
with a decision-model reranker, by a clear margin (nDCG@5 0.895 against 0.787). An ablation run
alongside shows where that margin comes from, and it is not from dropping the vector index. The
whole gain comes from the last step, verifying candidates against review evidence. Handing that
same step the top 48 results of a vector plus keyword search scored the same (0.901 against 0.895)
at 38% of the cost and about 170 ms sooner. Without verification, the table of contents did no
better than the reranked hybrid search (0.774 against 0.787).

The benchmark has weaknesses that matter, set out under
[Threats to validity](#threats-to-validity). Read this as a first measurement, not a settled
result.

Everything here was run on 11 December 2026. The numbers come from one run of all eight systems on
all 40 requests. It replaces an earlier run of six systems made the same day, which is used only
under [Repeatability](#repeatability). The system is described in
[ARCHITECTURE.md](ARCHITECTURE.md). Per-request numbers are in
[`results/benchmark-2026-12-11.csv`](../results/benchmark-2026-12-11.csv) and
[`.json`](../results/benchmark-2026-12-11.json).

## The claim being tested

The project started from a claim: *vector databases and rerankers are mostly done; what you need
is progressive disclosure, a cache-friendly Markdown structure, decision models and fast language
models.* Taken apart:

| Part of the claim | Tested here | What this run shows |
|---|---|---|
| Retrieval quality does not need a vector index | Yes, one corpus, one decision model | The reading pipeline, with no index, scored 0.895. The same verification fed by a hybrid search scored 0.901. No measurable difference: -0.006, interval -0.049 to +0.037. With the smaller clef-flash it did not hold: -0.087, interval -0.147 to -0.030 |
| Removing the vector index is what improves quality | Yes, by ablation | No. With verification taken away, the table-of-contents route scored 0.774 against 0.787 for the reranked hybrid search. The gain is verification: +0.117 (interval +0.085 to +0.152) averaged over both ways of finding candidates |
| It does not need a reranker | Partly | No separate reranking model is used, but scanning cards with a decision model is reranking by another name, and verification is a second, heavier pass of the same kind |
| Progressive disclosure is enough | Partly | Reading the table of contents first matched reading every card, at a third of the cost. But the level that earns the gain is the last one, the dossier. The levels above it can be replaced by a hybrid search with no measured loss |
| It is fast | Partly | About 1.1 s to a ranked result with evidence. Hybrid candidates with the same verification take about 0.9 s, the reranked baseline about 0.55 s. The written answer adds about 5 s |
| It is cheap | No | 1.64 cents a request, against 0.63 cents for hybrid candidates with the same verification and 0.06 cents for the reranked baseline |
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
| `hybrid+verify` | The same top 48 from `hybrid`, handed to our query path as its candidates. Their cards are scanned 16 per call with the same question, then the path runs as usual: shortlist, verification against the dossier, head-to-head, final score. The table of contents is never read |
| `ours-scan-only` ("scan only") | Contents first, stopped when the scan ends. The places the table of contents led to are ranked by scan probability. No topics call, no verification, no head-to-head |
| `ours-pruned` ("contents first") | The full query path, opening only the sections the table of contents points to |
| `ours-full` ("whole city") | The same, scanning the cards of all 3,685 places |

The reranking baseline uses the same decision model, the same cards and the same question as our
scan step. It differs from contents first in two ways at once: its candidates come from a hybrid
search instead of the table of contents, and it stops after the card scan, with no verification
against the dossier and no head-to-head. `hybrid+verify` and `ours-scan-only` each change one of
those two things, so the four systems form a two-by-two:

| | Ranked by the card scan | Then verified against the dossier |
|---|---|---|
| **Candidates from the hybrid search** | `hybrid+rerank` | `hybrid+verify` |
| **Candidates from the table of contents** | `ours-scan-only` | `ours-pruned` |

"Verified" here means everything the query path does after the scan: the topics call, a shortlist
of the 24 best cards plus up to four lexical rescues, one verification call per shortlisted place,
the head-to-head and the final score. The ablation removes or adds that whole block, not its parts.

The two candidate sources differ in size as well as in kind. The hybrid search hands over 48
places. The table of contents hands over several hundred: the 14 saved interactive runs scanned 297
to 1,426 places, median 544. The benchmark did not record the count.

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

For each request, the five results of all eight systems are pooled, giving 11 to 34 distinct places
(mean 19.1; 762 request-place pairs in all). `gemini-4-hydrogen` grades each place 0 to 3:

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
- **Two grading sessions.** 672 of the 762 pairs had been graded during the earlier runs of the
  day. The other 90 were graded in this run, in calls that held only newly returned places. Of
  those, 52 were returned only by scan only and 27 only by `hybrid+verify`.

## Measures

- **nDCG@5.** Gain 2^grade - 1, logarithmic position discount, normalised by the best possible
  ordering of that request's pool. Because the ideal comes from the pool, a good place that no
  system returned is invisible to this measure.
- **P@5.** Share of the five results graded 2 or 3.
- **Top-1.** Mean grade of the first result, and how often it is a 3.
- **Latency.** Time until the final ranked list exists. For our systems that includes the evidence
  and scores; it excludes the written answer. For `hybrid+verify` the clock starts before the
  hybrid search and runs through verification. Waiting for the rate limit is not counted.
- **Cost.** Model spend per request at list prices on the day: $0.10 per million input tokens for
  decisions, $0.20 per million for embeddings.

**Statistics.** Differences are means of per-request nDCG differences over the same 40 requests.
Intervals are percentile bootstrap, 10,000 resamples of requests, fixed seed. The sign test counts
a request as better or worse only when nDCG differs by more than 0.02, and is two-sided. The three
ablation contrasts (verification, candidates, interaction) are weighted sums of per-request nDCG
over the four systems of the two-by-two, with the same bootstrap. Thirteen paired comparisons and
three contrasts are reported and none is corrected for multiple testing.
`uv run python -m bench.export` recomputes all of it from a raw run.

## Results

### Overall

| System | nDCG@5 | P@5 | Top-1 grade | Top-1 is a 3 | Median ms | 95th pct ms | Cents per request |
|---|---|---|---|---|---|---|---|
| BM25 | 0.603 | 0.675 | 1.975 | 47.5% | 94 | 145 | 0 |
| Dense | 0.627 | 0.735 | 2.250 | 50% | 266 | 434 | under 0.001 |
| Hybrid | 0.630 | 0.695 | 2.125 | 52.5% | 236 | 444 | under 0.001 |
| Hybrid + rerank | 0.787 | 0.875 | 2.650 | 72.5% | 549 | 713 | 0.062 |
| Hybrid + verify | **0.901** | 0.970 | 2.850 | 85% | 900 | 1,301 | 0.628 |
| Scan only | 0.774 | 0.885 | 2.500 | 70% | 724 | 1,433 | 1.043 |
| Contents first | 0.895 | 0.960 | 2.825 | 82.5% | 1,070 | 2,056 | 1.636 |
| Whole city | 0.880 | 0.940 | 2.825 | 85% | 1,101 | 1,774 | 4.860 |

Contents first had the best or joint-best list of the eight systems on 25 of the 40 requests,
`hybrid+verify` on 22, whole city on 20, scan only on 9, `hybrid+rerank` on 8 and `bm25` on 7.

Contents first and whole city never returned a place graded 0. `hybrid+verify` did on 1 request,
`hybrid+rerank` and scan only on 2 each, `dense` on 9, `hybrid` on 10 and `bm25` on 12. Contents
first gave the best ordering its pool allowed (nDCG of 1) on 17 of 40 requests and `hybrid+verify`
on 19; `hybrid+rerank` on 4. All five results were graded 2 or better on 34 requests for contents
first and on 34 for `hybrid+verify`; for `hybrid+rerank`, 22.

### By class

Mean nDCG@5, ten requests per class.

| Class | BM25 | Dense | Hybrid | Hybrid + rerank | Hybrid + verify | Scan only | Contents first | Whole city |
|---|---|---|---|---|---|---|---|---|
| single | 0.888 | 0.836 | 0.917 | 0.930 | 0.977 | 0.929 | 0.976 | 0.967 |
| multi | 0.509 | 0.611 | 0.581 | 0.695 | 0.882 | 0.739 | 0.836 | 0.846 |
| negation | 0.266 | 0.446 | 0.336 | 0.754 | 0.872 | 0.688 | 0.895 | 0.886 |
| evidence | 0.747 | 0.614 | 0.687 | 0.769 | 0.871 | 0.739 | 0.872 | 0.821 |

The gap between the verified systems and the rest is small where one keyword would do (single) and
large where the request has several parts, an exclusion, or asks what reviewers say. BM25 on
negation is the clearest case: a search for "not touristy" finds the reviews that say "touristy".

### Paired comparisons

| Comparison | Mean difference | 95% interval | Better / level / worse | Sign test p |
|---|---|---|---|---|
| Contents first minus BM25 | +0.292 | +0.202 to +0.385 | 31 / 6 / 3 | under 0.001 |
| Contents first minus Dense | +0.268 | +0.201 to +0.335 | 36 / 3 / 1 | under 0.001 |
| Contents first minus Hybrid | +0.264 | +0.186 to +0.345 | 32 / 5 / 3 | under 0.001 |
| Contents first minus Hybrid + rerank | +0.108 | +0.058 to +0.160 | 27 / 8 / 5 | under 0.001 |
| Whole city minus BM25 | +0.277 | +0.187 to +0.369 | 30 / 5 / 5 | under 0.001 |
| Whole city minus Dense | +0.253 | +0.193 to +0.314 | 34 / 3 / 3 | under 0.001 |
| Whole city minus Hybrid | +0.250 | +0.170 to +0.334 | 29 / 6 / 5 | under 0.001 |
| Whole city minus Hybrid + rerank | +0.093 | +0.040 to +0.143 | 25 / 7 / 8 | 0.005 |
| Contents first minus Whole city | +0.015 | -0.024 to +0.052 | 11 / 22 / 7 | 0.48 |
| Contents first minus Hybrid + verify | -0.006 | -0.049 to +0.037 | 9 / 20 / 11 | 0.82 |
| Scan only minus Hybrid + rerank | -0.013 | -0.062 to +0.036 | 17 / 5 / 18 | 1.0 |
| Contents first minus Scan only | +0.121 | +0.080 to +0.163 | 26 / 9 / 5 | under 0.001 |
| Hybrid + verify minus Hybrid + rerank | +0.113 | +0.070 to +0.159 | 27 / 7 / 6 | under 0.001 |

The last four rows are the ablation, taken up in the next section.

Against `hybrid+rerank`, by class (ten requests each, so the intervals are wide):

| Class | Contents first minus hybrid + rerank | 95% interval | Better / level / worse |
|---|---|---|---|
| single | +0.046 | +0.002 to +0.091 | 5 / 4 / 1 |
| multi | +0.141 | +0.010 to +0.259 | 7 / 2 / 1 |
| negation | +0.141 | +0.049 to +0.257 | 8 / 1 / 1 |
| evidence | +0.103 | -0.002 to +0.209 | 7 / 1 / 2 |

Only the pooled comparison is solid. With ten requests a class the intervals are wide and their
ends sit close to zero: in this run they exclude it for single, multi and negation and just cross
it for evidence, while in the earlier run of the day they crossed it for single and multi.

### Where the gain comes from

Contents first differs from `hybrid+rerank` in two ways: how candidates are found, and whether
they are verified. The two-by-two separates them. Mean nDCG@5 over the 40 requests:

| | Ranked by the card scan | Then verified | Effect of verifying |
|---|---|---|---|
| **Candidates from the hybrid search** | 0.787 | 0.901 | +0.113 (+0.070 to +0.159) |
| **Candidates from the table of contents** | 0.774 | 0.895 | +0.121 (+0.080 to +0.163) |
| **Effect of the table of contents** | -0.013 (-0.062 to +0.036) | -0.006 (-0.049 to +0.037) | |

Averaged over the other factor:

| Contrast | Mean | 95% interval |
|---|---|---|
| Verification: the two verified systems minus the two that are not | +0.117 | +0.085 to +0.152 |
| Candidates: the two table-of-contents systems minus the two hybrid ones | -0.010 | -0.048 to +0.029 |
| Interaction: does verifying help more after the table of contents? | +0.008 | -0.043 to +0.060 |

What each cell cost:

| | nDCG@5 | Median ms | Cents per request |
|---|---|---|---|
| Hybrid + rerank | 0.787 | 549 | 0.062 |
| Hybrid + verify | 0.901 | 900 | 0.628 |
| Scan only | 0.774 | 724 | 1.043 |
| Contents first | 0.895 | 1,070 | 1.636 |

**The gain is verification.** Verifying added about 0.12 whichever way the candidates were found:
better on 26 or 27 requests of 40, worse on 5 or 6. The whole gap between contents first and
`hybrid+rerank` (+0.108) is accounted for by it.

**Where the candidates came from made no measurable difference.** With verification on both sides,
contents first scored 0.006 below `hybrid+verify`; with it on neither, scan only scored 0.013 below
`hybrid+rerank`. Both intervals straddle zero. They rule out a difference much beyond 0.05 in
either direction and cannot rule out a smaller one.

**So the cheapest route measured to this quality keeps the vector index.** `hybrid+verify` matched
contents first at 38% of its cost (0.628 against 1.636 cents) and 84% of its time (900 against
1,070 ms median; contents first was the slower of the two on 34 of 40 requests).

**Scanning more cards did not help on its own.** Scan only ranks several hundred places by their
cards where `hybrid+rerank` ranks 48, and scored no higher at 17 times the cost.

By class, ten requests each:

| Class | Verifying, hybrid candidates | Verifying, table-of-contents candidates | Table of contents, both verified | Table of contents, neither verified |
|---|---|---|---|---|
| single | +0.047 (+0.002 to +0.093) | +0.047 (+0.015 to +0.083) | -0.001 (-0.025 to +0.022) | -0.001 (-0.049 to +0.045) |
| multi | +0.187 (+0.099 to +0.278) | +0.097 (+0.014 to +0.177) | -0.046 (-0.149 to +0.027) | +0.044 (-0.088 to +0.178) |
| negation | +0.118 (+0.036 to +0.205) | +0.207 (+0.116 to +0.292) | +0.023 (-0.085 to +0.136) | -0.066 (-0.158 to +0.032) |
| evidence | +0.102 (+0.001 to +0.204) | +0.134 (+0.058 to +0.208) | +0.001 (-0.087 to +0.094) | -0.031 (-0.108 to +0.044) |

Verifying helped in every class with either source of candidates. The table of contents shows no
consistent sign in any class.

**The average hides large swings on single requests.** With both verified, the candidate source
left 20 requests level, helped on 9 and hurt on 11. The two routes often return different places:
they shared 132 of 200 results and returned the same five on 5 requests.

- The hybrid top 48 held 155 of the 200 places contents first returned: 45 of 50 on single
  requests, 47 of 50 on multi, 31 of 50 on negation, 32 of 50 on evidence. It held 323 of the 377
  pooled places graded 3.
- Where contents first won most, the hybrid search had missed what it found. On "brunch spot with
  no reservation needed and no long line" (0.92 against 0.49) none of contents first's five places
  was among the 48; on "bar where reviewers keep praising the bartenders" (0.93 against 0.71), one
  was.
- Where `hybrid+verify` won most, the reverse held. On "happy hour with cheap oysters and good
  cocktails in the Warehouse District" (0.88 against 0.42) and "seafood restaurant where the wait
  is not long" (0.92 against 0.62), three of its five places were not among contents first's five.
  Whether the table of contents never opened their sections or the scan passed them over was not
  recorded.
- On the 11 requests where the 48 held fewer than five places graded 3, both verified systems
  scored lower and about the same: 0.763 contents first, 0.778 `hybrid+verify`. On the other 29:
  0.945 and 0.947.

These swings cancel in the mean. Half of all pooled places were graded 3, so there are usually
more good places than five, and two routes can return different ones and score alike.

**Limits of this ablation.**

- Verification is the step that reads the dossier, and the judge reads the same dossier. Of all
  the numbers here, the verification effect is the one most exposed to that overlap (the first
  threat below). The candidate comparison is less exposed, because both sides of it are verified
  the same way.
- "Verification" is a block: topics call, shortlist with lexical rescues, verification calls,
  head-to-head. Which part does the work was not isolated.
- `hybrid+verify` still uses the keyword index inside the query path, for the lexical rescues and
  for the review sentences shown to the verifier. So does contents first.
- The hybrid candidates were fixed at 48 because the reranking baseline used 48. Other sizes were
  not tried. Nor was the union of both candidate sources.
- `hybrid+verify` and scan only were run once. The two older systems in the two-by-two were run
  twice; see [Repeatability](#repeatability).
- `hybrid+verify`'s clock runs the hybrid search and then the query path one after the other. The
  topics call could start alongside the search; that was not tried, so its time may be overstated.

### Where it lost

Contents first scored below `hybrid+rerank` on five requests.

| Request | Contents first | Hybrid + rerank | What happened |
|---|---|---|---|
| happy hour with cheap oysters and good cocktails in the Warehouse District | 0.42 | 0.72 | Three of its five carried the label of the neighbouring Central Business District. They matched every part of the request except where. (Area labels here are nearest-centre approximations, so some of this may be the labelling) |
| restaurant most praised for its bread pudding | 0.50 | 0.64 | Four of five were graded 2: praised, but by one or two reviewers. The baseline found places with repeated praise |
| restaurant with consistently excellent service even when it is busy | 0.80 | 0.93 | Twelve places in the pool earned a 3. With that many good answers, order among them is mostly chance |
| French Quarter restaurant that does not feel touristy | 0.77 | 0.87 | Its five included a deli and convenience store and a cocktail bar: strong evidence of a local feel, but not restaurants |
| rooftop bar with a view | 0.84 | 0.93 | It returned a rooftop bar and, separately, the hotel that houses it |

These are the same five requests it lost in the earlier run. Three of them share a cause (the
district, the bread pudding, the kind of place). Verification scores a place against topics, and
there are 18 of them. Where a place is, what kind of place it is, and one particular dish are not
topics. Those parts of a request are checked only by the single `overall` question and by the card
scan, while 55% of the fit score comes from topic scores that cannot see them. The reranking
baseline reads only the card, where area and category are the first things written, and kept to
them better.

`hybrid+verify` runs the same verification. On these five requests it scored 0.88, 0.62, 1.00,
0.79 and 0.84. It was well ahead of contents first on the district request, where three of its
five were in the named district, and level with it on the French Quarter and rooftop requests,
where it returned the same cocktail bar and the same hotel. So the weakness belongs to
verification, and different candidates only sometimes hide it.

The bread pudding request also shows what the topic ledger cannot do. "Most praised" needs a count
of reviews praising that dish. The ledger counts reviews mentioning food.

### Where it won most

The five requests where contents first beat `hybrid+rerank` by most, with the other two cells of
the two-by-two:

| Request | Hybrid + rerank | Hybrid + verify | Scan only | Contents first |
|---|---|---|---|---|
| brunch spot with no reservation needed and no long line | 0.34 | 0.49 | 0.55 | 0.92 |
| romantic dinner in a courtyard with live piano | 0.35 | 0.77 | 0.63 | 0.77 |
| bar where reviewers keep praising the bartenders | 0.50 | 0.71 | 0.70 | 0.93 |
| date night, she loves jazz, we want great cocktails | 0.68 | 1.00 | 1.00 | 1.00 |
| coffee shop with great pastries, quiet enough to read, in Uptown | 0.55 | 0.75 | 0.58 | 0.84 |

The earlier reading of these was that they turn on a detail a one-line card does not carry
(whether there is a line, who the praise is for, whether the piano is live) and that the dossier's
review sentences do. The ablation supports that for some and not for others. On the piano and
coffee shop requests, verifying the hybrid candidates recovers all or most of the gap. On the
brunch and bartenders requests it does not: neither step alone gets there, and contents first
needed both its own candidates and verification. On the date-night request either change alone
was enough.

The baselines were not always behind. Plain BM25 produced the best list of all eight systems on
two requests, "rooftop bar with a view" and "hidden gem for live music according to reviewers",
and tied for best on five more, where the request's own words appear in the reviews that matter.

### Table of contents or whole city

Reading the table of contents first scored 0.015 higher than scanning every card, with an interval
of -0.024 to +0.052: no measurable difference. It cost a third as much (1.64 against 4.86 cents)
and took about the same time (1,070 against 1,101 ms median), because the extra planning round is
offset by a narrower scan.

On single requests the two modes often differ a lot, in both directions (11 better, 22 level, 7
worse). Whole city found better answers for "seafood restaurant where the wait is not long" (0.93
against 0.62); contents first did for "brunch spot with no reservation needed and no long line"
(0.92 against 0.66). Seeing more places is not always better here, since both modes pass only the
24 best cards on to verification, and a wider scan puts more near-misses in competition for those
places. The ablation is consistent with that (scan only, which ranks many more cards than
`hybrid+rerank`, did no better), but it does not test it directly.

### Speed and cost

| | Hybrid + rerank | Hybrid + verify | Scan only | Contents first | Whole city |
|---|---|---|---|---|---|
| Median time to ranked result | 549 ms | 900 ms | 724 ms | 1,070 ms | 1,101 ms |
| 95th percentile | 713 ms | 1,301 ms | 1,433 ms | 2,056 ms | 1,774 ms |
| Cost per request | 0.062 cents | 0.628 cents | 1.043 cents | 1.636 cents | 4.860 cents |
| Decision input tokens per request | about 6,200 | about 62,800 | about 104,300 | about 163,600 | about 486,000 |

Contents first is 1.9 times slower and 26 times more expensive than `hybrid+rerank`. Its cost
ranged from 0.84 to 2.54 cents depending on how many sections the table of contents opened.
`hybrid+verify` is 1.6 times slower and 10 times more expensive than `hybrid+rerank`, and 2.6
times cheaper than contents first; its cost ranged from 0.32 to 0.85 cents.

Verification is the larger part of what `hybrid+verify` spends: its card scan is the reranker's
(about 6,200 tokens) and the rest, about 57,000 tokens, is the topics call, verification and the
head-to-head. The same block costs contents first about 59,000 tokens, the difference between it
and scan only. Of `hybrid+verify`'s 900 ms, the hybrid search takes a median of 236 ms.

Preparing the corpus is not where the difference lies. Compiling cards and dossiers took about five
minutes and no model calls; embedding 3,685 place documents for the dense baseline cost about
$0.60 at list price (estimated from document length).

At the Tier 1 limit of 3 million decision tokens a minute, contents first sustains about 18
requests a minute and `hybrid+verify` about 48. A vector search has no comparable ceiling.

### Repeatability

The six original systems were run twice on all 40 requests, an hour apart: in the earlier run of
the day and in the run reported here. Grades were cached, so this measures the systems and not the
judge.

| | Same five places | Same five, same order | Places shared, of 200 |
|---|---|---|---|
| BM25, dense, hybrid, hybrid + rerank | 40 of 40 | 40 of 40 | 200 |
| Contents first | 31 of 40 | 16 of 40 | 191 |
| Whole city | 25 of 40 | 18 of 40 | 185 |

The four baselines, the reranker included, returned identical lists. Our two modes did not: the
decision model's answers shift a little between runs, enough to reorder close candidates and, on
about a quarter of requests for contents first, to change one of the five.

Scored against one pool (both runs together), contents first's mean nDCG was 0.891 in the earlier
run and 0.895 in this one; whole city's was 0.869 and 0.880. Per request, nDCG changed by 0.011 on
average for contents first and 0.013 for whole city, by more than 0.02 on four requests each, and
by 0.17 and 0.15 at most. The difference between contents first and `hybrid+rerank` was +0.104 in
the earlier run and +0.108 in this one. Decision cost per request was the same to three decimal
places both times.

Latency moved more. Contents first's median went from 1,185 to 1,070 ms and its 95th percentile
from 1,724 to 2,056 ms.

The earlier run was published with slightly different numbers for the unchanged baselines (0.792
for `hybrid+rerank`, against 0.787 here). Their lists are identical; adding two systems enlarged
each request's pool, which raises the ideal ordering that nDCG is normalised by.

`hybrid+verify` and scan only were run once.

### A second decision model

On 13 December 2026 four systems were run again with
[clef-flash](https://huggingface.co/Cloudflare/clef-flash), Cloudflare's open decision model with 9
billion parameters (Apache-2.0), loaded from its published weights and served from Modal by
`deploy/modal_clef.py`. Nothing else changed: same corpus, requests, prompts, constants and judge.
The run is in `results/benchmark-2026-12-13-clef-flash.json`. The whole-city mode was left out.

Each run's nDCG is normalised by its own pool, and this run's pool is smaller (13.2 places a
request against 19.05), which flatters it. `bench/compare.py` scores both runs against the union of
their pools, 25.1 places a request, in `results/comparison-2026-12-13.json`:

| System | Gemini Decision 1 | clef-flash | Difference (95% interval) | Better / level / worse |
|---|---|---|---|---|
| `hybrid+rerank` | 0.775 | 0.678 | -0.097 (-0.145 to -0.052) | 6 / 12 / 22 |
| `hybrid+verify` | 0.888 | 0.842 | -0.046 (-0.087 to -0.005) | 8 / 12 / 20 |
| `ours-scan-only` | 0.765 | 0.609 | -0.156 (-0.228 to -0.088) | 8 / 3 / 29 |
| `ours-pruned` | 0.883 | 0.759 | -0.124 (-0.183 to -0.063) | 7 / 6 / 27 |

Within the clef-flash run, on its own pool:

- Verification is worth +0.163 nDCG@5 (interval +0.108 to +0.218), more than with the larger model.
- The source of candidates now matters: -0.079 for the table of contents against the hybrid search
  (interval -0.132 to -0.032). Contents first is 0.087 below `hybrid+verify` (interval -0.147 to
  -0.030; better on 8 requests, level on 11, worse on 21).
- `hybrid+verify` with clef-flash (0.842) is still above `hybrid+rerank` with Gemini Decision 1
  (0.775) on the shared pool.

The reading: choosing sections and scanning cards asks more of the decision model than checking a
dossier does, and the smaller model is weaker at it. The claim that a vector index is optional held
for one decision model and failed for a smaller one.

Speed and cost of hosting it. Decision tokens per request were 8,300 for `hybrid+rerank`, 72,700
for `hybrid+verify`, 108,900 for scan only and 175,500 for contents first (clef-flash's tokenizer;
the prompts are the same). A single L40S, measured on four requests, read about 4,400 tokens a
second, and an H100 about 6,900. At Modal's price of $1.99 an hour for an L40S that is about $0.126
per million tokens on a GPU that is never idle: 0.9 cents a request for `hybrid+verify` and 2.2
cents for contents first, both above what Gemini Decision 1 costs through its API. The full run
used up to four L40S for 35 minutes, at most $4.60 of GPU time, and $0.89 of judging. Median time
per request on those four GPUs was 9.7 seconds for `hybrid+verify` and 21.0 seconds for contents
first, because a request's hundred or so calls queue for the same few GPUs. The cost column in the
results file prices the tokens at Cloudflare's list price for the hosted model, $0.038 per million
(0.28 and 0.67 cents a request). That service was not called, and neither was its speed measured.

Limits of this comparison: one run; grades for the places only this run returned were added to the
cache by the same judge on a later day; the serving code batches requests, and batch composition
changes the numbers slightly, so two passes over the same four requests gave 0.90 and 0.96 for
contents first; and no prompt or threshold was adjusted for the new model, though all were set with
Gemini Decision 1.

## What the results support

- Verifying candidates against review evidence with a decision model improved nDCG@5 by about 0.12
  on this corpus, whether the candidates came from the table of contents (+0.121, interval +0.080
  to +0.163) or from a hybrid search (+0.113, +0.070 to +0.159), and in each of the four classes.
- A pipeline with no embeddings and no vector search can match one that has them, given that
  verification: 0.895 against 0.901.
- It can beat a standard hybrid search with a decision-model reranker, which does not verify,
  on requests with several constraints, exclusions, or questions about what reviewers say.
- A table of contents built from keyword counts is a good enough guide that reading it first loses
  nothing measurable against reading everything.
- Verified results are rarely wrong outright: no grade of 0 in 400 returned places across contents
  first and whole city, and one in 200 for `hybrid+verify`.

## What they do not support

- **That the vector index is the part to remove.** This was the open question in the first
  version of these notes, and the ablation answers it. With verification held fixed, replacing the
  table of contents with a hybrid search changed nDCG by 0.006 in the hybrid search's favour (not
  a measurable difference), cut cost by 62% and cut median time by 16%. With verification removed,
  the table of contents did no better than the reranked hybrid search at 17 times the cost. On
  this corpus the index is neither needed for quality nor the thing holding quality back.
- **That the verification effect would survive another judge.** The judge reads the dossier that
  verification reads. See the first threat below.
- **That the two candidate sources are interchangeable request by request.** They are level on
  average and differ by more than 0.02 on half the requests.
- **That this is cheaper or faster** than the reranked baseline. It is neither, with either source
  of candidates.
- **That it scales.** Cost is linear in cards scanned for contents first, and 3,685 places fit in
  one level of contents. How 48 hybrid candidates would hold up in a much larger corpus was not
  measured either.
- **That it generalises** to other cities, other languages, or text that is not reviews.

## Threats to validity

In rough order of how much they could change the conclusion.

1. **The judge reads the same compiled evidence our system reads.** It sees the dossier and a few
   keyword-matched excerpts, not the full reviews. A system that picks places because their
   dossier supports the request will tend to be graded well by a judge reading that dossier. A
   place whose merit shows only in raw reviews is under-graded for every system. This bears most on
   the ablation's main finding: the two verified systems are the two that choose by the dossier,
   so some of the +0.117 may be agreement between verifier and judge. It bears less on the
   candidate comparison, where both sides are verified alike.
2. **One judge, same vendor, no human check.** No second judge model, no human grades, no measure
   of agreement. The judge is lenient: half of all pooled places were graded 3 and three quarters
   were graded 2 or 3.
3. **Pooled grading.** Only places some system returned were graded. Recall is not measured, and
   nDCG is relative to the pool.
4. **The request set.** Forty requests by the system's author, weighted toward what the design is
   for. Five of them were also used as examples while building the system. Without those five the
   results are the same: over 35 requests, contents first 0.883, `hybrid+verify` 0.890,
   `hybrid+rerank` 0.776; contents first minus `hybrid+rerank` +0.107 (interval +0.052 to +0.165)
   and contents first minus `hybrid+verify` -0.007 (-0.058 to +0.043).
5. **Baselines.** The dense baseline embeds one document per place, not every review or passage.
   The fusion weights are untuned. The reranker is the decision model reading cards, not a
   purpose-built reranker and not reading dossiers. No vector database was run, so the "dense"
   latency is an embedding call plus a matrix product. The number of hybrid candidates, 48, was
   never varied.
6. **Grading in two sessions.** The 90 pairs first returned in this run were graded later than the
   rest and in calls of their own, mostly places from the two ablation systems. The judge was
   still not told the system. There is no sign it graded them more generously: the 29 newly graded
   places `hybrid+verify` returned averaged 2.69, against 2.74 for its 171 graded earlier.
7. **One run of the ablation systems, two of the rest.** See [Repeatability](#repeatability).
8. **Hand-set thresholds, one ablation.** The opening threshold, batch sizes, shortlist size, fit
   weights and head-to-head weight were set by eye. The ablation isolates verification as a block
   and the source of candidates. The parts inside that block (lexical rescue, verification calls,
   head-to-head) have not been isolated.
9. **One city, one domain.**
10. **Conditions.** One machine, one network, one night's API latency and that day's prices.
11. **Multiple comparisons** are uncorrected.

## What to run next

1. A second judge from another vendor and a human-graded sample, with full reviews as evidence.
   This is now the most useful missing piece, because the main finding rests on the step the
   judge is closest to.
2. Hybrid candidates at 24, 100 and 200 instead of 48, and the union of hybrid and
   table-of-contents candidates, into the same verification.
3. Verification taken apart: no head-to-head, no lexical rescue, a shortlist of 12 and 48, and
   verifying the top hybrid results directly with no card scan.
4. Location, kind of place and named dishes as checked constraints in verification, then the five
   lost requests again.
5. A model-compiled ledger (what a review says about a topic, not just that it mentions it) against
   the keyword ledger.
6. A second city, and a corpus ten times the size, where the table of contents needs two levels
   and 48 hybrid candidates are a much smaller share of the whole.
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

With another decision model (see `deploy/modal_clef.py` for serving clef-flash, and `.env.example`):

```bash
DECISION_MODEL=clef-flash HEDGE_AFTER_MS=0 REQUEST_TIMEOUT_MS=180000 \
  uv run python -m bench.run --systems hybrid+rerank,hybrid+verify,ours-scan-only,ours-pruned
uv run python -m bench.export                # writes results/benchmark-<date>-clef-flash.json
uv run python -m bench.compare bench/runs/<gemini run>.json bench/runs/<clef run>.json
```

This run spent $3.29 on retrieval calls ($0.02 for `hybrid+rerank`, $0.25 `hybrid+verify`, $0.42
scan only, $0.65 contents first, $1.94 whole city) and $0.38 on the judge for the 90 pairs not
graded before. Grading everything across the day's runs, 769 pairs, cost about $2.58. Raw runs,
including which places each system returned and the judge's reasons, are written to `bench/runs/`.
That folder holds Yelp content and is not in the repository; the published results keep the
requests, grades, timings and costs.

Grades will not reproduce exactly: the judge and the decision model are hosted models and both can
change.

## Every request

nDCG@5 per request. BM25, dense and hybrid are in the CSV.

| Class | Request | Hybrid + rerank | Hybrid + verify | Scan only | Contents first | Whole city |
|---|---|---|---|---|---|---|
| single | live jazz club | 0.92 | 0.93 | 0.88 | 1.00 | 0.92 |
| single | craft cocktail bar | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| single | best po-boys | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| single | vegan restaurant | 0.92 | 1.00 | 0.78 | 0.92 | 0.92 |
| single | rooftop bar with a view | 0.93 | 0.84 | 0.82 | 0.84 | 0.84 |
| single | oyster happy hour | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 |
| single | late night food after midnight | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| single | kid friendly brunch | 0.82 | 1.00 | 0.89 | 1.00 | 1.00 |
| single | coffee shop that is good to work from | 0.92 | 1.00 | 0.93 | 1.00 | 1.00 |
| single | crawfish boil | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| multi | date night, she loves jazz, we want great cocktails † | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 |
| multi | quiet courtyard brunch for eight with vegan options † | 0.91 | 0.89 | 0.66 | 0.90 | 0.66 |
| multi | dive bar with live brass bands and cheap beer † | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 |
| multi | upscale Creole dinner for an anniversary with excellent service and a great wine list | 0.93 | 0.93 | 0.88 | 1.00 | 0.92 |
| multi | family friendly seafood restaurant with outdoor seating in Metairie | 0.54 | 0.79 | 0.91 | 0.79 | 0.79 |
| multi | brunch with bottomless mimosas and a patio where a big group can be loud | 0.63 | 1.00 | 0.74 | 0.92 | 0.93 |
| multi | coffee shop with great pastries, quiet enough to read, in Uptown | 0.55 | 0.75 | 0.58 | 0.84 | 0.88 |
| multi | happy hour with cheap oysters and good cocktails in the Warehouse District | 0.72 | 0.88 | 0.51 | 0.42 | 0.78 |
| multi | romantic dinner in a courtyard with live piano | 0.35 | 0.77 | 0.63 | 0.77 | 0.72 |
| multi | gluten-free friendly Italian for a quiet date | 0.71 | 0.81 | 0.48 | 0.72 | 0.78 |
| negation | best beignets that are not Cafe du Monde † | 1.00 | 1.00 | 0.81 | 1.00 | 1.00 |
| negation | live music bar that is not loud or crowded | 0.72 | 0.78 | 0.83 | 0.92 | 0.92 |
| negation | seafood restaurant where the wait is not long | 0.49 | 0.92 | 0.22 | 0.62 | 0.93 |
| negation | French Quarter restaurant that does not feel touristy | 0.87 | 0.79 | 0.80 | 0.77 | 0.54 |
| negation | cocktail bar without a pretentious attitude | 0.85 | 1.00 | 0.66 | 1.00 | 1.00 |
| negation | brunch spot with no reservation needed and no long line | 0.34 | 0.49 | 0.55 | 0.92 | 0.66 |
| negation | jazz club with no cover charge | 0.67 | 0.93 | 0.55 | 0.81 | 1.00 |
| negation | late night food that is not fast food or pizza | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 |
| negation | cheap late-night po-boys near the French Quarter, not touristy † | 0.82 | 1.00 | 0.84 | 1.00 | 1.00 |
| negation | late night cocktails and dancing, not on Bourbon Street | 0.84 | 0.82 | 0.62 | 0.93 | 0.82 |
| evidence | the place locals most consistently recommend for gumbo | 0.87 | 1.00 | 0.93 | 0.93 | 1.00 |
| evidence | bar where reviewers keep praising the bartenders | 0.50 | 0.71 | 0.70 | 0.93 | 0.71 |
| evidence | restaurant most praised for its bread pudding | 0.64 | 0.62 | 0.54 | 0.50 | 0.51 |
| evidence | where people celebrate birthdays with large groups | 0.90 | 0.68 | 0.78 | 0.93 | 0.81 |
| evidence | hidden gem for live music according to reviewers | 0.48 | 0.93 | 0.43 | 0.73 | 0.72 |
| evidence | restaurant with consistently excellent service even when it is busy | 0.93 | 1.00 | 0.84 | 0.80 | 0.85 |
| evidence | place reviewers say has the best courtyard | 0.74 | 0.85 | 0.74 | 0.98 | 0.83 |
| evidence | music venue people say is worth the cover charge | 0.82 | 1.00 | 0.89 | 1.00 | 1.00 |
| evidence | where reviewers complain about the wait but say the food is worth it | 0.88 | 1.00 | 0.90 | 1.00 | 1.00 |
| evidence | most recommended first meal for a first-time visitor | 0.93 | 0.92 | 0.65 | 0.93 | 0.78 |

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
