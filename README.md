# Ask a city

Ask for a place in plain words and get a ranked answer with the review evidence behind it, in
about a second, with **no embeddings, no vector index and no separate reranker**.

A decision model finds the place by reading, the way a person uses a guidebook: the table of
contents, then the pages worth opening, then the reviews of the best candidates. At each step it
only answers yes or no. Nothing is generated until a language model writes a short answer at the
end.

First city: New Orleans, from the Yelp Open Dataset. 3,685 places, 536,442 reviews.

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the corpus is compiled, every step of the query
  path with its prompts and constants, scoring, latency and cost, the event protocol, the demo.
- [docs/RESEARCH.md](docs/RESEARCH.md): the benchmark. Method, results, an ablation of where the
  gain comes from, where it lost, and what the results do and do not support.
- [results/](results): per-request scores, timings and costs.

## How it works

```
table of contents    82 sections: one kind of place in one part of town, with evidence counts
  place cards        one line each: name, area, categories, price, flags, distinctive review terms
    review dossier   Markdown, one section per topic: "## Live music - 241 of 412 reviews, 230 positive"
      sentences      quoted review sentences under each topic, plus keyword hits for this request
```

| Step | Calls | What is decided |
|---|---|---|
| Plan | 5 in parallel | Which of 18 topics the request cares about; which sections could hold a match |
| Scan | 1 per 16 cards | For every card in the opened sections: is this place a strong match? |
| Verify | 1 per finalist, about 28 | Against the place's dossier: overall match, a score per topic, yes or no on each evidence sentence |
| Head-to-head | 1, alongside verify | The 16 strongest candidates compared directly |
| Answer | 1 streamed generation | A 60-word answer restating the ranked evidence. The only generated tokens |

The corpus is compiled once, with regular expressions and TF-IDF and no model calls. A keyword
index over the reviews catches places the table of contents missed. Models: `gemini-decision-1`
for decisions, `gemini-4-hydrogen` for the written answer.

## Results

Forty requests in four classes, top five graded 0 to 3 by a model that was not told which system
returned what. Run on 11 December 2026.

| System | nDCG@5 | Median time | Cost per request |
|---|---|---|---|
| BM25 over reviews | 0.603 | 94 ms | 0 |
| Dense (one embedding per place) | 0.627 | 266 ms | about 0 |
| Hybrid (rank fusion) | 0.630 | 236 ms | about 0 |
| Hybrid, top 48 reranked by the decision model | 0.787 | 549 ms | 0.06 cents |
| Hybrid top 48, then this project's verification step | 0.901 | 900 ms | 0.63 cents |
| Ask a city, stopped before verification | 0.774 | 724 ms | 1.04 cents |
| **Ask a city, table of contents first** | **0.895** | 1,070 ms | 1.64 cents |
| Ask a city, every card | 0.880 | 1,101 ms | 4.86 cents |

Against hybrid with reranking, the difference is +0.108 nDCG@5 (95% interval +0.058 to +0.160):
better on 27 requests, level on 8, worse on 5. The gap is largest on requests with several
constraints, an exclusion ("not touristy") or a question about what reviewers say.

The two rows in the middle are an ablation, and they say where that gap comes from. It comes from
verifying candidates against the reviews, not from leaving out the vector index:

- Verification is worth +0.117 nDCG@5 (interval +0.085 to +0.152), whichever way the candidates
  were found.
- Where the candidates come from makes no measurable difference: -0.010 for the table of contents
  against a hybrid search (interval -0.048 to +0.029).
- So a hybrid search followed by the same verification step matches Ask a city (0.901 against
  0.895) at 38% of the cost and about 170 ms sooner. On this benchmark that is the better system.
  Without verification, the table of contents does no better than the reranked hybrid search.

Ask a city is also about twice as slow and 26 times as expensive per request as the reranked
baseline. And the benchmark is small and has real weaknesses: the ablation systems were run once,
the requests were written by the author, and the judge comes from the same vendor and reads the
same compiled evidence that verification reads, which is the weakness that bears most on the
verification result. [docs/RESEARCH.md](docs/RESEARCH.md) sets these out.

## Run it

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/), a Gemini API key on a paid tier,
and the Yelp Open Dataset.

**1. Get the data.** Download the dataset and the photos archive from
[yelp.com/dataset](https://www.yelp.com/dataset) after reading its terms. Place the files like
this:

```
data/yelp/raw/yelp_academic_dataset_business.json
data/yelp/raw/yelp_academic_dataset_review.json
data/yelp/raw/yelp_academic_dataset_tip.json
data/yelp/photos_meta/photos.json          # from the photos archive
~/Downloads/Yelp-Photos.zip                # the photos archive itself; only read with --photos
```

The paths can be changed in `.env`.

**2. Configure.**

```bash
uv sync
```

```bash
cp .env.example .env
```

Put your key in `.env` as `GEMINI_API_KEY`. Use a paid tier: the free tier's limit is below one
request, and you should not send Yelp text through it.

**3. Compile the corpus.** About five minutes, no model calls. `--photos` also extracts this
city's photos for the demo.

```bash
uv run python -m askcity.ingest --photos
```

**4. Ask.** From the terminal:

```bash
uv run python -m bench.ask "date night, she loves jazz, we want great cocktails"
```

Or start the demo and open http://localhost:8787:

```bash
uv run uvicorn askcity.server:app --port 8787
```

A request costs about 1.6 cents in decision calls and about 1 cent for the written answer.

Without a key the server still starts, with a simulated decider that calls no model. It is for
working on the interface and is labelled as simulated; its answers mean nothing.

**5. Benchmark.** Twelve requests:

```bash
uv run python -m bench.run --per-class 3
```

All 40, eight systems. About $6 including the judge, plus about $0.60 the first time to embed the places for the dense baseline:

```bash
uv run python -m bench.run
```

Write the shareable summary to `results/`:

```bash
uv run python -m bench.export
```

## The demo

Every review is drawn as a point of light: each place is a column, and a review's height is the
year it was written. A request filters that cloud. Sections the table of contents does not open
go dark, each yellow frame is one decision call reading a section's cards, the finalists' judged
reviews turn yellow, and the winner's photos stand behind its column. A table counts the places
and reviews still in play after every step.

- "contents first" and "whole city" switch between reading the table of contents and reading
  every card.
- `r`, or "replay step by step", replays the last run slowly enough to follow.
- `?q=...` asks on load. `?replay=pruned&q=jazz` replays the newest saved run whose request
  contains that text, without calling a model. Add `&stop=toc` (or `scan`, `shortlist`, `verify`,
  `clash`, `result`, `done`) to hold on one step.
- If nothing in the city fits, the result says "no clear match" and so does the written answer.

There is no screenshot here because the demo shows Yelp content.

## Layout

```
askcity/aspects.py   the 18 topics that head every dossier section
askcity/ingest.py    Yelp files to DuckDB: places, reviews, topic ledger, cards, dossiers, sections, full-text index
askcity/gemini.py    async client: decisions (retry, hedge, gzip), streamed and structured generation
askcity/engine.py    the query path, as an async generator of events
askcity/server.py    FastAPI: the event stream, place layout, replay, photos, static files
askcity/config.py    settings from .env
web/                 the demo: one HTML file, one stylesheet, one script, no build step
bench/run.py         benchmark: four baselines, two modes of ours, two ablations, a blind judge
bench/export.py      raw run to the summary in results/
bench/queries.json   the 40 requests
bench/ask.py         one request with a printed trace
bench/smoke.py       shape and latency check of both API endpoints, on synthetic text
results/             published benchmark numbers
docs/                architecture and research notes
```

## Not built yet

- A model-compiled corpus. Topics are keyword matches and sentiment is the star rating.
- The cheaper path the benchmark found. Hybrid candidates followed by verification exists only as
  a benchmark system (`hybrid+verify`); the demo and the server still read the table of contents.
- The rest of the ablation: other numbers of hybrid candidates than 48, and verification taken
  apart into its steps.
- A second judge and human grades.
- Any city other than New Orleans, and any corpus larger than 3,685 places.

## Data and licence

The code is under the [MIT licence](LICENSE).

This repository contains no Yelp data. The benchmark results hold the requests, which were
written for this project, and numbers. Raw runs and saved traces contain review text and are
git-ignored along with `data/`.

The Yelp Open Dataset comes with its own
[terms of use](https://s3-media0.fl.yelpcdn.com/assets/srv0/engineering_pages/f64cb2d3efcc/assets/vendor/Dataset_User_Agreement.pdf).
Read them before using it. In particular, do not host the demo publicly with Yelp content unless
Yelp has agreed to it.

## Author

Muratcan Koylan. [@muratcan](https://x.com/muratcan) on X, [muratcankoylan.com](https://muratcankoylan.com).
