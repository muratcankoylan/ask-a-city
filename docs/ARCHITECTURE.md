# Architecture

Ask a city answers a plain-language request ("date night, she loves jazz, we want great cocktails")
with a ranked list of places and the review evidence behind each one. It does this without
embeddings, a vector index or a separate reranker. The reviews are compiled once into Markdown at
four levels of detail, and at query time a decision model reads down those levels, answering
yes-or-no questions about what it reads. A language model writes a short answer at the end; those
are the only generated tokens.

This document describes the system as built on 11 December 2026. Measurements come from the
benchmark in [RESEARCH.md](RESEARCH.md) and from 29 interactive runs saved the same day.

Words used here and their names in the code:

| Here | In the code | Meaning |
|---|---|---|
| topic | `aspect` | one of 18 things a request can care about (live music, noise, value, ...) |
| section | `shard` | one line of the city's table of contents: one kind of place in one part of town |
| yes-or-no question | `noul` | a decision question answered with a probability of "yes" |
| contents first | `mode="pruned"` | read the table of contents, then only the sections it points to |
| whole city | `mode="full"` | read a card for every place |

## Overview

```mermaid
flowchart TB
  subgraph Offline["Compile once: askcity/ingest.py, no model calls"]
    Y["Yelp JSON files"] --> D[("DuckDB")]
    D --> L["topic ledger<br/>regex per topic"]
    D --> F["full-text index<br/>over reviews"]
    L --> C["place cards"]
    L --> DO["review dossiers<br/>Markdown"]
    C --> T["table of contents<br/>82 sections"]
  end
  subgraph Online["Per request: askcity/engine.py"]
    Q["request"] --> P["plan"]
    P --> S["scan cards"]
    S --> SH["shortlist"]
    SH --> V["verify against dossier"]
    SH --> CL["head-to-head"]
    V --> R["ranked result"]
    CL --> R
    R --> W["written answer"]
  end
  T -. read by .-> P
  C -. read by .-> S
  DO -. read by .-> V
  F -. lexical hits .-> S
  F -. sentences .-> V
```

Two models are used. `gemini-decision-1` takes one shared input and a set of typed questions and
returns a probability for each question in one forward pass, without generating text.
`gemini-4-hydrogen` writes the closing answer, and separately grades the benchmark.

## The corpus

Source: the Yelp Open Dataset files `yelp_academic_dataset_business.json`, `..._review.json`,
`..._tip.json` and the photo metadata `photos.json`.

| Filter | Places | Reviews |
|---|---|---|
| Nearest metro is New Orleans, within 150 km of its centre | 9,925 | 761,708 |
| Has one of the categories Restaurants, Food, Nightlife, Bars, Arts & Entertainment | 5,310 | 643,350 |
| Still open: the set a request can return | 3,685 | 536,442 |

Reviews run from 14 March 2005 to 19 January 2022. The median place has 35 reviews, the 90th
percentile 327, the largest 7,673. Closed places keep their reviews in the full-text index (it
covers all 5,310 in-scope places) but have no section and are never returned.

Each place gets an area label: its Yelp city, or, when that city is New Orleans, the nearest of 22
hand-placed neighbourhood centres if one is within 4 km.

## Compiling the corpus

`uv run python -m askcity.ingest` builds `data/askcity.duckdb` in about five minutes. No model is
called: topics are assigned by regular expression and distinctive terms by TF-IDF. The code calls
this "level A". A model-compiled level (the decision model tagging every review) was planned and is
not built; see [What is not built](#what-is-not-built).

### Tables

| Table | Rows | Contents |
|---|---|---|
| `business` | 9,925 | name, coordinates, stars, categories, parsed attributes, price, area, `in_scope`, `is_open`, flags |
| `review` | 761,708 | review text, stars, date, useful votes |
| `tip`, `photo` | 106,479 / 23,235 | tips (loaded, unused); photo ids with Yelp's label and caption |
| `review_aspect` | 1,638,051 | one row per (review, topic) whose text matches the topic's pattern |
| `ledger` | 59,721 | per (place, topic): reviews, reviews since 2019, average stars, positive (4+ stars), negative (2 or fewer), first and last year |
| `snippet` | 181,557 | per (place, topic): the sentence containing the match, up to 240 characters |
| `business_terms` | one per place | the 12 most distinctive terms in its latest 150 reviews |
| `card` | 5,310 | the one-line card, with section number and position for the 3,685 open places |
| `dossier` | 5,310 | the Markdown dossier |
| `section` | 82 | the table of contents |
| `review_fts` | 643,350 | review text under a DuckDB full-text (BM25) index |

### Topics and the ledger

[`askcity/aspects.py`](../askcity/aspects.py) defines 18 topics. Each has a label (the dossier
heading), a phrase used in questions to the model, and a keyword pattern.

| Topic | Label | Topic | Label |
|---|---|---|---|
| `live_music` | Live music | `wait` | Wait and reservations |
| `cocktails` | Cocktails | `outdoor` | Outdoor and views |
| `beer_wine` | Beer and wine | `groups` | Groups |
| `food` | Food | `family` | Families |
| `romance` | Date night | `late_night` | Late night |
| `atmosphere` | Atmosphere | `brunch` | Brunch |
| `noise` | Noise and crowd | `dietary` | Dietary needs |
| `service` | Service | `local` | Local feel |
| `value` | Price and value | `coffee_dessert` | Coffee and dessert |

A review is tagged with a topic when the pattern matches anywhere in its lower-cased text. The
ledger counts those tags per place. Sentiment is the review's star rating, not a reading of the
sentence, so a five-star review that says the room was too loud counts as a positive mention of
noise. This is the weakest part of the compiled corpus.

Evidence sentences are the sentence around the keyword match. Per place and topic the ingest keeps
up to three from reviews of four or five stars, one from one or two stars and one from three stars,
preferring reviews since 2018, then by useful votes, then by date.

### The four levels of text

| Level | Unit | Count | Characters | Tokens (characters / 4) |
|---|---|---|---|---|
| Raw reviews | review | 536,442 | 280.8 M | about 70 M |
| Dossier | place | 3,685 | 14.4 M | about 3.6 M |
| Card | place | 3,685 | 0.81 M | about 203,000 |
| Table of contents | section | 82 | 25,800 | about 6,400 |

A contents-first request reads about 160,000 tokens of this, and a whole-city request about
480,000. Neither reads the raw reviews, apart from a handful of sentences pulled by the full-text
index.

**Card**, one line, 221 characters on average. The examples below are invented to show the format;
they are not from the dataset.

```
Blue Heron Room | Marigny | Jazz & Blues, Cocktail Bars | $$ | 4.5 stars, 412 reviews | full bar, live music, intimate | reviews mention: brass band, cover charge, sazerac, second set, ...
```

The fields are: name; area; up to four categories, rarest first, skipping generic ones such as
"Restaurants"; price; stars and review count; up to six flags from Yelp's attributes (alcohol,
live music or DJ, ambience words, noise level, outdoor seating, reservations, happy hour, dancing);
and ten distinctive review terms. Terms are unigrams and bigrams that appear in at least three of
the place's reviews, scored by frequency times inverse document frequency across places, with
bigrams weighted 1.6.

**Dossier**, Markdown, 3,905 characters on average (95th percentile 7,629), 11.3 topic sections per
place on average, ordered by review count.

```markdown
# Blue Heron Room | Marigny | Jazz & Blues, Cocktail Bars | $$ | 4.5 stars, 412 reviews | full bar, live music, intimate
## Live music [live_music] - 241 of 412 reviews (58%), 96 since 2019, 230 positive / 4 negative, 2011-2021
- (2021, 5 stars) "The trio played two sets and we could still hear each other talk."
- (2019, 2 stars) "Good band, but the cover went up and nobody told us at the door."
## Cocktails [cocktails] - 188 of 412 reviews (46%), ...
```

Each section shows up to two positive sentences (one when more than 40% of the topic's reviews are
negative) and one negative sentence.

**Section**, one line of the table of contents, 314 characters on average.

```
Live music, clubs and shows | Marigny, French Quarter, Bywater | 47 places | reviews back up: live music 39, service 35, cocktails 22 | e.g. <the three most-reviewed places>
```

Sections are built in two steps. Each open place is assigned to the first of 14 kinds its
categories match (live music and clubs, cocktail bars, Cajun and Creole and seafood, European,
Asian, Latin, American, bars, cafes, quick food, other restaurants, markets, arts, other). Each
kind is then split spatially: a recursive cut along the wider of latitude or longitude until every
group has at most 50 places. The result is 82 sections of 17 to 49 places (mean 44.9). The largest
kind, Cajun, Creole and seafood, has 558 places in 12 sections.

The "reviews back up" counts say how many of the section's places have real evidence for a topic:
at least five reviews mentioning it and at least 10% of the place's reviews. A topic is listed
when that holds for at least 12% of the section's places.

### Full-text index

DuckDB's `fts` extension indexes the review text of all in-scope places. It serves three purposes:
it finds places in sections the model did not open, it supplies review sentences that share words
with the request, and it is the BM25 baseline in the benchmark. It is a keyword index, not a
vector index.

## The decision API as used

[`askcity/gemini.py`](../askcity/gemini.py) posts to `/v1beta/decisions`:

```json
{
  "model": "gemini-decision-1",
  "input": "REQUEST: ...\n\nPLACES IN NEW ORLEANS:\n[0] ...\n[1] ...",
  "questions": {
    "p0": {"type": "noul", "instructions": "Place [0] is a strong match for the request."},
    "p1": {"type": "noul", "instructions": "Place [1] is a strong match for the request."}
  }
}
```

The response carries `answers[key]` and `usage.total_input_tokens`. Three question types are used:

| Type | Asked with | Read from the answer |
|---|---|---|
| `noul` | an instruction | `noul`: probability the statement is true |
| `score` | an instruction and a list of levels | `score`: a number on the scale of the levels, divided here by 3 to give 0 to 1 |
| `choice` | an instruction and named options | `probabilities`: one per option |

Billing is on input tokens only ($0.10 per million at the time of the benchmark). The questions
count as input.

## The query path

`Engine.ask(query, mode, write)` in [`askcity/engine.py`](../askcity/engine.py) is an async
generator. It yields one event per completed call, so the caller sees the work as it happens.

Two keyword options exist for the benchmark's ablations
([RESEARCH.md](RESEARCH.md#where-the-gain-comes-from)). Neither is used by the demo or the server,
and with both left off the path and its events are as described here.

| Option | Effect |
|---|---|
| `candidates=[place ids]` | The caller supplies the places to consider. The contents calls and the section scan are skipped; those places' cards are scanned 16 per call with the usual question, and the shortlist, verification, head-to-head and final score follow unchanged |
| `scan_only=True` | The path ends when the scan does. Places are ranked by scan probability; there is no topics call, no verification and no head-to-head |

```mermaid
flowchart TD
  Q["request"] --> G["full-text search<br/>in a thread"]
  Q --> TP["topics call<br/>18 yes-or-no questions"]
  Q --> TC["4 contents calls<br/>82 yes-or-no questions"]
  TC --> O{"open sections<br/>p at least 0.35<br/>6 to 30 of them"}
  G --> RS["up to 48 lexical hits<br/>outside the opened sections"]
  O --> SC["scan: 16 cards per call<br/>one question per card"]
  RS --> SC
  SC --> SL["shortlist: top 24 by scan<br/>plus up to 4 lexical rescues"]
  G --> SE["sentences sharing words<br/>with the request"]
  SL --> VE["verify: one call per finalist<br/>overall, topic scores, sentence checks"]
  TP --> VE
  SE --> VE
  SC --> CH["head-to-head: one choice call<br/>over the 16 best by scan"]
  VE --> FI["final score"]
  CH --> FI
  FI --> AN["written answer<br/>gemini-4-hydrogen, streamed"]
```

### 1. Plan

Five calls leave at once (one in whole-city mode).

*Topics.* Input `REQUEST: <query>`; 18 questions of the form "The request cares about live music or
performers (jazz, bands, piano, singers)." Topics at 0.5 or above are picked, at most five; if none
reach 0.5 the top three are taken. The picked topics decide which dossier sections are opened
during verification.

*Contents.* The 82 section lines are split across four calls. Each call's input is the request,
then:

```
TABLE OF CONTENTS FOR NEW ORLEANS. Each numbered section is one kind of place in one part of town, with how many of its places have reviews backing up each topic:
[0] <section line>
[1] <section line>
```

with one question per section: "Section [k] is likely to contain a strong match for the request."

Sections at 0.35 or above are opened, at most 30. If fewer than six reach 0.35, the six most likely
are opened. In the saved interactive runs the number opened ranged from 6 to 30 with a median of 11.

### 2. Lexical rescue

The full-text search runs in a thread from the start of the request. It returns, for every place
with a keyword hit, the summed BM25 score of its five best reviews and the ids of its three best.
Of the 160 best places by that score, up to 48 that sit in sections the model left closed are
judged anyway, as one extra batch. This is the guard against the table of contents being wrong.

### 3. Scan

Every card in the opened sections is judged, 16 cards per call, all calls in parallel. Input:

```
REQUEST: <query>

PLACES IN NEW ORLEANS:
[0] <card>
[1] <card>
```

with one question per card: "Place [i] is a strong match for the request."

Whole-city mode skips the contents calls and scans all 82 sections, one call per section (up to 50
cards per call). The topics call runs in parallel with the scan there, so that mode has one round
fewer.

A failed scan call is reported and skipped; the request fails only if every scan call fails.

### 4. Shortlist

The 24 best places by scan probability (`VERIFY_TOP_K`), plus up to four more from the 40 best
lexical hits that were scanned, scored at least 0.2 and are not already in. So 24 to 28 finalists.

For the finalists only, the sentences of their three best-matching reviews are split out, and those
of 35 to 240 characters that share word stems with the request are kept, best five per place.

### 5. Verify

One call per finalist, all in parallel. The input opens only the dossier sections for the picked
topics:

```
REQUEST: <query>

PLACE: <dossier heading line>

OPENED SECTIONS OF THIS PLACE'S REVIEW DOSSIER (counts are numbers of reviews):
## Live music [live_music] - 241 of 412 reviews (58%), ...
[0] (2021, 5 stars) <sentence>
[1] (2019, 2 stars) <sentence>
## Noise and crowd - no reviews mention this
REVIEW SENTENCES SHARING WORDS WITH THE REQUEST:
[2] (2018, 4 stars) <sentence>
SECTIONS LEFT CLOSED (reviews in each): Food 310, Service 280, ...
```

Questions in that one call:

- `overall` (yes or no): "Based on this evidence, the place is a strong match for the whole request."
- one `score` per picked topic: "How well does the evidence show this place delivers on <topic>, as
  the request needs it?" with four levels: no evidence or evidence it does not; weak or mixed
  evidence; good evidence; strong, consistent evidence.
- one yes-or-no per numbered sentence: "Sentence [i] is specific, convincing evidence that this
  place suits the request."

Sentences at 0.5 or above become the quotes shown with the result, best three per place.

### 6. Head-to-head

In the same round as verification, one `choice` call compares the 16 best places by scan
probability. Each candidate is given as its heading line, the review counts for the picked topics,
and one review sentence. The question is "Which candidate is the single best answer to the
request?" and the answer is a probability per candidate.

### 7. Final score

```
topic_score  = score / 3                                   for each picked topic, 0 to 1
fit          = 0.45 * overall + 0.35 * mean(topic_scores) + 0.20 * min(topic_scores)
final        = fit * (0.6 + 0.4 * head_to_head_p / best_head_to_head_p)
```

`min(topic_scores)` penalises a place that is strong on most of the request and empty on one part.
The head-to-head can move a verified place up or down by at most 40% of its fit; a place that
verification scored low cannot be carried by it. If the head-to-head call fails, `final = fit`.

The weights and thresholds in this section and the ones above were set by hand while looking at
traces of a few development requests. None was fitted to benchmark scores and none has been
ablated, but five of the development requests are also benchmark queries; see
[RESEARCH.md](RESEARCH.md#threats-to-validity).

### 8. No clear match

If the top place's `fit` is under 0.5, the interface labels the result "no clear match" and the
writer is told to say so. In saved runs, requests the city cannot answer had a best fit of 0.28 to
0.48 and answerable ones 0.54 or more. That threshold comes from about 30 runs and is not
validated beyond them.

### 9. Written answer

`gemini-4-hydrogen` receives the request and the top three places, each with its topic scores,
review counts and up to two quotes, and streams 50 to 70 words. The system prompt requires it to
name the top place in the request's terms, give one count and one quote, say where evidence is
thin (any topic under 0.6), and end with the two alternatives. It may not reorder the ranking.

## Client behaviour

- One HTTP/2 client with 32 connections, opened ahead of the first request (`warm()`).
- Request bodies are gzip-compressed; card batches compress about three times.
- A semaphore caps concurrent decision calls at `MAX_CONCURRENCY` (96).
- **Hedging.** If a decision call has not answered after `HEDGE_AFTER_MS`, a duplicate is sent and
  the first to answer wins. With dozens of calls in a round, the slowest call sets the round's
  time. The code default is 600 ms and `.env.example` sets 900. In the 29 saved runs a hedge
  fired at most twice in a whole-city run and never in a contents-first run.
- **Retries.** Up to three attempts on HTTP 408, 429 and 5xx and on transport errors, with jittered
  exponential backoff starting at 150 ms.
- Per-call timeout `REQUEST_TIMEOUT_MS` (5 s).

## Latency

A round of parallel decision calls takes about half a second whatever its width, so time to a
ranked result is roughly the number of rounds times that.

Medians over the saved interactive runs, milliseconds from the start of the request:

| | contents first (14 runs) | whole city (15 runs) |
|---|---|---|
| Plan done | 417 | 497 (in parallel with the scan) |
| Scan done | 943 | 739 |
| Verification and head-to-head done: ranked result | 1,486 | 1,200 |
| Range of ranked-result time | 1,155 to 1,869 | 979 to 1,652 |
| First word of the written answer | 6,741 | 6,154 |

The benchmark measured the same path over 40 queries: median 1,070 ms and 95th percentile 2,056 ms
contents first, 1,101 ms and 1,774 ms whole city. An earlier run the same day gave 1,185 and 1,724
ms contents first, 1,114 and 1,873 ms whole city.

The written answer is the slow part. Its first word arrived 1.0 to 8.4 seconds after the ranking
(median about 5 seconds), because the model spends up to about 1,900 thinking tokens (median about 1,000) before
writing about 100. The ranking and evidence are on screen before it starts.

## Cost and rate limits

| Per request | contents first | whole city |
|---|---|---|
| Decision calls | 51 to 132, median 70 | 108 to 112 |
| Yes-or-no and other questions | 840 to 2,076, median 1,300 | about 4,100 |
| Places scanned | 297 to 1,426, median 544 | 3,685 |
| Decision input tokens | 101,000 to 250,000, median 154,000 | 445,000 to 504,000 |
| Decision cost, benchmark mean | 1.64 cents | 4.86 cents |
| Written answer | about 1 cent | about 1 cent |

Per-stage token counts are not recorded, but the benchmark's scan-only ablation gives the main
split. Contents first stopped after the scan cost about 104,000 tokens a request, against about
164,000 for the full path. So the topics call, verification and the head-to-head together cost
about 59,000 tokens (31,000 to 77,000 across the 40 requests), and the contents calls and the scan
the rest. Taking the same 59,000 off whole-city mode leaves about 116 tokens per place scanned
there (card, question and a share of the call's header).

The Tier 1 limit on `gemini-decision-1` was 3 million input tokens a minute. At the benchmark's
mean spend that is about 18 contents-first requests or 6 whole-city requests a minute before calls
fail with HTTP 429. The benchmark harness paces itself to 2 million tokens a minute.

Cost grows linearly with the number of cards scanned. This design has been run on 3,685 places and
nothing larger.

## Event protocol

`GET /api/ask?q=<text>&mode=pruned|full` returns server-sent events. Every event has `type` and
`t`, milliseconds since the request began.

| Event | When | Main fields |
|---|---|---|
| `start` | immediately | `query`, `mode`, `places`, `sections`, `reviews`, `decision_model`, `gen_model`, `simulated` |
| `route` | topics call done | `picked` (topic ids), `aspects` (`id`, `label`, `p` for all 18), `ms` |
| `toc` | contents first only | `opened` (section ids), `sections` (`[id, p]` for all 82), `rescue` (place ids), `places_opened` |
| `scan` | each scan call | `shard` (section id; -1 is the rescue batch), `scores` (`[place id, p]`), `ms`, `hedged`, or `error` |
| `shortlist` | scan complete | `ids`, `rescued`, `scanned`, `above_half`, `failed`, `places` (name, area, categories, price, stars, review count, coordinates, flags, scan score) |
| `verify` | each finalist | `id`, `overall`, `aspects` (topic scores 0 to 1), `fit`, `quotes`, `sentences`, `ms` |
| `clash` | head-to-head done | `contenders`, `ranking` (`id`, `p`, `fit`, `final`), `ms` |
| `result` | ranking final | `places` (top five with scores, ledger counts, quotes, photos, a one-line finding), `aspects`, `meter` |
| `answer` | each streamed fragment | `delta` |
| `done` | end | `timings`, `ranking`, `meter` (calls, questions, tokens, hedges, retries, costs), `mode` |
| `error`, `answer_error` | on failure | `message` |

In whole-city mode `route` arrives among the `scan` events, because the topics call runs alongside
the scan.

With `candidates`, `start` and `done` report `mode` as `candidates`, `start` carries the number of
candidates, there is no `toc` event and the `scan` events have `shard` -2. With `scan_only`,
`start` and `done` carry `scan_only: true`, `route` lists no topics, and the stream ends after the
scan with a `result` whose places carry only their card facts, section and scan score, then `done`.

## Server

[`askcity/server.py`](../askcity/server.py) is a FastAPI app.

| Route | Returns |
|---|---|
| `GET /api/health` | metro, counts, model names, whether the decider is simulated and why |
| `GET /api/places` | every place (id, name, coordinates, section, area, cover photo), the 82 sections, and review counts per place per year |
| `GET /api/ask` | the event stream above; each run is also saved to `bench/runs/traces/` |
| `GET /api/last?mode=&q=` | the newest complete saved run, optionally of one mode or containing some text, for replay without a model call |
| `GET /api/bench` | headline benchmark numbers for the front page |
| `GET /photos/<id>.jpg` | extracted Yelp photos |
| `GET /` | the demo |

Saved traces contain review text and whatever was typed into the box, so `bench/runs/` is
git-ignored.

## The demo

[`web/`](../web) is one HTML file, one stylesheet and about 720 lines of JavaScript with no
dependencies and no build step.

- **Review cloud.** All 536,442 reviews are drawn as points on a WebGL2 canvas in a single draw
  call. Each place is a column on a ground plane measured in kilometres; a review's height is the
  year it was written. Per-place state (brightness, lift, share of points marked as read, winner
  tint) lives in a 4096 by 1 float texture that the vertex shader samples, so a step that changes
  thousands of places costs one texture upload.
- **Overlay.** A 2D canvas above it draws section outlines, the frames that sweep a section while
  its scan call is in flight, lines from finalists, the head-to-head, labels and photos, using the
  same camera projection computed in JavaScript.
- **Readout.** A table of places and reviews still in play after each step, a clock, and counters
  for calls, answers, tokens and cost, all driven by the events.
- **Pacing.** Live runs are shown as events arrive. "Replay step by step" re-fires the same events
  in the same order, spread over a little more than 20 seconds.
- **Stills.** The scene runs on its own clock, so a saved run can be advanced to the end of a step
  and held: `?replay=pruned&q=jazz&stop=toc` (or `scan`, `shortlist`, `verify`, `clash`, `result`,
  `done`).

## Running without a key

With `DECIDER=simulated`, or an empty or rejected key, the engine uses `SimDecider`: probabilities
derived from keyword overlap and a latency drawn from a lognormal distribution with a 380 ms
median. It exists so the interface can be worked on without spending. The interface marks such
runs as simulated, and the benchmark refuses to start with it.

## Configuration

Set in `.env`; see [`.env.example`](../.env.example).

| Variable | Default | Effect |
|---|---|---|
| `GEMINI_API_KEY` | empty | required for real runs; use a paid tier |
| `DECISION_MODEL` | `gemini-decision-1` | the decision model: `gemini-decision-1` (Google), or `clef-2`, `clef`, `clef-flash` |
| `SYSTEMONE_URL`, `SYSTEMONE_TOKEN` | empty | a clef model you host (`deploy/modal_clef.py`); when the URL is set, clef requests go there |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | empty | clef models on Cloudflare Workers AI, used when `SYSTEMONE_URL` is empty; not yet run against the live service |
| `DECISION_RPM` | 0, or 280 on Cloudflare | decision requests a minute |
| `DECISION_PRICE` | list price | USD per million decision tokens, to cost a self-hosted run |
| `GEN_MODEL` | `gemini-4-hydrogen` | writes the answer; grades the benchmark |
| `GEN_THINKING_LEVEL` | `low` | thinking level for the writer |
| `ASKCITY_METRO` | `New Orleans` | which metro the ingest keeps |
| `DECIDER` | `auto` | `auto`, `gemini` or `simulated` |
| `SCAN_SHARD_SIZE` | 50 | maximum places per section; cards per call in whole-city mode. Changing it means re-running the ingest |
| `VERIFY_TOP_K` | 24 | finalists taken from the scan |
| `FINAL_TOP_K` | 5 | places returned |
| `MAX_CONCURRENCY` | 96 | concurrent decision calls |
| `HEDGE_AFTER_MS` | 600 | send a duplicate call after this long; 0 disables |
| `REQUEST_TIMEOUT_MS` | 5000 | per-call timeout |

Constants fixed in `engine.py`: section opening threshold 0.35, 6 to 30 sections, 48 lexical
rescues, 16 cards per scan call when following the contents, 4 contents calls, 16 head-to-head
contenders.

## What is not built

- **A model-compiled corpus.** Topic tags are keyword matches and sentiment is the star rating.
  Having the decision model tag each review by topic and by what it says about that topic would
  fix the known errors in the ledger. It is a one-time batch over 536,442 reviews and has not been
  costed or run.
- **Hybrid candidates into verification.** The benchmark's ablation found that verifying the top
  48 results of a vector plus keyword search matches this path's quality at 38% of its cost
  ([RESEARCH.md](RESEARCH.md#where-the-gain-comes-from)). That path exists only as a benchmark
  system, through `Engine.ask(candidates=...)`. The server and the demo do not offer it, and no
  vector index exists outside `bench/`.
- **Prompt-prefix caching.** Every decision input begins with the request, followed by text that
  is the same for every request (the table of contents, a section's cards). Putting the stable text
  first is what a cached-prefix layout would need. It was not done, and whether the Decisions API
  discounts a repeated prefix was not checked.
- **A deeper table of contents.** One level of 82 sections is enough for 3,685 places. A larger
  corpus would need a level above it; that has not been tried.
- **Photo choice by looking.** Photos are picked from Yelp's own label and caption.
- **Other cities.** The ingest accepts any of the dataset's 11 metros, but neighbourhood labels
  exist only for New Orleans and nothing else has been run.
