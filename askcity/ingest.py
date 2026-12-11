"""Build the local database for one metro from the raw Yelp files. No model calls.

    uv run python -m askcity.ingest            # tables, keyword ledger, cards, dossiers, search index
    uv run python -m askcity.ingest --photos   # also copy this metro's JPGs out of the photos archive

Produces "level A" of the compiled corpus: everything that can be derived deterministically.
The compile step (askcity.compile) later upgrades cards, ledger and dossiers with model judgments.
"""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import time

import duckdb

from .aspects import ASPECTS
from .config import settings

METROS = {
    "Philadelphia": (39.95, -75.17), "Tampa Bay": (27.95, -82.46), "Nashville": (36.16, -86.78),
    "Indianapolis": (39.77, -86.16), "St. Louis": (38.63, -90.20), "New Orleans": (29.95, -90.07),
    "Tucson": (32.22, -110.97), "Reno": (39.53, -119.81), "Edmonton": (53.55, -113.49),
    "Santa Barbara": (34.42, -119.70), "Boise": (43.62, -116.20),
}

# Approximate neighbourhood centres, used only to give cards a human-readable area label.
AREAS = {
    "New Orleans": [
        ("French Quarter", 29.9584, -90.0644), ("Marigny", 29.9647, -90.0560), ("Bywater", 29.9627, -90.0420),
        ("CBD", 29.9508, -90.0740), ("Warehouse District", 29.9440, -90.0700), ("Treme", 29.9665, -90.0720),
        ("Mid-City", 29.9740, -90.0960), ("Lower Garden District", 29.9330, -90.0720),
        ("Garden District", 29.9270, -90.0850), ("Irish Channel", 29.9200, -90.0790), ("Uptown", 29.9240, -90.1080),
        ("Freret", 29.9350, -90.1050), ("Carrollton", 29.9470, -90.1290), ("Central City", 29.9390, -90.0880),
        ("Bayou St. John", 29.9790, -90.0850), ("Lakeview", 30.0060, -90.1090), ("Gentilly", 30.0030, -90.0540),
        ("Seventh Ward", 29.9770, -90.0640), ("Algiers", 29.9420, -90.0420), ("New Orleans East", 30.0350, -89.9700),
        ("Lower Ninth Ward", 29.9650, -90.0130), ("University", 29.9350, -90.1230),
    ]
}

SCOPE = ["Restaurants", "Food", "Nightlife", "Bars", "Arts & Entertainment"]
GENERIC = {"Restaurants", "Food", "Nightlife", "Arts & Entertainment", "Event Planning & Services", "Shopping"}

# The top level of the city's table of contents. First match wins, in this order.
KINDS: list[tuple[str, str, set[str]]] = [
    ("music", "Live music, clubs and shows", {"Jazz & Blues", "Music Venues", "Dance Clubs", "Karaoke", "Piano Bars",
        "Comedy Clubs", "Performing Arts", "Cabaret", "Country Dance Halls"}),
    ("cocktail", "Cocktail bars, wine bars and lounges", {"Cocktail Bars", "Lounges", "Wine Bars", "Speakeasies",
        "Whiskey Bars", "Champagne Bars", "Tiki Bars"}),
    ("creole", "Cajun, Creole, Southern and seafood restaurants", {"Cajun/Creole", "Southern", "Soul Food", "Seafood"}),
    ("european", "Italian, French, Mediterranean and Middle Eastern restaurants", {"Italian", "French", "Mediterranean",
        "Greek", "Spanish", "Tapas Bars", "Tapas/Small Plates", "Middle Eastern", "Modern European", "German", "Lebanese"}),
    ("asian", "Asian restaurants", {"Chinese", "Japanese", "Sushi Bars", "Vietnamese", "Thai", "Korean", "Indian",
        "Asian Fusion", "Ramen", "Noodles", "Poke", "Hawaiian", "Dim Sum"}),
    ("latin", "Mexican, Latin American and Caribbean restaurants", {"Mexican", "Tex-Mex", "Latin American", "Cuban",
        "Caribbean", "Tacos", "Honduran", "Peruvian", "Salvadoran"}),
    ("american", "American restaurants, steakhouses, barbecue and brunch", {"American (New)", "American (Traditional)",
        "Steakhouses", "Breakfast & Brunch", "Diners", "Barbeque", "Comfort Food", "Gastropubs"}),
    ("bars", "Bars, pubs, dive bars and breweries", {"Bars", "Pubs", "Dive Bars", "Sports Bars", "Beer Bar", "Breweries",
        "Irish Pub", "Hookah Bars", "Gay Bars", "Beer Gardens", "Brewpubs", "Pool Halls", "Nightlife"}),
    ("cafe", "Coffee, bakeries, desserts and juice", {"Coffee & Tea", "Bakeries", "Desserts", "Ice Cream & Frozen Yogurt",
        "Donuts", "Cafes", "Juice Bars & Smoothies", "Bubble Tea", "Cupcakes", "Shaved Ice", "Creperies", "Bagels",
        "Patisserie/Cake Shop", "Tea Rooms"}),
    ("quick", "Fast food, pizza, sandwiches and food trucks", {"Fast Food", "Pizza", "Sandwiches", "Chicken Wings", "Delis",
        "Hot Dogs", "Food Trucks", "Food Stands", "Chicken Shop", "Cheesesteaks", "Burgers", "Salad", "Soup", "Vegan",
        "Vegetarian"}),
    ("restaurant", "Other restaurants", {"Restaurants"}),
    ("market", "Groceries, markets, liquor stores and specialty food", {"Grocery", "Specialty Food", "Convenience Stores",
        "Beer", "Wine & Spirits", "Beer, Wine & Spirits", "Farmers Market", "Seafood Markets", "Candy Stores",
        "Meat Shops", "Health Markets", "Drugstores", "International Grocery", "Chocolatiers & Shops", "Butcher"}),
    ("arts", "Arts, attractions, festivals and tours", {"Arts & Entertainment"}),
    ("other", "Caterers, event services and other food businesses", set()),
]


def kind_of(cats: list[str]) -> str:
    have = set(cats)
    for kind, _label, members in KINDS:
        if have & members:
            return kind
    return "other"


STOP = """a about above after again all also always am an and any are aren as at back be because been before being
below best better between both but by came can cannot come could couldn did didn do does doesn doing don down during
each even ever every few first for from further get go going good got great had has have having he her here hers him
his how however i if in into is isn it its itself just know like little ll lot love loved made make many me more most
much my myself never new next nice no nor not now of off on once one only or other our ours out over own place pretty
really right said same say she should so some still such sure than that the their theirs them then there these they
thing things think this those though through time to too took try tried two under until up us very want was wasn way
we well went were what when where which while who will with won would wouldn you your yours orleans nola food
restaurant ordered order definitely around another since can't don't didn't wasn't i've i'm it's we've they're been
here's there's that's amazing awesome excellent ever'y come'd also'd maybe actually overall recommend""".split()


def log(msg: str) -> None:
    print(f"[ingest {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def km(lat1, lon1, lat2, lon2) -> float:
    return 111.2 * math.sqrt((lat1 - lat2) ** 2 + ((lon1 - lon2) * math.cos(math.radians(lat2))) ** 2)


def parse_attrs(raw: str | None) -> dict:
    """Yelp stores attribute values as Python-repr strings ("u'full_bar'", "{'romantic': False}")."""
    if not raw:
        return {}
    out = {}
    for k, v in (json.loads(raw) or {}).items():
        if isinstance(v, str):
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
        if v is None or v == "None":
            continue
        out[k] = v
    return out


def flags(a: dict) -> list[str]:
    f: list[str] = []
    alc = a.get("Alcohol")
    if alc == "full_bar":
        f.append("full bar")
    elif alc == "beer_and_wine":
        f.append("beer and wine")
    music = a.get("Music") if isinstance(a.get("Music"), dict) else {}
    if music.get("live"):
        f.append("live music")
    if music.get("dj"):
        f.append("DJ")
    amb = a.get("Ambience") if isinstance(a.get("Ambience"), dict) else {}
    f += [k for k in ("romantic", "intimate", "classy", "upscale", "trendy", "hipster", "divey", "touristy", "casual") if amb.get(k)]
    noise = a.get("NoiseLevel")
    if noise in ("quiet", "loud", "very_loud"):
        f.append(noise.replace("_", " "))
    if a.get("OutdoorSeating") is True:
        f.append("outdoor seating")
    if a.get("RestaurantsReservations") is True:
        f.append("takes reservations")
    if a.get("HappyHour") is True:
        f.append("happy hour")
    if a.get("GoodForDancing") is True:
        f.append("dancing")
    return f


def kd_shards(points: list[tuple[str, float, float]], size: int, groups: int | None = None) -> list[list[str]]:
    """Split places into spatially compact groups of at most `size`, as evenly filled as possible."""
    groups = groups or math.ceil(len(points) / size)
    if groups <= 1:
        return [[p[0] for p in points]]
    lat = [p[1] for p in points]
    lon = [p[2] for p in points]
    axis = 1 if (max(lat) - min(lat)) > (max(lon) - min(lon)) * math.cos(math.radians(lat[0])) else 2
    points = sorted(points, key=lambda p: p[axis])
    left = groups // 2
    cut = round(len(points) * left / groups)
    return kd_shards(points[:cut], size, left) + kd_shards(points[cut:], size, groups - left)


def build(photos: bool = False) -> None:
    s = settings()
    if s.metro not in METROS:
        sys.exit(f"unknown metro {s.metro!r}; choose one of {sorted(METROS)}")
    raw = s.yelp_raw_dir
    B, R, T = (str(raw / f"yelp_academic_dataset_{n}.json") for n in ("business", "review", "tip"))
    s.db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(s.db_path))
    con.execute("SET threads=8")
    con.execute("SET preserve_insertion_order=false")

    # ---- businesses ------------------------------------------------------
    log(f"loading businesses for {s.metro}")
    rows = con.execute(
        """SELECT business_id, name, address, city, postal_code, latitude, longitude, stars, review_count,
                  is_open, attributes, categories, hours
           FROM read_ndjson(?, columns={business_id:'VARCHAR', name:'VARCHAR', address:'VARCHAR', city:'VARCHAR',
             state:'VARCHAR', postal_code:'VARCHAR', latitude:'DOUBLE', longitude:'DOUBLE', stars:'DOUBLE',
             review_count:'BIGINT', is_open:'INTEGER', attributes:'JSON', categories:'VARCHAR', hours:'JSON'})""",
        [B],
    ).fetchall()
    clat, clon = METROS[s.metro]
    areas = AREAS.get(s.metro, [])
    out = []
    for bid, name, addr, city, pc, lat, lon, stars, rc, is_open, attrs_raw, cats_raw, hours in rows:
        if lat is None or lon is None:
            continue
        nearest = min(METROS, key=lambda m: km(lat, lon, *METROS[m]))
        if nearest != s.metro or km(lat, lon, clat, clon) > 150:
            continue
        cats = [c.strip() for c in (cats_raw or "").split(",") if c.strip()]
        attrs = parse_attrs(attrs_raw)
        price = attrs.get("RestaurantsPriceRange2")
        price = int(price) if isinstance(price, (int, str)) and str(price).isdigit() else None
        area = (city or "").strip()
        if areas and area.lower() == s.metro.lower():
            name_a, d = min(((n, km(lat, lon, la, lo)) for n, la, lo in areas), key=lambda x: x[1])
            if d <= 4.0:
                area = name_a
        out.append((bid, name, addr, (city or "").strip(), pc, lat, lon, stars, rc, bool(is_open), cats,
                    json.dumps(attrs), hours, price, area, any(c in SCOPE for c in cats), flags(attrs)))
    con.execute("DROP TABLE IF EXISTS business")
    con.execute(
        """CREATE TABLE business (business_id VARCHAR PRIMARY KEY, name VARCHAR, address VARCHAR, city VARCHAR,
             postal_code VARCHAR, lat DOUBLE, lon DOUBLE, stars DOUBLE, review_count BIGINT, is_open BOOLEAN,
             cats VARCHAR[], attrs JSON, hours JSON, price INTEGER, area VARCHAR, in_scope BOOLEAN, flags VARCHAR[])"""
    )
    con.executemany("INSERT INTO business VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", out)
    n_b, n_scope, n_live = con.execute(
        "SELECT count(*), count(*) FILTER (in_scope), count(*) FILTER (in_scope AND is_open) FROM business"
    ).fetchone()
    log(f"businesses {n_b:,} | in scope {n_scope:,} | in scope and open {n_live:,}")

    # ---- reviews, tips, photos ------------------------------------------
    log("loading reviews")
    con.execute(
        """CREATE OR REPLACE TABLE review AS
           SELECT r.review_id, r.business_id, CAST(r.stars AS TINYINT) AS stars, r.date, r.useful, r.text
           FROM read_ndjson(?, columns={review_id:'VARCHAR', user_id:'VARCHAR', business_id:'VARCHAR',
             stars:'DOUBLE', useful:'BIGINT', funny:'BIGINT', cool:'BIGINT', text:'VARCHAR', date:'TIMESTAMP'}) r
           SEMI JOIN business b USING (business_id)""",
        [R],
    )
    con.execute(
        """CREATE OR REPLACE TABLE tip AS
           SELECT t.business_id, t.date, t.text
           FROM read_ndjson(?, columns={user_id:'VARCHAR', business_id:'VARCHAR', text:'VARCHAR',
             date:'TIMESTAMP', compliment_count:'BIGINT'}) t SEMI JOIN business b USING (business_id)""",
        [T],
    )
    con.execute(
        """CREATE OR REPLACE TABLE photo AS
           SELECT p.photo_id, p.business_id, p.label, nullif(trim(p.caption), '') AS caption
           FROM read_ndjson(?, columns={photo_id:'VARCHAR', business_id:'VARCHAR', caption:'VARCHAR', label:'VARCHAR'}) p
           SEMI JOIN business b USING (business_id)""",
        [str(s.yelp_photos_json)],
    )
    n_r, n_t, n_p = (con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("review", "tip", "photo"))
    log(f"reviews {n_r:,} | tips {n_t:,} | photos {n_p:,}")

    # ---- keyword ledger (level A) ---------------------------------------
    log("building keyword ledger")
    con.execute(
        """CREATE OR REPLACE TEMP TABLE rl AS
           SELECT r.review_id, r.business_id, lower(r.text) AS lt
           FROM review r JOIN business b USING (business_id) WHERE b.in_scope"""
    )
    con.execute("CREATE OR REPLACE TABLE review_aspect (review_id VARCHAR, business_id VARCHAR, aspect VARCHAR, source VARCHAR)")
    for a in ASPECTS:
        con.execute(
            "INSERT INTO review_aspect SELECT review_id, business_id, ?, 'kw' FROM rl WHERE regexp_matches(lt, ?)",
            [a.id, a.pattern],
        )
    con.execute(
        """CREATE OR REPLACE TABLE ledger AS
           SELECT ra.business_id, ra.aspect, ra.source, count(*) AS n,
                  count(*) FILTER (r.date >= TIMESTAMP '2019-01-01') AS n_recent,
                  round(avg(r.stars), 2) AS avg_stars,
                  count(*) FILTER (r.stars >= 4) AS n_pos, count(*) FILTER (r.stars <= 2) AS n_neg,
                  year(min(r.date)) AS y0, year(max(r.date)) AS y1
           FROM review_aspect ra JOIN review r USING (review_id) GROUP BY 1, 2, 3"""
    )
    log("extracting evidence snippets")
    con.execute(
        "CREATE OR REPLACE TABLE snippet (business_id VARCHAR, aspect VARCHAR, review_id VARCHAR, stars TINYINT, date TIMESTAMP, sentence VARCHAR)"
    )
    for a in ASPECTS:
        con.execute(
            """INSERT INTO snippet
               WITH ranked AS (
                 SELECT ra.business_id, r.review_id, r.stars, r.date, r.text,
                        row_number() OVER (PARTITION BY ra.business_id, (r.stars >= 4), (r.stars <= 2)
                                           ORDER BY (r.date >= TIMESTAMP '2018-01-01') DESC, r.useful DESC, r.date DESC) AS rn
                 FROM review_aspect ra JOIN review r USING (review_id) WHERE ra.aspect = ?)
               SELECT business_id, ?, review_id, stars, date,
                      left(trim(regexp_extract(text, ?, 0)), 240)
               FROM ranked WHERE (stars >= 4 AND rn <= 3) OR (stars <= 2 AND rn <= 1) OR (stars = 3 AND rn <= 1)""",
            [a.id, a.id, f"(?i)[^.!?\\n]*(?:{a.pattern})[^.!?\\n]*[.!?]?"],
        )
    con.execute("DELETE FROM snippet WHERE sentence IS NULL OR length(sentence) < 25")

    # ---- distinctive terms per place ------------------------------------
    log("computing distinctive review terms")
    con.execute("CREATE OR REPLACE TEMP TABLE stop AS SELECT unnest(?::VARCHAR[]) AS word", [STOP])
    con.execute(
        """CREATE OR REPLACE TEMP TABLE toks AS
           WITH capped AS (
             SELECT r.business_id, r.review_id, lower(r.text) AS lt,
                    row_number() OVER (PARTITION BY r.business_id ORDER BY r.date DESC) AS rn
             FROM review r JOIN business b USING (business_id) WHERE b.in_scope)
           SELECT business_id, review_id, regexp_extract_all(lt, '[a-z]{3,}') AS t FROM capped WHERE rn <= 150"""
    )
    con.execute(
        """CREATE OR REPLACE TEMP TABLE terms AS
           SELECT DISTINCT business_id, review_id, term FROM (
             SELECT business_id, review_id, unnest(t) AS term FROM toks)
           WHERE term NOT IN (SELECT word FROM stop)
           UNION ALL
           SELECT DISTINCT business_id, review_id, w1 || ' ' || w2 FROM (
             SELECT business_id, review_id, unnest(t[1:len(t)-1]) AS w1, unnest(t[2:]) AS w2 FROM toks)
           WHERE w1 NOT IN (SELECT word FROM stop) AND w2 NOT IN (SELECT word FROM stop)"""
    )
    con.execute(
        """CREATE OR REPLACE TEMP TABLE bt AS
           SELECT business_id, term, count(*) AS n FROM terms GROUP BY 1, 2 HAVING count(*) >= 3"""
    )
    con.execute(
        """CREATE OR REPLACE TABLE business_terms AS
           WITH df AS (SELECT term, count(*) AS df FROM bt GROUP BY 1),
                nb AS (SELECT count(DISTINCT business_id) AS n FROM bt),
                nr AS (SELECT business_id, count(*) AS n FROM toks GROUP BY 1),
                scored AS (
                  SELECT bt.business_id, bt.term,
                         (bt.n::DOUBLE / nr.n) * ln((SELECT n FROM nb)::DOUBLE / df.df)
                           * (CASE WHEN contains(bt.term, ' ') THEN 1.6 ELSE 1.0 END) AS score
                  FROM bt JOIN df USING (term) JOIN nr USING (business_id)
                  WHERE df.df >= 3),
                ranked AS (SELECT *, row_number() OVER (PARTITION BY business_id ORDER BY score DESC) AS rn FROM scored)
           SELECT business_id, list(term ORDER BY score DESC) AS terms FROM ranked WHERE rn <= 12 GROUP BY 1"""
    )

    # ---- shards, cards, dossiers ----------------------------------------
    log("writing cards and dossiers")
    live = con.execute(
        "SELECT business_id, lat, lon, cats, name, area, review_count FROM business WHERE in_scope AND is_open ORDER BY business_id"
    ).fetchall()
    info = {r[0]: (r[4], r[5], r[6]) for r in live}
    by_kind: dict[str, list] = {}
    for bid, lat, lon, cats, *_ in live:
        by_kind.setdefault(kind_of(cats), []).append((bid, lat, lon))
    shards: list[list[str]] = []
    shard_kind: list[tuple[str, str]] = []
    for kind, kind_label, _ in KINDS:  # a section = one kind of place in one part of town
        if by_kind.get(kind):
            for ids in kd_shards(by_kind[kind], s.scan_shard_size):
                shards.append(ids)
                shard_kind.append((kind, kind_label))
    shard_of = {bid: (i, j) for i, ids in enumerate(shards) for j, bid in enumerate(ids)}

    cat_freq = dict(con.execute("SELECT c, count(*) FROM (SELECT unnest(cats) AS c FROM business WHERE in_scope) GROUP BY 1").fetchall())
    terms = dict(con.execute("SELECT business_id, terms FROM business_terms").fetchall())
    ledger: dict[str, list] = {}
    for bid, aspect, n, n_recent, avg_stars, n_pos, n_neg, y0, y1 in con.execute(
        "SELECT business_id, aspect, n, n_recent, avg_stars, n_pos, n_neg, y0, y1 FROM ledger WHERE source = 'kw'"
    ).fetchall():
        ledger.setdefault(bid, []).append((aspect, n, n_recent, avg_stars, n_pos, n_neg, y0, y1))
    snippets: dict[tuple[str, str], list] = {}
    for bid, aspect, rid, stars, date, sent in con.execute(
        "SELECT business_id, aspect, review_id, stars, date, sentence FROM snippet ORDER BY date DESC"
    ).fetchall():
        snippets.setdefault((bid, aspect), []).append((rid, stars, date.year, sent))
    nrev = dict(con.execute("SELECT business_id, count(*) FROM review GROUP BY 1").fetchall())
    label = {a.id: a.label for a in ASPECTS}

    cards, dossiers = [], []
    for bid, name, area, cats, price, stars, flg in con.execute(
        "SELECT business_id, name, area, cats, price, stars, flags FROM business WHERE in_scope"
    ).fetchall():
        specific = sorted((c for c in cats if c not in GENERIC), key=lambda c: cat_freq.get(c, 0))[:4] or cats[:2]
        n = nrev.get(bid, 0)
        head = f"{name} | {area} | {', '.join(specific)}"
        if price:
            head += f" | {'$' * price}"
        head += f" | {stars:g} stars, {n} reviews"
        if flg:
            head += f" | {', '.join(flg[:6])}"
        card = head + (f" | reviews mention: {', '.join(terms[bid][:10])}" if bid in terms else "")
        sh, idx = shard_of.get(bid, (None, None))
        cards.append((bid, sh, idx, card, "A"))

        lines = [f"# {head}"]
        for aspect, an, an_recent, avg, pos, neg, y0, y1 in sorted(ledger.get(bid, []), key=lambda x: -x[1]):
            share = round(100 * an / n) if n else 0
            lines.append(
                f"## {label[aspect]} [{aspect}] - {an} of {n} reviews ({share}%), {an_recent} since 2019, "
                f"{pos} positive / {neg} negative, {y0}-{y1}"
            )
            picked = sorted(snippets.get((bid, aspect), []), key=lambda x: (-(x[1] >= 4), -x[2]))
            share_neg = neg / an if an else 0
            keep = [x for x in picked if x[1] >= 4][: (1 if share_neg > 0.4 else 2)] + [x for x in picked if x[1] <= 2][:1]
            for rid, st, yr, sent in keep or picked[:2]:
                lines.append(f'- ({yr}, {st} stars) "{sent}"')
        dossiers.append((bid, "\n".join(lines), "A"))

    toc = []
    for i, ids in enumerate(shards):
        kind, kind_label = shard_kind[i]
        area_n: dict[str, int] = {}
        strong: dict[str, int] = {}
        for bid in ids:
            area_n[info[bid][1]] = area_n.get(info[bid][1], 0) + 1
            total = nrev.get(bid, 0)
            for aspect, an, *_ in ledger.get(bid, []):
                if an >= 5 and an >= 0.10 * total:
                    strong[aspect] = strong.get(aspect, 0) + 1
        areas = ", ".join(a for a, _ in sorted(area_n.items(), key=lambda x: -x[1])[:3])
        names = ", ".join(info[b][0] for b in sorted(ids, key=lambda b: -info[b][2])[:3])
        ev = ", ".join(f"{label[a].lower()} {c}" for a, c in sorted(strong.items(), key=lambda x: -x[1]) if c >= 0.12 * len(ids))
        toc.append((i, kind, kind_label, areas, len(ids),
                    f"{kind_label} | {areas} | {len(ids)} places | reviews back up: {ev or 'little so far'} | e.g. {names}"))
    con.execute("CREATE OR REPLACE TABLE section (shard INTEGER PRIMARY KEY, kind VARCHAR, label VARCHAR, areas VARCHAR, n INTEGER, text VARCHAR)")
    con.executemany("INSERT INTO section VALUES (?,?,?,?,?,?)", toc)

    con.execute("CREATE OR REPLACE TABLE card (business_id VARCHAR PRIMARY KEY, shard INTEGER, idx INTEGER, text VARCHAR, level VARCHAR)")
    con.executemany("INSERT INTO card VALUES (?,?,?,?,?)", cards)
    con.execute("CREATE OR REPLACE TABLE dossier (business_id VARCHAR PRIMARY KEY, text VARCHAR, level VARCHAR)")
    con.executemany("INSERT INTO dossier VALUES (?,?,?)", dossiers)

    # ---- full-text index (the "grep" channel and the BM25 baseline) -----
    log("building full-text index over in-scope reviews")
    con.execute("INSTALL fts")
    con.execute("LOAD fts")
    con.execute(
        """CREATE OR REPLACE TABLE review_fts AS
           SELECT r.review_id, r.business_id, r.text FROM review r JOIN business b USING (business_id) WHERE b.in_scope"""
    )
    con.execute("PRAGMA create_fts_index('review_fts', 'review_id', 'text', overwrite=1)")

    stats = con.execute(
        """SELECT (SELECT count(*) FROM card WHERE shard IS NOT NULL), (SELECT count(DISTINCT shard) FROM card),
                  (SELECT round(avg(length(text)) / 4) FROM card), (SELECT round(avg(length(text)) / 4) FROM dossier),
                  (SELECT round(quantile_cont(length(text), 0.95) / 4) FROM dossier),
                  (SELECT count(*) FROM review_aspect)"""
    ).fetchone()
    log(
        f"scan set {stats[0]:,} places in {stats[1]} shards | card ~{stats[2]:.0f} tokens | "
        f"dossier ~{stats[3]:.0f} tokens avg, ~{stats[4]:.0f} p95 | {stats[5]:,} review-aspect tags"
    )
    con.close()
    if photos:
        extract_photos()
    log("done")


def extract_photos() -> None:
    """Copy this metro's JPGs out of the Yelp photos archive in a single streaming pass."""
    s = settings()
    con = duckdb.connect(str(s.db_path), read_only=True)
    ids = [r[0] for r in con.execute("SELECT photo_id FROM photo").fetchall()]
    con.close()
    s.photos_dir.mkdir(parents=True, exist_ok=True)
    listing = s.photos_dir / "_wanted.txt"
    listing.write_text("".join(f"photos/{i}.jpg\n" for i in ids))
    log(f"extracting {len(ids):,} photos from {s.yelp_photos_zip.name}")
    unzip = subprocess.Popen(["unzip", "-p", str(s.yelp_photos_zip), "Yelp Photos/yelp_photos.tar"], stdout=subprocess.PIPE)
    tar = subprocess.run(
        ["tar", "-xf", "-", "-C", str(s.photos_dir), "--strip-components", "1", "-T", str(listing)], stdin=unzip.stdout
    )
    unzip.stdout.close()
    unzip.wait()
    listing.unlink(missing_ok=True)
    have = sum(1 for _ in s.photos_dir.glob("*.jpg"))
    log(f"photos on disk: {have:,} (tar exit {tar.returncode})")


if __name__ == "__main__":
    build(photos="--photos" in sys.argv)
