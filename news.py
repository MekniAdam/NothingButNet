"""
Fetches headlines before tip-off and turns them into features for the news arm.

The source is Google News RSS by default (--source google). GDELT's DOC API
(--source gdelt) was the first source, but it refused most requests and returned
0 articles on many days, so it couldn't cover the games with logged lines.
Neither source reaches back to the 2016-2024 training seasons, which is why the
news arm runs in temperature_window.py instead of lstm.py.

    python news.py fetch            # headlines for recent games + today's games
    python news.py build            # DistilBERT embeddings + per-game features

fetch: for each game and each team, searches for English headlines with the
  team name (e.g. "Charlotte Hornets") published in the 24 h before tip-off, up
  to 30 min before. Google items that carry only a date (no time) count as seen
  at the end of that day. Raw JSON is saved to data/news/raw_google/ (GDELT:
  data/news/raw/) as <GAME_ID>_<TEAM>.json. Finished games are skipped on
  re-runs, so it can run daily alongside log_lines.py.
build: embeds each headline with DistilBERT (mean of the last hidden layer,
  768 values) and averages them per team-game. Writes:
    data/news/headlines.parquet       one row per headline (+ embedding)
    data/news/team_game_news.parquet  GAME_ID, TEAM_ID, N_ARTICLES, EMB_0..767
  The first run downloads distilbert-base-uncased (~265 MB) into
  ~/.cache/huggingface.

To avoid leakage, a headline only counts if it was published before tip-off.
This is checked again in build, not just in the fetch.

Only the headline, URL, source and time are stored, and data/ isn't committed.
"""

import argparse
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NEWS_DIR = Path(os.environ.get("NBN_NEWS_DIR", ROOT / "data" / "news"))   # can point at test data
# Headline source. "google" (Google News RSS) is the default: GDELT's DOC API refuses most
# requests and returns 0 articles on many days. Each source keeps its own raw folder.
SOURCES = {"google": "raw_google", "gdelt": "raw"}
NEWS_SOURCE = os.environ.get("NBN_NEWS_SOURCE", "google")
RAW_DIR = NEWS_DIR / SOURCES[NEWS_SOURCE]
GOOGLE = "https://news.google.com/rss/search"
GOOGLE_PAUSE_S = 2
SCHEDULE_DIR = ROOT / "data" / "raw" / "schedule"
GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"

LOOKBACK_H = 24          # headlines from the 24 h before tip-off ...
CUTOFF_MIN = 30          # ... ending 30 min before tip-off
WINDOW_DAYS = 85         # GDELT DOC searches ~3 months back; stay inside it
PAUSE_S = 6              # GDELT asks for at most one request every 5 s ...
MAX_PAUSE_S = 120        # ... but in practice refuses much more, so the pause grows after refusals
RETRY_WAITS = [30, 60, 120, 240, 300, 300]   # waits after a refusal (~17 min total), then stop
MAX_RECORDS = 250        # the most GDELT's DOC API returns per request
KEEP_GOING_WAIT_S = 900  # with --keep-going: rest this long after GDELT keeps refusing, then retry
MODEL_NAME = "distilbert-base-uncased"
EMB_DIM = 768

INJURY_WORDS = re.compile(
    r"\b(out|injur\w*|questionable|doubtful|probable|sidelined|sprain\w*|strain\w*|"
    r"surgery|illness|sick|day-to-day|ruled|miss\w*|return\w*|rest\w*|status|available|"
    r"concussion|knee|ankle|hamstring|calf|foot|hip|shoulder|wrist)\b")


def gdelt_time(ts):
    return ts.strftime("%Y%m%d%H%M%S")


def load_schedule():
    cols = ["gameId", "gameDateTimeUTC", "seasonYear",
            "homeTeam_teamId", "homeTeam_teamTricode", "homeTeam_teamCity", "homeTeam_teamName",
            "awayTeam_teamId", "awayTeam_teamTricode", "awayTeam_teamCity", "awayTeam_teamName"]
    s = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(SCHEDULE_DIR.glob("*.parquet"))])
    s = s[~s["gameId"].str.startswith("001")].drop_duplicates("gameId")      # no preseason
    s["TIPOFF"] = pd.to_datetime(s["gameDateTimeUTC"], utc=True)
    return s


def team_rows(sched):
    """One row per (game, team) with the search phrase for that team."""
    out = []
    for side in ("home", "away"):
        t = sched[["gameId", "TIPOFF", "seasonYear"]].copy()
        t["TEAM_ID"] = sched[f"{side}Team_teamId"]
        t["TRICODE"] = sched[f"{side}Team_teamTricode"]
        t["PHRASE"] = sched[f"{side}Team_teamCity"] + " " + sched[f"{side}Team_teamName"]
        out.append(t)
    return pd.concat(out).rename(columns={"gameId": "GAME_ID"}).reset_index(drop=True)


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", " ", text.lower())


class GdeltRefused(Exception):
    pass


def query_gdelt(phrase, start, end, session):
    """One GDELT DOC request. Returns (articles, how many times it was refused first)."""
    import requests
    params = {"query": f'"{phrase}" sourcelang:english', "mode": "artlist", "format": "json",
              "maxrecords": MAX_RECORDS, "sort": "datedesc",
              "startdatetime": gdelt_time(start), "enddatetime": gdelt_time(end)}
    for refusals, wait in enumerate(RETRY_WAITS + [None]):
        try:
            r = session.get(GDELT, params=params, timeout=60)
            text = r.text.strip()
            if r.ok and text.startswith("{"):
                return json.loads(text).get("articles", []), refusals
            if r.ok and not text:                   # GDELT answers empty for zero results
                return [], refusals
        except (requests.RequestException, json.JSONDecodeError) as e:
            text = f"{type(e).__name__}: {e}"
        if wait is None:
            raise GdeltRefused(text[:80])
        print(f"    GDELT said: {text[:80]!r}; waiting {wait}s")
        time.sleep(wait)


def query_google(phrase, start, end, session):
    """Google News RSS headlines for an exact phrase, kept only if published in [start, end).

    Some items carry a date but no time (stamped 08:00 GMT, i.e. midnight Pacific). Those
    could have been published any time that day, so they count as seen 24 h later.
    """
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime
    q = f'"{phrase}" after:{(start - timedelta(days=1)):%Y-%m-%d} before:{(end + timedelta(days=1)):%Y-%m-%d}'
    for wait in [10, 30, 60, None]:
        try:
            r = session.get(GOOGLE, params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}, timeout=30)
            if r.ok:
                items = ET.fromstring(r.content).findall(".//item")
                break
            text = f"HTTP {r.status_code}"
        except Exception as e:                      # network error or bad XML
            text = f"{type(e).__name__}: {e}"
        if wait is None:
            raise GdeltRefused(text[:80])
        print(f"    Google News said: {text[:80]!r}; waiting {wait}s")
        time.sleep(wait)
    arts = []
    for it in items:
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate")).astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        seen = pub + timedelta(hours=24) if (pub.hour, pub.minute, pub.second) == (8, 0, 0) else pub
        if not (start <= seen < end):
            continue
        src = (it.findtext("source") or "").strip()
        title = (it.findtext("title") or "").strip()
        if src and title.endswith(f" - {src}"):
            title = title[: -len(src) - 3]
        arts.append({"title": title, "url": it.findtext("link"), "domain": src,
                     "seendate": seen.strftime("%Y%m%dT%H%M%SZ"), "published": pub.isoformat()})
    return arts


def fetch(args):
    import requests
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    sched = load_schedule()
    first = pd.Timestamp(args.since, tz="UTC") if args.since else pd.Timestamp(now - timedelta(days=WINDOW_DAYS))
    last = pd.Timestamp(now + timedelta(hours=args.ahead_hours))
    todo = team_rows(sched[(sched["TIPOFF"] >= first) & (sched["TIPOFF"] <= last)])
    todo = todo.sort_values("TIPOFF")
    print(f"{todo['GAME_ID'].nunique()} games, {len(todo)} team-games between "
          f"{first:%Y-%m-%d} and {last:%Y-%m-%d %H:%M} UTC")

    session = requests.Session()
    session.headers["User-Agent"] = "NothingButNet course project (research use)"
    done = skipped = 0
    pause = PAUSE_S
    for _, r in todo.iterrows():
        path = RAW_DIR / f"{r['GAME_ID']}_{r['TRICODE']}.json"
        end_wanted = r["TIPOFF"] - timedelta(minutes=CUTOFF_MIN)
        end = min(end_wanted, pd.Timestamp(now))
        if path.exists():
            old = json.loads(path.read_text())
            if pd.Timestamp(old["window_end"]) >= end_wanted or pd.Timestamp(old["window_end"]) >= end:
                skipped += 1
                continue                          # already complete (or nothing new yet)
        start = r["TIPOFF"] - timedelta(hours=LOOKBACK_H)
        if end <= start:
            continue
        arts = None
        while arts is None:
            try:
                if NEWS_SOURCE == "google":
                    arts, refusals = query_google(r["PHRASE"], start, end, session), 0
                else:
                    arts, refusals = query_gdelt(r["PHRASE"], start, end, session)
            except GdeltRefused as e:
                if not args.keep_going:
                    print(f"GDELT kept refusing for ~17 min ({e}). Stopping here; saved games are kept, "
                          f"so run it again later to continue.")
                    break
                print(f"GDELT kept refusing for ~17 min ({e}). Sleeping {KEEP_GOING_WAIT_S // 60} min, "
                      f"then trying again ({datetime.now():%H:%M})")
                time.sleep(KEEP_GOING_WAIT_S)
                session = requests.Session()
                session.headers["User-Agent"] = "NothingButNet course project (research use)"
        if arts is None:
            break
        # Refused first: slow down. Went straight through: speed back up a little.
        pause = min(pause * 2, MAX_PAUSE_S) if refusals else max(PAUSE_S, pause * 0.8)
        if NEWS_SOURCE == "google":
            pause = GOOGLE_PAUSE_S
        path.write_text(json.dumps({
            "GAME_ID": r["GAME_ID"], "TEAM_ID": int(r["TEAM_ID"]), "TRICODE": r["TRICODE"],
            "phrase": r["PHRASE"], "tipoff": r["TIPOFF"].isoformat(),
            "window_start": start.isoformat(), "window_end": end.isoformat(),
            "fetched_at": now.isoformat(), "source": NEWS_SOURCE, "articles": arts}))
        done += 1
        print(f"  {r['TIPOFF']:%Y-%m-%d} {r['TRICODE']:<3} {len(arts):3d} articles"
              f"   (next request in {pause:.0f}s)")
        if args.limit and done >= args.limit:
            break
        time.sleep(pause)
    print(f"fetched {done}, already complete {skipped}; raw files in {RAW_DIR}")


def load_headlines():
    """All fetched headlines, one row each, only those seen before tip-off."""
    rows = []
    for f in sorted(RAW_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        tip = pd.Timestamp(d["tipoff"])
        for a in d["articles"]:
            seen = pd.to_datetime(a.get("seendate"), format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce")
            if pd.isna(seen) or seen >= tip:      # leakage guard
                continue
            rows.append({"GAME_ID": d["GAME_ID"], "TEAM_ID": d["TEAM_ID"], "TRICODE": d["TRICODE"],
                         "TIPOFF": tip, "SEEN": seen, "title": a.get("title", "").strip(),
                         "domain": a.get("domain"), "url": a.get("url")})
    h = pd.DataFrame(rows)
    if h.empty:
        return h
    h = h[h["title"] != ""]
    return h.drop_duplicates(["GAME_ID", "TEAM_ID", "title"]).reset_index(drop=True)


def fetched_team_games():
    """(GAME_ID, TEAM_ID) pairs whose fetch window is complete, even with 0 articles."""
    rows = []
    for f in RAW_DIR.glob("*.json"):
        d = json.loads(f.read_text())
        complete = pd.Timestamp(d["window_end"]) >= pd.Timestamp(d["tipoff"]) - timedelta(minutes=CUTOFF_MIN)
        rows.append({"GAME_ID": d["GAME_ID"], "TEAM_ID": d["TEAM_ID"], "complete": complete})
    return pd.DataFrame(rows, columns=["GAME_ID", "TEAM_ID", "complete"])


def embed_titles(titles, batch=64):
    """DistilBERT mean-pooled embeddings (n, 768)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(titles), batch):
            enc = tok(titles[i:i + batch], padding=True, truncation=True, max_length=48,
                      return_tensors="pt")
            hidden = model(**enc).last_hidden_state                 # (b, tokens, 768)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())  # mean over real tokens
            print(f"  embedded {min(i + batch, len(titles))}/{len(titles)}", end="\r")
    print()
    return np.concatenate(out).astype(np.float32)


def build(args):
    h = load_headlines()
    if h.empty:
        raise SystemExit("no headlines yet: run  python news.py fetch  first")
    cache_path = NEWS_DIR / "title_embeddings.parquet"
    cache = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=["title"])
    new = sorted(set(h["title"]) - set(cache["title"]))
    if new:
        print(f"embedding {len(new)} new headlines with {MODEL_NAME}")
        emb = embed_titles(new)
        add = pd.DataFrame(emb, columns=[f"EMB_{i}" for i in range(EMB_DIM)])
        add.insert(0, "title", new)
        cache = pd.concat([cache, add], ignore_index=True)
        cache.to_parquet(cache_path, index=False)
    h.to_parquet(NEWS_DIR / "headlines.parquet", index=False)

    emb_cols = [f"EMB_{i}" for i in range(EMB_DIM)]
    he = h.merge(cache, on="title", how="left")
    per_game = he.groupby(["GAME_ID", "TEAM_ID"])[emb_cols].mean()
    per_game.insert(0, "N_ARTICLES", he.groupby(["GAME_ID", "TEAM_ID"]).size())
    # team-games fetched completely but with zero articles: N_ARTICLES = 0, embedding 0
    tg = fetched_team_games()
    tg = tg[tg["complete"]].set_index(["GAME_ID", "TEAM_ID"]).drop(columns="complete")
    per_game = tg.join(per_game, how="left").fillna(0.0).reset_index()
    per_game.to_parquet(NEWS_DIR / "team_game_news.parquet", index=False)
    print(f"{len(h):,} headlines, {len(per_game):,} complete team-games "
          f"({(per_game['N_ARTICLES'] == 0).mean():.0%} with no articles) -> "
          f"{NEWS_DIR / 'team_game_news.parquet'}")


def player_mentions(rows, headlines):
    """For each player-game row: headlines naming him, and those that also use an injury word.

    rows needs PLAYER_NAME, GAME_ID, TEAM_ID. Matching is on the normalized last name
    (or full name when the last name is short, e.g. "Ja Morant" -> "ja morant").
    """
    by_game = {}
    for (gid, tid), grp in headlines.groupby(["GAME_ID", "TEAM_ID"]):
        by_game[(gid, tid)] = [normalize(t) for t in grp["title"]]
    mentions, injury = np.zeros(len(rows)), np.zeros(len(rows))
    for i, (name, gid, tid) in enumerate(zip(rows["PLAYER_NAME"], rows["GAME_ID"], rows["TEAM_ID"])):
        titles = by_game.get((gid, tid))
        if not titles:
            continue
        parts = normalize(name).split()
        parts = [p for p in parts if p not in {"jr", "sr", "ii", "iii", "iv"}]
        key = parts[-1] if parts and len(parts[-1]) >= 4 else " ".join(parts)
        pat = re.compile(rf"\b{re.escape(key)}\b")
        hits = [t for t in titles if pat.search(t)]
        mentions[i] = len(hits)
        injury[i] = sum(bool(INJURY_WORDS.search(t)) for t in hits)
    return mentions, injury


def main():
    global NEWS_SOURCE, RAW_DIR
    ap = argparse.ArgumentParser(description="Pre-game headlines (Google News or GDELT) -> news features")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download headlines before each recent tip-off")
    f.add_argument("--since", help="first game date (default: GDELT's ~3-month window)")
    f.add_argument("--ahead-hours", type=float, default=24, help="also fetch games tipping off this soon")
    f.add_argument("--limit", type=int, default=0, help="stop after this many requests (testing)")
    f.add_argument("--keep-going", action="store_true",
                   help="never give up on refusals: rest 15 min and retry until every game is fetched")
    sub.add_parser("build", help="embed headlines and build per-game features")
    ap.add_argument("--source", choices=list(SOURCES), default=NEWS_SOURCE,
                    help=f"headline source (default {NEWS_SOURCE}); each keeps its own raw folder")
    args = ap.parse_args()
    NEWS_SOURCE, RAW_DIR = args.source, NEWS_DIR / SOURCES[args.source]
    print(f"source: {NEWS_SOURCE} ({RAW_DIR})")
    {"fetch": fetch, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
