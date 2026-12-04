"""
backfill_lines.py - Download HISTORICAL odds (paid Odds API plan) for past games.

Why: log_lines.py can only save lines from today onward. The paid plan's historical
endpoints give pre-game snapshots for past games, so we can get real lines for the
whole validation season (2024-25) instead of a few weeks of logs.

What it downloads, per game day of the chosen season (games come from our local
NBA schedule, data/raw/schedule/):
  1. Game odds  (spreads, totals) for ALL games of the day in one snapshot,
     taken MINUTES_BEFORE minutes before the day's first tip-off.
       cost: 10 x 2 markets x 1 region = 20 credits per game DAY
     This response also gives each game's Odds API event id, needed for step 2.
  2. player_points lines per game, in a snapshot MINUTES_BEFORE minutes before
     that game's tip-off.
       cost: 10 x 1 market x 1 region = 10 credits per GAME
     (if --skip-game-odds is used, the event ids come from the events endpoint
      instead: 1 credit per game day)

Outputs (data/lines/history/, NOT committed, kept apart from the live logs):
  raw/                       every raw API response (resume markers too)
  player_points_lines.csv    same columns as log_lines.py -> python match_lines.py --history
  game_lines.csv             one row per event x book x market x outcome

Safety:
  * --max-credits stops the run BEFORE a call would go past the cap (default 100)
  * already-downloaded days and games are skipped, so re-running never pays twice
  * --dry-run prints the plan and its estimated cost without calling the API

    python backfill_lines.py --dry-run                                    # whole 2024-25, cost estimate
    python backfill_lines.py --start 2025-01-15 --end 2025-01-15 --max-games 5   # small test
    python backfill_lines.py --max-credits 16000                          # the full season

Morning (softer) lines for a random sample of game days, kept in their own folder:
    python backfill_lines.py --props-at 16:00 --sample-days 50 --skip-game-odds \
        --out-dir data/lines/history_morning --max-credits 4000
  --props-at HH:MM  snapshot props at this UTC time on game day (16:00 UTC = 11:00 ET
                    in winter) instead of MINUTES_BEFORE before tip-off (never later than that)
  Event ids are taken from the main backfill's raw files, so no game-odds calls are needed.

Historical data starts June 2020 for game odds and May 2023 for player props.
"""

import argparse
import csv
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from log_lines import CSV_COLUMNS, SPORT, flatten, get, iso, load_api_key

ROOT = Path(__file__).resolve().parent
SCHED_DIR = ROOT / "data" / "raw" / "schedule"
HIST_DIR = ROOT / "data" / "lines" / "history"
RAW_DIR = HIST_DIR / "raw"
DEFAULT_RAW = RAW_DIR          # event ids already saved by the main backfill are reused from here
PROPS_CSV = HIST_DIR / "player_points_lines.csv"
GAMES_CSV = HIST_DIR / "game_lines.csv"

REGIONS = "us"
GAME_MARKETS = "spreads,totals"
PROP_MARKET = "player_points"
MINUTES_BEFORE = 15            # snapshot this long before tip-off
MAX_TIPOFF_GAP_H = 3           # schedule tip vs Odds API commence_time
# Documented costs, used for the cap check and the dry-run estimate.
# The real cost of each call is read from the x-requests-last header.
COST_GAME_ODDS = 10 * len(GAME_MARKETS.split(","))   # per game day
COST_PROPS = 10                                       # per game
COST_EVENTS = 1                                       # per game day

GAME_COLUMNS = [
    "snapshot_utc", "event_id", "commence_time", "home_team", "away_team",
    "bookmaker", "market", "market_last_update", "outcome", "point", "price_american",
]


# ------------------------------------------------------------------ schedule
def load_games(season, start, end, playoffs):
    """Our NBA schedule -> one row per game with its UTC tip-off and Eastern game date."""
    path = SCHED_DIR / f"schedule_{season}.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run setup_data.py first.")
    s = pd.read_parquet(path)
    # gameId prefix: 001 preseason, 002 regular season, 004 playoffs, 005 play-in
    kinds = ("002", "004", "005") if playoffs else ("002",)
    s = s[s["gameId"].str[:3].isin(kinds)].copy()
    s["tip"] = pd.to_datetime(s["gameDateTimeUTC"], utc=True, errors="coerce")
    s["day"] = pd.to_datetime(s["gameDateEst"]).dt.date
    s = s.dropna(subset=["tip"])
    if start:
        s = s[s["day"] >= pd.Timestamp(start).date()]
    if end:
        s = s[s["day"] <= pd.Timestamp(end).date()]
    return s[["gameId", "day", "tip", "homeTeam_teamName", "awayTeam_teamName"]] \
        .sort_values("tip").reset_index(drop=True)


def find_event(game, events):
    """Schedule game -> Odds API event with the same teams and a tip-off within a few hours."""
    for ev in events:
        same_teams = (ev["home_team"].endswith(game.homeTeam_teamName)
                      and ev["away_team"].endswith(game.awayTeam_teamName))
        gap = abs(pd.Timestamp(ev["commence_time"]) - game.tip)
        if same_teams and gap <= pd.Timedelta(hours=MAX_TIPOFF_GAP_H):
            return ev
    return None


# ------------------------------------------------------------------ output
def append_csv(path, columns, rows):
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def flatten_game_odds(events, snapshot_utc):
    """Game-odds snapshot -> one row per event x book x market x outcome."""
    rows = []
    for ev in events:
        for book in ev.get("bookmakers", []):
            for m in book.get("markets", []):
                for out in m.get("outcomes", []):
                    rows.append({
                        "snapshot_utc": snapshot_utc, "event_id": ev["id"],
                        "commence_time": ev["commence_time"],
                        "home_team": ev["home_team"], "away_team": ev["away_team"],
                        "bookmaker": book["key"], "market": m["key"],
                        "market_last_update": m.get("last_update", ""),
                        "outcome": out.get("name", ""),        # team name, or Over/Under
                        "point": out.get("point", ""),         # spread / total; empty for h2h
                        "price_american": out.get("price", ""),
                    })
    return rows


class Budget:
    """Tracks credits actually spent (x-requests-last) and refuses calls past the cap."""

    def __init__(self, cap):
        self.cap, self.spent, self.remaining = cap, 0, "?"

    def allows(self, expected):
        return self.spent + expected <= self.cap

    def record(self, headers, expected):
        last = headers.get("x-requests-last")
        self.spent += int(float(last)) if last not in (None, "") else expected
        self.remaining = headers.get("x-requests-remaining", self.remaining)
        return last


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Backfill historical NBA odds (paid Odds API plan).")
    ap.add_argument("--season", default="2024-25")
    ap.add_argument("--start", help="first game day, YYYY-MM-DD (Eastern date)")
    ap.add_argument("--end", help="last game day, YYYY-MM-DD (Eastern date)")
    ap.add_argument("--playoffs", action="store_true", help="include play-in and playoff games")
    ap.add_argument("--max-games", type=int, help="download props for at most this many games")
    ap.add_argument("--max-credits", type=int, default=100,
                    help="hard cap on credits this run may spend (default 100)")
    ap.add_argument("--skip-game-odds", action="store_true",
                    help="no spreads/totals; get event ids from the 1-credit events endpoint")
    ap.add_argument("--skip-props", action="store_true", help="only download game odds")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and cost, call nothing")
    ap.add_argument("--props-at", help="take prop snapshots at this UTC time on game day, HH:MM")
    ap.add_argument("--sample-days", type=int, help="random sample of this many game days")
    ap.add_argument("--seed", type=int, default=42, help="seed for --sample-days")
    ap.add_argument("--out-dir", help="output folder (default data/lines/history)")
    args = ap.parse_args()

    global RAW_DIR, PROPS_CSV, GAMES_CSV
    if args.out_dir:
        out = (ROOT / args.out_dir).resolve()
        RAW_DIR, PROPS_CSV, GAMES_CSV = out / "raw", out / "player_points_lines.csv", out / "game_lines.csv"

    games = load_games(args.season, args.start, args.end, args.playoffs)
    if args.sample_days:
        all_days = sorted(games["day"].unique())
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(len(all_days), size=min(args.sample_days, len(all_days)), replace=False)
        games = games[games["day"].isin([all_days[i] for i in keep])].reset_index(drop=True)
    if args.max_games is not None:
        games = games.head(args.max_games)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # what's already downloaded (resume)
    days_done = {p.name.split("_")[0] for d in {RAW_DIR, DEFAULT_RAW} for p in d.glob("*_games.json")}
    games_done = {p.name.split("_")[0] for p in RAW_DIR.glob("*_props.json")}
    days = sorted(games["day"].unique())
    new_days = [d for d in days if str(d) not in days_done]
    new_games = games[~games["gameId"].isin(games_done)]

    per_day = COST_EVENTS if args.skip_game_odds else COST_GAME_ODDS
    est = len(new_days) * per_day + (0 if args.skip_props else len(new_games) * COST_PROPS)
    print(f"season {args.season}: {len(days)} game days, {len(games)} games selected "
          f"({len(games) - len(new_games)} games / {len(days) - len(new_days)} days already done)")
    print(f"estimated cost: ~{est:,} credits  (cap this run: {args.max_credits:,})")
    if args.dry_run:
        return

    key = load_api_key()
    budget = Budget(args.max_credits)
    n_props = n_prop_rows = n_missing = 0

    for day in days:
        todays = games[games["day"] == day]
        if todays["gameId"].isin(games_done).all() and str(day) in days_done:
            continue
        when = iso(todays["tip"].min() - timedelta(minutes=MINUTES_BEFORE))
        day_file = RAW_DIR / f"{day}_games.json"
        saved = [f for f in (day_file, DEFAULT_RAW / f"{day}_games.json") if f.exists()]

        # 1. game odds (or the event list) for the day -> event ids
        if saved:
            events = json.loads(saved[0].read_text())["data"]
        else:
            expected = per_day
            if not budget.allows(expected):
                print(f"\nstopping: next call would pass the {args.max_credits}-credit cap")
                break
            if args.skip_game_odds:
                path, params = f"/historical/sports/{SPORT}/events", {"apiKey": key, "date": when}
            else:
                path, params = f"/historical/sports/{SPORT}/odds", {
                    "apiKey": key, "date": when, "regions": REGIONS, "markets": GAME_MARKETS,
                    "oddsFormat": "american", "dateFormat": "iso"}
            try:
                resp, headers = get(path, params)
            except Exception as err:
                print(f"{day}: game odds failed: {err}")
                continue
            cost = budget.record(headers, expected)
            events = resp.get("data", [])
            day_file.write_text(json.dumps(resp, indent=1))
            if not args.skip_game_odds:
                rows = flatten_game_odds(events, resp.get("timestamp", when))
                append_csv(GAMES_CSV, GAME_COLUMNS, rows)
                print(f"{day}: game odds snapshot {resp.get('timestamp')}  "
                      f"{len(events)} events, {len(rows)} rows (cost {cost})")
            else:
                print(f"{day}: event list snapshot {resp.get('timestamp')}  "
                      f"{len(events)} events (cost {cost})")

        if args.skip_props:
            continue

        # 2. player_points per game, just before its own tip-off
        for g in todays.itertuples():
            if g.gameId in games_done:
                continue
            ev = find_event(g, events)
            if ev is None:
                print(f"  {g.awayTeam_teamName} @ {g.homeTeam_teamName}: no Odds API event found")
                n_missing += 1
                continue
            if not budget.allows(COST_PROPS):
                print(f"\nstopping: next call would pass the {args.max_credits}-credit cap")
                break
            g_when = g.tip - timedelta(minutes=MINUTES_BEFORE)
            if args.props_at:
                hh, mm = map(int, args.props_at.split(":"))
                g_when = min(g_when, pd.Timestamp(str(g.day), tz="UTC") + pd.Timedelta(hours=hh, minutes=mm))
            g_when = iso(g_when)
            try:
                resp, headers = get(f"/historical/sports/{SPORT}/events/{ev['id']}/odds", {
                    "apiKey": key, "date": g_when, "regions": REGIONS, "markets": PROP_MARKET,
                    "oddsFormat": "american", "dateFormat": "iso"})
            except Exception as err:
                print(f"  {g.awayTeam_teamName} @ {g.homeTeam_teamName}: {err}")
                continue
            cost = budget.record(headers, COST_PROPS)
            (RAW_DIR / f"{g.gameId}_props.json").write_text(json.dumps(resp, indent=1))
            data = resp.get("data") or {}
            rows = flatten(data, resp.get("timestamp", g_when)) if data else []
            append_csv(PROPS_CSV, CSV_COLUMNS, rows)
            n_props += 1
            n_prop_rows += len(rows)
            n_players = len({r["player_name"] for r in rows})
            print(f"  {g.awayTeam_teamName} @ {g.homeTeam_teamName}: snapshot "
                  f"{resp.get('timestamp')}  {n_players} players, {len(rows)} rows (cost {cost})")
        else:
            continue
        break                                   # inner loop hit the cap

    print(f"\nprops downloaded for {n_props} games ({n_prop_rows:,} rows), "
          f"{n_missing} games without an event match")
    print(f"credits spent this run: {budget.spent}   remaining on the plan: {budget.remaining}")
    out = RAW_DIR.parent.relative_to(ROOT)
    print(f"outputs in {out}/  ->  next: python match_lines.py --dir {out}")


if __name__ == "__main__":
    main()
