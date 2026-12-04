"""
match_lines.py - Turn the logged sportsbook lines into one clean line per player-game.

Reads:  data/lines/player_points_lines.csv     (written daily by log_lines.py)
        data/raw/schedule/, data/raw/player_gamelogs/   (written by setup_data.py)
Writes: data/lines/book_lines.csv       one MAIN line per bookmaker x player x game
        data/lines/consensus_lines.csv  one line per player x game (all books combined)
        data/lines/unmatched_names.csv  player names we could not map (fix with ALIASES)

Run from the project root (after log_lines.py, and after setup_data.py has
refreshed the box scores if you want actual points filled in):
    python match_lines.py

Steps:
  1. Event -> GAME_ID     home team name + tip-off time matched to the NBA schedule
  2. Name  -> PLAYER_ID   normalized names ("Luka Dončić" == "luka doncic"), looked up
                          first among players of the two teams, then all players
  3. Main line            some books post several lines per player (alternate lines).
                          The main line is the one whose Over and Under prices are
                          closest to even.
  4. Vig-free probability raw implied probabilities of Over + Under add up to more
                          than 1 (the bookmaker's margin, "vig"). Dividing each by
                          their sum gives the market's fair P(over).
  5. Consensus            median main line across books, average fair P(over) of the
                          books posting that line, and the best available prices
  6. Actual points        filled in from the box scores once the game has been played

Only the LAST snapshot taken before tip-off is used for each game, so a line
never contains information from after the game started.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LINES_DIR = ROOT / "data" / "lines"
RAW = ROOT / "data" / "raw"
LINES_CSV = LINES_DIR / "player_points_lines.csv"

MAX_TIPOFF_GAP_H = 3     # odds tip-off vs schedule tip-off may differ by a few minutes

# Names that normalization alone can't fix: sportsbook name -> NBA.com name.
# Add entries here when unmatched_names.csv lists someone.
ALIASES = {
    "herb jones": "herbert jones",
    "bj boston": "brandon boston",
    "carlton carrington": "bub carrington",
    "james huff": "jay huff",
    "kenyon martin": "kj martin",
    "moe wagner": "moritz wagner",
    "mohamed bamba": "mo bamba",
    "nicolas claxton": "nic claxton",
    "ron holland": "ronald holland",
    "vincent williams": "vince williams",
}


# ------------------------------------------------------------------ helpers
def normalize_name(name):
    """'Luka Dončić Jr.' -> 'luka doncic'. Lowercase, no accents, punctuation or suffixes."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z ]", "", name.lower().replace("-", " "))
    words = [w for w in name.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    name = " ".join(words)
    return ALIASES.get(name, name)


def implied_prob(american):
    """American odds -> implied probability. -110 -> 0.524, +150 -> 0.400."""
    a = np.asarray(american, dtype=float)
    m = np.abs(a)
    return np.where(a < 0, m, 100) / (m + 100)


def decimal_odds(american):
    """American odds -> decimal payout per 1 unit staked (stake included). -110 -> 1.909."""
    a = np.asarray(american, dtype=float)
    return np.where(a < 0, 1 + 100 / np.where(a < 0, -a, 1), 1 + a / 100)


def read_all(folder, pattern):
    files = sorted(folder.glob(pattern))
    if not files:
        raise SystemExit(f"No files matching {folder / pattern}. Run setup_data.py first.")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ------------------------------------------------------------------ 1. events -> GAME_ID
def match_games(lines):
    sched = read_all(RAW / "schedule", "schedule_*.parquet")
    sched = sched[["gameId", "gameDateTimeUTC", "homeTeam_teamName", "homeTeam_teamTricode",
                   "awayTeam_teamName", "awayTeam_teamTricode"]].copy()
    sched["tip"] = pd.to_datetime(sched["gameDateTimeUTC"], utc=True, errors="coerce")
    sched = sched.dropna(subset=["homeTeam_teamName", "awayTeam_teamName", "tip"])  # e.g. TBD playoff games
    sched = sched[(sched["homeTeam_teamName"] != "") & (sched["awayTeam_teamName"] != "")]

    events = lines[["event_id", "commence_time", "home_team", "away_team"]].drop_duplicates("event_id")
    rows = []
    for ev in events.itertuples():
        tip = pd.Timestamp(ev.commence_time)
        # "Los Angeles Lakers" ends with "Lakers"; "Portland Trail Blazers" with "Trail Blazers"
        home_ok = np.array([ev.home_team.endswith(n) for n in sched["homeTeam_teamName"]])
        away_ok = np.array([ev.away_team.endswith(n) for n in sched["awayTeam_teamName"]])
        cand = sched[home_ok & away_ok]
        gap = (cand["tip"] - tip).abs()
        cand = cand[gap <= pd.Timedelta(hours=MAX_TIPOFF_GAP_H)]
        if len(cand) == 1:
            g = cand.iloc[0]
            rows.append({"event_id": ev.event_id, "GAME_ID": g["gameId"],
                         "HOME_TRICODE": g["homeTeam_teamTricode"],
                         "AWAY_TRICODE": g["awayTeam_teamTricode"]})
        else:
            print(f"  could not match event {ev.home_team} vs {ev.away_team} at {tip} "
                  f"({len(cand)} schedule candidates)")
    return pd.DataFrame(rows, columns=["event_id", "GAME_ID", "HOME_TRICODE", "AWAY_TRICODE"])


# ------------------------------------------------------------------ 2. names -> PLAYER_ID
def build_player_lookup():
    """Player names (normalized) with their most recent team, newest seasons first."""
    logs = read_all(RAW / "player_gamelogs", "player_*.parquet")
    logs = logs.sort_values("GAME_DATE")
    latest = logs.groupby("PLAYER_ID").tail(1)[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_DATE"]]
    latest = latest.assign(NAME_KEY=latest["PLAYER_NAME"].map(normalize_name))
    return latest, logs


def match_players(df, lookup):
    """Add PLAYER_ID: same-name player on one of the two teams first, else unique name league-wide."""
    by_name = lookup.groupby("NAME_KEY")
    ids, how = [], []
    for name_key, home, away in zip(df["NAME_KEY"], df["HOME_TRICODE"], df["AWAY_TRICODE"]):
        if name_key not in by_name.groups:
            ids.append(np.nan); how.append("not found")
            continue
        cand = by_name.get_group(name_key)
        on_team = cand[cand["TEAM_ABBREVIATION"].isin([home, away])]
        if len(on_team) == 1:
            ids.append(on_team["PLAYER_ID"].iloc[0]); how.append("name+team")
        elif len(cand) == 1:
            ids.append(cand["PLAYER_ID"].iloc[0]); how.append("name only")   # e.g. traded recently
        else:
            # several players share the name: take the most recent one
            ids.append(cand.sort_values("GAME_DATE")["PLAYER_ID"].iloc[-1]); how.append("name, newest")
    return df.assign(PLAYER_ID=pd.array(ids, dtype="Int64"), MATCH=how)


# ------------------------------------------------------------------ 3-4. main line per book
def book_main_lines(lines):
    """One row per snapshot x event x book x player: the line with prices closest to even."""
    key = ["snapshot_utc", "event_id", "bookmaker", "player_name", "line"]
    wide = lines.pivot_table(index=key, columns="side", values="price_american",
                             aggfunc="first").reset_index()
    wide = wide.dropna(subset=["Over", "Under"])              # need both sides to remove the vig
    wide = wide.rename(columns={"Over": "price_over", "Under": "price_under"})
    p_o, p_u = implied_prob(wide["price_over"]), implied_prob(wide["price_under"])
    wide["vig"] = p_o + p_u - 1
    wide["p_over_fair"] = p_o / (p_o + p_u)
    wide["dist_from_even"] = (wide["p_over_fair"] - 0.5).abs()
    group = ["snapshot_utc", "event_id", "bookmaker", "player_name"]
    wide["n_lines_posted"] = wide.groupby(group)["line"].transform("size")
    main = wide.sort_values("dist_from_even").groupby(group).head(1)
    return main.drop(columns="dist_from_even")


# ------------------------------------------------------------------ 5. consensus
def consensus(book):
    rows = []
    for (gid, pid), g in book.groupby(["GAME_ID", "PLAYER_ID"]):
        line = g["line"].median()
        # median of an even number of books can fall between lines (e.g. 22.75): use the
        # most common line among the books nearest the median instead
        at = g[g["line"] == line]
        if at.empty:
            nearest = (g["line"] - line).abs()
            line = g.loc[nearest == nearest.min(), "line"].mode().iloc[0]
            at = g[g["line"] == line]
        rows.append({
            "GAME_ID": gid, "PLAYER_ID": pid,
            "PLAYER_NAME": g["PLAYER_NAME"].iloc[0], "commence_time": g["commence_time"].iloc[0],
            "n_books": g["bookmaker"].nunique(), "n_books_at_line": len(at),
            "line": line, "line_min": g["line"].min(), "line_max": g["line"].max(),
            "p_over_market": at["p_over_fair"].mean(),
            "avg_vig": at["vig"].mean(),
            # best prices at the consensus line (for ROI: you'd bet at the best book)
            "best_price_over": at["price_over"].max(), "best_book_over": at.loc[at["price_over"].idxmax(), "bookmaker"],
            "best_price_under": at["price_under"].max(), "best_book_under": at.loc[at["price_under"].idxmax(), "bookmaker"],
            "snapshot_utc": g["snapshot_utc"].iloc[0],
        })
    out = pd.DataFrame(rows)
    out["dec_odds_over"] = decimal_odds(out["best_price_over"])
    out["dec_odds_under"] = decimal_odds(out["best_price_under"])
    return out


# ------------------------------------------------------------------ main
def main():
    global LINES_DIR, LINES_CSV
    import argparse
    ap = argparse.ArgumentParser(description="Match logged lines to games, players and results.")
    ap.add_argument("--history", action="store_true",
                    help="use the backfilled lines in data/lines/history/ (backfill_lines.py); "
                         "outputs are written there too, apart from the live logs")
    ap.add_argument("--dir", help="any other lines folder, e.g. data/lines/history_morning")
    args = ap.parse_args()
    if args.history or args.dir:
        LINES_DIR = (ROOT / args.dir).resolve() if args.dir else LINES_DIR / "history"
        LINES_CSV = LINES_DIR / "player_points_lines.csv"
    if not LINES_CSV.exists():
        raise SystemExit(f"{LINES_CSV} not found. Run log_lines.py (or backfill_lines.py) first.")
    lines = pd.read_csv(LINES_CSV)
    print(f"logged rows: {len(lines):,}  snapshots: {lines['snapshot_utc'].nunique()}  "
          f"games: {lines['event_id'].nunique()}")

    # Only snapshots taken BEFORE tip-off, and only the latest of those per game
    snap = pd.to_datetime(lines["snapshot_utc"], utc=True)
    tip = pd.to_datetime(lines["commence_time"], utc=True)
    lines = lines[snap < tip]
    last = lines.groupby("event_id")["snapshot_utc"].transform("max")
    lines = lines[lines["snapshot_utc"] == last]

    # 1. games
    games = match_games(lines)
    print(f"games matched to the NBA schedule: {len(games)} / {lines['event_id'].nunique()}")

    # 3-4. main line per book
    book = book_main_lines(lines)
    book = book.merge(lines[["event_id", "commence_time"]].drop_duplicates(), on="event_id")
    book = book.merge(games, on="event_id")                    # drops unmatched games

    # 2. players
    lookup, logs = build_player_lookup()
    book["NAME_KEY"] = book["player_name"].map(normalize_name)
    book = match_players(book, lookup)
    names = lookup.set_index("PLAYER_ID")["PLAYER_NAME"]
    book["PLAYER_NAME"] = book["PLAYER_ID"].map(names)

    unmatched = book[book["PLAYER_ID"].isna()]
    players = book[["player_name", "MATCH"]].drop_duplicates("player_name")
    print(f"player names matched: {(players['MATCH'] != 'not found').sum()} / {len(players)}  "
          f"({players['MATCH'].value_counts().to_dict()})")
    (unmatched[["player_name", "NAME_KEY", "HOME_TRICODE", "AWAY_TRICODE"]]
     .drop_duplicates("player_name").to_csv(LINES_DIR / "unmatched_names.csv", index=False))
    if len(unmatched):
        print(f"  unmatched names saved to {LINES_DIR / 'unmatched_names.csv'} "
              f"(add them to ALIASES): {sorted(unmatched['player_name'].unique())[:10]}")
    book = book[book["PLAYER_ID"].notna()]
    print(f"books posting several lines for a player: "
          f"{(book['n_lines_posted'] > 1).mean():.0%} of book-player pairs (main line kept)")

    # 5. consensus
    cons = consensus(book)

    # 6. actual points, once the game is in the box scores (DNP = no row = stays empty)
    pts = logs[["GAME_ID", "PLAYER_ID", "PTS", "MIN"]].drop_duplicates(["GAME_ID", "PLAYER_ID"])
    cons = cons.merge(pts, on=["GAME_ID", "PLAYER_ID"], how="left")
    cons["result"] = np.select([cons["PTS"] > cons["line"], cons["PTS"] < cons["line"],
                                cons["PTS"] == cons["line"]], ["over", "under", "push"], default="")

    book_cols = ["snapshot_utc", "commence_time", "GAME_ID", "event_id", "PLAYER_ID", "PLAYER_NAME",
                 "player_name", "MATCH", "bookmaker", "line", "price_over", "price_under",
                 "vig", "p_over_fair", "n_lines_posted"]
    book[book_cols].sort_values(["commence_time", "GAME_ID", "PLAYER_NAME", "bookmaker"]) \
        .to_csv(LINES_DIR / "book_lines.csv", index=False)
    cons.sort_values(["commence_time", "GAME_ID", "PLAYER_NAME"]) \
        .to_csv(LINES_DIR / "consensus_lines.csv", index=False)

    played = cons["PTS"].notna()
    print(f"\nconsensus lines: {len(cons):,} player-games  "
          f"(median {cons['n_books'].median():.0f} books each, avg vig {cons['avg_vig'].mean():.1%})")
    print(f"with actual points so far: {played.sum():,}  "
          f"(the rest are not played yet / not downloaded: re-run setup_data.py)")
    if played.any():
        print("results:", cons.loc[played, "result"].value_counts().to_dict())
    print(f"saved book_lines.csv and consensus_lines.csv in {LINES_DIR}")


if __name__ == "__main__":
    main()
