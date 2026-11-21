"""
Availability features for the injury arm.

nba_api doesn't have historical injury reports, so availability is inferred
from the box scores, only using games before the one being predicted:

  OWN_MISSED     team games the player missed right before this one (0 if he
                 played the last one, capped at 10). Players coming back from
                 an absence often have limited minutes.
  MATES_OUT      rotation teammates who didn't play in the team's previous game
                 (probably still out).
  MATES_OUT_MIN  those teammates' combined minutes per game, i.e. how many
                 minutes are up for grabs.

A rotation teammate played in at least 5 of the team's last 10 games this
season, averaged 15+ minutes in them, and last played for this team (so a
traded player doesn't count as "out" for his old team).

Limitations:
  * Missing the previous game is only a proxy for an injury. Rest days and
    coach's decisions look the same.
  * A player who got hurt in the previous game but still played isn't caught.

Used by lstm.py (--arm injury) and temperature_window.py. Run it directly to see
how often each feature is non-zero:
    python availability.py
"""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

INJURY_COLS = ["OWN_MISSED", "MATES_OUT", "MATES_OUT_MIN"]

ROTATION_WINDOW = 10     # look at the team's last N games
ROTATION_MIN_GAMES = 5   # ... played in at least this many of them
ROTATION_MIN_MINUTES = 15
OWN_MISSED_CAP = 10


def _team_game_index(df):
    """Position of each (TEAM_ID, GAME_ID) in that team's season, in date order."""
    tg = (df[["TEAM_ID", "GAME_ID", "GAME_DATE", "SEASON"]]
          .drop_duplicates(["TEAM_ID", "GAME_ID"])
          .sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]))
    tg["TEAM_GAME_IDX"] = tg.groupby(["TEAM_ID", "SEASON"]).cumcount()
    return tg.set_index(["TEAM_ID", "GAME_ID"])["TEAM_GAME_IDX"]


def _own_missed(df, idx):
    """Team games the player missed between his previous appearance and this one."""
    d = df[["PLAYER_ID", "TEAM_ID", "GAME_ID", "GAME_DATE", "SEASON"]].copy()
    d["TG"] = idx.reindex(pd.MultiIndex.from_frame(d[["TEAM_ID", "GAME_ID"]])).to_numpy()
    d = d.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
    g = d.groupby("PLAYER_ID")
    same_team_season = (g["TEAM_ID"].shift(1) == d["TEAM_ID"]) & (g["SEASON"].shift(1) == d["SEASON"])
    gap = (d["TG"] - g["TG"].shift(1) - 1).clip(lower=0, upper=OWN_MISSED_CAP)
    # First game for a team (trade, new season, debut) counts as 0 missed.
    return gap.where(same_team_season, 0).fillna(0).reindex(df.index)


def _mates_out(df):
    """Per row: rotation teammates absent from the team's previous game (and their minutes)."""
    d = df[["PLAYER_ID", "TEAM_ID", "GAME_ID", "GAME_DATE", "SEASON", "MIN"]]
    history = defaultdict(lambda: deque(maxlen=ROTATION_WINDOW))   # team -> recent games {player: min}
    team_season = {}
    last_team = {}                                                   # player -> team of last game
    out_by_game = {}                                                 # (team, game) -> {player: avg min}

    for date, day in d.sort_values("GAME_DATE").groupby("GAME_DATE", sort=True):
        games = list(day.groupby(["TEAM_ID", "GAME_ID"]))
        # 1) features for each game on this date, using only earlier dates
        for (team, gid), rows in games:
            season = rows["SEASON"].iloc[0]
            if team_season.get(team) != season:                     # new season: fresh rotation
                history[team].clear()
                team_season[team] = season
            hist = history[team]
            if not hist:
                out_by_game[(team, gid)] = {}
                continue
            count, minutes = defaultdict(int), defaultdict(float)
            for game in hist:
                for p, m in game.items():
                    count[p] += 1
                    minutes[p] += m
            rotation = {p: minutes[p] / count[p] for p in count
                        if count[p] >= ROTATION_MIN_GAMES
                        and minutes[p] / count[p] >= ROTATION_MIN_MINUTES
                        and last_team.get(p) == team}
            prev = hist[-1]
            out_by_game[(team, gid)] = {p: m for p, m in rotation.items() if p not in prev}
        # 2) then add this date's games to the history
        for (team, gid), rows in games:
            history[team].append(dict(zip(rows["PLAYER_ID"], rows["MIN"].astype(float))))
            for p in rows["PLAYER_ID"]:
                last_team[p] = team

    n_out = np.zeros(len(d))
    min_out = np.zeros(len(d))
    for i, (p, t, gid) in enumerate(zip(d["PLAYER_ID"], d["TEAM_ID"], d["GAME_ID"])):
        out = out_by_game.get((t, gid), {})
        others = {q: m for q, m in out.items() if q != p}           # the player himself is OWN_MISSED
        n_out[i] = len(others)
        min_out[i] = sum(others.values())
    return pd.Series(n_out, index=df.index), pd.Series(min_out, index=df.index)


def add_availability(df):
    """Return df with OWN_MISSED, MATES_OUT, MATES_OUT_MIN added (same rows, same order)."""
    df = df.copy()
    df["OWN_MISSED"] = _own_missed(df, _team_game_index(df)).astype(float)
    df["MATES_OUT"], df["MATES_OUT_MIN"] = _mates_out(df)
    return df


if __name__ == "__main__":
    from split import DATA
    import time
    t = time.time()
    df = add_availability(pd.read_parquet(DATA))
    print(f"built in {time.time() - t:.1f}s for {len(df):,} rows\n")
    for c in INJURY_COLS:
        s = df[c]
        print(f"{c:<14} non-zero {np.mean(s > 0):6.1%}   mean {s.mean():6.2f}   max {s.max():6.1f}")
    print("\nscoring spread by teammates out (std of points - 10-game avg):")
    d = df.dropna(subset=["PTS_ROLL10"])
    for k, grp in d.groupby(d["MATES_OUT"].clip(upper=3)):
        print(f"  {int(k)}{'+' if k == 3 else ' '} out   std {np.std(grp['PTS'] - grp['PTS_ROLL10']):5.2f}   ({len(grp):,} rows)")
    print("\nby own games missed before this one:")
    for k, grp in d.groupby(d["OWN_MISSED"].clip(upper=3)):
        print(f"  {int(k)}{'+' if k == 3 else ' '}       std {np.std(grp['PTS'] - grp['PTS_ROLL10']):5.2f}   ({len(grp):,} rows)")
