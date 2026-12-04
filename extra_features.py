"""
extra_features.py - Extra inputs for the "plus" feature set of lstm.py (--features plus).

Per past game (go into the LSTM sequence; build_sequences() only ever uses PREVIOUS games):
  FG3A, AST, TOV, PLUS_MINUS     straight from the box score
  USG_SHARE                      the player's share of his team's possessions used that game:
                                 (FGA + 0.44*FTA + TOV) / same sum over the team's players

Known before tonight's tip-off (go into the context; all use earlier games only):
  USG_ROLL10                     mean USG_SHARE over the previous 10 games (min 3)
  PTS_SEASON_AVG, MIN_SEASON_AVG season-to-date averages before tonight (same season only)
  OWN_MISSED, MATES_OUT, MATES_OUT_MIN   availability.py (feed mu here, not only sigma)

Feature set "plus2" (lstm.py --features plus2) adds, for the rotation teammates who
missed the team's previous game (same definition as MATES_OUT in availability.py):
  MATES_OUT_USG                  sum of their average USG_SHARE over the team's last 10 games
  MATES_OUT_PTS                  sum of their average points over those games
  i.e. how many possessions / points are up for grabs tonight, not just how many players.

Call it on ALL players before any --frac sampling, so team sums include every teammate.
"""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from availability import (INJURY_COLS, ROTATION_MIN_GAMES, ROTATION_MIN_MINUTES,
                          ROTATION_WINDOW, add_availability)

SEQ_EXTRA = ["FG3A", "AST", "TOV", "PLUS_MINUS", "USG_SHARE"]
CTX_EXTRA = ["USG_ROLL10", "PTS_SEASON_AVG", "MIN_SEASON_AVG", *INJURY_COLS]
CTX_EXTRA2 = CTX_EXTRA + ["MATES_OUT_USG", "MATES_OUT_PTS"]


def _mates_out_usage(df):
    """Same rotation / absence logic as availability._mates_out, but summing the absent
    teammates' average usage share and points instead of counting them."""
    history = defaultdict(lambda: deque(maxlen=ROTATION_WINDOW))   # team -> recent games
    team_season, last_team, out_by_game = {}, {}, {}
    cols = ["PLAYER_ID", "TEAM_ID", "GAME_ID", "GAME_DATE", "SEASON", "MIN", "USG_SHARE", "PTS"]
    d = df[cols]
    for _, day in d.sort_values("GAME_DATE").groupby("GAME_DATE", sort=True):
        games = list(day.groupby(["TEAM_ID", "GAME_ID"]))
        for (team, gid), rows in games:                             # features: earlier dates only
            season = rows["SEASON"].iloc[0]
            if team_season.get(team) != season:
                history[team].clear()
                team_season[team] = season
            hist = history[team]
            if not hist:
                out_by_game[(team, gid)] = {}
                continue
            n, mins, usg, pts = defaultdict(int), defaultdict(float), defaultdict(float), defaultdict(float)
            for game in hist:
                for p, (m, u, pt) in game.items():
                    n[p] += 1
                    mins[p] += m
                    usg[p] += u
                    pts[p] += pt
            rotation = {p: (usg[p] / n[p], pts[p] / n[p]) for p in n
                        if n[p] >= ROTATION_MIN_GAMES and mins[p] / n[p] >= ROTATION_MIN_MINUTES
                        and last_team.get(p) == team}
            out_by_game[(team, gid)] = {p: v for p, v in rotation.items() if p not in hist[-1]}
        for (team, gid), rows in games:                             # then add today's games
            vals = zip(rows["MIN"].astype(float), rows["USG_SHARE"].fillna(0).astype(float),
                       rows["PTS"].astype(float))
            history[team].append(dict(zip(rows["PLAYER_ID"], vals)))
            for p in rows["PLAYER_ID"]:
                last_team[p] = team

    usg_out, pts_out = np.zeros(len(d)), np.zeros(len(d))
    for i, (p, t, gid) in enumerate(zip(d["PLAYER_ID"], d["TEAM_ID"], d["GAME_ID"])):
        others = [v for q, v in out_by_game.get((t, gid), {}).items() if q != p]
        usg_out[i] = sum(v[0] for v in others)
        pts_out[i] = sum(v[1] for v in others)
    return pd.Series(usg_out, index=df.index), pd.Series(pts_out, index=df.index)


def add_extra_features(df):
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    if "MATES_OUT" not in df.columns:
        df = add_availability(df)

    used = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]
    team_used = used.groupby([df["GAME_ID"], df["TEAM_ID"]]).transform("sum")
    df["USG_SHARE"] = np.where(team_used > 0, used / team_used, np.nan)

    prev = df.groupby("PLAYER_ID")["USG_SHARE"].shift(1)          # previous games only
    df["USG_ROLL10"] = prev.groupby(df["PLAYER_ID"]).transform(
        lambda s: s.rolling(10, min_periods=3).mean())

    by_season = df.groupby(["PLAYER_ID", "SEASON"])
    for col, new in [("PTS", "PTS_SEASON_AVG"), ("MIN", "MIN_SEASON_AVG")]:
        df[new] = by_season[col].transform(lambda s: s.shift(1).expanding().mean())
    df["MATES_OUT_USG"], df["MATES_OUT_PTS"] = _mates_out_usage(df)
    return df
