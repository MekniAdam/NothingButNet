"""
odds_head.py - Give the frozen LSTM the game's betting odds (spread and total), then
ask the stacker again whether the LSTM now knows something the player line doesn't.

Inputs per player-game, from the pre-game snapshot saved by backfill_lines.py:
  implied team total  IMPL = total/2 - spread/2  (spread from the player's team's side,
                      negative = favourite, so favourites get the bigger share)
  blowout risk        |spread|
These price pace, game script and late lineup news that 10 past games can't see.

The head (6 numbers on top of the frozen LSTM, like the temperature arms):
    mu'        = mu * exp(a0 + a1*x1 + a2*x2)
    log sigma' = log sigma + g0 + g1*x1 + g2*x2
    x1 = (IMPL - 115) / 10,   x2 = (|spread| - 6) / 10     (fixed scaling, set in advance)
All six start at 0, i.e. the head starts as the base LSTM. They are fitted by Gaussian
NLL on POINTS (every 2024-25 player-game with odds, not only those with a prop line).

No look-ahead: the head is refitted at the start of each month on all EARLIER games of
the season and used for that month only. The first month uses the base LSTM.

Then two checks, both on 2024-25 (the validation season):
  1. points:  NLL and MAE, base LSTM vs LSTM + odds head
  2. lines:   stacker.py's walk-forward stacker with z from the base LSTM vs from the
              odds head. The odds help the LSTM beat the line only if b moves off 0 and
              the stacker beats the market-only control.

    python odds_head.py

Needs: backfill_lines.py, then match_lines.py --history
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from match_lines import match_games
from split import VAL_SEASON
from stacker import (HISTORY, day_bootstrap, design, fit, load_lines, log_loss_each, report,
                     walk_forward)

ROOT = Path(__file__).resolve().parent
GAME_LINES = ROOT / "data" / "lines" / "history" / "game_lines.csv"
L2 = 1e-4                                   # tiny pull of the 6 head numbers toward 0


# ------------------------------------------------------------------ game odds
def game_odds():
    """One row per GAME_ID: consensus (median across books) total and home spread."""
    g = pd.read_csv(GAME_LINES)
    g = g[pd.to_datetime(g["snapshot_utc"], utc=True) < pd.to_datetime(g["commence_time"], utc=True)]
    last = g.groupby("event_id")["snapshot_utc"].transform("max")       # latest pre-tip snapshot
    g = g[g["snapshot_utc"] == last]
    total = g[(g["market"] == "totals") & (g["outcome"] == "Over")].groupby("event_id")["point"].median()
    home = g[(g["market"] == "spreads") & (g["outcome"] == g["home_team"])]
    spread = home.groupby("event_id")["point"].median()
    ev = g[["event_id", "commence_time", "home_team", "away_team"]].drop_duplicates("event_id")
    ev = ev.merge(match_games(ev), on="event_id")
    ev["TOTAL"], ev["HOME_SPREAD"] = ev["event_id"].map(total), ev["event_id"].map(spread)
    return ev.dropna(subset=["TOTAL", "HOME_SPREAD"])[["GAME_ID", "TOTAL", "HOME_SPREAD"]] \
        .drop_duplicates("GAME_ID")


# ------------------------------------------------------------------ the head
def head_params(theta, x1, x2):
    a0, a1, a2, g0, g1, g2 = theta
    return np.exp(a0 + a1 * x1 + a2 * x2), np.exp(g0 + g1 * x1 + g2 * x2)


def nll_each(pts, mu, sig):
    return np.log(sig) + 0.5 * np.log(2 * np.pi) + 0.5 * ((pts - mu) / sig) ** 2


def fit_head(d):
    pts, mu, sig, x1, x2 = (d[c].to_numpy(float) for c in ["PTS", "MU_LSTM", "SIG_LSTM", "x1", "x2"])

    def loss(theta):
        m, s = head_params(theta, x1, x2)
        return nll_each(pts, mu * m, sig * s).mean() + L2 * np.sum(theta ** 2)

    return minimize(loss, np.zeros(6), method="L-BFGS-B").x


def apply_head(d):
    """Monthly walk-forward: fit on earlier games of the season, apply to this month."""
    d["MU_ODDS"], d["SIG_ODDS"] = d["MU_LSTM"], d["SIG_LSTM"]
    fits = []
    for month in sorted(d["month"].unique()):
        prior, now = d["month"] < month, d["month"] == month
        if prior.sum() < 1000:
            fits.append((month, int(prior.sum()), None))
            continue
        theta = fit_head(d[prior])
        m, s = head_params(theta, d.loc[now, "x1"].to_numpy(), d.loc[now, "x2"].to_numpy())
        d.loc[now, "MU_ODDS"] = d.loc[now, "MU_LSTM"] * m
        d.loc[now, "SIG_ODDS"] = d.loc[now, "SIG_LSTM"] * s
        fits.append((month, int(prior.sum()), theta))
    return fits


# ------------------------------------------------------------------ main
def main():
    from predict import Predictor
    from scipy.stats import norm
    pred = Predictor()

    odds = game_odds()
    d = pred.df[pred.df["USABLE"] & (pred.df["SEASON"] == VAL_SEASON)].copy()
    n_all = len(d)
    d = d.merge(odds, on="GAME_ID", how="inner")
    team_spread = np.where(d["HOME"] == 1, d["HOME_SPREAD"], -d["HOME_SPREAD"])
    d["IMPL"] = d["TOTAL"] / 2 - team_spread / 2
    d["x1"], d["x2"] = (d["IMPL"] - 115) / 10, (np.abs(team_spread) - 6) / 10
    d["month"] = d["GAME_DATE"].dt.strftime("%Y-%m")
    d["day"] = d["GAME_DATE"].dt.strftime("%Y-%m-%d")
    print(f"{VAL_SEASON}: {len(d):,} of {n_all:,} usable player-games have game odds "
          f"({odds['GAME_ID'].nunique()} games)")

    fits = apply_head(d)
    print("\nmonthly head fits (a = mu, g = log sigma; 0 = base LSTM):")
    for month, n, th in fits:
        if th is None:
            print(f"  {month}  base LSTM (only {n} earlier games)")
        else:
            print(f"  {month}  fitted on {n:,}:  a0={th[0]:+.3f} a1={th[1]:+.3f} a2={th[2]:+.3f}  "
                  f"g0={th[3]:+.3f} g1={th[4]:+.3f} g2={th[5]:+.3f}")

    # 1. points, on the months where the head was actually fitted
    ev = d[d["month"].isin([m for m, _, th in fits if th is not None])].copy()
    ev["nll_base"] = nll_each(ev["PTS"], ev["MU_LSTM"], ev["SIG_LSTM"])
    ev["nll_odds"] = nll_each(ev["PTS"], ev["MU_ODDS"], ev["SIG_ODDS"])
    diff = ev["nll_odds"] - ev["nll_base"]
    lo, hi = day_bootstrap(ev.assign(_d=diff).reset_index(drop=True), lambda s: s["_d"].mean())
    print(f"\nPOINTS ({len(ev):,} player-games, walk-forward months only)")
    print(f"  base LSTM        NLL {ev['nll_base'].mean():.4f}   MAE {(ev['PTS'] - ev['MU_LSTM']).abs().mean():.3f}")
    print(f"  + odds head      NLL {ev['nll_odds'].mean():.4f}   MAE {(ev['PTS'] - ev['MU_ODDS']).abs().mean():.3f}")
    print(f"  difference       NLL {diff.mean():+.4f}   95% CI by day [{lo:+.4f}, {hi:+.4f}]")

    # 2. prop lines: stacker with z from the base LSTM vs from the odds head
    lines = load_lines(HISTORY, pred)
    lines = lines.merge(d[["PLAYER_ID", "GAME_ID", "MU_ODDS", "SIG_ODDS"]], on=["PLAYER_ID", "GAME_ID"])
    print(f"  of which {len(lines):,} have game odds")
    lines["p_lstm_odds"] = 1 - norm.cdf(lines["line"], lines["MU_ODDS"], lines["SIG_ODDS"])
    z_base = lines["z"].copy()
    z_odds = (lines["MU_ODDS"] - lines["line"]) / lines["SIG_ODDS"]

    out = {}
    for name, z in [("base", z_base), ("odds", z_odds)]:
        run = lines.copy()
        run["z"] = z
        walk_forward(run)
        out[name] = run
    lines["p_control"] = out["base"]["p_control"]
    lines["p_stack"], lines["p_stack_odds"] = out["base"]["p_stack"], out["odds"]["p_stack"]

    print(f"\nPROP LINES, walk-forward stacker ({lines['day'].nunique()} game days)")
    report(lines, {"p_market": "Market (vig-free consensus)", "p_lstm": "LSTM alone",
                   "p_lstm_odds": "LSTM + odds head alone",
                   "p_control": "Market only, recalibrated (b = 0)",
                   "p_stack": "Stacker, base LSTM z", "p_stack_odds": "Stacker, odds-head z"})
    y = lines["y"].to_numpy()
    for key, label in [("p_stack", "base"), ("p_stack_odds", "odds head")]:
        dd = log_loss_each(lines[key], y) - log_loss_each(lines["p_control"], y)
        lo, hi = day_bootstrap(lines.assign(_d=dd), lambda s: s["_d"].mean())
        print(f"LSTM contribution, {label:<10}(stacker - control): {dd.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

    # b on all lines, with day-bootstrap CI
    print(f"\nb (LSTM weight) fitted on all {len(lines):,} lines, 95% CI by day (300 resamples):")
    for name, z in [("base", z_base), ("odds head", z_odds)]:
        run = lines.assign(z=z)
        b = fit(design(run), y)[1]
        lo, hi = day_bootstrap(run, lambda s: fit(design(s), s["y"].to_numpy())[1], n=300)
        print(f"  {name:<10} b = {b:+.3f}   [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
