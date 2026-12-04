"""
stacker.py - Does the LSTM know anything the betting market doesn't?

The question, as one logistic regression (the "stacker"):

    logit P(over) = a * logit(p_market) + b * z + c,      z = (mu_LSTM - line) / sigma_LSTM

  * a = 1, b = 0, c = 0 is exactly the market (the vig-free consensus P(over)).
  * b is the LSTM's contribution. b > 0 with a confidence interval above 0 means
    the LSTM adds information beyond the line; an interval around 0 means it doesn't
    (on these lines, with this many games).
  * A "market only" control fits a and c with b fixed at 0. It shows how much of any
    gain is just re-calibrating the market (e.g. its favourite/longshot bias) rather
    than information from the LSTM. The LSTM's real contribution is stack vs control.

How it is fitted and scored (no look-ahead):
  * Walk-forward: before each game day, a, b, c are refitted on the lines settled on
    EARLIER days only, and used for that day. Until MIN_PRIOR earlier lines exist the
    market itself is used (a, b, c = 1, 0, 0).
  * A small L2 penalty LAM pulls (a, b, c) toward (1, 0, 0), so with little data the
    stacker stays at the market. LAM is fixed here in advance, not tuned on these lines.
  * Confidence intervals: lines from the same game day are correlated (same games,
    same news), so the bootstrap resamples whole game days, not single lines.

Lines:
  python stacker.py             # 2024-25 lines from backfill_lines.py (validation season)
  python stacker.py --lines data/lines/history_morning/consensus_lines.csv   # morning lines
  python stacker.py --live      # fit once on ALL 2024-25 lines, then score that frozen
                                # stacker on the live logged lines (current season = test
                                # seasons in split.py: agree as a team before running this)

Needs: python match_lines.py --history  (and python match_lines.py for --live)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "data" / "lines" / "history" / "consensus_lines.csv"
LIVE = ROOT / "data" / "lines" / "consensus_lines.csv"

MIN_PRIOR = 200          # settled earlier lines needed before the first fit
LAM = 1e-3               # L2 pull toward the market (1, 0, 0); fixed in advance
N_BOOT = 1000            # bootstrap resamples (by game day)
SEED = 42
EPS = 1e-4               # probabilities are clipped to [EPS, 1 - EPS]
THETA0 = np.array([1.0, 0.0, 0.0])   # (a, b, c) = the market


# ------------------------------------------------------------------ math
def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def log_loss_each(p, y):
    """Per-line log loss, so differences can be bootstrapped."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def design(d):
    """Columns: logit(market), z, 1."""
    return np.column_stack([logit(d["p_market"]), d["z"], np.ones(len(d))])


def fit(X, y, free=(True, True, True), lam=LAM, iters=50):
    """Penalised logistic regression by Newton's method.

    Minimises  mean log loss + lam * ||theta - THETA0||^2  over the free parameters;
    fixed ones stay at THETA0 (e.g. free=(True, False, True) is the market-only control).
    """
    free = np.array(free)
    theta = THETA0.copy()
    Xf = X[:, free]
    for _ in range(iters):
        p = sigmoid(X @ theta)
        grad = Xf.T @ (p - y) / len(y) + 2 * lam * (theta[free] - THETA0[free])
        H = (Xf * (p * (1 - p))[:, None]).T @ Xf / len(y) + 2 * lam * np.eye(free.sum())
        step = np.linalg.solve(H, grad)
        theta[free] -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return theta


# ------------------------------------------------------------------ data
def load_lines(path, pred):
    """Consensus lines + the LSTM's mu and sigma for the same player-game."""
    if not path.exists():
        raise SystemExit(f"{path} not found. Run match_lines.py (--history) first.")
    lines = pd.read_csv(path, dtype={"GAME_ID": str})
    lines = lines[lines["result"].isin(["over", "under"])]          # settled, no pushes
    model = pred.df.loc[pred.df["USABLE"], ["PLAYER_ID", "GAME_ID", "MU_LSTM", "SIG_LSTM"]]
    d = lines.merge(model.astype({"GAME_ID": str}), on=["PLAYER_ID", "GAME_ID"], how="inner")
    print(f"{path.relative_to(ROOT)}: {len(lines):,} settled lines, "
          f"{len(d):,} with an LSTM prediction (the rest lack 10 earlier games or features)")

    from scipy.stats import norm
    d["y"] = (d["result"] == "over").astype(float)
    d["p_market"] = d["p_over_market"]
    d["z"] = (d["MU_LSTM"] - d["line"]) / d["SIG_LSTM"]
    d["p_lstm"] = 1 - norm.cdf(d["line"], d["MU_LSTM"], d["SIG_LSTM"])
    # game day in US Eastern (late tip-offs after midnight UTC count as the evening before)
    d["day"] = (pd.to_datetime(d["commence_time"], utc=True) - pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d")
    return d.sort_values("commence_time").reset_index(drop=True)


# ------------------------------------------------------------------ evaluation
def walk_forward(d):
    """Refit stack and control before each game day on earlier days only."""
    X, y = design(d), d["y"].to_numpy()
    d["p_stack"], d["p_control"] = np.nan, np.nan
    fits = []
    for day in sorted(d["day"].unique()):
        today = (d["day"] == day).to_numpy()
        prior = (d["day"] < day).to_numpy()
        if prior.sum() >= MIN_PRIOR:
            th_s = fit(X[prior], y[prior])
            th_c = fit(X[prior], y[prior], free=(True, False, True))
        else:
            th_s = th_c = THETA0
        d.loc[today, "p_stack"] = sigmoid(X[today] @ th_s)
        d.loc[today, "p_control"] = sigmoid(X[today] @ th_c)
        fits.append({"day": day, "n_prior": int(prior.sum()), "a": th_s[0], "b": th_s[1], "c": th_s[2]})
    return pd.DataFrame(fits)


def day_bootstrap(d, stat, n=N_BOOT, seed=SEED):
    """95% percentile interval of stat(resampled frame), resampling whole game days."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in d.groupby("day")]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(d.loc[np.concatenate([groups[i] for i in pick])]))
    return np.percentile(vals, [2.5, 97.5])


def report(d, cols, base="p_market"):
    """Log loss per model, and each model minus the base with a day-bootstrap CI."""
    y = d["y"].to_numpy()
    for c in cols:
        d[f"ll_{c}"] = log_loss_each(d[c], y)
    print(f"\n{'model':<34}{'log loss':>10}{'vs market':>12}{'95% CI (by day)':>24}")
    for c, label in cols.items():
        ll = d[f"ll_{c}"].mean()
        if c == base:
            print(f"{label:<34}{ll:>10.4f}")
            continue
        diff = d[f"ll_{c}"] - d[f"ll_{base}"]
        lo, hi = day_bootstrap(d.assign(_d=diff), lambda s: s["_d"].mean())
        print(f"{label:<34}{ll:>10.4f}{diff.mean():>+12.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>24}")


def main():
    ap = argparse.ArgumentParser(description="Logistic stacker: LSTM vs the betting market.")
    ap.add_argument("--live", action="store_true",
                    help="fit on all 2024-25 lines, score the frozen stacker on the live lines")
    ap.add_argument("--lines", help="another consensus_lines.csv to run the walk-forward on, "
                                    "e.g. data/lines/history_morning/consensus_lines.csv")
    args = ap.parse_args()

    from predict import Predictor
    pred = Predictor()
    hist = load_lines((ROOT / args.lines).resolve() if args.lines else HISTORY, pred)
    print(f"{hist['day'].nunique()} game days, {hist['day'].min()} to {hist['day'].max()}")
    cols = {"p_market": "Market (vig-free consensus)", "p_lstm": "LSTM alone",
            "p_control": "Market only, recalibrated (b = 0)", "p_stack": "Stacker (market + LSTM)"}

    if not args.live:
        print(f"\nWALK-FORWARD on these lines (refit before each day; market until {MIN_PRIOR} earlier lines)")
        fits = walk_forward(hist)
        report(hist, cols)
        diff = log_loss_each(hist["p_stack"], hist["y"]) - log_loss_each(hist["p_control"], hist["y"])
        lo, hi = day_bootstrap(hist.assign(_d=diff), lambda s: s["_d"].mean())
        print(f"\nLSTM's own contribution (stacker - control): {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
        last = fits.iloc[-1]
        print(f"last walk-forward fit ({last['n_prior']:,} lines): "
              f"a={last['a']:.3f}  b={last['b']:.3f}  c={last['c']:.3f}")

    # the coefficients on ALL 2024-25 lines, with day-bootstrap CIs
    X, y = design(hist), hist["y"].to_numpy()
    th = fit(X, y)
    ci = np.array([day_bootstrap(hist, lambda s, k=k: fit(design(s), s["y"].to_numpy())[k], n=300)
                   for k in range(3)])
    print(f"\nfit on all {len(hist):,} 2024-25 lines (95% CI by day, 300 resamples):")
    for k, name in enumerate(["a (market)", "b (LSTM z)", "c (bias)"]):
        print(f"  {name:<12}{th[k]:>8.3f}   [{ci[k, 0]:.3f}, {ci[k, 1]:.3f}]")

    if args.live:
        live = load_lines(LIVE, pred)
        th_c = fit(X, y, free=(True, False, True))
        Xl = design(live)
        live["p_stack"], live["p_control"] = sigmoid(Xl @ th), sigmoid(Xl @ th_c)
        print(f"\nFROZEN stacker (fitted on 2024-25) scored on {len(live):,} live lines")
        report(live, cols)


if __name__ == "__main__":
    main()
