"""
Sigma-temperature experiment on recent games.

News only goes back ~3 months (GDELT limit, see news.py), so the news arm can't
be trained on 2016-2024 like lstm.py. Instead every arm here starts from the
same frozen base LSTM (models/lstm.pt), with the same mu, sigma and games. The
only difference between arms is what feeds a small temperature head:

    sigma_arm = sigma_base * T,   T = exp(g(features)),  g starts at 0 (T = 1)

  base          no head (T = 1)
  injury        g(availability features)            availability.py
  news          g(news features)                    news.py
  injury+news   g(both)

mu doesn't change, so MAE and the over/under pick are the same for every arm.
The arms can only differ in calibration (NLL, ECE, log loss vs real lines).

Rows: current-season games (default 2026-27) with usable features and a
completed news fetch for the player's team. Split by date:
    fit    games before --cutoff      (last 20% of these dates for early stopping)
    eval   games on/after --cutoff    (the reported numbers)
Note: split.py treats 2025-26 onward as test data. These games are used here
because there's no older news. Still need to agree as a team on how to report
this (e.g. treat the eval window as this arm's held-out set, evaluated once).

    python temperature_window.py                    # cutoff = middle date
    python temperature_window.py --cutoff 2026-11-10

Writes runs/<time>_temp_window/ (params.json, log.txt, metrics.json).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm

from availability import INJURY_COLS, add_availability
from baseline import evaluate
from news import NEWS_DIR, load_headlines, player_mentions
from runlog import save_metrics, start_run
from split import LINE

ROOT_LINES = Path(__file__).resolve().parent / "data" / "lines" / "consensus_lines.csv"
TEMP_CLAMP = 1.5


def build_rows(season, pca_k):
    from predict import Predictor                 # frozen base LSTM + baseline on every row
    p = Predictor()
    df = add_availability(p.df)
    df = df[df["USABLE"] & (df["SEASON"] == season)].copy()

    tg = pd.read_parquet(NEWS_DIR / "team_game_news.parquet")
    df = df.merge(tg, on=["GAME_ID", "TEAM_ID"], how="inner")   # only team-games with news fetched
    if df.empty:
        raise SystemExit("no rows with news: run  python news.py fetch  and  python news.py build")
    df["PLAYER_MENTIONS"], df["PLAYER_INJ_MENTIONS"] = player_mentions(df, load_headlines())
    df["LOG_ARTICLES"] = np.log1p(df["N_ARTICLES"])
    df = df.sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"]).reset_index(drop=True)
    return p, df


def add_pca(df, fit_mask, k):
    """Project the 768-d DistilBERT team-game embedding onto k directions fit on the fit rows only."""
    emb_cols = [c for c in df.columns if c.startswith("EMB_")]
    fit_games = df.loc[fit_mask].drop_duplicates(["GAME_ID", "TEAM_ID"])
    fit_games = fit_games[fit_games["N_ARTICLES"] > 0]
    X = fit_games[emb_cols].to_numpy(float)
    mean = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    comps = vt[:k]
    has = (df["N_ARTICLES"] > 0).to_numpy()
    Z = (df[emb_cols].to_numpy(float) - mean) @ comps.T
    Z[~has] = 0.0                                   # no articles -> neutral
    cols = [f"NEWS_PC{i + 1}" for i in range(k)]
    df[cols] = Z
    return cols


class TempHead(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[2].weight)          # start at T = 1 (the base model)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x):
        return torch.exp(self.net(x)[:, 0].clamp(-TEMP_CLAMP, TEMP_CLAMP))


def nll(y, mu, sigma):
    return (torch.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2).mean() + 0.5 * np.log(2 * np.pi)


def fit_head(X, y, mu, sig, train_m, stop_m, args):
    """Fit T(X) by Gaussian NLL with mu/sigma frozen; early-stop on the stop set."""
    torch.manual_seed(args.seed)
    mean, std = X[train_m].mean(0), X[train_m].std(0) + 1e-6
    Xs = torch.tensor((X - mean) / std, dtype=torch.float32)
    y, mu, sig = (torch.tensor(a, dtype=torch.float32) for a in (y, mu, sig))
    tr, st = torch.tensor(train_m), torch.tensor(stop_m)
    head = TempHead(X.shape[1])
    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(args.epochs):
        head.train()
        loss = nll(y[tr], mu[tr], sig[tr] * head(Xs[tr]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            stop = nll(y[st], mu[st], sig[st] * head(Xs[st])).item()
        history.append((epoch, loss.item(), stop))
        if stop < best - 1e-5:
            best, bad = stop, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        T = head(Xs).numpy()
    return T, {"epochs": len(history), "best_stop_nll": best}


def real_line_scores(ev, sig_by_arm):
    """Log loss / Brier of P(over) against settled real consensus lines, plus the market's."""
    if not ROOT_LINES.exists():
        return None
    lines = pd.read_csv(ROOT_LINES, dtype={"GAME_ID": str})[["PLAYER_ID", "GAME_ID", "line", "p_over_market"]]
    m = ev.reset_index().merge(lines, on=["PLAYER_ID", "GAME_ID"], how="inner")
    m = m[m["PTS"] != m["line"]]                    # pushes don't settle
    if m.empty:
        return {"rows": 0}
    over = (m["PTS"] > m["line"]).to_numpy(float)
    out = {"rows": int(len(m))}

    def score(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return {"log_loss": float(-np.mean(over * np.log(p) + (1 - over) * np.log(1 - p))),
                "brier": float(np.mean((p - over) ** 2))}
    out["market"] = score(m["p_over_market"].to_numpy())
    for arm, sig in sig_by_arm.items():
        p = 1 - norm.cdf(m["line"], m["MU_LSTM"], sig[m["index"].to_numpy()])
        out[arm] = score(p)
    return out


def main():
    ap = argparse.ArgumentParser(description="Sigma-temperature arms on recent games (frozen base LSTM)")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--cutoff", help="first eval date YYYY-MM-DD (default: middle date of the window)")
    ap.add_argument("--pca", type=int, default=8, help="DistilBERT embedding -> this many components")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=1e-3, help="weight decay (small data: keep the head simple)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-fit-dates", type=int, default=5,
                    help="game days needed before the cutoff (lower only when news is scarce; results get noisier)")
    args = ap.parse_args()

    run_dir = start_run("temp_window", vars(args))
    p, df = build_rows(args.season, args.pca)
    dates = np.sort(df["GAME_DATE"].unique())
    cutoff = pd.Timestamp(args.cutoff) if args.cutoff else pd.Timestamp(dates[len(dates) // 2])
    fit_m = (df["GAME_DATE"] < cutoff).to_numpy()
    eval_m = ~fit_m
    fit_dates = np.sort(df.loc[fit_m, "GAME_DATE"].unique())
    if len(fit_dates) < args.min_fit_dates or eval_m.sum() == 0:
        raise SystemExit(f"not enough dates around the cutoff {cutoff:%Y-%m-%d}: "
                         f"{len(fit_dates)} fit dates, {eval_m.sum()} eval rows")
    stop_from = fit_dates[int(len(fit_dates) * 0.8)]
    stop_m = fit_m & (df["GAME_DATE"] >= stop_from).to_numpy()
    train_m = fit_m & ~stop_m
    print(f"rows: {len(df):,}  fit {fit_m.sum():,} (train {train_m.sum():,}, early-stop {stop_m.sum():,})"
          f"  eval {eval_m.sum():,} from {cutoff:%Y-%m-%d}")

    pcs = add_pca(df, fit_m, args.pca)
    news_cols = ["LOG_ARTICLES", "PLAYER_MENTIONS", "PLAYER_INJ_MENTIONS"] + pcs
    arms = {"base": [], "injury": INJURY_COLS, "news": news_cols, "injury+news": INJURY_COLS + news_cols}

    y = df["PTS"].to_numpy(float)
    mu, sig0 = df["MU_LSTM"].to_numpy(float), df["SIG_LSTM"].to_numpy(float)
    line = df[LINE].to_numpy(float)
    metrics = {"rows": {"fit": int(fit_m.sum()), "eval": int(eval_m.sum())},
               "cutoff": f"{cutoff:%Y-%m-%d}", "features": arms, "eval": {}, "fit_info": {},
               "temperature": {}}
    sig_by_arm = {}
    print(f"\nEval ({cutoff:%Y-%m-%d} onward), proxy line; mu is the same for every arm:")
    if df["MU_BASE"].notna().all():
        metrics["eval"]["linear regression"] = evaluate(
            "linear regression", y[eval_m], df["MU_BASE"].to_numpy()[eval_m], p.base_sigma, line[eval_m])
    for arm, cols in arms.items():
        if cols:
            T, info = fit_head(df[cols].to_numpy(float), y, mu, sig0, train_m, stop_m, args)
            metrics["fit_info"][arm] = info
        else:
            T = np.ones(len(df))
        sig = sig0 * T
        sig_by_arm[arm] = sig
        metrics["eval"][arm] = evaluate(f"LSTM {arm}", y[eval_m], mu[eval_m], sig[eval_m], line[eval_m])
        metrics["temperature"][arm] = {"median": float(np.median(T[eval_m])),
                                       "p10": float(np.percentile(T[eval_m], 10)),
                                       "p90": float(np.percentile(T[eval_m], 90))}

    print("\nLearned temperature on eval rows (1 = base sigma):")
    for arm, t in metrics["temperature"].items():
        print(f"  {arm:<12} median {t['median']:.3f}   10th {t['p10']:.3f}   90th {t['p90']:.3f}")

    real = real_line_scores(df.loc[eval_m], sig_by_arm)
    metrics["real_lines"] = real
    if real and real.get("rows"):
        print(f"\nSettled REAL lines in the eval window ({real['rows']} rows), P(over) scores:")
        for k, v in real.items():
            if k != "rows":
                print(f"  {k:<12} log loss {v['log_loss']:.4f}   Brier {v['brier']:.4f}")
    else:
        print("\nNo settled real lines in the eval window yet (log_lines.py + match_lines.py).")
    save_metrics(run_dir, metrics)


if __name__ == "__main__":
    main()
