"""
experimental.py - Experimental variants of the LSTM's P(over), scored on the logged lines.

Nothing here changes the models or the main Bets view. Each variant is computed
from the same consensus lines next to the original, so the two can be compared:

  lstm_cal     LSTM with sigma scaled by one factor fitted on the validation season
               (VAL_SEASON). The factor is s = sqrt(mean(z^2)), z = (PTS - mu) / sigma,
               which is the s that minimises Gaussian NLL. It never sees the logged lines.
               Scaling sigma keeps mu, so the over/under side (and hit rate) is unchanged;
               only the probabilities move.
  lstm_lines   LSTM with sigma scaled by a factor refitted before each game day on the
               lines settled on earlier days only (walk-forward), by log loss. Until
               MIN_PRIOR earlier lines exist, the validation factor is used.
  blend        w * lstm_cal + (1 - w) * market. w is refitted before each game day on
               the lines settled on earlier days only (walk-forward), by log loss.
               Until MIN_PRIOR earlier lines exist, w = DEFAULT_W.
  anchored     LSTM mean pulled toward the market line: mu' = line + k * (mu - line),
               with the validation-calibrated sigma. k is refitted before each game day
               on the lines settled on earlier days only (walk-forward), by log loss.
               k = 1 is the LSTM as is, k = 0 ignores it (P(over) = 50% at the line).
               Until MIN_PRIOR earlier lines exist, k = 1.
  small_edge   Takes lstm_cal's side only when it is within MAX_EDGE of the market,
               otherwise no pick. MAX_EDGE was chosen after looking at these lines,
               so treat this one as exploratory.

    python experimental.py          # print the comparison table

app.py serves the same numbers at /api/experimental.
"""

import numpy as np
import pandas as pd

from split import VAL_SEASON

MIN_PRIOR = 100          # settled lines needed before the blend weight is fitted
DEFAULT_W = 0.5          # blend weight until then
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
S_GRID = np.round(np.arange(0.8, 6.0001, 0.05), 2)   # sigma factors tried for lstm_lines
K_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)     # anchored: share of (mu - line) kept
MAX_EDGE = 0.10          # small_edge: largest |lstm_cal - market| that still gets a pick


def sigma_scale(pred):
    """Fit the sigma factor on the validation season. Returns (s, n, nll_before, nll_after)."""
    d = pred.df
    v = d[(d["SEASON"] == VAL_SEASON) & d["USABLE"]]
    z = ((v["PTS"] - v["MU_LSTM"]) / v["SIG_LSTM"]).to_numpy(float)
    s = float(np.sqrt(np.mean(z ** 2)))

    def nll(scale):
        sig = v["SIG_LSTM"].to_numpy(float) * scale
        return float(np.mean(np.log(sig) + 0.5 * np.log(2 * np.pi) + 0.5 * (z / scale) ** 2))

    return s, int(len(v)), nll(1.0), nll(s)


def log_loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def best_w(p_model, p_market, y):
    losses = [log_loss(w * p_model + (1 - w) * p_market, y) for w in W_GRID]
    return float(W_GRID[int(np.argmin(losses))])


def best_s(line, mu, sigma, y):
    from scipy.stats import norm
    losses = [log_loss(1 - norm.cdf(line, mu, sigma * k), y) for k in S_GRID]
    return float(S_GRID[int(np.argmin(losses))])


def best_k(line, mu, sigma, y):
    from scipy.stats import norm
    losses = [log_loss(1 - norm.cdf(line, line + k * (mu - line), sigma), y) for k in K_GRID]
    return float(K_GRID[int(np.argmin(losses))])


def build(bets, pred):
    """bets: app.view_bets() output. Adds the experimental columns and a summary table."""
    from scipy.stats import norm

    s, n_val, nll_before, nll_after = sigma_scale(pred)
    df = pd.DataFrame([r for r in bets["rows"] if r.get("lstm") is not None and r.get("p_market") is not None])
    if df.empty:
        return {"sigma": {"scale": s, "n_val": n_val, "nll_before": nll_before, "nll_after": nll_after},
                "rows": [], "summary": [], "weights": []}

    df["lstm_cal"] = 1 - norm.cdf(df["line"], df["mu"], df["sigma"] * s)
    # game day in US Eastern (tip-offs after midnight UTC still count as the evening before)
    df["day"] = (pd.to_datetime(df["tipoff_utc"], utc=True) - pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d")
    df["settled"] = df["result"].isin(["over", "under"])
    df["y"] = (df["result"] == "over").astype(float)

    # walk-forward sigma factor and blend weight, one of each per game day
    weights, df["w"], df["s_lines"], df["k"] = [], np.nan, np.nan, np.nan
    for day in sorted(df["day"].unique()):
        prior = df[df["settled"] & (df["day"] < day)]
        fitted = len(prior) >= MIN_PRIOR
        w = best_w(prior["lstm_cal"], prior["p_market"], prior["y"]) if fitted else DEFAULT_W
        k = best_s(prior["line"], prior["mu"], prior["sigma"], prior["y"]) if fitted else s
        a = best_k(prior["line"], prior["mu"], prior["sigma"] * s, prior["y"]) if fitted else 1.0
        weights.append({"day": day, "w": w, "s": k, "k": a, "fitted_on": int(len(prior)), "default": not fitted})
        df.loc[df["day"] == day, ["w", "s_lines", "k"]] = w, k, a
    df["lstm_lines"] = 1 - norm.cdf(df["line"], df["mu"], df["sigma"] * df["s_lines"])
    df["mu_anchored"] = df["line"] + df["k"] * (df["mu"] - df["line"])
    df["anchored"] = 1 - norm.cdf(df["line"], df["mu_anchored"], df["sigma"] * s)
    df["blend"] = df["w"] * df["lstm_cal"] + (1 - df["w"]) * df["p_market"]
    df["small_edge"] = np.where((df["lstm_cal"] - df["p_market"]).abs() <= MAX_EDGE, df["lstm_cal"], np.nan)

    st = df[df["settled"]]
    variants = [
        ("p_market", "Market favourite", "Vig-free consensus from the books"),
        ("lstm", "LSTM (original)", "As in the Bets tab"),
        ("baseline", "Baseline (original)", "As in the Bets tab"),
        ("lstm_cal", "LSTM, calibrated σ", f"σ × {s:.2f}, fitted on {VAL_SEASON}"),
        ("lstm_lines", "LSTM, σ fitted on lines", "σ factor refitted each day on earlier days"),
        ("anchored", "LSTM anchored to the line", "μ pulled toward the line, share refitted each day"),
        ("blend", "LSTM + market blend", "Weight refitted each day on earlier days"),
        ("small_edge", "LSTM, small edges only", f"Pick only within {MAX_EDGE * 100:.0f} pp of market (exploratory)"),
    ]
    summary = []
    for key, label, note in variants:
        if key not in st:
            continue
        m = st[st[key].notna()]
        pk = m[m[key] != 0.5]                     # exactly 50% takes no side, so it isn't a pick
        wins = int(((pk[key] > 0.5) == (pk["y"] == 1)).sum())
        summary.append({"key": key, "label": label, "note": note, "picks": int(len(pk)),
                        "of": int(len(st)), "wins": wins,
                        "hit": wins / len(pk) if len(pk) else None,
                        # log loss only where every settled line has a probability
                        "log_loss": log_loss(m[key], m["y"]) if len(m) == len(st) and len(m) else None})

    keep = ["player_id", "game_id", "name", "matchup", "tipoff_utc", "day", "line", "p_market",
            "lstm", "lstm_cal", "lstm_lines", "anchored", "mu_anchored", "blend", "small_edge", "w", "s_lines", "k",
            "result", "pts"]
    rows = df[[c for c in keep if c in df]].to_dict("records")
    return {"sigma": {"scale": s, "n_val": n_val, "nll_before": nll_before, "nll_after": nll_after,
                      "season": VAL_SEASON},
            "settings": {"min_prior": MIN_PRIOR, "default_w": DEFAULT_W, "max_edge": MAX_EDGE},
            "summary": summary, "weights": weights, "rows": rows}


if __name__ == "__main__":
    import app
    out = build(app.view_bets(), app.predictor())
    sg = out["sigma"]
    print(f"sigma scale {sg['scale']:.3f} on {sg['n_val']:,} {VAL_SEASON} rows "
          f"(val NLL {sg['nll_before']:.4f} -> {sg['nll_after']:.4f})\n")
    print(f"{'variant':<26}{'picks':>8}{'wins':>7}{'hit':>8}{'log loss':>10}")
    for r in out["summary"]:
        hit = f"{r['hit']:.3f}" if r["hit"] is not None else "-"
        ll = f"{r['log_loss']:.4f}" if r["log_loss"] is not None else "-"
        print(f"{r['label']:<26}{r['picks']:>8}{r['wins']:>7}{hit:>8}{ll:>10}")
    print("\nwalk-forward blend weight (w), sigma factor (s) and anchor share (k) by day:")
    for w in out["weights"]:
        print(f"  {w['day']}  w={w['w']:.2f}  s={w['s']:.2f}  k={w['k']:.2f}  " + ("(default)" if w["default"] else f"(fitted on {w['fitted_on']} lines)"))
