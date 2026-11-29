"""
suggest.py - Model-ranked bets: each book's price against a model's P(over).

For every logged line, each book's own line and prices (book_lines.csv) are
scored with a model's probability at that book's line:

    EV per $1 staked = p * (decimal odds - 1) - (1 - p)

The suggestion for a player-game is the side and book with the highest EV,
listed only if that EV is above MIN_EV. The same rule is replayed on settled
lines so the page can show how it would have done (profit in units of 1 stake).

Probabilities (pick one with ?model=):
  blend       w * LSTM(sigma fitted on lines) + (1 - w) * that book's vig-free price,
              with w from experimental.py (walk-forward). Default: best log loss.
  lstm_lines  LSTM with the walk-forward sigma factor from experimental.py
  lstm        LSTM as trained (overconfident on real lines, so its EVs run high)

A course project about uncertainty: the models have no proven edge over the books.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from experimental import build

ROOT_LINES = "data/lines/book_lines.csv"
MIN_EV = 0.0             # list a suggestion only when its EV per $1 is above this
MODELS = {"blend": "LSTM + market blend", "lstm_lines": "LSTM, σ fitted on lines", "lstm": "LSTM (original)"}
BOOK_NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "betrivers": "BetRivers",
              "bovada": "Bovada", "betonlineag": "BetOnline", "williamhill_us": "Caesars", "espnbet": "ESPN BET",
              "fanatics": "Fanatics", "ballybet": "Bally Bet", "hardrockbet": "Hard Rock"}


def decimal(american):
    a = np.asarray(american, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def view_suggestions(bets, pred, root, model="blend"):
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}")
    path = root / ROOT_LINES
    if not path.exists():
        return {"model": model, "models": MODELS, "rows": [], "books": [], "record": None}
    exp = build(bets, pred)
    er = pd.DataFrame(exp["rows"])
    if er.empty:
        return {"model": model, "models": MODELS, "rows": [], "books": [], "record": None}
    mu_sig = pd.DataFrame([{"player_id": r["player_id"], "game_id": r["game_id"], "mu": r.get("mu"),
                            "sigma": r.get("sigma")}
                           for r in bets["rows"] if r.get("mu") is not None])
    er = er.merge(mu_sig, on=["player_id", "game_id"], how="left", suffixes=("", "_b"))

    b = pd.read_csv(path, dtype={"GAME_ID": str}).rename(columns={"GAME_ID": "game_id", "PLAYER_ID": "player_id"})
    b = b.merge(er[["player_id", "game_id", "name", "matchup", "tipoff_utc", "result", "pts", "w", "s_lines",
                    "mu", "sigma", "p_market"]], on=["player_id", "game_id"], how="inner")
    b = b[b["mu"].notna()].copy()

    # model P(over) at each book's own line
    p_raw = 1 - norm.cdf(b["line"], b["mu"], b["sigma"])
    p_lines = 1 - norm.cdf(b["line"], b["mu"], b["sigma"] * b["s_lines"])
    b["p"] = {"lstm": p_raw, "lstm_lines": p_lines,
              "blend": b["w"] * p_lines + (1 - b["w"]) * b["p_over_fair"]}[model]
    b["dec_over"], b["dec_under"] = decimal(b["price_over"]), decimal(b["price_under"])
    b["ev_over"] = b["p"] * (b["dec_over"] - 1) - (1 - b["p"])
    b["ev_under"] = (1 - b["p"]) * (b["dec_under"] - 1) - b["p"]

    rows = []
    for (pid, gid), g in b.groupby(["player_id", "game_id"], sort=False):
        best = None
        for side in ("over", "under"):
            i = g[f"ev_{side}"].idxmax()
            cand = {"side": side, "book": g.at[i, "bookmaker"], "line": float(g.at[i, "line"]),
                    "price": int(g.at[i, f"price_{side}"]), "dec": float(g.at[i, f"dec_{side}"]),
                    "p_win": float(g.at[i, "p"] if side == "over" else 1 - g.at[i, "p"]),
                    "ev": float(g.at[i, f"ev_{side}"])}
            if best is None or cand["ev"] > best["ev"]:
                best = cand
        first = g.iloc[0]
        result = first["result"]
        outcome = None
        if result in ("over", "under") and not pd.isna(first["pts"]):
            pts = float(first["pts"])
            if pts == best["line"]:
                outcome = "push"
            else:
                outcome = "win" if (pts > best["line"]) == (best["side"] == "over") else "loss"
        books = [{"book": r["bookmaker"], "line": float(r["line"]), "over": int(r["price_over"]),
                  "under": int(r["price_under"]), "p_over": float(r["p"]),
                  "ev_over": float(r["ev_over"]), "ev_under": float(r["ev_under"])}
                 for _, r in g.sort_values("bookmaker").iterrows()]
        rows.append({"player_id": int(pid), "game_id": gid, "name": first["name"], "matchup": first["matchup"],
                     "tipoff_utc": first["tipoff_utc"], "p_market": float(first["p_market"]),
                     "pending": result == "pending", "pts": None if pd.isna(first["pts"]) else float(first["pts"]),
                     "pick": best, "suggested": best["ev"] > MIN_EV, "outcome": outcome, "books": books})

    # replay: one unit staked on every suggestion that has settled
    done = [r for r in rows if r["suggested"] and r["outcome"] is not None]
    profit = sum((r["pick"]["dec"] - 1) if r["outcome"] == "win" else -1 if r["outcome"] == "loss" else 0
                 for r in done)
    record = {"bets": len(done), "wins": sum(r["outcome"] == "win" for r in done),
              "losses": sum(r["outcome"] == "loss" for r in done),
              "pushes": sum(r["outcome"] == "push" for r in done),
              "profit": profit, "roi": profit / len(done) if done else None}
    rows.sort(key=lambda r: (not r["pending"], -r["pick"]["ev"]))
    books = sorted(b["bookmaker"].unique())
    return {"model": model, "models": MODELS, "min_ev": MIN_EV, "record": record,
            "books": [{"key": k, "name": BOOK_NAMES.get(k, k)} for k in books], "rows": rows}


if __name__ == "__main__":
    import app
    for m in MODELS:
        out = view_suggestions(app.view_bets(), app.predictor(), app.ROOT, m)
        r = out["record"]
        pend = [x for x in out["rows"] if x["pending"] and x["suggested"]]
        print(f"{MODELS[m]:<26} settled: {r['bets']} bets, {r['wins']}-{r['losses']}-{r['pushes']}, "
              f"profit {r['profit']:+.2f} units, ROI {'-' if r['roi'] is None else format(r['roi'], '+.1%')}"
              f"   pending suggestions: {len(pend)}")
