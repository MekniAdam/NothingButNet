"""
Runs the trained baseline and LSTM on a single player-game.

Loads the weights from models/ and predicts points as a Gaussian (mu, sigma),
for either:
  * a game that's already in the box scores (features from players_features.parquet)
  * an upcoming game (features rebuilt the same way build_teams.py does it,
    from the games before tip-off)

Either way, only games before the one being predicted are used.

app.py uses this, but it also runs on its own:
    python predict.py "Brandon Miller"              # next game, proxy line
    python predict.py "Brandon Miller" --line 20.5  # next game, custom line
    python predict.py --check                       # rebuilt features match the parquet?

Reads: data/clean/players_features.parquet, data/clean/team_features.parquet,
       data/raw/schedule/, models/baseline_*.pkl, models/lstm.pt

Which LSTM: models/lstm.pt by default. NBN_LSTM picks others, comma-separated for a
seed ensemble (their Gaussians are combined by moment matching: mean of the means,
variance of the mixture), e.g.
    NBN_LSTM=lstm_best_s1.pt,lstm_best_s2.pt python stacker.py
Models trained with --dist log are converted to a Gaussian in points the same way.
Models trained with --features plus work for played games only (the extra context
features of an upcoming game aren't rebuilt here).
"""

import os

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from extra_features import add_extra_features
from lstm import PropLSTM, build_sequences, scale
from split import DATA, FEATURES, LINE, VAL_SEASON, split_name, usable_mask

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
TEAM_DATA = ROOT / "data" / "clean" / "team_features.parquet"
SCHEDULE_DIR = ROOT / "data" / "raw" / "schedule"

ROLL_COLS = ["PTS", "MIN", "FGA", "FTA"]            # rolled over 5 and 10 games
OPP_COLS = {"PTS_ALLOWED": "OPP_PTS_ALLOWED_ROLL10",  # team_features column -> player feature
            "PACE": "OPP_PACE_ROLL10",
            "DEF_RTG": "OPP_DEF_RTG_ROLL10"}


def p_over(line, mu, sigma):
    """P(points > line) under N(mu, sigma)."""
    return float(1 - norm.cdf(line, mu, sigma))


def _roll(values, w):
    """Same as build_teams.py: mean of the last w games, needs at least 3 of them."""
    last = pd.Series(values[-w:], dtype=float)
    return float(last.mean()) if last.notna().sum() >= 3 else np.nan


class Predictor:
    """Loads the data and both models once, then answers predictions."""

    def __init__(self):
        df = pd.read_parquet(DATA)
        df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
        df["GAMES_PLAYED_LOG"] = np.log1p(df["GAMES_PLAYED"])

        # LSTM(s): weights plus the scaling stats from their training run (don't refit these)
        self.members = []
        for name in os.environ.get("NBN_LSTM", "lstm.pt").split(","):
            path = Path(name.strip())
            path = path if path.is_absolute() or path.exists() else MODEL_DIR / path
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            if cfg.get("TEMP_COLS"):
                raise ValueError(f"{path.name}: temperature-arm models aren't supported here")
            net = PropLSTM(len(cfg["SEQ_COLS"]) + 1, len(cfg["CTX_COLS"]), hidden=cfg["HIDDEN"],
                           dropout=cfg.get("DROPOUT", 0.1), layers=cfg.get("LAYERS", 1))
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.members.append({"name": path.name, "cfg": cfg, "stats": ckpt["stats"], "net": net})
        self.cfg, self.stats, self.lstm = (self.members[0][k] for k in ("cfg", "stats", "net"))
        needed = {c for m in self.members for c in m["cfg"]["SEQ_COLS"] + m["cfg"]["CTX_COLS"]}
        if needed - set(df.columns):
            df = add_extra_features(df)                         # --features plus models
        self.df = df
        self.by_player = df.groupby("PLAYER_ID").indices        # player -> row positions

        self.teams = pd.read_parquet(TEAM_DATA).sort_values(["TEAM_ID", "GAME_DATE"])
        cols = ["gameId", "gameDateEst", "gameDateTimeUTC", "gameStatus", "seasonYear",
                "homeTeam_teamId", "homeTeam_teamTricode", "homeTeam_teamCity", "homeTeam_teamName",
                "awayTeam_teamId", "awayTeam_teamTricode", "awayTeam_teamCity", "awayTeam_teamName"]
        sched = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(SCHEDULE_DIR.glob("*.parquet"))])
        sched = sched[~sched["gameId"].str.startswith("001")]  # drop preseason
        sched["GAME_DATE"] = pd.to_datetime(sched["gameDateEst"].str[:10])
        self.schedule = sched.drop_duplicates("gameId").set_index("gameId")

        # baseline: linear regression with one fixed sigma (saved by baseline.py)
        saved = joblib.load(MODEL_DIR / "baseline_model.pkl")
        self.base_model, self.base_sigma = saved["model"], float(saved["sigma"])
        self.base_scaler = joblib.load(MODEL_DIR / "baseline_scaler.pkl")

        self._predict_all_rows()

    # ------------------------------------------------------------------ model calls
    def _lstm_forward(self, seq_raw, ctx_raw, member=None, native=False):
        """Raw (unscaled) inputs -> (mu, sigma) in points, using the checkpoint's stats."""
        member = member or self.members[0]
        st, net = member["stats"], member["net"]
        has_game = ~np.isnan(seq_raw[:, :, :1])
        seq = np.concatenate([scale(seq_raw, st["seq_mean"], st["seq_std"]),
                              has_game.astype(np.float32)], axis=2)
        ctx = scale(ctx_raw, st["ctx_mean"], st["ctx_std"])
        mus, sigmas = [], []
        with torch.no_grad():
            for i in range(0, len(seq), 8192):
                mu, sigma = net(torch.from_numpy(seq[i:i + 8192]),
                                torch.from_numpy(ctx[i:i + 8192]))
                mus.append(mu.numpy())
                sigmas.append(sigma.numpy())
        mu = np.concatenate(mus) * st["y_std"] + st["y_mean"]
        sigma = np.concatenate(sigmas) * st["y_std"]          # sigma scales too
        if native:                                            # the model's own units
            return mu, sigma
        if member["cfg"].get("DIST") == "log":                # log(1 + pts) -> moments in points
            mu, sigma = (np.exp(mu + sigma ** 2 / 2) - 1,
                         np.sqrt((np.exp(sigma ** 2) - 1) * np.exp(2 * mu + sigma ** 2)))
        return mu, sigma

    def _ensemble(self, seqs_ctxs):
        """One (mu, sigma) per member -> one Gaussian with the mixture's mean and variance."""
        outs = [self._lstm_forward(s, c, m) for m, (s, c) in zip(self.members, seqs_ctxs)]
        mus, sigs = np.array([o[0] for o in outs]), np.array([o[1] for o in outs])
        mu = mus.mean(axis=0)
        return mu, np.sqrt((sigs ** 2 + mus ** 2).mean(axis=0) - mu ** 2), outs

    def _baseline_forward(self, X):
        X = pd.DataFrame(X, columns=FEATURES)
        return self.base_model.predict(self.base_scaler.transform(X))

    def _predict_all_rows(self):
        """Predict every played game at startup, with the same inputs as lstm.py and baseline.py."""
        df = self.df
        inputs = [(build_sequences(df, m["cfg"]["SEQ_COLS"], m["cfg"]["SEQ_LEN"]),   # previous games
                   df[m["cfg"]["CTX_COLS"]].to_numpy(float)) for m in self.members]
        mu, sig, self.member_preds = self._ensemble(inputs)
        self.member_native = [self._lstm_forward(s, c, m, native=True)       # for ensemble.py
                              for m, (s, c) in zip(self.members, inputs)]
        df["MU_LSTM"], df["SIG_LSTM"] = mu, sig

        ok = df[FEATURES].notna().all(axis=1).to_numpy()
        df["MU_BASE"] = np.nan
        df.loc[ok, "MU_BASE"] = self._baseline_forward(df.loc[ok, FEATURES])
        df["USABLE"] = usable_mask(df)

    # ------------------------------------------------------------------ lookups
    def search_players(self, q, limit=12):
        """Players whose name contains q, most recently active first."""
        last = self.df.groupby("PLAYER_ID").agg(
            name=("PLAYER_NAME", "last"), team=("TEAM_ABBREVIATION", "last"),
            last_game=("GAME_DATE", "max"), games=("GAME_ID", "size"))
        if q:
            last = last[last["name"].str.lower().str.contains(q.lower(), regex=False)]
        last = last.sort_values("last_game", ascending=False).head(limit)
        return [{"player_id": int(pid), "name": r["name"], "team": r["team"],
                 "last_game": r["last_game"].strftime("%Y-%m-%d"), "games": int(r["games"])}
                for pid, r in last.iterrows()]

    def player_rows(self, player_id):
        idx = self.by_player.get(int(player_id))
        if idx is None:
            raise KeyError(f"unknown player {player_id}")
        return self.df.iloc[idx]

    def games(self, player_id, recent=12, upcoming=4):
        """Upcoming games for the player's current team + their most recent played games."""
        rows = self.player_rows(player_id)
        last = rows.iloc[-1]
        team = int(last["TEAM_ID"])
        s = self.schedule
        future = s[((s["homeTeam_teamId"] == team) | (s["awayTeam_teamId"] == team))
                   & (s["GAME_DATE"] > last["GAME_DATE"]) & (s["gameStatus"] != 3)]
        out = []
        for gid, g in future.sort_values("GAME_DATE").head(upcoming).iterrows():
            home = int(g["homeTeam_teamId"]) == team
            out.append({"game_id": gid, "date": g["GAME_DATE"].strftime("%Y-%m-%d"),
                        "home": home, "status": "upcoming",
                        "opp": g["awayTeam_teamTricode"] if home else g["homeTeam_teamTricode"],
                        "team": g["homeTeam_teamTricode"] if home else g["awayTeam_teamTricode"]})
        for _, r in rows.iloc[::-1].head(recent).iterrows():
            out.append({"game_id": r["GAME_ID"], "date": r["GAME_DATE"].strftime("%Y-%m-%d"),
                        "home": bool(r["HOME"]), "status": "played", "opp": r["OPP_TEAM_ABBREVIATION"],
                        "team": r["TEAM_ABBREVIATION"], "pts": int(r["PTS"]),
                        "split": split_name(r["SEASON"])})
        return out

    # ------------------------------------------------------------------ predictions
    def predict(self, player_id, game_id, line=None):
        """Predict one player-game: played games use the parquet row, upcoming ones a rebuilt row."""
        rows = self.player_rows(player_id)
        hit = rows[rows["GAME_ID"] == game_id]
        if len(hit):
            return self._played(hit.iloc[0], line)
        return self._upcoming(rows, game_id, line)

    def _result(self, info, mu_l, sig_l, mu_b, line, recent):
        line = float(line) if line is not None else info["proxy_line"]
        res = {**info, "line": line, "recent": recent,
               "lstm": {"mu": float(mu_l), "sigma": float(sig_l), "p_over": p_over(line, mu_l, sig_l)},
               "baseline": None}
        if mu_b is not None and not np.isnan(mu_b):
            res["baseline"] = {"mu": float(mu_b), "sigma": self.base_sigma,
                               "p_over": p_over(line, mu_b, self.base_sigma)}
        return res

    def _recent(self, hist, n=10):
        hist = hist.tail(n)
        return [{"date": r["GAME_DATE"].strftime("%Y-%m-%d"), "opp": r["OPP_TEAM_ABBREVIATION"],
                 "home": bool(r["HOME"]), "pts": int(r["PTS"]), "min": float(r["MIN"])}
                for _, r in hist.iterrows()]

    def _played(self, r, line):
        hist = self.player_rows(r["PLAYER_ID"])
        hist = hist[hist["GAME_DATE"] < r["GAME_DATE"]]
        proxy = r[LINE]
        info = {"status": "played", "player_id": int(r["PLAYER_ID"]), "name": r["PLAYER_NAME"],
                "game_id": r["GAME_ID"], "date": r["GAME_DATE"].strftime("%Y-%m-%d"),
                "team": r["TEAM_ABBREVIATION"], "opp": r["OPP_TEAM_ABBREVIATION"],
                "home": bool(r["HOME"]), "season": r["SEASON"], "split": split_name(r["SEASON"]),
                "actual": int(r["PTS"]), "minutes": float(r["MIN"]),
                "proxy_line": None if pd.isna(proxy) else float(proxy),
                "context": self._context(r)}
        if info["proxy_line"] is None and line is None:
            info["proxy_line"] = round(float(r["MU_LSTM"]) * 2) / 2
        return self._result(info, r["MU_LSTM"], r["SIG_LSTM"], r["MU_BASE"], line, self._recent(hist))

    def _context(self, r):
        return {"rest_days": None if pd.isna(r["REST_DAYS"]) else float(r["REST_DAYS"]),
                "b2b": bool(r["B2B"]), "games_played": int(r["GAMES_PLAYED"]),
                "pts_roll10": None if pd.isna(r["PTS_ROLL10"]) else float(r["PTS_ROLL10"]),
                "opp_def_rtg": None if pd.isna(r["OPP_DEF_RTG_ROLL10"]) else float(r["OPP_DEF_RTG_ROLL10"]),
                "opp_pace": None if pd.isna(r["OPP_PACE_ROLL10"]) else float(r["OPP_PACE_ROLL10"])}

    def build_upcoming_row(self, hist, game_id):
        """Rebuild one feature row for a game that isn't in the box scores yet.

        Same steps as build_teams.py: rolling stats over the player's previous
        games (min 3), rest days capped at 7, opponent rolling-10 within the season.
        """
        if game_id not in self.schedule.index:
            raise KeyError(f"game {game_id} is not on the schedule")
        g = self.schedule.loc[game_id]
        hist = hist[hist["GAME_DATE"] < g["GAME_DATE"]]
        if hist.empty:
            raise ValueError("no games before this one")
        team = int(hist.iloc[-1]["TEAM_ID"])
        home_id, away_id = int(g["homeTeam_teamId"]), int(g["awayTeam_teamId"])
        if team not in (home_id, away_id):
            raise ValueError("the player's most recent team is not in this game (trade?)")
        home = int(team == home_id)
        opp = away_id if home else home_id

        row = {"HOME": home, "GAMES_PLAYED": len(hist)}
        for col in ROLL_COLS:
            vals = hist[col].to_numpy(float)
            for w in (5, 10):
                row[f"{col}_ROLL{w}"] = _roll(vals, w)
        pts10 = pd.Series(hist["PTS"].to_numpy(float)[-10:])
        row["PTS_STD10"] = float(pts10.std()) if pts10.notna().sum() >= 3 else np.nan
        row["REST_DAYS"] = float(min((g["GAME_DATE"] - hist.iloc[-1]["GAME_DATE"]).days, 7))
        row["B2B"] = int(row["REST_DAYS"] == 1)
        row["GAMES_PLAYED_LOG"] = float(np.log1p(row["GAMES_PLAYED"]))

        t = self.teams
        opp_games = t[(t["TEAM_ID"] == opp) & (t["SEASON"] == g["seasonYear"])
                      & (t["GAME_DATE"] < g["GAME_DATE"])]
        for src, dst in OPP_COLS.items():
            row[dst] = _roll(opp_games[src].to_numpy(float), 10)
        row[LINE] = round(row["PTS_ROLL10"] * 2) / 2 if not np.isnan(row["PTS_ROLL10"]) else np.nan

        # LSTM sequence: the last SEQ_LEN games, oldest first, NaN-padded at the front
        n = self.cfg["SEQ_LEN"]
        seq = hist[self.cfg["SEQ_COLS"]].to_numpy(np.float32)[-n:]
        if len(seq) < n:
            seq = np.vstack([np.full((n - len(seq), seq.shape[1]), np.nan, np.float32), seq])
        teams = {"team": g["homeTeam_teamTricode"] if home else g["awayTeam_teamTricode"],
                 "opp": g["awayTeam_teamTricode"] if home else g["homeTeam_teamTricode"]}
        return row, seq, g, teams, hist

    def _upcoming(self, rows, game_id, line):
        row, seq, g, teams, hist = self.build_upcoming_row(rows, game_id)
        inputs = []
        for m in self.members:
            missing = [c for c in m["cfg"]["CTX_COLS"] if c not in row]
            if missing:
                raise ValueError(f"{m['name']} needs {missing} for upcoming games; "
                                 "use a --features base model for those")
            n, cols = m["cfg"]["SEQ_LEN"], m["cfg"]["SEQ_COLS"]
            s = hist[cols].to_numpy(np.float32)[-n:]
            if len(s) < n:
                s = np.vstack([np.full((n - len(s), len(cols)), np.nan, np.float32), s])
            inputs.append((s[None], np.array([[row[c] for c in m["cfg"]["CTX_COLS"]]], float)))
        mu_l, sig_l, _ = self._ensemble(inputs)
        mu_b = None
        if all(not pd.isna(row[f]) for f in FEATURES):
            mu_b = float(self._baseline_forward([[row[f] for f in FEATURES]])[0])
        last = rows.iloc[-1]
        info = {"status": "upcoming", "player_id": int(last["PLAYER_ID"]), "name": last["PLAYER_NAME"],
                "game_id": game_id, "date": g["GAME_DATE"].strftime("%Y-%m-%d"),
                "tipoff_utc": g["gameDateTimeUTC"], "home": bool(row["HOME"]),
                "season": g["seasonYear"], "split": split_name(g["seasonYear"]),
                "actual": None, "minutes": None, "proxy_line": None if pd.isna(row[LINE]) else row[LINE],
                "context": {"rest_days": row["REST_DAYS"], "b2b": bool(row["B2B"]),
                            "games_played": row["GAMES_PLAYED"], "pts_roll10": row["PTS_ROLL10"],
                            "opp_def_rtg": row["OPP_DEF_RTG_ROLL10"], "opp_pace": row["OPP_PACE_ROLL10"]},
                **teams}
        if info["proxy_line"] is None and line is None:
            info["proxy_line"] = round(float(mu_l[0]) * 2) / 2
        return self._result(info, mu_l[0], sig_l[0], mu_b, line, self._recent(hist))

    # ------------------------------------------------------------------ evaluation views
    def calibration(self, season=VAL_SEASON, bins=10):
        """Reliability table on one season: stated P(over) vs how often it went over.

        Same binning and push rule as baseline.evaluate(), against the proxy line.
        """
        d = self.df[self.df["USABLE"] & (self.df["SEASON"] == season)]
        d = d[d["PTS"] != d[LINE]]                       # drop pushes
        went_over = (d["PTS"] > d[LINE]).to_numpy()
        out = {"season": season, "rows": int(len(d)), "line": LINE, "models": {}}
        edges = np.linspace(0, 1, bins + 1)
        for name, mu, sig in [("lstm", d["MU_LSTM"], d["SIG_LSTM"]),
                              ("baseline", d["MU_BASE"], self.base_sigma)]:
            p = 1 - norm.cdf(d[LINE], mu, sig)
            which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
            table = []
            for b in range(bins):
                m = which == b
                table.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                              "stated": float(p[m].mean()) if m.any() else None,
                              "observed": float(went_over[m].mean()) if m.any() else None})
            ece = sum(t["n"] / len(d) * abs(t["stated"] - t["observed"]) for t in table if t["n"])
            out["models"][name] = {"bins": table, "ece": float(ece)}
        return out

    def sigma_vs_form(self, season=VAL_SEASON):
        """Median LSTM sigma by recent scoring level, next to the baseline's single sigma."""
        d = self.df[self.df["USABLE"] & (self.df["SEASON"] == season)]
        edges = list(range(0, 36, 5))
        cut = pd.cut(d["PTS_ROLL10"], edges + [np.inf], right=False)
        g = d.groupby(cut, observed=True)
        rows = []
        for iv, grp in g:
            rows.append({"lo": float(iv.left), "hi": None if np.isinf(iv.right) else float(iv.right),
                         "n": int(len(grp)), "lstm_sigma": float(grp["SIG_LSTM"].median()),
                         "actual_spread": float((grp["PTS"] - grp["MU_LSTM"]).std())})
        return {"season": season, "baseline_sigma": self.base_sigma, "rows": rows}


def _check(p, n=200, seed=0):
    """Rebuild n played games as if they were upcoming and compare with the parquet path."""
    rng = np.random.default_rng(seed)
    d = p.df[p.df["USABLE"] & (p.df["SEASON"] == VAL_SEASON)]
    d = d[d["GAME_ID"].isin(p.schedule.index)]
    diffs = []
    for i in rng.choice(len(d), size=min(n, len(d)), replace=False):
        r = d.iloc[i]
        rows = p.player_rows(r["PLAYER_ID"])
        try:
            up = p._upcoming(rows[rows["GAME_DATE"] <= r["GAME_DATE"]], r["GAME_ID"], r[LINE])
        except ValueError:
            continue                                     # trade on the day etc.
        diffs.append([abs(up["lstm"]["mu"] - r["MU_LSTM"]), abs(up["lstm"]["sigma"] - r["SIG_LSTM"]),
                      abs(up["baseline"]["mu"] - r["MU_BASE"]) if up["baseline"] else np.nan])
    diffs = np.array(diffs)
    print(f"checked {len(diffs)} games   max |diff|  LSTM mu {np.nanmax(diffs[:, 0]):.4f}  "
          f"LSTM sigma {np.nanmax(diffs[:, 1]):.4f}  baseline mu {np.nanmax(diffs[:, 2]):.4f}")
    print(f"median |diff|  LSTM mu {np.nanmedian(diffs[:, 0]):.4f}  baseline mu {np.nanmedian(diffs[:, 2]):.4f}")


def main():
    ap = argparse.ArgumentParser(description="Predict a player's points with both models.")
    ap.add_argument("player", nargs="?", help="player name (or part of it)")
    ap.add_argument("--game", help="GAME_ID (default: the player's next game)")
    ap.add_argument("--line", type=float, help="over/under line (default: proxy line)")
    ap.add_argument("--check", action="store_true", help="verify the upcoming-game builder")
    args = ap.parse_args()

    p = Predictor()
    if args.check:
        _check(p)
        return
    if not args.player:
        ap.error("give a player name, or --check")
    found = p.search_players(args.player, limit=1)
    if not found:
        raise SystemExit(f"no player matching {args.player!r}")
    pid = found[0]["player_id"]
    game = args.game or p.games(pid)[0]["game_id"]
    r = p.predict(pid, game, args.line)
    print(f"{r['name']}  {r['date']}  {r['team']} {'vs' if r['home'] else '@'} {r['opp']}  ({r['status']})")
    print(f"line {r['line']}")
    for k in ["lstm", "baseline"]:
        m = r[k]
        if m:
            print(f"  {k:<9} mu {m['mu']:5.1f}  sigma {m['sigma']:4.1f}  P(over) {m['p_over']:.1%}")
    if r["actual"] is not None:
        print(f"  actual    {r['actual']} points")


if __name__ == "__main__":
    main()
