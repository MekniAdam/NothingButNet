"""
Local web UI for the project (live demo + team dashboard).

    python app.py              # http://127.0.0.1:8000
    python app.py --port 8080
    python app.py --open       # also opens the browser

Uses Python's built-in http.server, so no extra packages. The models are loaded
once (a few seconds), then the page in ui/ asks for JSON from the endpoints
below. Numbers on the page come from predict.py, the run folders in runs/, or
the files in data/ and figures/.

Endpoints (GET, JSON unless noted):
  /api/status                      which pipeline steps have output on disk
  /api/players?q=miller            player search
  /api/games?player_id=...         upcoming + recent games for a player
  /api/predict?player_id&game_id[&line]
  /api/bets                        logged consensus lines vs model calls vs results
  /api/runs                        every run folder (params + metrics + history)
  /api/calibration                 reliability table on the validation season
  /api/sigma                       LSTM sigma by scoring level vs the fixed sigma
  /api/suggest?model=blend         model-ranked bets per book (suggest.py)
  /api/experimental                experimental P(over) variants vs the originals (experimental.py)
  /files/<figures|runs>/...        images from figures/ and runs/ (read-only)
"""

import argparse
import json
import math
import threading
import traceback
import webbrowser
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
RUNS_DIR = ROOT / "runs"
LINES_DIR = ROOT / "data" / "lines"
FILE_ROOTS = {"figures": ROOT / "figures", "runs": RUNS_DIR}   # the only folders /files/ serves

_predictor = None
_predictor_error = None
_lock = threading.Lock()
_cache = {}


def predictor():
    """Load the models once, the first time a request needs them."""
    global _predictor, _predictor_error
    with _lock:
        if _predictor is None and _predictor_error is None:
            try:
                from predict import Predictor
                _predictor = Predictor()
            except Exception as e:                       # missing data / weights
                _predictor_error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
    if _predictor is None:
        raise RuntimeError(_predictor_error)
    return _predictor


def cached(key, fn):
    if key not in _cache:
        _cache[key] = fn()
    return _cache[key]


def clean(obj):
    """numpy / NaN -> plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def file_info(path):
    if not path.exists():
        return None
    return {"path": str(path.relative_to(ROOT)),
            "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes")}


def latest_run(kind):
    runs = sorted(RUNS_DIR.glob(f"*_{kind}")) if RUNS_DIR.exists() else []
    return runs[-1] if runs else None


def view_status():
    """Status of each pipeline step, based on which output files exist."""
    raw = ROOT / "data" / "raw" / "player_gamelogs"
    feats = ROOT / "data" / "clean" / "players_features.parquet"
    figs = sorted((ROOT / "figures").glob("eda_*.png"))
    lines_csv = LINES_DIR / "player_points_lines.csv"
    consensus = LINES_DIR / "consensus_lines.csv"
    unmatched = LINES_DIR / "unmatched_names.csv"

    def step(id_, name, script, state, detail, file=None):
        return {"id": id_, "name": name, "script": script, "state": state,
                "detail": detail, "file": file}

    seasons = len(list(raw.glob("*.parquet"))) if raw.exists() else 0
    days_logged, last_snap = 0, None
    if lines_csv.exists():
        snaps = pd.read_csv(lines_csv, usecols=["snapshot_utc"])["snapshot_utc"]
        days_logged = snaps.str[:10].nunique()
        last_snap = snaps.max()
    n_unmatched = max(0, len(pd.read_csv(unmatched))) if unmatched.exists() else 0
    n_lines = len(pd.read_csv(consensus)) if consensus.exists() else 0
    base_run, lstm_run = latest_run("baseline"), latest_run("lstm")
    inj_run, win_run = latest_run("lstm_injury"), latest_run("temp_window")
    news_file = ROOT / "data" / "news" / "team_game_news.parquet"
    news_games = len(pd.read_parquet(news_file, columns=["GAME_ID"])) if news_file.exists() else 0

    steps = [
        step("download", "Download box scores", "setup_data.py",
             "built" if seasons else "missing", f"{seasons} season files" if seasons else "run setup_data.py",
             file_info(raw)),
        step("features", "Build features", "build_teams.py",
             "built" if feats.exists() else "missing", "players_features.parquet", file_info(feats)),
        step("eda", "Data exploration", "eda.py",
             "built" if figs else "missing", f"{len(figs)} plots in figures/"),
        step("baseline", "Baseline: linear regression, fixed σ", "baseline.py",
             "built" if base_run else "missing", base_run.name if base_run else "no run folder yet"),
        step("lstm", "LSTM: per-game σ, Gaussian NLL", "lstm.py",
             "built" if lstm_run else "missing", lstm_run.name if lstm_run else "no run folder yet"),
        step("logger", "Log real prop lines", "log_lines.py",
             "built" if lines_csv.exists() else "missing",
             f"{days_logged} day(s) logged, last snapshot {last_snap}" if last_snap else "no lines logged",
             file_info(lines_csv)),
        step("match", "Match lines to games", "match_lines.py",
             "built" if consensus.exists() else "missing",
             f"{n_lines} player-game lines, {n_unmatched} unmatched names", file_info(consensus)),
        step("demo", "Live demo UI", "app.py", "built", "this page"),
        # "ready" = the code exists but hasn't been run yet, "built" = a run folder exists.
        step("injury", "Injury temperature on σ", "lstm.py --arm injury",
             "built" if inj_run else "ready",
             inj_run.name if inj_run else "code ready; no run yet", None),
        step("news", "News temperature on σ (Google News + DistilBERT)", "news.py",
             "built" if news_games else "ready",
             f"{news_games} team-games with headlines" if news_games else "code ready; run news.py fetch, then build"),
        step("experiment", "Controlled experiment: base vs +injury vs +news", "temperature_window.py",
             "built" if win_run else "ready",
             win_run.name if win_run else "recent-window arms; needs news first"),
        step("test", "Final test evaluation (2025-26 →)", "", "planned", "evaluated once, at the end"),
    ]
    runs = sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir()) if RUNS_DIR.exists() else []
    return {"steps": steps, "counts": {"runs": len(runs), "lines": n_lines,
                                       "built": sum(s["state"] == "built" for s in steps),
                                       "steps": len(steps)},
            "latest": {"baseline": base_run.name if base_run else None,
                       "lstm": lstm_run.name if lstm_run else None},
            "figures": [{"file": f"figures/{f.name}", "name": f.stem} for f in figs],
            "eda_summary": (ROOT / "figures" / "eda_summary.txt").read_text()
            if (ROOT / "figures" / "eda_summary.txt").exists() else None,
            "models_loaded": _predictor is not None, "model_error": _predictor_error}


def view_runs():
    out = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True) if RUNS_DIR.exists() else []:
        if not d.is_dir():
            continue
        run = {"name": d.name, "kind": d.name.split("_")[-1], "files": sorted(f.name for f in d.iterdir())}
        for key, fname in [("params", "params.json"), ("metrics", "metrics.json")]:
            f = d / fname
            run[key] = json.loads(f.read_text()) if f.exists() else None
        h = d / "history.csv"
        run["history"] = pd.read_csv(h).to_dict("records") if h.exists() else None
        run["learning_curve"] = f"runs/{d.name}/learning_curve.png" if (d / "learning_curve.png").exists() else None
        out.append(run)
    return out


def view_bets():
    """Every logged consensus line with both models' P(over), and the result once played.

    Actual points come from match_lines.py (PTS column), or from
    players_features.parquet if match_lines.py hasn't been re-run.
    """
    path = LINES_DIR / "consensus_lines.csv"
    if not path.exists():
        return {"rows": [], "summary": None, "source": None}
    p = predictor()
    lines = pd.read_csv(path, dtype={"GAME_ID": str})
    played = p.df.set_index(["PLAYER_ID", "GAME_ID"])["PTS"]
    rows = []
    for _, r in lines.iterrows():
        pid, gid, line = int(r["PLAYER_ID"]), r["GAME_ID"], float(r["line"])
        item = {"player_id": pid, "game_id": gid, "name": r["PLAYER_NAME"], "tipoff_utc": r["commence_time"],
                "line": line, "n_books": int(r["n_books"]), "p_market": r["p_over_market"],
                "best_over": r["best_price_over"], "best_under": r["best_price_under"],
                "lstm": None, "baseline": None, "error": None}
        try:
            pr = p.predict(pid, gid, line)
            item["lstm"], item["baseline"] = pr["lstm"]["p_over"], (pr["baseline"] or {}).get("p_over")
            item["mu"], item["sigma"] = pr["lstm"]["mu"], pr["lstm"]["sigma"]
            item["matchup"] = f"{pr['team']} {'vs' if pr['home'] else '@'} {pr['opp']}"
        except Exception as e:
            item["error"] = str(e)
        pts = r["PTS"] if "PTS" in r and not pd.isna(r["PTS"]) else played.get((pid, gid))
        if pts is None or pd.isna(pts):
            item["result"] = "pending"
        else:
            item["pts"] = int(pts)
            item["result"] = "push" if pts == line else ("over" if pts > line else "under")
        rows.append(item)

    def record(key):
        """A pick is the side the model gives > 50%. Pushes and pending lines are skipped."""
        settled = [x for x in rows if x["result"] in ("over", "under") and x[key] is not None]
        wins = sum((x[key] > 0.5) == (x["result"] == "over") for x in settled)
        return {"settled": len(settled), "wins": wins}

    summary = {"total": len(rows), "pending": sum(x["result"] == "pending" for x in rows),
               "settled": sum(x["result"] in ("over", "under", "push") for x in rows),
               "lstm": record("lstm"), "baseline": record("baseline"), "market": record("p_market"),
               "games": int(lines["GAME_ID"].nunique()),
               "last_snapshot": lines["snapshot_utc"].max()}
    return {"rows": rows, "summary": summary, "source": file_info(path)}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(UI_DIR), **kw)

    def end_headers(self):
        # Always revalidate ui/ files, so an edited app.js isn't served from the browser cache
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):            # only log API calls
        if "/api/" in str(args[0] if args else "") or (args and str(args[0]).isdigit()):
            super().log_message(fmt, *args)

    def send_json(self, data, code=200):
        body = json.dumps(clean(data)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path.startswith("/api/"):
            try:
                self.send_json(self.api(url.path[5:], q))
            except (KeyError, ValueError) as e:
                self.send_json({"error": str(e).strip("'\"")}, 404)
            except Exception as e:
                traceback.print_exc()
                self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)
            return
        if url.path.startswith("/files/"):
            return self.serve_file(unquote(url.path[7:]))
        return super().do_GET()                     # ui/index.html, ui/app.js, ...

    def api(self, name, q):
        if name == "status":
            return view_status()
        if name == "runs":
            return view_runs()
        p = predictor()
        if name == "players":
            return p.search_players(q.get("q", ""))
        if name == "games":
            return p.games(int(q["player_id"]))
        if name == "predict":
            line = float(q["line"]) if q.get("line") else None
            return p.predict(int(q["player_id"]), q["game_id"], line)
        if name == "bets":
            return cached("bets", view_bets)
        if name == "calibration":
            return cached("calibration", p.calibration)
        if name == "sigma":
            return cached("sigma", p.sigma_vs_form)
        if name == "suggest":
            from suggest import view_suggestions
            model = q.get("model", "blend")
            return cached(f"suggest-{model}", lambda: view_suggestions(cached("bets", view_bets), p, ROOT, model))
        if name == "experimental":
            from experimental import build
            return cached("experimental", lambda: build(cached("bets", view_bets), p))
        raise KeyError(f"no endpoint /api/{name}")

    def serve_file(self, rel):
        top, _, rest = rel.partition("/")
        base = FILE_ROOTS.get(top)
        path = (base / rest).resolve() if base else None
        if not path or base.resolve() not in path.parents or not path.is_file() \
                or path.suffix.lower() not in {".png", ".txt", ".csv", ".json"}:
            self.send_error(404)
            return
        data = path.read_bytes()
        types = {".png": "image/png", ".txt": "text/plain", ".csv": "text/csv", ".json": "application/json"}
        self.send_response(200)
        self.send_header("Content-Type", types[path.suffix.lower()])
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    ap = argparse.ArgumentParser(description="Nothing But Net UI")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="open the browser")
    args = ap.parse_args()

    # Load models in the background so the page opens immediately.
    threading.Thread(target=lambda: _safe(predictor), daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Nothing But Net UI on {url}   (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


def _safe(fn):
    try:
        fn()
    except Exception:
        pass


if __name__ == "__main__":
    main()
