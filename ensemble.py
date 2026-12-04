"""
ensemble.py - Combine several trained LSTMs (usually the same settings, different seeds)
and score them on the validation season (or, once, the test seasons), each one alone
and as an ensemble, next to the linear baseline.

The ensemble is a MIXTURE: its density is the average of the members' densities, and
its P(over) the average of their P(over)s. Averaging models trained from different
random starts cancels part of each one's random error, which usually lowers NLL.
Members can be Gaussian or --dist log models (each is scored in its own form).

    python lstm.py --tag best_s1 --seed 1 <settings> ... (one run per seed), then
    python ensemble.py lstm_best_s1.pt lstm_best_s2.pt lstm_best_s3.pt
    python ensemble.py --glob "lstm_best_s*.pt"
    python ensemble.py --glob "lstm_best_log_s*.pt" --split test   # final test, run ONCE

For stacker.py / the app the same files go in NBN_LSTM (see predict.py).
Writes: runs/<time>_ensemble/ (params.json, log.txt, metrics.json)
"""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.stats import norm

from runlog import save_metrics, start_run
from split import LINE, TARGET, TEST_FIRST, VAL_SEASON

MODEL_DIR = Path(os.environ.get("NBN_MODEL_DIR", Path(__file__).resolve().parent / "models"))


def member_density(y, mu, sig, dist):
    """Density in POINTS (log models: N(log1p y) / (1 + y))."""
    if dist == "log":
        return norm.pdf(np.log1p(y), mu, sig) / (1 + y)
    return norm.pdf(y, mu, sig)


def member_p_over(line, mu, sig, dist):
    if dist == "log":
        return 1 - norm.cdf((np.log1p(line) - mu) / sig)
    return 1 - norm.cdf(line, mu, sig)


def member_point(mu, dist):
    """Point prediction: the mean (Gaussian) or the median in points (log)."""
    return np.expm1(mu) if dist == "log" else mu


def score(name, y, point, dens, p_over, line):
    mae = float(np.mean(np.abs(y - point)))
    nll = float(-np.mean(np.log(np.maximum(dens, 1e-300))))
    went_over, no_push = (y > line), y != line
    hit = float(np.mean((p_over > 0.5)[no_push] == went_over[no_push]))
    b = np.clip(np.digitize(p_over[no_push], np.linspace(0, 1, 11)) - 1, 0, 9)
    ece = float(sum((b == k).mean() * abs(p_over[no_push][b == k].mean() - went_over[no_push][b == k].mean())
                    for k in range(10) if (b == k).any()))
    print(f"{name:<34} MAE={mae:5.3f}  NLL={nll:6.4f}  hit={hit:6.1%}  ECE={ece:.3f}")
    return {"mae": mae, "nll": nll, "hit_rate": hit, "ece": ece}


def main():
    ap = argparse.ArgumentParser(description="Score a seed ensemble of LSTMs on the validation or test seasons.")
    ap.add_argument("models", nargs="*", help="checkpoint files in models/ (or paths)")
    ap.add_argument("--glob", help='e.g. "lstm_best_s*.pt"')
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="val = 2024-25 (default); test = 2025-26 onward, the final evaluation (run once)")
    args = ap.parse_args()
    files = list(args.models) + ([p.name for p in sorted(MODEL_DIR.glob(args.glob))] if args.glob else [])
    if not files:
        raise SystemExit("no models given")
    files = [f if Path(f).exists() else str(MODEL_DIR / f) for f in files]

    seasons = VAL_SEASON if args.split == "val" else f"{TEST_FIRST} onward"
    run_dir = start_run("ensemble" if args.split == "val" else "ensemble_test",
                        {"members": files, "split": args.split, "season": seasons})
    os.environ["NBN_LSTM"] = ",".join(files)
    from predict import Predictor
    pred = Predictor()

    df = pred.df
    in_split = df["SEASON"] == VAL_SEASON if args.split == "val" else df["SEASON"] >= TEST_FIRST
    m = (df["USABLE"] & in_split).to_numpy()
    y, line = df.loc[m, TARGET].to_numpy(float), df.loc[m, LINE].to_numpy(float)
    print(f"{args.split} rows ({seasons}): {m.sum():,}\n")

    # reference: the linear baseline (fixed sigma), scored on the same rows
    mu_b = df.loc[m, "MU_BASE"].to_numpy(float)
    sig_b = np.full_like(mu_b, pred.base_sigma)
    baseline = score("baseline (linear, fixed sigma)", y, mu_b, member_density(y, mu_b, sig_b, "gaussian"),
                     member_p_over(line, mu_b, sig_b, "gaussian"), line)
    print()

    dens, povers, points = [], [], []
    metrics = {"split": args.split, "rows": int(m.sum()), "baseline": baseline, "members": {}}
    for mem, (mu, sig) in zip(pred.members, pred.member_native):
        dist = mem["cfg"].get("DIST", "gaussian")
        mu, sig = mu[m], sig[m]
        dens.append(member_density(y, mu, sig, dist))
        povers.append(member_p_over(line, mu, sig, dist))
        points.append(member_point(mu, dist))
        metrics["members"][mem["name"]] = score(mem["name"], y, points[-1], dens[-1], povers[-1], line)

    print()
    metrics["ensemble"] = score(f"ENSEMBLE of {len(files)}", y, np.mean(points, axis=0),
                                np.mean(dens, axis=0), np.mean(povers, axis=0), line)
    avg = {k: float(np.mean([v[k] for v in metrics["members"].values()])) for k in ("mae", "nll", "ece")}
    print(f"\naverage single member: MAE={avg['mae']:.3f}  NLL={avg['nll']:.4f}  ECE={avg['ece']:.3f}")
    metrics["member_average"] = avg
    save_metrics(run_dir, metrics)


if __name__ == "__main__":
    main()
