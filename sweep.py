"""
sweep.py - Run lstm.py with several settings and rank them by validation NLL.

Every run uses the same seed and the same --frac sample of players, so the only thing
that differs is the setting. Runs and weights go to runs/sweep_<time>/, never into
runs/ or models/ themselves.

    python sweep.py                                  # stage 1: one change at a time from the base
    python sweep.py --frac 0.3 -s "features=plus dist=log" -s "features=plus dist=log hidden=256"
    python sweep.py --seeds 1 2 3 -s default -s "features=plus"   # repeat each over seeds

Each -s is one setting: lstm.py options written as name=value (or a bare flag name,
e.g. "patience=5 scheduler"); "default" = the default model.
Writes runs/sweep_<time>/results.csv, sorted by mean val NLL.
Small NLL differences (a few thousandths) can be seed noise: confirm winners with --seeds.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

STAGE1 = ["default", "features=plus", "dist=log", "seq-len=5", "seq-len=20",
          "hidden=64", "hidden=256", "layers=2", "dropout=0.3",
          "lr=3e-4", "weight-decay=1e-5", "patience=5 scheduler"]


def to_options(setting):
    """'features=plus scheduler' -> ['--features', 'plus', '--scheduler']"""
    opts = []
    for tok in setting.split():
        if tok == "default":
            continue
        name, _, value = tok.partition("=")
        opts += [f"--{name.lstrip('-')}"] + ([value] if value else [])
    return opts


def main():
    ap = argparse.ArgumentParser(description="Small hyperparameter sweep over lstm.py.")
    ap.add_argument("-s", "--setting", dest="settings", action="append", default=[],
                    help='one setting, e.g. -s "hidden=256 dropout=0.3" (repeatable)')
    ap.add_argument("--frac", type=float, default=0.3, help="fraction of players (default 0.3)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    settings = args.settings or STAGE1

    out = ROOT / "runs" / f"sweep_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    (out / "models").mkdir(parents=True)
    env = {**os.environ, "NBN_RUNS_DIR": str(out), "NBN_MODEL_DIR": str(out / "models"),
           "PYTHONUNBUFFERED": "1"}
    for f in (ROOT / "models").glob("baseline_*"):            # lets lstm.py print the baseline too
        (out / "models" / f.name).write_bytes(f.read_bytes())

    rows = []
    for i, setting in enumerate(settings):
        for seed in args.seeds:
            tag = f"sw{i:02d}_s{seed}"
            cmd = [sys.executable, "lstm.py", "--frac", str(args.frac), "--seed", str(seed),
                   "--epochs", str(args.epochs), "--tag", tag, *to_options(setting)]
            print(f"[{i + 1}/{len(settings)}] seed {seed}: {setting}", flush=True)
            res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
            run = sorted(out.glob(f"*_lstm_{tag}"))
            if res.returncode != 0 or not run or not (run[-1] / "metrics.json").exists():
                print("   failed:", res.stderr.strip().splitlines()[-1:] or res.stdout[-300:])
                continue
            met = json.loads((run[-1] / "metrics.json").read_text())
            v = met["val"]["LSTM"]
            rows.append({"setting": setting, "seed": seed, "val_nll": v["nll"],
                         "mae": v["mae"], "ece": v["ece"], "hit_proxy": v["hit_rate"],
                         "best_epoch": met["best_epoch"], "params": met["parameters"],
                         "run": run[-1].name})
            print(f"   val NLL {v['nll']:.4f}  MAE {v['mae']:.3f}  ECE {v['ece']:.3f}  "
                  f"(best epoch {met['best_epoch']})", flush=True)

    res = pd.DataFrame(rows)
    if res.empty:
        return
    res.to_csv(out / "results.csv", index=False)
    summary = (res.groupby("setting", sort=False)
               .agg(val_nll=("val_nll", "mean"), nll_sd=("val_nll", "std"), mae=("mae", "mean"),
                    ece=("ece", "mean"), n=("seed", "size"))
               .sort_values("val_nll"))
    summary.to_csv(out / "summary.csv")
    print("\nranked by mean val NLL (lower is better):")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nsaved {out.relative_to(ROOT)}/results.csv and summary.csv")


if __name__ == "__main__":
    main()
