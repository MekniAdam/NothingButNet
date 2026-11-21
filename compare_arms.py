"""
Compares the lstm.py arms (base vs +injury) side by side.

Uses the newest run of each arm with the same seed and data fraction, so the
arm is the only difference between columns. Prints validation metrics overall,
by scorer tier and by availability group, read from metrics.json.

    python compare_arms.py               # seed 42, all players
    python compare_arms.py --seed 7 --frac 0.1

The recent-window arms (including news) are compared within a single
temperature_window.py run instead.
"""

import argparse
import json

from runlog import RUNS_DIR

ARMS = {"base": "lstm", "injury": "lstm_injury"}
METRICS = [("nll", "NLL", 3), ("ece", "ECE", 3), ("mae", "MAE", 2), ("hit_rate", "hit", 3)]


def newest_run(suffix, seed, frac):
    for d in sorted(RUNS_DIR.glob(f"*_{suffix}"), reverse=True):
        try:
            params = json.loads((d / "params.json").read_text())["params"]
            metrics = json.loads((d / "metrics.json").read_text())
        except FileNotFoundError:
            continue                                   # crashed run: no metrics
        if params.get("seed") == seed and float(params.get("frac", 1)) == frac:
            return d.name, metrics
    return None, None


def model_entry(block):
    """The LSTM entry of a metrics block ('LSTM' or 'LSTM +<arm>')."""
    return next(v for k, v in block.items() if k.startswith("LSTM"))


def main():
    ap = argparse.ArgumentParser(description="Compare lstm.py arms")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frac", type=float, default=1.0)
    args = ap.parse_args()

    runs = {}
    for arm, suffix in ARMS.items():
        name, m = newest_run(suffix, args.seed, args.frac)
        if name:
            runs[arm] = (name, m)
            print(f"{arm:<7} {name}")
        else:
            print(f"{arm:<7} no run with seed {args.seed}, frac {args.frac}:  python lstm.py --arm {arm}")
    if len(runs) < 2:
        return

    def table(title, get):
        print(f"\n{title}")
        print(f"  {'':<30}" + "".join(f"{arm + ' ' + lbl:>16}" for _, lbl, _ in METRICS for arm in runs))
        groups = get(next(iter(runs.values()))[1])
        for g in groups:
            row = f"  {g:<30}"
            for key, _, d in METRICS:
                for arm, (_, m) in runs.items():
                    row += f"{model_entry(get(m)[g])[key]:>16.{d}f}"
            print(row)

    table("Validation, overall", lambda m: {"all rows": m["val"]})
    table("By scorer tier", lambda m: m["val_by_tier"])
    if all("val_by_availability" in m for _, m in runs.values()):
        table("By availability", lambda m: m["val_by_availability"])
    else:
        print("\n(rerun the base arm with the current lstm.py to get the availability breakdown)")


if __name__ == "__main__":
    main()
