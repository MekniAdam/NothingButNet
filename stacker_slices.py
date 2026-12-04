"""
stacker_slices.py - Is the LSTM's weight b positive in some SUB-market, even though
it is ~0 overall?  (stacker.py fitted separately on slices of the 2024-25 lines)

Slices (all known before tip-off, none uses the result):
  line size         line < 12.5,  12.5-22.5,  > 22.5
  LSTM's lean       z > 0 (model says over) / z < 0 (model says under)
  teammates out     none,  some,  major (rotation teammates out who average >= MAJOR_MIN
                    minutes in total, from availability.py)

Per slice:
  * b fitted on that slice's lines, with a 95% CI that resamples game days
  * walk-forward: the stacker refitted before each day on EARLIER lines of the same
    slice only, minus the market-only control (b = 0). Below 0 = the LSTM helps there.
With 8 slices, one CI excluding 0 by chance is not unlikely (multiple comparisons):
treat a single "hit" as a lead to confirm on other data, not a result.

    python stacker_slices.py                         # the default model (models/lstm.pt)
    NBN_LSTM=lstm_best_log_s1.pt,...,lstm_best_log_s5.pt python stacker_slices.py
"""

import numpy as np
import pandas as pd

from availability import add_availability
from stacker import (HISTORY, MIN_PRIOR, day_bootstrap, design, fit, load_lines,
                     log_loss_each, walk_forward)

MAJOR_MIN = 30          # minutes per game of the absent rotation teammates, in total
N_BOOT_B = 300


def slices(d):
    out_min = d["MATES_OUT_MIN"]
    return {
        "line < 12.5": d["line"] < 12.5,
        "line 12.5-22.5": d["line"].between(12.5, 22.5),
        "line > 22.5": d["line"] > 22.5,
        "LSTM leans over (z > 0)": d["z"] > 0,
        "LSTM leans under (z < 0)": d["z"] < 0,
        "no teammate out": d["MATES_OUT"] == 0,
        f"teammates out < {MAJOR_MIN} min": (d["MATES_OUT"] > 0) & (out_min < MAJOR_MIN),
        f"major: teammates out >= {MAJOR_MIN} min": out_min >= MAJOR_MIN,
    }


def main():
    from predict import Predictor
    pred = Predictor()
    names = ", ".join(m["name"] for m in pred.members)
    print(f"model: {names}")
    if "MATES_OUT" not in pred.df.columns:
        pred.df = add_availability(pred.df)
    d = load_lines(HISTORY, pred)
    d = d.merge(pred.df[["PLAYER_ID", "GAME_ID", "MATES_OUT", "MATES_OUT_MIN"]].astype({"GAME_ID": str}),
                on=["PLAYER_ID", "GAME_ID"], how="left")

    print(f"\n{'slice':<34}{'lines':>7}{'days':>6}{'market':>9}{'LSTM':>8}"
          f"{'b':>8}{'b 95% CI':>18}{'WF stack-ctrl':>15}{'95% CI':>20}")
    for name, mask in slices(d).items():
        s = d[mask.to_numpy()].reset_index(drop=True)
        y = s["y"].to_numpy()
        b = fit(design(s), y)[1]
        b_lo, b_hi = day_bootstrap(s, lambda x: fit(design(x), x["y"].to_numpy())[1], n=N_BOOT_B)

        wf = s.copy()
        walk_forward(wf)                                   # refit on earlier days of this slice
        diff = log_loss_each(wf["p_stack"], y) - log_loss_each(wf["p_control"], y)
        lo, hi = day_bootstrap(wf.assign(_d=diff), lambda x: x["_d"].mean())
        flag = " *" if b_lo > 0 or hi < 0 else ""
        print(f"{name:<34}{len(s):>7,}{s['day'].nunique():>6}"
              f"{log_loss_each(s['p_market'], y).mean():>9.4f}{log_loss_each(s['p_lstm'], y).mean():>8.4f}"
              f"{b:>+8.3f}{f'[{b_lo:+.3f}, {b_hi:+.3f}]':>18}"
              f"{diff.mean():>+15.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>20}{flag}")
    print(f"\n* = b's CI above 0, or the walk-forward stacker beats the control (CI below 0).")
    print(f"walk-forward uses the market until a slice has {MIN_PRIOR} earlier lines.")


if __name__ == "__main__":
    main()
