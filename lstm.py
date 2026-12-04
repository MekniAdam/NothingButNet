"""
lstm.py - LSTM with a probabilistic head for Nothing But Net.

Goal: fix the baseline's main weakness, the FIXED sigma.
This model predicts a separate mean (mu) AND spread (sigma) for every player-game,
trained with Gaussian negative log-likelihood (NLL).

Inputs for each player-game:
  * sequence: the player's last N games (points, minutes, shots, home, rest)
  * context:  what we know about TONIGHT (home, rest, opponent defense, history length)

Arms (--arm). Everything else stays the same between them:
  base    sigma comes straight from the LSTM head                    (default)
  injury  sigma is multiplied by a learned temperature T, which only sees the
          availability features (availability.py). T starts at 1, so this arm
          starts out as the base model. Availability doesn't feed mu directly,
          but mu can still shift a bit because a wider sigma gives those games
          less weight in the NLL.
The news arm only has recent data, so it's in temperature_window.py.

Reads:  data/clean/players_features.parquet   (split + features defined in split.py)
        models/baseline_*.pkl   (optional, for a side-by-side comparison)
Writes: runs/<time>_lstm/ or runs/<time>_lstm_<arm>/, models/lstm.pt or models/lstm_<arm>.pt

Run from the project root (same folder as baseline.py):
    python lstm.py                 # base arm
    python lstm.py --arm injury    # + injury temperature on sigma

Tuning options (defaults = the settings above, so plain `python lstm.py` is unchanged):
    --features plus     extra inputs from extra_features.py (usage share, 3PA, assists,
                        turnovers, +/-, season averages, teammates out feeding mu)
    --features plus2    plus + the absent teammates' usage share and points
    --seq-len N  --hidden N  --layers N  --dropout X  --lr X  --weight-decay X
    --patience N        early-stopping patience (epochs)
    --scheduler         halve the learning rate when val NLL stops improving
    --dist log          model log(1 + points) as a Gaussian (skewed in points, never < 0);
                        val NLL is converted back to points, so it is comparable
    --tag NAME          names the run folder and the weights: models/lstm_NAME.pt.
                        Any non-default setting without --tag uses the tag "custom",
                        so models/lstm.pt (used by the app) is never overwritten by tuning.
    sweep.py runs many of these and ensemble.py combines several seeds.
"""

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Same metrics as the baseline, and the same split / row filter from split.py,
# so the comparison is apples to apples.
from availability import INJURY_COLS, add_availability
from baseline import evaluate
from runlog import save_metrics, start_run
from split import (LINE, SEED, TARGET, TRAIN_LAST, VAL_SEASON, load_players, split_masks,
                   subsample_players)

import matplotlib
matplotlib.use("Agg")          # draw plots to files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
# NBN_MODEL_DIR lets a quick test save weights elsewhere (never overwrites models/lstm.pt).
MODEL_DIR = Path(os.environ.get("NBN_MODEL_DIR", ROOT / "models"))

# ------------------------------------------------------------------ settings
SEQ_LEN = 10            # how many previous games the LSTM looks at
SEQ_COLS = ["PTS", "MIN", "FGA", "FTA", "HOME", "REST_DAYS"]   # per past game
CTX_COLS = [            # known before tonight's tip-off
    "HOME", "REST_DAYS", "B2B", "GAMES_PLAYED_LOG",
    "OPP_PTS_ALLOWED_ROLL10", "OPP_PACE_ROLL10", "OPP_DEF_RTG_ROLL10",
]
HIDDEN = 128
DROPOUT = 0.1
BATCH = 512
LR = 1e-3
MAX_EPOCHS = 30
PATIENCE = 3            # stop if val NLL doesn't improve for this many epochs

from extra_features import CTX_EXTRA, CTX_EXTRA2, SEQ_EXTRA, add_extra_features   # noqa: E402
FEATURE_SETS = {"base": (SEQ_COLS, CTX_COLS),
                "plus": (SEQ_COLS + SEQ_EXTRA, CTX_COLS + CTX_EXTRA),
                "plus2": (SEQ_COLS + SEQ_EXTRA, CTX_COLS + CTX_EXTRA2)}

# Inputs of the sigma temperature, per arm. Only these differ between arms.
ARMS = {"base": [], "injury": INJURY_COLS}
TEMP_CLAMP = 1.5        # log-temperature limited to [-1.5, 1.5] -> T in [0.22, 4.5]


# ------------------------------------------------------------------ data
def build_sequences(df, cols=None, seq_len=None):
    """For every row, stack the player's previous SEQ_LEN games -> (rows, SEQ_LEN, cols).

    shift(k) = the game k games ago for the same player, so tonight's game is never
    included (no leakage). Players with fewer than SEQ_LEN past games get NaN at the
    front, which becomes zero padding plus a mask channel saying 'no game here'.
    """
    cols, seq_len = cols or SEQ_COLS, seq_len or SEQ_LEN
    g = df.groupby("PLAYER_ID")[cols]
    lags = [g.shift(k).to_numpy(dtype=np.float32) for k in range(seq_len, 0, -1)]
    return np.stack(lags, axis=1)          # oldest game first, most recent last


def scale(arr, mean, std):
    out = (arr - mean) / std
    return np.nan_to_num(out, nan=0.0).astype(np.float32)   # missing -> average (0)


def prepare(df, temp_cols=(), seq_cols=None, ctx_cols=None, seq_len=None, dist="gaussian"):
    seq_cols, ctx_cols = seq_cols or SEQ_COLS, ctx_cols or CTX_COLS
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    df["GAMES_PLAYED_LOG"] = np.log1p(df["GAMES_PLAYED"])
    # Availability columns are always added since every arm reports metrics by
    # them, but only the injury arm uses them as inputs. main() builds them on all
    # players before --frac sampling so teammates don't drop out with the sample.
    if "MATES_OUT" not in df.columns:
        df = add_availability(df)

    seq_raw = build_sequences(df, seq_cols, seq_len)   # built on ALL rows so history is complete
    has_game = ~np.isnan(seq_raw[:, :, :1])                   # (rows, SEQ_LEN, 1)

    # Same rows as the baseline: usable rows of each split (see split.py).
    # test is NOT used here; it is evaluated once, at the very end of the project.
    masks = split_masks(df)
    train_m, val_m = masks["train"], masks["val"]

    # --- scaling statistics from TRAIN rows only
    seq_mean = np.nanmean(df.loc[train_m, seq_cols].to_numpy(float), axis=0)
    seq_std = np.nanstd(df.loc[train_m, seq_cols].to_numpy(float), axis=0) + 1e-6
    ctx_mean = df.loc[train_m, ctx_cols].mean().to_numpy()
    ctx_std = df.loc[train_m, ctx_cols].std().to_numpy() + 1e-6
    # --dist log: the model works on log(1 + points); y is still returned in points
    target = np.log1p(df[TARGET]) if dist == "log" else df[TARGET]
    y_mean = target[train_m].mean()
    y_std = target[train_m].std()

    seq = np.concatenate([scale(seq_raw, seq_mean, seq_std),
                          has_game.astype(np.float32)], axis=2)
    ctx = scale(df[ctx_cols].to_numpy(float), ctx_mean, ctx_std)
    y = df[TARGET].to_numpy(dtype=np.float32)

    stats = dict(seq_mean=seq_mean, seq_std=seq_std, ctx_mean=ctx_mean,
                 ctx_std=ctx_std, y_mean=y_mean, y_std=y_std)

    temp = None
    if temp_cols:                                  # temperature inputs, scaled with TRAIN stats
        temp_cols = list(temp_cols)
        stats["temp_mean"] = df.loc[train_m, temp_cols].mean().to_numpy()
        stats["temp_std"] = df.loc[train_m, temp_cols].std().to_numpy() + 1e-6
        temp = scale(df[temp_cols].to_numpy(float), stats["temp_mean"], stats["temp_std"])
    return df, seq, ctx, y, train_m.to_numpy(), val_m.to_numpy(), stats, temp


# ------------------------------------------------------------------ model
class PropLSTM(nn.Module):
    def __init__(self, n_seq, n_ctx, hidden=HIDDEN, n_temp=0, dropout=DROPOUT, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_ctx, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2),                     # -> [mu, raw_sigma]
        )
        self.n_temp = n_temp
        if n_temp:
            # Separate seed, and the RNG is restored after, so the LSTM weights and
            # batch order match the base arm exactly.
            with torch.random.fork_rng():
                torch.manual_seed(12345)
                self.temp_head = nn.Sequential(nn.Linear(n_temp, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.temp_head[2].weight)   # log T = 0 at the start -> T = 1
            nn.init.zeros_(self.temp_head[2].bias)

    def temperature(self, temp):
        """T = exp(g(features)), clamped; multiplies sigma. 1 = no change."""
        return torch.exp(self.temp_head(temp)[:, 0].clamp(-TEMP_CLAMP, TEMP_CLAMP))

    def forward(self, seq, ctx, temp=None):
        _, (h, _) = self.lstm(seq)                # h[-1] = summary of the last N games
        out = self.head(torch.cat([h[-1], ctx], dim=1))
        mu = out[:, 0]
        sigma = nn.functional.softplus(out[:, 1]) + 1e-3   # softplus keeps sigma > 0
        if self.n_temp:
            sigma = sigma * self.temperature(temp)
        return mu, sigma                          # both in STANDARDIZED target units


def gaussian_nll(y, mu, sigma):
    return (torch.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2).mean()


@torch.no_grad()
def predict(model, seq, ctx, stats, device, temp=None):
    model.eval()
    mus, sigmas = [], []
    for i in range(0, len(seq), 4096):
        s = torch.from_numpy(seq[i:i + 4096]).to(device)
        c = torch.from_numpy(ctx[i:i + 4096]).to(device)
        t = torch.from_numpy(temp[i:i + 4096]).to(device) if temp is not None else None
        mu, sigma = model(s, c, t)
        mus.append(mu.cpu().numpy())
        sigmas.append(sigma.cpu().numpy())
    # convert BOTH back to points (forgetting sigma here is a classic bug)
    mu = np.concatenate(mus) * stats["y_std"] + stats["y_mean"]
    sigma = np.concatenate(sigmas) * stats["y_std"]
    return mu, sigma


def nll_points(y, mu, sigma, dist="gaussian"):
    """Mean NLL in POINTS. For --dist log, mu/sigma are on log(1 + points); the
    density in points is N(log1p(y)) / (1 + y), hence the + log1p(y) term."""
    if dist == "log":
        z = np.log1p(y)
        return float(np.mean(np.log(sigma) + 0.5 * ((z - mu) / sigma) ** 2
                             + 0.5 * np.log(2 * np.pi) + z))
    return float(np.mean(np.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2 + 0.5 * np.log(2 * np.pi)))


def evaluate_log(name, y, mu, sigma, line):
    """Same metrics as baseline.evaluate, for a Gaussian on log(1 + points).
    MAE uses the median in points, expm1(mu)."""
    from scipy.stats import norm
    mae = np.mean(np.abs(y - np.expm1(mu)))
    nll = nll_points(y, mu, sigma, "log")
    p_over = 1 - norm.cdf((np.log1p(line) - mu) / sigma)
    went_over, no_push = (y > line).astype(int), y != line
    hit_rate = np.mean((p_over > 0.5)[no_push] == went_over[no_push].astype(bool))
    which_bin = np.clip(np.digitize(p_over[no_push], np.linspace(0, 1, 11)) - 1, 0, 9)
    ece = sum((which_bin == b).mean() * abs(p_over[no_push][which_bin == b].mean()
                                            - went_over[no_push][which_bin == b].mean())
              for b in range(10) if (which_bin == b).any())
    print(f"{name:<22} MAE={mae:5.2f}  NLL={nll:5.3f}  hit={hit_rate:6.1%}  ECE={ece:.3f}")
    return {"mae": mae, "nll": nll, "hit_rate": hit_rate, "ece": ece}


# ------------------------------------------------------------------ main
def save_checkpoint(model, stats, path, temp_cols=(), cfg=None):
    """Weights + scaling stats + settings: everything needed to predict later."""
    cfg = cfg or dict(SEQ_LEN=SEQ_LEN, SEQ_COLS=SEQ_COLS, CTX_COLS=CTX_COLS, HIDDEN=HIDDEN)
    torch.save({"state_dict": model.state_dict(), "stats": stats,
                "config": dict(cfg, TEMP_COLS=list(temp_cols))},
               path)


def plot_learning_curve(history, best_epoch, baseline_nll, path):
    """Train vs val NLL per epoch, both in points so they share one axis."""
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [h["train_nll"] for h in history], marker="o", label="train NLL")
    ax.plot(epochs, [h["val_nll"] for h in history], marker="o", label=f"val NLL ({VAL_SEASON})")
    ax.axvline(best_epoch, color="gray", linestyle=":", label=f"best epoch ({best_epoch})")
    if baseline_nll is not None:
        ax.axhline(baseline_nll, color="red", linestyle="--",
                   label=f"linear regression val NLL ({baseline_nll:.3f})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Gaussian NLL (points, lower is better)")
    ax.set_title("LSTM learning curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="LSTM with a mean + sigma head.")
    parser.add_argument("--frac", type=float, default=1.0,
                        help="fraction of players to use, e.g. 0.1 for a quick run (default: all)")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="random seed for weights, shuffling and player sampling")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                        help="maximum epochs (early stopping may end sooner)")
    parser.add_argument("--arm", choices=list(ARMS), default="base",
                        help="experiment arm: what drives the sigma temperature (default: base, none)")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="base")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--scheduler", action="store_true",
                        help="halve the learning rate when val NLL stops improving")
    parser.add_argument("--dist", choices=["gaussian", "log"], default="gaussian")
    parser.add_argument("--tag", help="name for the run folder and models/lstm_<tag>.pt")
    args = parser.parse_args()
    tuned = (args.features != "base" or args.seq_len != SEQ_LEN or args.hidden != HIDDEN
             or args.layers != 1 or args.dropout != DROPOUT or args.lr != LR
             or args.weight_decay != 0.0 or args.patience != PATIENCE or args.scheduler
             or args.dist != "gaussian")
    if tuned and not args.tag:
        args.tag = "custom"          # never overwrite models/lstm.pt with a tuning run
    return args


def main():
    args = parse_args()
    temp_cols = ARMS[args.arm]
    run_name = "lstm" if args.arm == "base" else f"lstm_{args.arm}"
    if args.tag:
        run_name += f"_{args.tag}"
    model_label = "LSTM" if args.arm == "base" else f"LSTM +{args.arm}"
    seq_cols, ctx_cols = FEATURE_SETS[args.features]
    cfg = dict(SEQ_LEN=args.seq_len, SEQ_COLS=seq_cols, CTX_COLS=ctx_cols, HIDDEN=args.hidden,
               LAYERS=args.layers, DROPOUT=args.dropout, DIST=args.dist, FEATURES=args.features)
    # Run folder: params.json + log.txt + metrics.json + history.csv + plots (see runlog.py)
    run_dir = start_run(run_name, {
        "SEQ_LEN": args.seq_len, "SEQ_COLS": seq_cols, "CTX_COLS": ctx_cols,
        "HIDDEN": args.hidden, "LAYERS": args.layers, "DROPOUT": args.dropout,
        "BATCH": BATCH, "LR": args.lr, "WEIGHT_DECAY": args.weight_decay,
        "SCHEDULER": args.scheduler, "DIST": args.dist, "FEATURES": args.features,
        "MAX_EPOCHS": args.epochs, "PATIENCE": args.patience, "seed": args.seed, "frac": args.frac,
        "arm": args.arm, "TEMP_COLS": temp_cols,
        "split": {"train": f"<= {TRAIN_LAST}", "val": VAL_SEASON},
    })

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    players = add_availability(load_players())              # all players: teammates are real
    if args.features in ("plus", "plus2"):
        players = add_extra_features(players)                 # team sums need every teammate
    players = subsample_players(players, args.frac, args.seed)  # then the same sample as before
    df, seq, ctx, y, train_m, val_m, stats, temp = prepare(
        players, temp_cols, seq_cols, ctx_cols, args.seq_len, args.dist)
    print(f"features: {args.features}  ({len(seq_cols)} per past game, {len(ctx_cols)} context)  "
          f"dist: {args.dist}")
    print(f"arm: {args.arm}   temperature inputs: {temp_cols or 'none'}")
    print(f"train rows: {train_m.sum():,}   val rows: {val_m.sum():,}")

    y_target = np.log1p(y) if args.dist == "log" else y
    y_scaled = ((y_target - stats["y_mean"]) / stats["y_std"]).astype(np.float32)
    tensors = [torch.from_numpy(seq[train_m]), torch.from_numpy(ctx[train_m])]
    if temp is not None:
        tensors.append(torch.from_numpy(temp[train_m]))
    train_ds = TensorDataset(*tensors, torch.from_numpy(y_scaled[train_m]))
    loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    temp_val = temp[val_m] if temp is not None else None

    model = PropLSTM(seq.shape[2], ctx.shape[1], hidden=args.hidden, n_temp=len(temp_cols),
                     dropout=args.dropout, layers=args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}\n")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
             if args.scheduler else None)

    y_val, line_val = y[val_m], df.loc[val_m, LINE].to_numpy(float)
    best_nll, best_state, bad_epochs = np.inf, None, 0
    best_epoch, history = 0, []
    # train loss is in standardized units; adding these constants turns it into NLL in
    # points (same scale as val NLL), because sigma_points = sigma_scaled * y_std
    to_points = np.log(stats["y_std"]) + 0.5 * np.log(2 * np.pi)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            batch = [b.to(device) for b in batch]
            target = batch[-1]
            mu, sigma = model(*batch[:-1])        # (seq, ctx) or (seq, ctx, temp)
            loss = gaussian_nll(target, mu, sigma)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(target)

        mu_v, sig_v = predict(model, seq[val_m], ctx[val_m], stats, device, temp_val)
        val_nll = nll_points(y_val, mu_v, sig_v, args.dist)
        if sched is not None:
            sched.step(val_nll)
        train_loss = total / len(train_ds)
        print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  val NLL {val_nll:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_nll": train_loss + to_points, "val_nll": val_nll})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        if val_nll < best_nll - 1e-4:
            best_nll, bad_epochs, best_epoch = val_nll, 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            save_checkpoint(model, stats, run_dir / "best.pt", temp_cols, cfg)   # checkpoint on every improvement
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping (val NLL stopped improving)")
                break

    model.load_state_dict(best_state)
    mu_v, sig_v = predict(model, seq[val_m], ctx[val_m], stats, device, temp_val)

    # ------------------------------------------------------------ results
    val = df.loc[val_m]
    print(f"\nValidation ({VAL_SEASON}):")
    lstm_eval = evaluate_log if args.dist == "log" else evaluate
    results = {model_label: (mu_v, sig_v, lstm_eval)}
    base_path = MODEL_DIR / "baseline_model.pkl"
    if base_path.exists():
        saved = joblib.load(base_path)
        scaler = joblib.load(MODEL_DIR / "baseline_scaler.pkl")
        mu_b = saved["model"].predict(scaler.transform(val[saved["features"]]))
        results = {"linear regression": (mu_b, np.full_like(mu_b, saved["sigma"]), evaluate), **results}

    metrics = {"train_rows": int(train_m.sum()), "val_rows": int(val_m.sum()),
               "parameters": n_params, "best_epoch": best_epoch,
               "epochs_run": len(history), "val": {}, "val_by_tier": {}}
    for name, (mu, sig, ev) in results.items():
        metrics["val"][name] = ev(name, y_val, mu, sig, line_val)

    # Does a per-player sigma fix calibration where the fixed sigma failed?
    print("\nBy player type:")
    tiers = {"low scorers (<10)": val["PTS_ROLL10"] < 10,
             "mid (10-20)": val["PTS_ROLL10"].between(10, 20),
             "high scorers (>20)": val["PTS_ROLL10"] > 20}
    for tier, m in tiers.items():
        m = m.to_numpy()
        print(f"  {tier}  ({m.sum():,} rows)")
        metrics["val_by_tier"][tier] = {"rows": int(m.sum())}
        for name, (mu, sig, ev) in results.items():
            metrics["val_by_tier"][tier][name] = ev(
                f"    {name}", y_val[m], mu[m], sig[m], line_val[m])

    print("\nLSTM sigma" + (" (log units)" if args.dist == "log" else " (points)") + ":")
    metrics["lstm_median_sigma"] = {}
    for tier, m in tiers.items():
        med = np.median(sig_v[m.to_numpy()])
        metrics["lstm_median_sigma"][tier] = med
        print(f"  {tier:<20} median sigma = {med:.2f}")

    # Same metrics on availability groups. Every arm writes these, so
    # compare_arms.py can put base vs +injury side by side on identical rows.
    print("\nBy availability:")
    groups = {"no rotation teammate out": val["MATES_OUT"] == 0,
              "1 teammate out": val["MATES_OUT"] == 1,
              "2+ teammates out": val["MATES_OUT"] >= 2,
              "back from 1+ missed games": val["OWN_MISSED"] >= 1}
    metrics["val_by_availability"] = {}
    for name, m in groups.items():
        m = m.to_numpy()
        print(f"  {name}  ({m.sum():,} rows)")
        metrics["val_by_availability"][name] = {"rows": int(m.sum())}
        for label, (mu, sig, ev) in results.items():
            metrics["val_by_availability"][name][label] = ev(
                f"    {label}", y_val[m], mu[m], sig[m], line_val[m])

    if temp is not None:                       # what did the temperature learn?
        with torch.no_grad():
            T = model.temperature(torch.from_numpy(temp_val).to(device)).cpu().numpy()
        metrics["temperature"] = {name: {"median": float(np.median(T[m.to_numpy()])),
                                         "p90": float(np.percentile(T[m.to_numpy()], 90))}
                                  for name, m in groups.items()}
        print("\nLearned sigma temperature T (1 = no change):")
        for name, v in metrics["temperature"].items():
            print(f"  {name:<28} median {v['median']:.3f}   90th pct {v['p90']:.3f}")

    # ------------------------------------------------------------ save
    save_metrics(run_dir, metrics)
    baseline_nll = metrics["val"].get("linear regression", {}).get("nll")
    plot_learning_curve(history, best_epoch, baseline_nll, run_dir / "learning_curve.png")
    print(f"learning curve saved to {run_dir.name}/learning_curve.png")

    MODEL_DIR.mkdir(exist_ok=True)
    latest = MODEL_DIR / f"{run_name}.pt"       # models/lstm.pt or models/lstm_<arm>.pt
    save_checkpoint(model, stats, latest, temp_cols, cfg)   # 'latest' copy for later use
    print(f"saved to {latest}")


if __name__ == "__main__":
    main()


# =============================================================================
# HOW TO READ THE OUTPUT
# =============================================================================
#
# device: cuda / cpu
#     Whether training runs on your GPU. "cpu" on a machine with an RTX card means
#     PyTorch was installed without CUDA support; reinstall it from pytorch.org.
#
# train rows / val rows
#     Should match baseline.py exactly. Same rows means a fair comparison.
#
# parameters
#     Size of the model. Your proposal says ~50k-300k (excluding DistilBERT).
#
# epoch N  train loss ...  val NLL ...
#     train loss = Gaussian NLL on training data, in standardized units (it can be
#                  negative; that's normal for NLL).
#     val NLL    = NLL on 2024-25, in POINTS, the same scale as baseline.py.
#     Healthy run: both drop for a few epochs, then val NLL flattens.
#     If train loss keeps dropping while val NLL rises -> overfitting; early stopping
#     then keeps the best epoch, not the last one.
#
# Validation (2024-25): one line per model, same metrics as baseline.py
#     MAE  - average miss in points (judges mu only). Lower is better.
#     NLL  - quality of the whole distribution (mu + sigma). Lower is better.
#            This is the main metric: the LSTM should beat linear regression here.
#     hit  - % correct over/under picks vs. the PROXY line (an easy line; not a
#            betting result).
#     ECE  - how far stated probabilities are from what actually happened,
#            e.g. 0.03 = off by ~3 percentage points. Lower is better.
#
# By player type
#     The same metrics split by recent scoring. The baseline uses ONE sigma for
#     everyone, so expect its ECE/NLL to be worst for low or high scorers.
#     If the LSTM's per-player sigma works, its ECE should be lower in those groups.
#     This is the clearest evidence for the project's main claim.
#
# LSTM sigma (points)
#     The typical spread the LSTM predicts for each group. Unlike the baseline's
#     single value (~5.9), these should DIFFER: small for low scorers, larger for
#     high scorers. If all three are about the same, sigma isn't adapting.
#
# saved to models/lstm.pt
#     Weights + scaling statistics + settings. To predict later, rebuild inputs
#     with the SAME columns and scale them with these saved stats (never refit).
# =============================================================================
