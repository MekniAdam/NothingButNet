"""
daily.py - The daily routine in one command.

Steps, in order (each is a normal script you can also run by itself):
  1. setup_data.py       last night's box scores (only the current season is refreshed)
  2. build_teams.py      rebuild the features with those games
  3. match_lines.py      settle logged lines against the results
  4. log_lines.py        today's prop lines (~1 Odds API credit per game)
  5. news.py fetch       headlines for the news arm (slowest step, so it goes last)

A failed step doesn't stop the run, because today's lines (step 4) can't be
fetched later. If setup_data.py fails, steps 2-3 are skipped since there's
nothing new for them to use.

log_lines.py is skipped if lines were already logged today, so running this
twice doesn't waste credits (use --force-lines to log again anyway).

    python daily.py                 # the full routine
    python daily.py --dry-run       # list today's games without spending credits, no news
    python daily.py --skip-news     # everything except the GDELT fetch

Output is also saved to logs/daily_<date>_<time>.txt. Exits with code 1 if any
step failed.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINES_CSV = ROOT / "data" / "lines" / "player_points_lines.csv"
LOG_DIR = ROOT / "logs"


class Log:
    """Prints to the terminal and appends to the day's log file."""

    def __init__(self, path):
        path.parent.mkdir(exist_ok=True)
        self.file = open(path, "a")
        self.path = path

    def write(self, text):
        sys.stdout.write(text)
        sys.stdout.flush()
        self.file.write(text)
        self.file.flush()

    def line(self, text=""):
        self.write(text + "\n")


def run(log, step, script, *args):
    """Run one script with this Python, copying its output to the log. Returns True if it worked."""
    cmd = [sys.executable, script, *args]
    log.line(f"\n{'=' * 70}\n[{step}] {' '.join(cmd[1:])}\n{'=' * 70}")
    start = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}           # show output as it happens
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for text in proc.stdout:
        log.write(text)
    code = proc.wait()
    elapsed = time.time() - start
    if code == 0:
        log.line(f"[{step}] done in {elapsed:.0f}s")
    else:
        log.line(f"[{step}] FAILED (exit code {code}) after {elapsed:.0f}s")
    return code == 0


def logged_today():
    """True if log_lines.py already saved a snapshot today (local date)."""
    if not LINES_CSV.exists():
        return False
    today = datetime.now().date()
    with open(LINES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            snap = datetime.fromisoformat(row["snapshot_utc"].replace("Z", "+00:00"))
            if snap.astimezone().date() == today:
                return True
    return False


def main():
    ap = argparse.ArgumentParser(description="Run the daily data routine.")
    ap.add_argument("--dry-run", action="store_true",
                    help="log_lines.py --dry-run (no credits) and skip the news fetch")
    ap.add_argument("--skip-news", action="store_true", help="skip news.py fetch")
    ap.add_argument("--force-lines", action="store_true",
                    help="run log_lines.py even if lines were already logged today")
    args = ap.parse_args()

    started = datetime.now()
    log = Log(LOG_DIR / f"daily_{started:%Y-%m-%d_%H%M}.txt")
    log.line(f"daily.py started {started:%Y-%m-%d %H:%M}")
    results = {}

    results["box scores"] = run(log, "1/5 box scores", "setup_data.py")
    if results["box scores"]:
        results["features"] = run(log, "2/5 features", "build_teams.py")
        results["match lines"] = run(log, "3/5 match lines", "match_lines.py")
    else:
        log.line("\n[2/5 features] and [3/5 match lines] skipped: no new box scores")

    if args.dry_run:
        results["log lines"] = run(log, "4/5 log lines", "log_lines.py", "--dry-run")
    elif logged_today() and not args.force_lines:
        log.line("\n[4/5 log lines] skipped: lines already logged today (--force-lines to log again)")
    else:
        results["log lines"] = run(log, "4/5 log lines", "log_lines.py")
        # match again so today's new lines show up as pending (Bets tab, suggested bets)
        results["match new"] = run(log, "4/5 match new lines", "match_lines.py")

    if args.dry_run or args.skip_news:
        log.line("\n[5/5 news] skipped")
    else:
        results["news"] = run(log, "5/5 news", "news.py", "fetch")

    minutes = (datetime.now() - started).total_seconds() / 60
    log.line(f"\n{'=' * 70}\nFinished in {minutes:.1f} min:")
    for step, ok in results.items():
        log.line(f"  {step:<12} {'ok' if ok else 'FAILED'}")
    log.line(f"Log saved to {log.path.relative_to(ROOT)}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
