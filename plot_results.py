"""Generate figures from results.csv.

  fig_accuracy.png       N vs accuracy (mean solved), one line per condition
  fig_first_failure.png  N vs mean first_illegal_move, one line per condition
  fig_tokens.png         N vs mean thinking_tokens (only if any are recorded)

Usage:
    uv run python plot_results.py [--in results.csv]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _to_float(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def aggregate(rows: list[dict]):
    # keyed by condition -> n -> list of values
    acc = defaultdict(lambda: defaultdict(list))
    fail = defaultdict(lambda: defaultdict(list))
    tok = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cond = r["condition"]
        try:
            n = int(r["n"])
        except (KeyError, ValueError):
            continue
        s = _to_float(r.get("solved"))
        if s is not None:
            acc[cond][n].append(s)
        fi = _to_float(r.get("first_illegal_move"))
        if fi is not None:
            fail[cond][n].append(fi)
        tt = _to_float(r.get("thinking_tokens"))
        if tt is not None:
            tok[cond][n].append(tt)
    return acc, fail, tok


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _line_plot(per_cond, ylabel, title, out, ylim=None):
    plt.figure(figsize=(6, 4))
    plotted = False
    for cond in sorted(per_cond):
        ns = sorted(per_cond[cond])
        xs, ys = [], []
        for n in ns:
            m = _mean(per_cond[cond][n])
            if m is not None:
                xs.append(n)
                ys.append(m)
        if xs:
            plt.plot(xs, ys, marker="o", label=cond)
            plotted = True
    if not plotted:
        plt.close()
        print(f"  (no data for {out}; skipped)")
        return False
    plt.xlabel("N (number of disks)")
    plt.ylabel(ylabel)
    plt.title(title)
    if ylim:
        plt.ylim(*ylim)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  wrote {out}")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results.csv")
    args = ap.parse_args(argv)

    path = Path(args.inp)
    if not path.exists():
        print(f"ERROR: {path} not found. Run the experiment first.")
        return 1

    rows = load(path)
    if not rows:
        print("ERROR: results.csv is empty.")
        return 1

    acc, fail, tok = aggregate(rows)

    _line_plot(acc, "accuracy (mean solved)", "Accuracy vs N", "fig_accuracy.png", ylim=(-0.05, 1.05))
    _line_plot(fail, "mean first illegal move (1-based)", "First failure position vs N", "fig_first_failure.png")

    has_tokens = any(any(v for v in tok[c].values()) for c in tok)
    if has_tokens:
        _line_plot(tok, "mean thinking tokens", "Thinking tokens vs N", "fig_tokens.png")
    else:
        print("  (no thinking_tokens recorded; fig_tokens skipped)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
