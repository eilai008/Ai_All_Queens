#!/usr/bin/env python3
"""
Plot score-distribution from the All-Queens SQLite DB.

This version is more robust:

- If matplotlib is available it will produce and save a PNG (or show it).
- If matplotlib is not available (or you pass --ascii) it falls back to:
    * printing a simple ASCII histogram to the terminal (--ascii)
    * and/or saving a CSV with bin centers and counts (--csv)
- You can still weight bins by visit counts with --weight.

Usage examples:
    python plot_score_distribution.py --db data.db --bins 40 --output dist.png
    python plot_score_distribution.py --db data.db --bins 40 --weight --output dist.png
    python plot_score_distribution.py --db data.db --bins 40 --ascii
    python plot_score_distribution.py --db data.db --bins 40 --csv dist.csv
"""

from typing import Dict, Tuple, List
import sqlite3
import argparse
import os
import sys
import csv

# Try to import matplotlib; if not available, we'll fall back
try:
    import matplotlib.pyplot as plt  # type: ignore
    HAS_MPL = True
except Exception:
    HAS_MPL = False

import numpy as np


def load_db_scores(db_path: str) -> Dict[str, Tuple[int, float]]:
    """
    Load board -> (cnt, score) mapping from sqlite DB.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DB not found: {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT board, cnt, score FROM boards")
    rows = cur.fetchall()
    conn.close()
    return {board: (int(cnt), float(score)) for board, cnt, score in rows}


def make_histogram(db_dict: Dict[str, Tuple[int, float]],
                   bins: int = 40,
                   weight_by_visits: bool = False):
    """
    Build histogram data from db_dict.
    Returns (counts, bin_edges, bin_centers)
    - If weight_by_visits is False: counts = number of boards per bin
    - If weight_by_visits is True: counts = sum of visits (cnt) per bin
    """
    scores: List[float] = []
    weights: List[float] = []

    for cnt, score in db_dict.values():
        scores.append(score)
        weights.append(float(cnt))

    scores_arr = np.array(scores, dtype=float)

    if weight_by_visits:
        weights_arr = np.array(weights, dtype=float)
        counts, bin_edges = np.histogram(scores_arr, bins=bins, range=(-1.0, 1.0), weights=weights_arr)
    else:
        counts, bin_edges = np.histogram(scores_arr, bins=bins, range=(-1.0, 1.0))

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return counts.astype(float), bin_edges, bin_centers


def plot_and_save_matplotlib(counts, bin_edges, output_path: str, title: str, xlabel: str = "Score", ylabel: str = "Boards"):
    # compute bin centers for bar plot
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    width = bin_edges[1] - bin_edges[0]

    plt.figure(figsize=(10, 5))
    plt.bar(bin_centers, counts, align="center", width=width * 0.95, color="#4C78A8", edgecolor="black")
    plt.axvline(0.0, color="gray", linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xlim(-1.02, 1.02)
    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to: {output_path}")
    # try to show interactively (may fail in headless env)
    try:
        plt.show()
    except Exception:
        pass
    plt.close()


def ascii_histogram(counts, bin_centers, width: int = 60):
    """
    Print a simple ASCII histogram to stdout.
    `counts` and `bin_centers` should be aligned arrays.
    """
    max_count = max(counts) if len(counts) > 0 else 0
    if max_count <= 0:
        print("(no data to display)")
        return

    # Normalize bars to requested width
    for c, center in zip(counts, bin_centers):
        bar_len = int(round((c / max_count) * width)) if max_count > 0 else 0
        center_lbl = f"{center:+.2f}"
        print(f"{center_lbl:>6} | {'#' * bar_len} {int(c)}")


def save_csv(bin_centers, counts, csv_path: str):
    """
    Save bin_centers and counts to a CSV file with two columns: center,count
    """
    try:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["center", "count"])
            for center, c in zip(bin_centers, counts):
                writer.writerow([f"{center:.6f}", f"{float(c):.6f}"])
        print(f"Saved CSV to: {csv_path}")
    except Exception as e:
        print(f"Failed to save CSV to {csv_path}: {e}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description="Plot score distribution from All-Queens SQLite DB")
    p.add_argument("--db", "-d", default="data.db", help="Path to SQLite DB (default: data.db)")
    p.add_argument("--bins", "-b", type=int, default=2000, help="Number of bins (default: 2000)")
    p.add_argument("--weight", action="store_true", help="Weight bins by visit counts (cnt) instead of simple board counts")
    p.add_argument("--output", "-o", default="score_distribution.png", help="Output PNG path (default: score_distribution.png). If matplotlib is unavailable, use --csv to save numeric data.")
    p.add_argument("--ascii", action="store_true", help="Print ASCII histogram to terminal instead of (or in addition to) plotting")
    p.add_argument("--csv", type=str, default="", help="Save numeric histogram data to CSV path (center,count)")
    args = p.parse_args()

    try:
        db = load_db_scores(args.db)
    except Exception as e:
        print("Error loading DB:", e, file=sys.stderr)
        sys.exit(2)

    if len(db) == 0:
        print("Database contains no boards; nothing to plot.", file=sys.stderr)
        sys.exit(0)

    counts, bin_edges, bin_centers = make_histogram(db, bins=args.bins, weight_by_visits=args.weight)
    ylabel = "Total visits (weighted)" if args.weight else "Number of boards"
    title = f"Score distribution ({'weighted by visits' if args.weight else 'board counts'})"

    # If user asked for CSV, save numeric data
    if args.csv:
        save_csv(bin_centers, counts, args.csv)

    # ASCII output if requested (always available)
    if args.ascii:
        print("\nASCII histogram (bin center : bar ; count):\n")
        ascii_histogram(counts.tolist(), bin_centers.tolist(), width=70)

    # If matplotlib available and output looks like an image path, try plotting
    if HAS_MPL and args.output:
        try:
            plot_and_save_matplotlib(counts, bin_edges, args.output, title, xlabel="Score ([-1, +1])", ylabel=ylabel)
        except Exception as e:
            print("Matplotlib plotting failed:", e, file=sys.stderr)
            # Fall back to CSV if user provided an output but plotting failed
            if not args.csv:
                fallback_csv = os.path.splitext(args.output)[0] + ".csv"
                save_csv(bin_centers, counts, fallback_csv)
    else:
        if not args.ascii and not args.csv:
            # No matplotlib and user didn't request ascii or csv — inform and save CSV fallback
            fallback_csv = os.path.splitext(args.output)[0] + ".csv"
            save_csv(bin_centers, counts, fallback_csv)
            print("Matplotlib is not available; saved numeric histogram to", fallback_csv)
        elif not HAS_MPL and args.output and args.output.lower().endswith(('.png', '.jpg', '.jpeg')):
            # user requested an image output but we can't create it
            print("Matplotlib not available; cannot create image output. Use --csv to save numeric data or --ascii to print histogram.", file=sys.stderr)


if __name__ == "__main__":
    main()