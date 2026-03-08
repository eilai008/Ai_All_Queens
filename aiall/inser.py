#!/usr/bin/env python3
"""
Plot score-distribution from the All-Queens SQLite DB.

This simplified version allows setting parameters at the top of the file.
"""

import sqlite3
import os
import matplotlib.pyplot as plt
import numpy as np
import csv

# ------------------------------
# PARAMETERS (set here)
# ------------------------------
DB_PATH = "data.db"           # path to your SQLite database
NUM_BINS = 40                 # number of bins in histogram
OUTPUT_PNG = "score_dist.png" # output image file
SAVE_CSV = ""   # output CSV file, leave "" if you don't want CSV
SHOW_ASCII = True             # print ASCII histogram to terminal
# ------------------------------

def load_db_scores(db_path):
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"DB not found: {db_path}")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT board, cnt, score FROM boards")
    rows = cur.fetchall()
    conn.close()
    return [float(score) for _, _, score in rows]

def make_histogram(scores, bins=40):
    counts, bin_edges = np.histogram(scores, bins=bins, range=(-1.0, 1.0))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return counts, bin_edges, bin_centers

def plot_and_save(counts, bin_edges, output_path):
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    width = bin_edges[1] - bin_edges[0]
    plt.figure(figsize=(10,5))
    plt.bar(bin_centers, counts, width=width*0.95, color="#4C78A8", edgecolor="black")
    plt.axvline(0.0, color="gray", linestyle="--")
    plt.title("Score distribution")
    plt.xlabel("Score ([-1,+1])")
    plt.ylabel("Number of boards")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to: {output_path}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close()

def ascii_histogram(counts, bin_centers, width=60):
    max_count = max(counts) if len(counts) > 0 else 0
    for c, center in zip(counts, bin_centers):
        bar_len = int(round((c / max_count) * width)) if max_count > 0 else 0
        print(f"{center:+.2f} | {'#' * bar_len} {int(c)}")

def save_csv(bin_centers, counts, csv_path):
    if not csv_path:
        return
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["center","count"])
        for center, c in zip(bin_centers, counts):
            writer.writerow([f"{center:.6f}", int(c)])
    print(f"Saved CSV to: {csv_path}")

def main():
    scores = load_db_scores(DB_PATH)
    counts, bin_edges, bin_centers = make_histogram(scores, NUM_BINS)

    if SHOW_ASCII:
        print("\nASCII histogram:\n")
        ascii_histogram(counts, bin_centers)

    plot_and_save(counts, bin_edges, OUTPUT_PNG)
    save_csv(bin_centers, counts, SAVE_CSV)

if __name__ == "__main__":
    main()
