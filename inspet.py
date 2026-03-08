import sqlite3
from collections import defaultdict
import math

DB_PATH = "data.db"


def load_db_to_dict(db_path: str):
    """
    Load the SQLite boards table into a Python dictionary:
    {
        board_string: (cnt, score)
    }
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("SELECT board, cnt, score FROM boards")
    rows = cur.fetchall()

    conn.close()

    db_dict = {board: (cnt, score) for board, cnt, score in rows}
    return db_dict


def analyze(db_dict):
    total_positions = len(db_dict)

    total_visits = 0
    black_better = 0
    white_better = 0
    neutral = 0

    min_cnt = math.inf
    max_cnt = 0

    score_hist = defaultdict(int)

    for cnt, score in db_dict.values():
        total_visits += cnt
        min_cnt = min(min_cnt, cnt)
        max_cnt = max(max_cnt, cnt)

        if score > 0.1:
            black_better += 1
        elif score < -0.1:
            white_better += 1
        else:
            neutral += 1

        # bucket scores for rough distribution
        bucket = round(score, 1)
        score_hist[bucket] += 1

    print("\n=== DATABASE SUMMARY ===")
    print(f"Unique boards           : {total_positions}")
    print(f"Total board visits      : {total_visits}")
    print(f"Min visits per board    : {min_cnt}")
    print(f"Max visits per board    : {max_cnt}")
    print()
    print(f"Black-favored boards    : {black_better}")
    print(f"White-favored boards    : {white_better}")
    print(f"Neutral boards          : {neutral}")

    print("\n=== SCORE DISTRIBUTION (rounded) ===")
    for k in sorted(score_hist):
        print(f"{k:+.1f} : {score_hist[k]}")


def main():
    print("Loading database into memory...")
    db_dict = load_db_to_dict(DB_PATH)

    print(f"Loaded {len(db_dict)} board positions.")
    analyze(db_dict)

    # db_dict remains in memory only
    # You can inspect it here in a debugger or REPL if you want
    #print(db_dict)


if __name__ == "__main__":
    main()

