#!/usr/bin/env python3
"""
Export the SQLite boards DB to a JSON file.

Output format:
{
    "<board_string>": [<count>, <avg_score>],
    ...
}

where avg_score is in [-1, +1] (same as stored in the DB).
"""

import sqlite3
import json
import sys
import os

DB_PATH  = "data.db"
OUT_PATH = "export.json"

def main():
    db_path  = sys.argv[1] if len(sys.argv) > 1 else DB_PATH
    out_path = sys.argv[2] if len(sys.argv) > 2 else OUT_PATH

    if not os.path.exists(db_path):
        print(f"DB not found: {db_path}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM boards")
        total = cur.fetchone()[0]
        print(f"Exporting {total} rows from '{db_path}' ...", file=sys.stderr)

        data = {}
        cur.execute("SELECT board, cnt, score FROM boards")
        for board, cnt, score in cur:
            data[board] = [int(cnt), float(score)]

    finally:
        conn.close()

    with open(out_path, "w") as f:
        json.dump(data, f)

    print(f"Done. Written to '{out_path}' ({len(data)} entries).", file=sys.stderr)

if __name__ == "__main__":
    main()