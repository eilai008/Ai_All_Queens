import sqlite3
from typing import List, Set, Tuple, Dict
import numpy as np
DB_PATH = "data.db"


def load_db_to_dict(db_path: str) -> Dict[str, Tuple[int, float]]:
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


# ---------- Symmetry helpers ----------

def board_to_grid(board: str, size: int = 5) -> List[List[str]]:
    if len(board) != size * size:
        raise ValueError(f"Board length {len(board)} doesn't match size {size}x{size}")
    return [list(board[i * size:(i + 1) * size]) for i in range(size)]


def grid_to_board(grid: List[List[str]]) -> str:
    return "".join("".join(row) for row in grid)


def rotate90(grid: List[List[str]]) -> List[List[str]]:
    # Rotate 90 degrees clockwise
    return [list(row) for row in zip(*grid[::-1])]


def reflect_horizontal(grid: List[List[str]]) -> List[List[str]]:
    # Mirror left-right (reverse each row)
    return [row[::-1] for row in grid]


def gen_symmetries(board: str, size: int = 5) -> Set[str]:
    """
    Generate all 8 symmetries (D4 group) of a square board string.
    Returns a set of board strings (row-major).
    """
    grid = board_to_grid(board, size)
    results = set()

    g = grid
    # rotations of original
    for _ in range(4):
        results.add(grid_to_board(g))
        g = rotate90(g)

    # reflect original horizontally, then rotations of that
    g_ref = reflect_horizontal(grid)
    for _ in range(4):
        results.add(grid_to_board(g_ref))
        g_ref = rotate90(g_ref)

    return results


# ---------- Expand dict with symmetries and produce X/Y lists ----------

def expand_dict_with_symmetries(db_dict: Dict[str, Tuple[int, float]],
                                size: int = 5,
                                overwrite: bool = False) -> Dict[str, Tuple[int, float]]:
    """
    Return a new dictionary where every board in db_dict has all its symmetries present
    with the same (cnt, score).

    - overwrite=False: existing entries in db_dict (or already-set symmetries) are preserved.
    - overwrite=True: symmetries will be set/overwritten with the source board's (cnt, score).
    """
    expanded = dict(db_dict)  # start with original entries

    for board, (cnt, score) in db_dict.items():
        syms = gen_symmetries(board, size)
        for s in syms:
            if not overwrite and s in expanded:
                continue
            expanded[s] = (cnt, score)

    return expanded


def dict_to_lists(db_dict: Dict[str, Tuple[int, float]],
                  order_by: str = "board") -> Tuple[List[str], List[float]]:
    """
    Convert a dict {board: (cnt, score)} into parallel lists (X, Y):
      - X: list of boards
      - Y: list of scores aligned with X

    order_by: "board" (default), "cnt", "score", or None for insertion order (not guaranteed).
    """
    items = list(db_dict.items())  # list of (board, (cnt, score))

    if order_by is not None:
        if order_by not in ("board", "cnt", "score"):
            raise ValueError("order_by must be one of 'board', 'cnt', 'score', or None")
        if order_by == "board":
            items.sort(key=lambda kv: kv[0])
        elif order_by == "cnt":
            items.sort(key=lambda kv: kv[1][0])
        elif order_by == "score":
            items.sort(key=lambda kv: kv[1][1])

    X = [board for board, (cnt, score) in items]
    Y = [score for board, (cnt, score) in items]
    return X, Y


# ---------- Convenience: load DB, expand, get lists ----------

def load_expand_and_get_lists(db_path: str,
                              size: int = 5,
                              overwrite: bool = False,
                              order_by: str = "board") -> Tuple[List[str], List[float]]:
    """
    Load the DB into a dict, expand it with symmetries, and return X, Y lists.
    """
    d = load_db_to_dict(db_path)
    expanded = expand_dict_with_symmetries(d, size=size, overwrite=overwrite)
    X, Y = dict_to_lists(expanded, order_by=order_by)
    return X, Y
def board_str_to_grid_int(board: str, size: int = 5):
    """
    Convert a board string like '0123401234...' into
    a size×size list of lists of ints.
    """
    return [
        [int(board[i * size + j]) for j in range(size)]
        for i in range(size)
    ]

# ---------- Example usage ----------
if __name__ == "__main__":
    # Load DB into dict
    db_dict = load_db_to_dict(DB_PATH)
    print(f"Original DB entries: {len(db_dict)}")

    # Expand the dict so every board's symmetries exist with same cnt/score (don't overwrite existing)
    expanded = expand_dict_with_symmetries(db_dict, size=5, overwrite=False)
    print(f"Expanded dict entries (after adding symmetries): {len(expanded)}")

    # Get X and Y lists (boards and their scores)
    X, Y = dict_to_lists(expanded, order_by="board")
    print(f"X length: {len(X)}, Y length: {len(Y)}")
    X_grids = [board_str_to_grid_int(b, size=5) for b in X]
    X_np = np.array(X_grids, dtype=np.int8)  # shape: (N, 5, 5)
    Y_np = np.array(Y, dtype=np.float32)  # shape: (N,)

    np.save("aiall/X.npy", X_np)
    np.save("aiall/Y.npy", Y_np)