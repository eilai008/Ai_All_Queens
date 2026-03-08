#!/usr/bin/env python3
"""
All-Queens runner using SQLite-backed knowledge with +/-1 scores.

Change: workers now flush batches to temp files AND immediately send their temp-file
paths to the parent via a multiprocessing.Manager.Queue. The parent listens on the queue
and merges each chunk into the SQLite DB as it arrives, so the DB is updated periodically
instead of only at the end.

Behavior:
- Per-position score is in [-1, +1]: +1 = black win, -1 = white win.
- Symmetry canonicalization: board strings are canonicalized so that rotations/reflections
  map to the same key.
- Workers use a read-only SQLite lookup with an LRU cache (small memory footprint).
- Workers accumulate results in batches and flush to temp files; each flush path is put
  on a Manager.Queue so the parent can merge it immediately.
- Parent launches all workers with apply_async and processes queue items while workers run.
"""

from typing import List, Tuple, Optional, Callable, Dict
import random
import json
import multiprocessing as mp
from collections import defaultdict
import tempfile
import pickle
import gzip
import os
import sys
import sqlite3
import gc
from functools import lru_cache
import time
import queue as pyqueue

# === Configuration ===
TOTAL_GAMES = 5000000
WORKERS = mp.cpu_count()
DATA_DB = "data.db"
DATA_JSON = "data.json"
BATCH_SIZE = 1000
CACHE_SIZE = 4300        # per-worker LRU cache entries
STRATEGY_BLACK = "smart"
STRATEGY_WHITE = "random"
BOARD_SIZE = 5
MAX_MOVES = 100
GAMA= 0.97
# === Symmetry helpers ===
def str_to_board(s: str, size: int = BOARD_SIZE) -> List[List[int]]:
    assert len(s) == size * size
    it = iter(s)
    board = []
    for r in range(size):
        row = [int(next(it)) for _ in range(size)]
        board.append(row)
    return board

def board_to_str(board: List[List[int]]) -> str:
    return "".join(str(v) for row in board for v in row)

def rotate90(board: List[List[int]]) -> List[List[int]]:
    return [list(row) for row in zip(*board[::-1])]

def reflect_horizontal(board: List[List[int]]) -> List[List[int]]:
    return [row[::-1] for row in board]

def canonicalize_board_str(s: str, size: int = BOARD_SIZE) -> str:
    b = str_to_board(s, size)
    variants = []
    cur = b
    for _ in range(4):
        variants.append(board_to_str(cur))
        cur = rotate90(cur)
    cur_ref = reflect_horizontal(b)
    for _ in range(4):
        variants.append(board_to_str(cur_ref))
        cur_ref = rotate90(cur_ref)
    return min(variants)

def canonicalize_board_matrix(board: List[List[int]]) -> str:
    variants = []
    cur = [row[:] for row in board]
    for _ in range(4):
        variants.append(board_to_str(cur))
        cur = rotate90(cur)
    cur_ref = reflect_horizontal(board)
    for _ in range(4):
        variants.append(board_to_str(cur_ref))
        cur_ref = rotate90(cur_ref)
    return min(variants)

# === Game implementation ===
class Game:
    def __init__(self, boardsize: int = BOARD_SIZE, strategy_black: str = "random",
                 strategy_white: str = "random", knowledge_lookup: Optional[Callable[[str], float]] = None):
        self.boardsize = boardsize
        self.strategy_black = strategy_black
        self.strategy_white = strategy_white
        self.knowledge_lookup = knowledge_lookup
        self.board = [[0 for _ in range(self.boardsize)] for _ in range(self.boardsize)]
        for i in range(self.boardsize):
            self.board[0][i] = i % 2 + 1
            self.board[self.boardsize - 1][i] = (i + 1) % 2 + 1
        self.board[2][0] = 2
        self.board[2][self.boardsize - 1] = 1
        self.blackpos: List[List[int]] = []
        self.whitepos: List[List[int]] = []
        self.emptypos: List[List[int]] = []
        self._rebuild_positions()

    def _rebuild_positions(self):
        self.blackpos.clear(); self.whitepos.clear(); self.emptypos.clear()
        for r in range(self.boardsize):
            for c in range(self.boardsize):
                v = self.board[r][c]
                if v == 1:
                    self.blackpos.append([r, c])
                elif v == 2:
                    self.whitepos.append([r, c])
                else:
                    self.emptypos.append([r, c])

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.boardsize and 0 <= c < self.boardsize

    def _legal_moves_for(self, r: int, c: int) -> List[Tuple[int, int]]:
        color = self.board[r][c]
        if color not in (1, 2): return []
        moves: List[Tuple[int, int]] = []
        dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        for dr, dc in dirs:
            step = 1
            while True:
                nr, nc = r + dr*step, c + dc*step
                if not self._in_bounds(nr, nc): break
                if self.board[nr][nc] == 0:
                    moves.append((nr, nc)); step += 1
                else:
                    break
        return moves

    def _has_any_moves(self, color: int) -> bool:
        pos_list = self.blackpos if color == 1 else self.whitepos
        for (r, c) in pos_list:
            if self._legal_moves_for(r, c): return True
        return False

    def _apply_move(self, from_rc: Tuple[int,int], to_rc: Tuple[int,int]):
        fr, fc = from_rc; tr, tc = to_rc
        color = self.board[fr][fc]
        self.board[tr][tc] = color; self.board[fr][fc] = 0
        if color == 1:
            self.blackpos.remove([fr, fc]); self.blackpos.append([tr, tc])
        else:
            self.whitepos.remove([fr, fc]); self.whitepos.append([tr, tc])
        if [tr, tc] in self.emptypos: self.emptypos.remove([tr, tc])
        if [fr, fc] not in self.emptypos: self.emptypos.append([fr, fc])

    def get_all_moves_for_color(self, color: int) -> List[Tuple[Tuple[int,int], Tuple[int,int]]]:
        moves = []
        pos_list = self.blackpos if color == 1 else self.whitepos
        for (r, c) in list(pos_list):
            for (nr, nc) in self._legal_moves_for(r, c):
                moves.append(((r, c), (nr, nc)))
        return moves

    def _simulate_move_boardstring(self, from_rc: Tuple[int,int], to_rc: Tuple[int,int]) -> str:
        board_copy = [row[:] for row in self.board]
        fr, fc = from_rc; tr, tc = to_rc
        board_copy[tr][tc] = board_copy[fr][fc]; board_copy[fr][fc] = 0
        return canonicalize_board_matrix(board_copy)

    def _choose_move_from_knowledge(self, color: int) -> Optional[Tuple[Tuple[int,int],Tuple[int,int]]]:
        cand = self.get_all_moves_for_color(color)
        if not cand: return None
        best_score = None; best_moves = []
        for from_rc, to_rc in cand:
            key = self._simulate_move_boardstring(from_rc, to_rc)
            score = self.knowledge_lookup(key) if callable(self.knowledge_lookup) else 0.0
            if color == 1:
                if best_score is None or score > best_score:
                    best_score, best_moves = score, [(from_rc, to_rc)]
                elif score == best_score:
                    best_moves.append((from_rc, to_rc))
            else:
                if best_score is None or score < best_score:
                    best_score, best_moves = score, [(from_rc, to_rc)]
                elif score == best_score:
                    best_moves.append((from_rc, to_rc))
        return random.choice(best_moves)

    def _move_wins(self, from_rc: Tuple[int,int], to_rc: Tuple[int,int], color: int) -> bool:
        board_copy = [row[:] for row in self.board]
        fr, fc = from_rc; tr, tc = to_rc
        board_copy[tr][tc] = board_copy[fr][fc]; board_copy[fr][fc] = 0
        dirs = [(0,1),(1,0),(1,1),(-1,1)]
        for r in range(self.boardsize):
            for c in range(self.boardsize):
                if board_copy[r][c] != color:
                    continue
                for dr, dc in dirs:
                    ok = True
                    for k in range(1, 4):
                        nr, nc = r + dr*k, c + dc*k
                        if not (0 <= nr < self.boardsize and 0 <= nc < self.boardsize) or board_copy[nr][nc] != color:
                            ok = False; break
                    if ok:
                        return True
        return False

    def pick_white(self) -> bool:
        if not self._has_any_moves(2): return False
        if self.strategy_white == "random":
            for (r, c) in list(self.whitepos):
                moves = self._legal_moves_for(r, c)
                for (nr, nc) in moves:
                    if self._move_wins((r, c), (nr, nc), 2):
                        self._apply_move((r, c), (nr, nc)); return True
            pieces = []
            for (r, c) in list(self.whitepos):
                m = self._legal_moves_for(r, c)
                if m: pieces.append(((r, c), m))
            if not pieces: return False
            (r, c), moves = random.choice(pieces)
            nr, nc = random.choice(moves); self._apply_move((r, c), (nr, nc)); return True
        else:
            m = self._choose_move_from_knowledge(2)
            if m is None: return False
            self._apply_move(m[0], m[1]); return True

    def pick_black(self) -> bool:
        if not self._has_any_moves(1): return False
        if self.strategy_black == "random":
            for (r, c) in list(self.blackpos):
                moves = self._legal_moves_for(r, c)
                for (nr, nc) in moves:
                    if self._move_wins((r, c), (nr, nc), 1):
                        self._apply_move((r, c), (nr, nc)); return True
            pieces = []
            for (r, c) in list(self.blackpos):
                m = self._legal_moves_for(r, c)
                if m: pieces.append(((r, c), m))
            if not pieces: return False
            (r, c), moves = random.choice(pieces)
            nr, nc = random.choice(moves); self._apply_move((r, c), (nr, nc)); return True
        else:
            m = self._choose_move_from_knowledge(1)
            if m is None: return False
            self._apply_move(m[0], m[1]); return True

    def tos(self) -> str:
        return canonicalize_board_matrix(self.board)

    def _has_line_of_four(self, color: int) -> bool:
        L = 4; dirs = [(0,1),(1,0),(1,1),(-1,1)]
        for r in range(self.boardsize):
            for c in range(self.boardsize):
                if self.board[r][c] != color: continue
                for dr, dc in dirs:
                    ok = True
                    for k in range(1, L):
                        nr, nc = r + dr*k, c + dc*k
                        if not self._in_bounds(nr, nc) or self.board[nr][nc] != color:
                            ok = False; break
                    if ok: return True
        return False

    def finished(self) -> int:
        if self._has_line_of_four(1): return 1
        if self._has_line_of_four(2): return -1
        return 0

    def start(self) -> Tuple[int, List[str]]:
        boards: List[str] = []
        turn = 0
        while True:
            if turn % 2 == 0:
                ok = self.pick_black()
                if not ok:
                    return -1, boards
            else:
                ok = self.pick_white()
                if not ok:
                    return 1, boards
            boards.append(self.tos())
            k = self.finished()
            if k != 0:
                return k, boards
            turn += 1

# === SQLite helpers (score column) ===
def init_db_from_json(db_path: str, json_path: str):
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS boards (
                board TEXT PRIMARY KEY,
                cnt INTEGER NOT NULL,
                score REAL NOT NULL
            )
        """)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM boards")
        row = cur.fetchone()
        empty = (row is None or row[0] == 0)
        if empty and os.path.exists(json_path):
            with open(json_path, "r") as f:
                loaded = json.load(f)
            agg: Dict[str, Tuple[int, float]] = {}
            for k, v in loaded.items():
                try:
                    cnt = int(v[0]); avg = float(v[1])
                except Exception:
                    cnt, avg = 0, 0.0
                if cnt <= 0:
                    continue
                score = max(-1.0, min(1.0, (avg * 2.0 - 1.0)))
                canonical = canonicalize_board_str(k, BOARD_SIZE)
                if canonical in agg:
                    prev_cnt, prev_total = agg[canonical]
                    agg[canonical] = (prev_cnt + cnt, prev_total + score * cnt)
                else:
                    agg[canonical] = (cnt, score * cnt)
            items = []
            for key, (cnt, total_score) in agg.items():
                avg_score = total_score / cnt
                items.append((key, cnt, avg_score))
            if items:
                cur.executemany("INSERT OR REPLACE INTO boards(board,cnt,score) VALUES (?, ?, ?)", items)
                conn.commit()
    finally:
        conn.close()

def make_knowledge_lookup(db_path: str, cache_size: int) -> Callable[[str], float]:
    if not os.path.exists(db_path):
        return lambda _: 0.0
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    cur = conn.cursor()

    @lru_cache(maxsize=cache_size)
    def lookup(board_str: str) -> float:
        try:
            cur.execute("SELECT score FROM boards WHERE board = ?", (board_str,))
            row = cur.fetchone()
            if row is None: return 0.0
            return float(row[0])
        except Exception:
            return 0.0

    def close_conn():
        try:
            conn.close()
        except Exception:
            pass
    lookup.close = close_conn  # type: ignore
    return lookup

def _flush_to_temp_and_queue(local_data: Dict[str, Tuple[int, float]],
                             black_wins: int, white_wins: int, games: int,
                             result_queue: mp.Manager().Queue) -> None:
    """
    Write local_data to a temp gzipped pickle and put the path on result_queue.
    Parent will read the path and merge.
    """
    saved = {"chunk": dict(local_data), "black_wins": black_wins, "white_wins": white_wins, "games": games}
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".pkl.gz")
    tmp_name = tf.name
    tf.close()
    with gzip.open(tmp_name, "wb") as f:
        pickle.dump(saved, f, protocol=4)
    # put path on queue for parent to process immediately
    result_queue.put(tmp_name)

def playgames(worker_index: int,numgames: int,db_path: str,batch_size: int,strategy_black: str,strategy_white: str,cache_size: int,cache_size: int: int,result_queue) -> int:
    """
    Worker run: writes batch temp files and pushes paths to result_queue as they happen.
    Returns total games processed (for parent's bookkeeping).
    """
    lookup = make_knowledge_lookup(db_path, cache_size)
    local_data: Dict[str, List[float]] = defaultdict(lambda: [0, 0.0])
    black_wins = 0; white_wins = 0; games_since_flush = 0
    processed = 0

    try:
        for i in range(numgames):
            g = Game(knowledge_lookup=lookup, strategy_black=strategy_black, strategy_white=strategy_white)
            winner, boards = g.start()

            if winner == 1:
                black_wins += 1; res_score = 1.0
            elif winner == -1:
                white_wins += 1; res_score = -1.0
            else:
                res_score = 0.0

            for board in boards:
                cnt, avg = local_data[board]
                new_cnt = cnt + 1
                new_avg = (avg * cnt + res_score) / new_cnt
                local_data[board] = [new_cnt, new_avg]

            games_since_flush += 1
            processed += 1

            if (i + 1) % 1000 == 0:
                print(f"[worker {worker_index}] finished {i+1} games", file=sys.stderr)

            if games_since_flush >= batch_size:
                # flush to temp and notify parent via queue
                _flush_to_temp_and_queue(local_data, black_wins, white_wins, games_since_flush, result_queue)
                local_data.clear(); black_wins = 0; white_wins = 0; games_since_flush = 0
                gc.collect()

    except MemoryError:
        if games_since_flush > 0:
            try:
                _flush_to_temp_and_queue(local_data, black_wins, white_wins, games_since_flush, result_queue)
            except Exception as e:
                print(f"[worker {worker_index}] MemoryError flush failed: {e}", file=sys.stderr)
        return processed
    except Exception as e:
        print(f"[worker {worker_index}] Exception: {e}", file=sys.stderr)
        if games_since_flush > 0:
            try:
                _flush_to_temp_and_queue(local_data, black_wins, white_wins, games_since_flush, result_queue)
            except Exception as e2:
                print(f"[worker {worker_index}] Flush after exception failed: {e2}", file=sys.stderr)
        return processed

    if games_since_flush > 0:
        _flush_to_temp_and_queue(local_data, black_wins, white_wins, games_since_flush, result_queue)
        local_data.clear(); gc.collect()

    try:
        if hasattr(lookup, "close"):
            lookup.close()  # type: ignore
    except Exception:
        pass

    # signal completion by putting None (optional). We'll rely on AsyncResult status instead.
    return processed

def _playgames_unpack(args):
    return playgames(*args)

def merge_chunk_into_db(db_path: str, chunk: Dict[str, Tuple[int, float]]):
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        cur = conn.cursor(); cur.execute("BEGIN IMMEDIATE")
        for board, (cnt_chunk, avg_chunk) in chunk.items():
            cur.execute("SELECT cnt, score FROM boards WHERE board = ?", (board,))
            row = cur.fetchone()
            if row is None:
                cur.execute("INSERT INTO boards(board,cnt,score) VALUES (?, ?, ?)",
                            (board, int(cnt_chunk), float(avg_chunk)))
            else:
                prev_cnt, prev_avg = int(row[0]), float(row[1])
                new_cnt = prev_cnt + int(cnt_chunk)
                if new_cnt == 0:
                    new_avg = 0.0
                else:
                    new_avg = (prev_avg * prev_cnt + float(avg_chunk) * int(cnt_chunk)) / new_cnt
                cur.execute("UPDATE boards SET cnt = ?, score = ? WHERE board = ?",
                            (new_cnt, new_avg, board))
        conn.commit()
    except Exception:
        conn.rollback(); raise
    finally:
        conn.close()

def main():
    # prepare DB
    if not os.path.exists(DATA_DB) and os.path.exists(DATA_JSON):
        print("Initializing SQLite DB from JSON...", file=sys.stderr); init_db_from_json(DATA_DB, DATA_JSON)
    else:
        conn = sqlite3.connect(DATA_DB)
        try:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS boards (board TEXT PRIMARY KEY, cnt INTEGER NOT NULL, score REAL NOT NULL)""")
            conn.commit()
        finally:
            conn.close()

    games_per_worker = max(1, TOTAL_GAMES // WORKERS)

    # Manager queue for worker -> parent notifications
    manager = mp.Manager()
    result_queue = manager.Queue()

    # launch workers with apply_async, passing result_queue so they can push partial results
    ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    pool = ctx.Pool(WORKERS)
    asyncs = []
    for i in range(WORKERS):
        args = (i, games_per_worker, DATA_DB, BATCH_SIZE, STRATEGY_BLACK, STRATEGY_WHITE, CACHE_SIZE,MAX_MOVES, result_queue)
        asyncs.append(pool.apply_async(playgames, args=args))

    total_games = total_black_wins = total_white_wins = 0
    start_time = time.time()

    # Parent loop: process queue items as they arrive while workers are running
    try:
        while True:
            # process any available queue items
            try:
                tmp_path = result_queue.get(timeout=1.0)  # wait up to 1s for a flush
            except pyqueue.Empty:
                tmp_path = None

            if tmp_path:
                try:
                    with gzip.open(tmp_path, "rb") as f:
                        saved = pickle.load(f)
                except Exception as e:
                    print("Failed to load worker temp file", tmp_path, ":", e, file=sys.stderr)
                    try: os.remove(tmp_path)
                    except Exception: pass
                    continue

                chunk = saved.get("chunk", {})
                try:
                    merge_chunk_into_db(DATA_DB, chunk)
                except Exception as e:
                    print("Failed to merge chunk into DB:", e, file=sys.stderr)

                g = int(saved.get("games", 0)); bw = int(saved.get("black_wins", 0)); ww = int(saved.get("white_wins", 0))
                total_games += g; total_black_wins += bw; total_white_wins += ww

                elapsed = time.time() - start_time
                gps = total_games / elapsed if elapsed > 0 else 0.0

                print(f"Merged {os.path.basename(tmp_path)} -> games={g}, black={bw}, white={ww}", file=sys.stderr)
                print(f"Cumulative: total_games={total_games}, black={total_black_wins} ({100.0 * total_black_wins / total_games:.2f}%), "
                      f"white={total_white_wins} ({100.0 * total_white_wins / total_games:.2f}%), {gps:.1f} games/sec", file=sys.stderr)

                try: os.remove(tmp_path)
                except Exception: pass

            # check if all workers finished and queue empty
            all_done = all(a.ready() for a in asyncs)
            if all_done:
                # drain remaining items in queue
                drained = False
                while True:
                    try:
                        tmp_path = result_queue.get_nowait()
                    except pyqueue.Empty:
                        break
                    drained = True
                    try:
                        with gzip.open(tmp_path, "rb") as f:
                            saved = pickle.load(f)
                    except Exception as e:
                        print("Failed to load worker temp file", tmp_path, ":", e, file=sys.stderr)
                        try: os.remove(tmp_path)
                        except Exception: pass
                        continue
                    chunk = saved.get("chunk", {})
                    try:
                        merge_chunk_into_db(DATA_DB, chunk)
                    except Exception as e:
                        print("Failed to merge chunk into DB:", e, file=sys.stderr)
                    g = int(saved.get("games", 0)); bw = int(saved.get("black_wins", 0)); ww = int(saved.get("white_wins", 0))
                    total_games += g; total_black_wins += bw; total_white_wins += ww
                    try: os.remove(tmp_path)
                    except Exception: pass
                break

        # wait for all asyncs to finish and get return values (processed counts)
        for a in asyncs:
            try:
                a.get(timeout=5)
            except Exception:
                pass

    finally:
        pool.close()
        pool.join()
        try:
            manager.shutdown()
        except Exception:
            pass

    elapsed = time.time() - start_time
    gps = total_games / elapsed if elapsed > 0 else 0.0
    print("Run complete. Final summary:", file=sys.stderr)
    if total_games > 0:
        pct_black = 100.0 * total_black_wins / total_games; pct_white = 100.0 * total_white_wins / total_games
    else:
        pct_black = pct_white = 0.0
    print(f"Final summary: total_games={total_games}, black_wins={total_black_wins} ({pct_black:.2f}%), white_wins={total_white_wins} ({pct_white:.2f}%), {gps:.1f} games/sec")
    print(f"SQLite DB saved at: {os.path.abspath(DATA_DB)}")

if __name__ == "__main__":
    main()