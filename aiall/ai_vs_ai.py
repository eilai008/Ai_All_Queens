#!/usr/bin/env python3
"""
All-Queens runner (Windows-optimized) without CLI arguments.

Uses fixed defaults for:
- total games
- workers
- strategies
- DB and JSON paths
- batch size, cache size
- AI model path
"""
import json
import os
import sys
import time
import gzip
import pickle
import tempfile
import random
import sqlite3
import gc
from typing import List, Tuple, Optional, Callable, Dict
from collections import defaultdict
import multiprocessing as mp

import numpy as np

# === Default configuration ===
TOTAL_GAMES = 60
WORKERS = max(1, mp.cpu_count())
DATA_DB = "data.db"
DATA_JSON = "data.json"
BATCH_SIZE = 2000
CACHE_SIZE = 4300
STRATEGY_BLACK = "ai"    # options: "random", "lookup", "ai"
STRATEGY_WHITE = "lookup"
AI_MODEL_PATH = "modle2"  # set path to model here, e.g., "model.h5"
THREADS_PER_WORKER = 1
DISABLE_GPU = True
  # Limit workers to avoid oversubscription with AI
BOARD_SIZE = 5

# --- Environment helpers ---
def _set_env_if_unset(k: str, v: str):
    if os.environ.get(k) is None:
        os.environ[k] = v

# --- Board symmetry helpers ---
def str_to_board(s: str, size: int = BOARD_SIZE) -> List[List[int]]:
    it = iter(s)
    return [[int(next(it)) for _ in range(size)] for _ in range(size)]

def board_to_str(board: List[List[int]]) -> str:
    return "".join(str(v) for row in board for v in row)

def rotate90(board: List[List[int]]) -> List[List[int]]:
    return [list(row) for row in zip(*board[::-1])]

def reflect_horizontal(board: List[List[int]]) -> List[List[int]]:
    return [row[::-1] for row in board]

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

def canonicalize_board_str(s: str, size: int = BOARD_SIZE) -> str:
    return canonicalize_board_matrix(str_to_board(s, size))

# --- Game logic ---
class Game:
    def __init__(self, boardsize=BOARD_SIZE,
                 strategy_black="random", strategy_white="random",
                 knowledge_lookup: Optional[Callable[[str], float]] = None,
                 ai_predict: Optional[Callable[[List[List[int]], int], float]] = None):
        self.boardsize = boardsize
        self.strategy_black = strategy_black
        self.strategy_white = strategy_white
        self.knowledge_lookup = knowledge_lookup
        self.ai_predict = ai_predict

        # Initialize board
        self.board = [[0]*boardsize for _ in range(boardsize)]
        for i in range(boardsize):
            self.board[0][i] = i % 2 + 1
            self.board[boardsize-1][i] = (i+1) % 2 + 1
        self.board[2][0] = 2
        self.board[2][boardsize-1] = 1

        self.blackpos: List[List[int]] = []
        self.whitepos: List[List[int]] = []
        self.emptypos: List[List[int]] = []
        self._rebuild_positions()

    def _rebuild_positions(self):
        self.blackpos.clear(); self.whitepos.clear(); self.emptypos.clear()
        for r in range(self.boardsize):
            for c in range(self.boardsize):
                v = self.board[r][c]
                if v == 1: self.blackpos.append([r,c])
                elif v == 2: self.whitepos.append([r,c])
                else: self.emptypos.append([r,c])

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.boardsize and 0 <= c < self.boardsize

    def _legal_moves_for(self, r: int, c: int) -> List[Tuple[int,int]]:
        if self.board[r][c] not in (1,2): return []
        moves = []
        dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        for dr,dc in dirs:
            step=1
            while True:
                nr,nc = r+dr*step, c+dc*step
                if not self._in_bounds(nr,nc): break
                if self.board[nr][nc]==0: moves.append((nr,nc)); step+=1
                else: break
        return moves

    def _has_any_moves(self, color:int) -> bool:
        pos_list = self.blackpos if color==1 else self.whitepos
        for r,c in pos_list:
            if self._legal_moves_for(r,c): return True
        return False

    def _apply_move(self, from_rc: Tuple[int,int], to_rc: Tuple[int,int]):
        fr,fc = from_rc; tr,tc = to_rc
        color = self.board[fr][fc]
        self.board[tr][tc] = color; self.board[fr][fc] = 0
        if color==1: self.blackpos.remove([fr,fc]); self.blackpos.append([tr,tc])
        else: self.whitepos.remove([fr,fc]); self.whitepos.append([tr,tc])
        if [tr,tc] in self.emptypos: self.emptypos.remove([tr,tc])
        if [fr,fc] not in self.emptypos: self.emptypos.append([fr,fc])

    def get_all_moves_for_color(self, color:int) -> List[Tuple[Tuple[int,int],Tuple[int,int]]]:
        moves=[]
        pos_list = self.blackpos if color==1 else self.whitepos
        for r,c in list(pos_list):
            for nr,nc in self._legal_moves_for(r,c):
                moves.append(((r,c),(nr,nc)))
        return moves

    def _simulate_move_boardstring(self, from_rc, to_rc) -> str:
        b=[row[:] for row in self.board]
        fr,fc=from_rc; tr,tc=to_rc
        b[tr][tc]=b[fr][fc]; b[fr][fc]=0
        return canonicalize_board_matrix(b)

    def _choose_move_from_knowledge(self, color:int):
        cand = self.get_all_moves_for_color(color)
        if not cand: return None
        best_score=None; best_moves=[]
        for from_rc,to_rc in cand:
            key=self._simulate_move_boardstring(from_rc,to_rc)
            score=self.knowledge_lookup(key) if callable(self.knowledge_lookup) else 0.0
            if color==1:
                if best_score is None or score>best_score: best_score,best_moves=score,[(from_rc,to_rc)]
                elif score==best_score: best_moves.append((from_rc,to_rc))
            else:
                if best_score is None or score<best_score: best_score,best_moves=score,[(from_rc,to_rc)]
                elif score==best_score: best_moves.append((from_rc,to_rc))
        return random.choice(best_moves)

    def _choose_move_from_ai(self, color:int):
        if not callable(self.ai_predict): return None
        cand = self.get_all_moves_for_color(color)
        if not cand: return None
        best_score=None; best_moves=[]
        for from_rc,to_rc in cand:
            br=[row[:] for row in self.board]
            fr,fc=from_rc; tr,tc=to_rc
            br[tr][tc]=br[fr][fc]; br[fr][fc]=0
            key=np.array(br,dtype=np.float32)
            key[key==2]=-1
            key=key.reshape(1,5,5,1)
            try: score=float(self.ai_predict(key,color))
            except: score=0.0
            if color==1:
                if best_score is None or score>best_score: best_score,best_moves=score,[(from_rc,to_rc)]
                elif score==best_score: best_moves.append((from_rc,to_rc))
            else:
                if best_score is None or score<best_score: best_score,best_moves=score,[(from_rc,to_rc)]
                elif score==best_score: best_moves.append((from_rc,to_rc))
        if best_moves: return random.choice(best_moves)
        return random.choice(cand) if cand else None

    def pick_white(self) -> bool:
        if not self._has_any_moves(2): return False
        if self.strategy_white=="random":
            pieces=[((r,c),self._legal_moves_for(r,c)) for r,c in list(self.whitepos) if self._legal_moves_for(r,c)]
            if not pieces: return False
            (r,c),moves=random.choice(pieces)
            nr,nc=random.choice(moves); self._apply_move((r,c),(nr,nc)); return True
        elif self.strategy_white=="lookup":
            m=self._choose_move_from_knowledge(2)
            if m is None: return False
            self._apply_move(m[0],m[1]); return True
        elif self.strategy_white=="ai":
            m=self._choose_move_from_ai(2)
            if m is None: return False
            self._apply_move(m[0],m[1]); return True
        else: return self.pick_white()

    def pick_black(self) -> bool:
        if not self._has_any_moves(1): return False
        if self.strategy_black=="random":
            pieces=[((r,c),self._legal_moves_for(r,c)) for r,c in list(self.blackpos) if self._legal_moves_for(r,c)]
            if not pieces: return False
            (r,c),moves=random.choice(pieces)
            nr,nc=random.choice(moves); self._apply_move((r,c),(nr,nc)); return True
        elif self.strategy_black=="lookup":
            m=self._choose_move_from_knowledge(1)
            if m is None: return False
            self._apply_move(m[0],m[1]); return True
        elif self.strategy_black=="ai":
            m=self._choose_move_from_ai(1)
            if m is None: return False
            self._apply_move(m[0],m[1]); return True
        else: return self.pick_black()

    def tos(self) -> str:
        return canonicalize_board_matrix(self.board)

    def _has_line_of_four(self,color:int)->bool:
        dirs=[(0,1),(1,0),(1,1),(-1,1)]
        L=4
        for r in range(self.boardsize):
            for c in range(self.boardsize):
                if self.board[r][c]!=color: continue
                for dr,dc in dirs:
                    if all(self._in_bounds(r+dr*k,c+dc*k) and self.board[r+dr*k][c+dc*k]==color for k in range(1,L)):
                        return True
        return False

    def finished(self) -> int:
        if self._has_line_of_four(1): return 1
        if self._has_line_of_four(2): return -1
        return 0

    def start(self) -> Tuple[int,List[str]]:
        boards=[]; turn=0
        while True:
            ok = self.pick_black() if turn%2==0 else self.pick_white()
            if not ok: return (-1 if turn%2==0 else 1), boards
            boards.append(self.tos())
            k=self.finished()
            if k!=0: return k, boards
            turn+=1

# --- SQLite helpers ---
def init_db_from_json(db_path:str,json_path:str):
    if not os.path.exists(json_path): return
    conn=sqlite3.connect(db_path,timeout=30)
    try:
        cur=conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS boards(board TEXT PRIMARY KEY,cnt INTEGER NOT NULL,score REAL NOT NULL)""")
        conn.commit()
        with open(json_path,"r") as f: loaded=json.load(f)
        agg={}
        for k,v in loaded.items():
            try: cnt=int(v[0]); avg=float(v[1])
            except: cnt,avg=0,0.0
            if cnt<=0: continue
            score=max(-1.0,min(1.0,(avg*2.0-1.0)))
            canon=canonicalize_board_str(k,BOARD_SIZE)
            if canon in agg:
                prev_cnt,prev_total=agg[canon]
                agg[canon]=(prev_cnt+cnt,prev_total+score*cnt)
            else:
                agg[canon]=(cnt,score*cnt)
        items=[(k,cnt,total/cnt) for k,(cnt,total) in agg.items()]
        if items: cur.executemany("INSERT OR REPLACE INTO boards(board,cnt,score) VALUES (?,?,?)",items); conn.commit()
    finally:
        conn.close()

def make_knowledge_lookup(db_path:str,cache_size:int) -> Callable[[str],float]:
    if not os.path.exists(db_path): return lambda _:0.0
    uri=f"file:{os.path.abspath(db_path)}?mode=ro"
    conn=sqlite3.connect(uri,uri=True,check_same_thread=False); cur=conn.cursor()
    from functools import lru_cache
    @lru_cache(maxsize=cache_size)
    def lookup(board_str:str)->float:
        try: cur.execute("SELECT score FROM boards WHERE board=?",(board_str,))
        except: return 0.0
        row=cur.fetchone()
        return float(row[0]) if row else 0.0
    lookup.close=lambda: conn.close()  # type: ignore
    return lookup

def _flush_to_temp(local_data:Dict[str,List[float]],bw,ww,games) -> str:
    saved={"chunk":dict(local_data),"black_wins":bw,"white_wins":ww,"games":games}
    tfp=tempfile.NamedTemporaryFile(delete=False,suffix=".pkl.gz"); tmp_name=tfp.name; tfp.close()
    with gzip.open(tmp_name,"wb") as f: pickle.dump(saved,f,protocol=4)
    return tmp_name

# --- Main worker ---
def playgames(worker_index:int,numgames:int,db_path:str,batch_size:int,strategy_black:str,strategy_white:str,cache_size:int,ai_model_path:Optional[str]=None)->List[str]:
    lookup=make_knowledge_lookup(db_path,cache_size)
    ai_predict_fn=None
    if (strategy_black=="ai" or strategy_white=="ai") and ai_model_path:
        try:
            import tensorflow as tf
            model=tf.keras.models.load_model(ai_model_path)
            def ai_predict(board_matrix,color):
                arr=np.array(board_matrix,dtype=np.float32)
                arr_m=arr.copy()
                if color==1: arr_m[arr_m==2]=-1
                else: arr_m[arr_m==2]=1; arr_m[arr_m==1]=-1
                arr_m=arr_m.reshape(1,5,5,1).astype(np.float32)
                pred=model.predict(arr_m,verbose=0)
                try: return float(pred[0][0])
                except: return float(pred[0]) if hasattr(pred[0],"__getitem__") else float(pred)
            ai_predict_fn=ai_predict
        except Exception as e: print(f"[worker {worker_index}] AI load failed: {e}",file=sys.stderr); ai_predict_fn=None

    temp_paths=[]; local_data=defaultdict(lambda:[0,0.0]); bw=0; ww=0; games_since_flush=0
    try:
        for i in range(numgames):
            g=Game(knowledge_lookup=lookup,strategy_black=strategy_black,strategy_white=strategy_white,ai_predict=ai_predict_fn)
            winner,boards=g.start()
            res_score=1.0 if winner==1 else (-1.0 if winner==-1 else 0.0)
            if winner==1: bw+=1
            elif winner==-1: ww+=1
            for board in boards:
                cnt,avg=local_data[board]; new_cnt=cnt+1; new_avg=(avg*cnt+res_score)/new_cnt; local_data[board]=[new_cnt,new_avg]
            games_since_flush+=1
            if games_since_flush>=batch_size:
                tmp=_flush_to_temp(local_data,bw,ww,games_since_flush); temp_paths.append(tmp)
                local_data.clear(); bw=0; ww=0; games_since_flush=0; gc.collect()
    finally:
        if games_since_flush>0: tmp=_flush_to_temp(local_data,bw,ww,games_since_flush); temp_paths.append(tmp); gc.collect()
        if hasattr(lookup,"close"): lookup.close()
    return temp_paths

def _playgames_unpack(args): return playgames(*args)

def merge_chunk_into_db(db_path:str,chunk:Dict[str,Tuple[int,float]]):
    conn=sqlite3.connect(db_path,timeout=30)
    try:
        cur=conn.cursor(); cur.execute("BEGIN IMMEDIATE")
        for board,(cnt_chunk,avg_chunk) in chunk.items():
            cur.execute("SELECT cnt,score FROM boards WHERE board=?",(board,))
            row=cur.fetchone()
            if row is None: cur.execute("INSERT INTO boards(board,cnt,score) VALUES(?,?,?)",(board,int(cnt_chunk),float(avg_chunk)))
            else:
                prev_cnt,prev_avg=int(row[0]),float(row[1]); new_cnt=prev_cnt+int(cnt_chunk)
                new_avg=(prev_avg*prev_cnt+float(avg_chunk)*int(cnt_chunk))/new_cnt if new_cnt>0 else 0.0
                cur.execute("UPDATE boards SET cnt=?,score=? WHERE board=?",(new_cnt,new_avg,board))
        conn.commit()
    finally: conn.close()

# --- Main run ---
def main():
    global WORKERS
    using_ai = AI_MODEL_PATH is not None and (STRATEGY_BLACK=="ai" or STRATEGY_WHITE=="ai")
    if using_ai:
        _set_env_if_unset("OMP_NUM_THREADS",str(THREADS_PER_WORKER))
        _set_env_if_unset("OPENBLAS_NUM_THREADS",str(THREADS_PER_WORKER))
        _set_env_if_unset("MKL_NUM_THREADS", str(THREADS_PER_WORKER))
        _set_env_if_unset("TF_NUM_INTRAOP_THREADS", str(THREADS_PER_WORKER))
        _set_env_if_unset("TF_NUM_INTEROP_THREADS", "1")
        if DISABLE_GPU:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        # Reduce default workers to avoid oversubscription
        if WORKERS > 2:
            WORKERS = min(8, WORKERS)
            print(f"AI enabled: reducing workers to {WORKERS} to avoid memory/CPU oversubscription.", file=sys.stderr)

    # Initialize DB
    if not os.path.exists(DATA_DB) and os.path.exists(DATA_JSON):
        print("Initializing SQLite DB from JSON...", file=sys.stderr)
        init_db_from_json(DATA_DB, DATA_JSON)
    else:
        conn = sqlite3.connect(DATA_DB)
        try:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS boards (
                               board TEXT PRIMARY KEY,
                               cnt INTEGER NOT NULL,
                               score REAL NOT NULL
                           )""")
            conn.commit()
        finally:
            conn.close()

    # Prepare multiprocessing jobs
    games_per_worker = max(1, TOTAL_GAMES // WORKERS)
    jobs = [(i, games_per_worker, DATA_DB, BATCH_SIZE, STRATEGY_BLACK, STRATEGY_WHITE, CACHE_SIZE, AI_MODEL_PATH)
            for i in range(WORKERS)]

    total_games = total_black_wins = total_white_wins = 0
    start_time = time.time()

    # Ensure spawn method on Windows
    if sys.platform == "win32":
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass
    ctx = mp.get_context("spawn" if sys.platform=="win32" else "fork")

    print(f"Starting {WORKERS} workers, {games_per_worker} games each (~{games_per_worker*WORKERS})", file=sys.stderr)
    if using_ai and AI_MODEL_PATH:
        print(f"AI model: {AI_MODEL_PATH} (disable GPU: {DISABLE_GPU}; threads per worker: {THREADS_PER_WORKER})", file=sys.stderr)

    # Run workers
    with ctx.Pool(WORKERS) as pool:
        for result in pool.imap_unordered(_playgames_unpack, jobs, chunksize=1):
            if not result:
                print("Worker produced no temp files (possible error).", file=sys.stderr)
                continue
            for tmp_path in result:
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

                g = int(saved.get("games", 0))
                bw = int(saved.get("black_wins", 0))
                ww = int(saved.get("white_wins", 0))
                total_games += g
                total_black_wins += bw
                total_white_wins += ww

                elapsed = time.time() - start_time
                gps = total_games / elapsed if elapsed > 0 else 0.0

                print(f"Merged {os.path.basename(tmp_path)} -> games={g}, black={bw}, white={ww}", file=sys.stderr)
                print(f"Cumulative: total_games={total_games}, black={total_black_wins} ({100.0*total_black_wins/total_games:.2f}%), "
                      f"white={total_white_wins} ({100.0*total_white_wins/total_games:.2f}%), {gps:.1f} games/sec", file=sys.stderr)

                try: os.remove(tmp_path)
                except Exception: pass

    # Final summary
    elapsed = time.time() - start_time
    gps = total_games / elapsed if elapsed > 0 else 0.0
    pct_black = 100.0 * total_black_wins / total_games if total_games > 0 else 0.0
    pct_white = 100.0 * total_white_wins / total_games if total_games > 0 else 0.0
    print("Run complete. Final summary:", file=sys.stderr)
    print(f"Total games: {total_games}")
    print(f"Black wins: {total_black_wins} ({pct_black:.2f}%)")
    print(f"White wins: {total_white_wins} ({pct_white:.2f}%)")
    print(f"Games/sec: {gps:.1f}")
    print(f"SQLite DB saved at: {os.path.abspath(DATA_DB)}")

if __name__ == "__main__":
    main()
