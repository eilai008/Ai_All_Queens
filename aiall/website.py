#!/usr/bin/env python3
import os
import json
import threading
import random
import numpy as np
from contextlib import asynccontextmanager
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Tuple
from fastapi.staticfiles import StaticFiles
import uuid
import time
from fastapi import Request
import asyncio
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
import secrets
from collections import deque

@tf.keras.utils.register_keras_serializable()
def weighted_mse(y_true, y_pred):
    weights = tf.where(y_true == 0, 0.2, 1.0)
    weights = tf.cast(weights, y_true.dtype)
    loss = weights * tf.square(y_true - y_pred)
    return tf.reduce_mean(loss)

@tf.keras.utils.register_keras_serializable()
def weighted_mse3(y_true, y_pred):
    weights = tf.where(y_true == 0, 0.05, 1.0)
    weights = tf.cast(weights, y_true.dtype)
    loss = weights * tf.square(y_true - y_pred)
    return tf.reduce_mean(loss)

IP_LIMIT = 3
ip_games = {}

# =====================
# Paths
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================
# Stats
# =====================
STATS_FILE = os.path.join(BASE_DIR, "stats.json")
_stats_lock = threading.Lock()

def load_stats():
    if os.path.exists(STATS_FILE):
        with open(STATS_FILE, "r") as f:
            return json.load(f)
    return {str(i): {"wins": 0, "losses": 0, "draws": 0} for i in range(5)}

def save_stats(stats):
    tmp = STATS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(stats, f, indent=2)
    os.replace(tmp, STATS_FILE)

def record_result(model_index: int, result: str):
    with _stats_lock:
        stats = load_stats()
        key = str(model_index)
        if key not in stats:
            stats[key] = {"wins": 0, "losses": 0, "draws": 0}
        if result == "win":
            stats[key]["wins"] += 1
        elif result == "loss":
            stats[key]["losses"] += 1
        elif result == "draw":
            stats[key]["draws"] += 1
        save_stats(stats)

# =====================
# Request log (capped at 500 entries)
# =====================
request_log = deque(maxlen=500)
_log_lock = threading.Lock()

def add_log(method, path, status, ip, body="{}"):
    if path == "/admin/logs" or path == "/admin/logs/clear":
        return
    entry = {
        "time": time.strftime("%H:%M:%S"),
        "method": method,
        "path": path,
        "status": status,
        "ip": ip,
        "body": body
    }
    with _log_lock:
        request_log.append(entry)

# =====================
# Models
# =====================
model3 = tf.keras.models.load_model(os.path.join(BASE_DIR, "model1"), custom_objects={"weighted_mse": weighted_mse})
model  = tf.keras.models.load_model(os.path.join(BASE_DIR, "model2"))
model1 = tf.keras.models.load_model(os.path.join(BASE_DIR, "model3"), custom_objects={"weighted_mse3": weighted_mse3})
model2 = tf.keras.models.load_model(os.path.join(BASE_DIR, "model4"), custom_objects={"weighted_mse": weighted_mse})
model4 = tf.keras.models.load_model(os.path.join(BASE_DIR, "model5"), custom_objects={"weighted_mse": weighted_mse})

# =====================
# Game config
# =====================
MAX_GAMES = 500
BOARD_SIZE = 5
GAME_TIMEOUT = 1 * 60
DIRS = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
WIN_DIRS = [(0,1),(1,0),(1,1),(-1,1)]

def in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

def has_line_of_four_on_board(board, color):
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] != color:
                continue
            for dr, dc in WIN_DIRS:
                ok = True
                for k in range(1, 4):
                    nr, nc = r + dr*k, c + dc*k
                    if not in_bounds(nr, nc) or board[nr][nc] != color:
                        ok = False
                        break
                if ok:
                    return True
    return False

class GameState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = [[0]*BOARD_SIZE for _ in range(BOARD_SIZE)]
        for i in range(BOARD_SIZE):
            self.board[0][i] = i % 2 + 1
            self.board[BOARD_SIZE-1][i] = (i + 1) % 2 + 1
        self.board[2][0] = 2
        self.board[2][BOARD_SIZE-1] = 1
        self.turn = 1

    def legal_moves_for(self, r, c):
        if self.board[r][c] == 0:
            return []
        moves = []
        for dr, dc in DIRS:
            step = 1
            while True:
                nr, nc = r + dr*step, c + dc*step
                if not in_bounds(nr, nc):
                    break
                if self.board[nr][nc] == 0:
                    moves.append((nr, nc))
                    step += 1
                else:
                    break
        return moves

    def apply_move(self, fr, fc, tr, tc):
        self.board[tr][tc] = self.board[fr][fc]
        self.board[fr][fc] = 0
        self.turn = 2 if self.turn == 1 else 1

    def winner(self):
        p1 = has_line_of_four_on_board(self.board, 1)
        p2 = has_line_of_four_on_board(self.board, 2)
        if p1 and p2:
            return 3
        if p1:
            return 1
        if p2:
            return 2
        return 0

def ai_select_move(state, color, strategy, model_index=0, difficulty=0):
    moves = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if state.board[r][c] == color:
                for nr, nc in state.legal_moves_for(r, c):
                    moves.append(((r, c), (nr, nc)))
    if not moves:
        return None
    if strategy == "random":
        return random.choice(moves)

    all_models = [model3, model, model1, model2, model4]
    selected_model = all_models[model_index % len(all_models)]
    scored_moves = []
    for (fr, fc), (tr, tc) in moves:
        board_copy = [row[:] for row in state.board]
        board_copy[tr][tc] = board_copy[fr][fc]
        board_copy[fr][fc] = 0
        arr = np.array(board_copy, dtype=np.float32)
        if color == 1:
            arr[arr == 2] = -1
        else:
            arr[arr == 2] = 1
            arr[arr == 1] = -1
        arr = arr.reshape(1, 5, 5, 1)
        score = float(selected_model.predict(arr, verbose=0)[0][0])
        scored_moves.append((score, ((fr, fc), (tr, tc))))
    scored_moves.sort(key=lambda x: x[0], reverse=True)
    grouped = []
    current_score = None
    current_group = []
    for score, move in scored_moves:
        if current_score is None or score != current_score:
            if current_group:
                grouped.append(current_group)
            current_score = score
            current_group = [move]
        else:
            current_group.append(move)
    if current_group:
        grouped.append(current_group)
    rank = min(difficulty, len(grouped) - 1)
    return random.choice(grouped[rank])

# =====================
# Cleanup
# =====================
def cleanup_games():
    now = time.time()
    to_delete = []
    for game_id, (_, last_active, ip, _mi) in games.items():
        if now - last_active > GAME_TIMEOUT:
            to_delete.append((game_id, ip))
    for game_id, ip in to_delete:
        del games[game_id]
        if ip in ip_games:
            ip_games[ip] -= 1
            if ip_games[ip] <= 0:
                del ip_games[ip]
    if to_delete:
        print(f"🧹 Cleaned {len(to_delete)} inactive games")

async def cleanup_loop():
    while True:
        await asyncio.sleep(60)
        cleanup_games()

@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(cleanup_loop())
    print("🧹 Cleanup task started")
    yield
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass
    print("🛑 Cleanup task stopped")

app = FastAPI(lifespan=lifespan)
games = {}

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# =====================
# Auth
# =====================
active_tokens = set()

class SignInRequest(BaseModel):
    username: str
    password: str

@app.post("/sign")
def sign(req: SignInRequest, response: Response):
    if req.username == "eilai" and req.password == "kiki":
        token = secrets.token_hex(32)
        active_tokens.add(token)
        response.set_cookie(key="adminToken", value=token, httponly=True)
        return {"ok": True}
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/admin")
def admin_page(request: Request):
    token = request.cookies.get("adminToken")
    if token not in active_tokens:
        raise HTTPException(status_code=403, detail="Not authorized")
    return FileResponse(os.path.join(BASE_DIR, "static", "admin.html"))

@app.get("/admin/logs")
def get_logs(request: Request):
    token = request.cookies.get("adminToken")
    if token not in active_tokens:
        raise HTTPException(status_code=403, detail="Not authorized")
    with _log_lock:
        return list(request_log)

@app.post("/admin/logs/clear")
def clear_logs(request: Request):
    token = request.cookies.get("adminToken")
    if token not in active_tokens:
        raise HTTPException(status_code=403, detail="Not authorized")
    with _log_lock:
        request_log.clear()
    return {"ok": True}

# =====================
# Game endpoints
# =====================
class MoveRequest(BaseModel):
    from_row: int
    from_col: int
    to_row: int
    to_col: int

class LegalMoveRequest(BaseModel):
    row: int
    col: int

class AiRequest(BaseModel):
    strategy: str = "smart"
    model_index: int = 0
    difficulty: int = 0

@app.get("/")
def root():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))

@app.post("/new_game")
def new_game(request: Request):
    ip = request.client.host
    ip_games[ip] = ip_games.get(ip, 0)
    if ip_games[ip] >= IP_LIMIT:
        raise HTTPException(status_code=429, detail="Too many games from this IP")
    cleanup_games()
    if len(games) >= MAX_GAMES:
        raise HTTPException(status_code=503, detail="Server busy")
    game_id = str(uuid.uuid4())
    games[game_id] = (GameState(), time.time(), ip, -1)
    ip_games[ip] += 1
    return {"game_id": game_id}

def get_game(game_id: str) -> GameState:
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")
    game, _, ip, model_index = games[game_id]
    games[game_id] = (game, time.time(), ip, model_index)
    return game

def get_model_index(game_id: str) -> int:
    if game_id not in games:
        return -1
    return games[game_id][3]

@app.get("/state/{game_id}")
def get_state(game_id: str):
    game = get_game(game_id)
    return {"board": game.board, "turn": game.turn, "winner": game.winner()}

@app.post("/legal_moves/{game_id}")
def legal_moves(game_id: str, req: LegalMoveRequest):
    game = get_game(game_id)
    return {"moves": game.legal_moves_for(req.row, req.col)}

@app.post("/move/{game_id}")
def move(game_id: str, req: MoveRequest):
    game = get_game(game_id)
    if (req.to_row, req.to_col) not in game.legal_moves_for(req.from_row, req.from_col):
        raise HTTPException(status_code=400, detail="Illegal move")
    game.apply_move(req.from_row, req.from_col, req.to_row, req.to_col)
    winner = game.winner()
    model_index = get_model_index(game_id)
    if model_index >= 0:
        if winner == 2:
            record_result(model_index, "loss")
        elif winner == 3:
            record_result(model_index, "draw")
    return {"ok": True}

@app.post("/ai_move/{game_id}")
def ai_move(game_id: str, req: AiRequest):
    game = get_game(game_id)
    _, last_active, ip, _ = games[game_id]
    games[game_id] = (game, last_active, ip, req.model_index)
    move = ai_select_move(game, game.turn, req.strategy, req.model_index, req.difficulty)
    if move:
        (fr, fc), (tr, tc) = move
        game.apply_move(fr, fc, tr, tc)
    winner = game.winner()
    if winner == 1:
        record_result(req.model_index, "win")
    elif winner == 3:
        record_result(req.model_index, "draw")
    return {"ok": True}

@app.get("/stats")
def get_stats():
    with _stats_lock:
        return load_stats()

@app.post("/restart/{game_id}")
def restart(game_id: str):
    if game_id not in games:
        raise HTTPException(status_code=404, detail="Game not found")
    game, _, ip, _ = games[game_id]
    game.reset()
    games[game_id] = (game, time.time(), ip, -1)
    return {"ok": True}

# =====================
# Middleware
# =====================
SECRET = "my-secret-key"
EXEMPT_PATHS = {"/", "/favicon.ico", "/stats", "/sign", "/admin", "/admin/logs", "/admin/logs/clear"}

@app.middleware("http")
async def log_requests(request: Request, call_next):
    body_str = "{}"
    if request.method == "POST":
        try:
            raw = await request.body()
            body_str = raw.decode("utf-8") if raw else "{}"
            async def receive() -> dict:
                return {"type": "http.request", "body": raw, "more_body": False}
            request = Request(request.scope, receive)
        except Exception:
            pass

    response = await call_next(request)

    # For /state/ endpoints, capture the response body so we can show the board
    response_body_str = None
    if request.url.path.startswith("/state/"):
        try:
            chunks = []
            async for chunk in response.body_iterator:
                chunks.append(chunk)
            response_body_str = b"".join(chunks).decode("utf-8")
            # Rebuild the response since we consumed the iterator
            from fastapi.responses import Response as RawResponse
            response = RawResponse(
                content=response_body_str,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type
            )
        except Exception:
            pass

    ip = request.client.host if request.client else "unknown"
    log_body = response_body_str if response_body_str else body_str
    add_log(request.method, request.url.path, response.status_code, ip, log_body)
    return response

@app.middleware("http")
async def check_key(request: Request, call_next):
    path = request.url.path
    if request.method == "OPTIONS":
        return await call_next(request)
    if path.startswith("/static") or path in EXEMPT_PATHS:
        return await call_next(request)
    if request.headers.get("X-KEY") != SECRET:
        return JSONResponse(status_code=403, content={"detail": "Forbidden"})
    return await call_next(request)

@app.middleware("http")
async def no_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)