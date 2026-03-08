#!/usr/bin/env python3
"""
Pygame GUI for the 5x5 All-Queens game that uses the SQLite knowledge DB.

Features:
- Load scores from SQLite DB (DATA_DB).
- Toggle AI strategy between "random" and "smart".
- Toggle which side the human plays (Black or White).
- Click a piece to select, then click a legal destination to move.
- AI plays automatically on its turn.

Change: AI selection for both "random" and "smart" now follows this priority:
  1) If any winning move exists for the AI, play one.
  2) Else if the opponent currently has an immediate winning move, play a move
     that removes those immediate opponent winning moves (i.e. blocks).
     We simulate each candidate move and pick any that leave the opponent with
     no immediate winning moves. If none fully block, pick moves that minimize
     the number of opponent immediate winning moves after the candidate.
  3) Else:
     - "random": pick a random legal move
     - "smart": pick a move based on the knowledge DB (score lookup)
"""

import pygame
import sqlite3
from functools import lru_cache
import os
import sys
import random
from typing import List, Tuple, Optional, Callable
from collections import defaultdict

# Configuration
DATA_DB = "data.db"
BOARD_SIZE = 5
FPS = 30
CACHE_SIZE = 4096

# --- Symmetry helpers (same canonicalization as worker script) ---
def board_to_str(board: List[List[int]]) -> str:
    return "".join(str(v) for row in board for v in row)

def rotate90(board: List[List[int]]) -> List[List[int]]:
    return [list(row) for row in zip(*board[::-1])]

def reflect_horizontal(board: List[List[int]]) -> List[List[int]]:
    return [row[::-1] for row in board]

def canonicalize_board_matrix(board: List[List[int]]) -> str:
    variants = []
    cur = [row[:] for row in board]
    for i in range(4):
        variants.append(board_to_str(cur))
        cur = rotate90(cur)
    cur_ref = reflect_horizontal(board)
    for i in range(4):
        variants.append(board_to_str(cur_ref))
        cur_ref = rotate90(cur_ref)
    return min(variants)

# --- Small helpers to operate on arbitrary board copies ---
DIRS = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
WIN_DIRS = [(0,1),(1,0),(1,1),(-1,1)]

def in_bounds(r: int, c: int, boardsize: int = BOARD_SIZE) -> bool:
    return 0 <= r < boardsize and 0 <= c < boardsize

def legal_moves_on_board(board: List[List[int]], r: int, c: int, boardsize: int = BOARD_SIZE) -> List[Tuple[int,int]]:
    color = board[r][c]
    if color not in (1,2):
        return []
    moves = []
    for dr, dc in DIRS:
        step = 1
        while True:
            nr, nc = r + dr*step, c + dc*step
            if not in_bounds(nr, nc, boardsize):
                break
            if board[nr][nc] == 0:
                moves.append((nr, nc))
                step += 1
            else:
                break
    return moves

def has_line_of_four_on_board(board: List[List[int]], color: int, boardsize: int = BOARD_SIZE) -> bool:
    L = 4
    for r in range(boardsize):
        for c in range(boardsize):
            if board[r][c] != color:
                continue
            for dr, dc in WIN_DIRS:
                ok = True
                for k in range(1, L):
                    nr, nc = r + dr*k, c + dc*k
                    if not in_bounds(nr, nc, boardsize) or board[nr][nc] != color:
                        ok = False
                        break
                if ok:
                    return True
    return False

def move_wins_on_board(board: List[List[int]], from_rc: Tuple[int,int], to_rc: Tuple[int,int], color: int, boardsize: int = BOARD_SIZE) -> bool:
    # apply the move and check for line of four
    br = [row[:] for row in board]
    fr, fc = from_rc; tr, tc = to_rc
    br[tr][tc] = br[fr][fc]
    br[fr][fc] = 0
    return has_line_of_four_on_board(br, color, boardsize)

def opponent_has_immediate_win(board: List[List[int]], opponent_color: int, boardsize: int = BOARD_SIZE) -> bool:
    # iterate opponent pieces and their legal moves on this board to see if any wins now
    for r in range(boardsize):
        for c in range(boardsize):
            if board[r][c] != opponent_color:
                continue
            for nr, nc in legal_moves_on_board(board, r, c, boardsize):
                if move_wins_on_board(board, (r,c), (nr,nc), opponent_color, boardsize):
                    return True
    return False

def opponent_winning_moves(board: List[List[int]], opponent_color: int, boardsize: int = BOARD_SIZE) -> List[Tuple[Tuple[int,int],Tuple[int,int]]]:
    wins = []
    for r in range(boardsize):
        for c in range(boardsize):
            if board[r][c] != opponent_color:
                continue
            for nr, nc in legal_moves_on_board(board, r, c, boardsize):
                if move_wins_on_board(board, (r,c), (nr,nc), opponent_color, boardsize):
                    wins.append(((r,c),(nr,nc)))
    return wins

# --- SQLite knowledge lookup with LRU cache ---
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
            if row is None:
                return 0.0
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

# --- Game logic (no DB writes, just move rules and win check) ---
class GameState:
    def __init__(self, boardsize=BOARD_SIZE):
        self.boardsize = boardsize
        self.reset()

    def reset(self):
        self.board = [[0 for _ in range(self.boardsize)] for _ in range(self.boardsize)]
        for i in range(self.boardsize):
            self.board[0][i] = i % 2 + 1
            self.board[self.boardsize - 1][i] = (i + 1) % 2 + 1
        self.board[2][0] = 2
        self.board[2][self.boardsize - 1] = 1
        self._rebuild_positions()
        self.turn = 1  # 1 black, 2 white

    def _rebuild_positions(self):
        self.blackpos = [[r,c] for r in range(self.boardsize) for c in range(self.boardsize) if self.board[r][c]==1]
        self.whitepos = [[r,c] for r in range(self.boardsize) for c in range(self.boardsize) if self.board[r][c]==2]
        self.emptypos = [[r,c] for r in range(self.boardsize) for c in range(self.boardsize) if self.board[r][c]==0]

    def _in_bounds(self, r,c): return 0 <= r < self.boardsize and 0 <= c < self.boardsize

    def legal_moves_for(self, r:int, c:int) -> List[Tuple[int,int]]:
        color = self.board[r][c]
        if color not in (1,2): return []
        moves=[]
        for dr,dc in DIRS:
            step=1
            while True:
                nr, nc = r+dr*step, c+dc*step
                if not self._in_bounds(nr,nc): break
                if self.board[nr][nc]==0:
                    moves.append((nr,nc)); step += 1
                else: break
        return moves

    def apply_move(self, from_rc: Tuple[int,int], to_rc: Tuple[int,int]):
        fr,fc = from_rc; tr,tc = to_rc
        color = self.board[fr][fc]
        self.board[tr][tc] = color
        self.board[fr][fc] = 0
        self._rebuild_positions()
        self.turn = 2 if self.turn==1 else 1

    def tos_canonical(self) -> str:
        return canonicalize_board_matrix(self.board)

    def has_line_of_four(self, color:int) -> bool:
        return has_line_of_four_on_board(self.board, color, self.boardsize)

    def winner_signed(self) -> int:
        if self.has_line_of_four(1): return 1
        if self.has_line_of_four(2): return -1
        return 0

# --- AI move selection ---
def ai_select_move(state: GameState, color:int, strategy:str, lookup:Callable[[str], float]) -> Optional[Tuple[Tuple[int,int],Tuple[int,int]]]:
    """
    AI behavior (for both 'random' and 'smart'):
     1) If any winning move exists for `color`, play one (random among winning moves).
     2) Else, simulate each candidate move and keep those that leave the opponent with
        no immediate winning moves. Pick randomly among those (full blockers).
        If none fully block, pick moves that minimize the number of opponent immediate
        winning moves after the candidate (partial blockers), random among tied.
     3) Else:
        - random strategy: pick a random legal move
        - smart strategy: pick best move by lookup (as before)
    """
    boardsize = state.boardsize
    # gather current legal moves for `color`
    moves = []
    pos_list = state.blackpos if color==1 else state.whitepos
    for r,c in pos_list:
        for nr,nc in state.legal_moves_for(r,c):
            moves.append(((r,c),(nr,nc)))
    if not moves:
        return None

    # 1) winning moves for AI
    winning_moves = []
    for fm, to in moves:
        if move_wins_on_board(state.board, fm, to, color, boardsize):
            winning_moves.append((fm,to))
    if winning_moves:
        return random.choice(winning_moves)

    # 2) blocking by simulating each candidate move and checking opponent immediate wins on the resulting board
    opponent = 1 if color==2 else 2
    full_blockers = []
    partial_candidates = []  # (move, remaining_count)
    best_partial_count = None

    for fm, to in moves:
        # simulate our candidate move
        br = [row[:] for row in state.board]
        fr, fc = fm; tr, tc = to
        br[tr][tc] = br[fr][fc]; br[fr][fc] = 0

        # count opponent immediate winning moves on simulated board
        opp_wins_after = opponent_winning_moves(br, opponent, boardsize)
        remaining = len(opp_wins_after)
        if remaining == 0:
            full_blockers.append((fm,to))
        else:
            if best_partial_count is None or remaining < best_partial_count:
                best_partial_count = remaining
                partial_candidates = [((fm,to), remaining)]
            elif remaining == best_partial_count:
                partial_candidates.append(((fm,to), remaining))

    if full_blockers:
        return random.choice(full_blockers)

    if partial_candidates:
        # pick any move that minimizes remaining opponent wins
        return random.choice([m for (m,_) in partial_candidates])

    # 3) fallback
    if strategy == "random":
        return random.choice(moves)
    else:
        # smart: evaluate using lookup
        best_score = None
        best_moves = []
        for fm, to in moves:
            br = [row[:] for row in state.board]
            fr, fc = fm; tr, tc = to
            br[tr][tc] = br[fr][fc]; br[fr][fc] = 0
            key = canonicalize_board_matrix(br)
            score = lookup(key) if callable(lookup) else 0.0
            if color == 1:
                if best_score is None or score > best_score:
                    best_score, best_moves = score, [(fm,to)]
                elif score == best_score:
                    best_moves.append((fm,to))
            else:
                if best_score is None or score < best_score:
                    best_score, best_moves = score, [(fm,to)]
                elif score == best_score:
                    best_moves.append((fm,to))
        return random.choice(best_moves) if best_moves else random.choice(moves)

# --- Pygame GUI ---
CELL = 90
MARGIN = 4
WIDTH = CELL * BOARD_SIZE + MARGIN*2
HEIGHT = CELL * BOARD_SIZE + 140

WHITE_BG = (240,240,240)
BOARD_COLOR = (50,120,50)
GRID_COLOR = (30,30,30)
HIGHLIGHT = (255,200,0)
BLACK_COLOR = (10,10,10)
WHITE_COLOR = (220,220,220)
TEXT_COLOR = (10,10,10)
BUTTON_COLOR = (200,200,200)
BUTTON_HOVER = (170,170,170)

def draw_button(screen, rect, text, font, hover=False):
    color = BUTTON_HOVER if hover else BUTTON_COLOR
    pygame.draw.rect(screen, color, rect, border_radius=6)
    pygame.draw.rect(screen, GRID_COLOR, rect, width=2, border_radius=6)
    txt = font.render(text, True, TEXT_COLOR)
    txtr = txt.get_rect(center=rect.center)
    screen.blit(txt, txtr)

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    bigfont = pygame.font.SysFont(None, 32)

    # Knowledge lookup
    lookup = make_knowledge_lookup(DATA_DB, CACHE_SIZE)

    state = GameState()
    selected = None
    legal_dests = []
    human_side = 2  # human plays white by default (2)
    ai_strategy = "smart"  # "random" or "smart"
    ai_enabled = True

    # Buttons (rects)
    btn_toggle_ai = pygame.Rect(MARGIN, CELL*BOARD_SIZE + 30, 180, 36)
    btn_toggle_side = pygame.Rect(MARGIN+200, CELL*BOARD_SIZE + 30, 200, 36)
    btn_restart = pygame.Rect(MARGIN+150, CELL*BOARD_SIZE + 80, 80, 36)

    running = True
    ai_thinking = False
    ai_delay = 0.25  # seconds delay to see AI move
    ai_timer = 0.0

    while running:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running=False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx,my = event.pos
                # check buttons
                if btn_toggle_ai.collidepoint((mx,my)):
                    ai_strategy = "random" if ai_strategy=="smart" else "smart"
                elif btn_toggle_side.collidepoint((mx,my)):
                    human_side = 1 if human_side==2 else 2
                elif btn_restart.collidepoint((mx,my)):
                    state.reset(); selected=None; legal_dests=[]
                else:
                    # click on board?
                    bx = (mx - MARGIN) // CELL
                    by = (my - MARGIN) // CELL
                    if 0 <= bx < BOARD_SIZE and 0 <= by < BOARD_SIZE:
                        r,c = by,bx
                        if selected is None:
                            # select a piece owned by human if it's their turn
                            if state.board[r][c] != 0 and state.board[r][c] == human_side and ((state.turn==1 and human_side==1) or (state.turn==2 and human_side==2)):
                                selected = (r,c)
                                legal_dests = state.legal_moves_for(r,c)
                        else:
                            # if clicked a legal dest, move
                            if (r,c) in legal_dests:
                                state.apply_move(selected, (r,c))
                                selected=None; legal_dests=[]
                            else:
                                # select another piece if it's player's own
                                if state.board[r][c] != 0 and state.board[r][c] == human_side and state.board[r][c] == ((1 if state.turn==1 else 2)):
                                    selected=(r,c); legal_dests=state.legal_moves_for(r,c)
                                else:
                                    selected=None; legal_dests=[]

        # If it's AI's turn and AI enabled and human not to move, let AI pick move
        if (state.turn != human_side) and ai_enabled:
            # do AI with small delay so user can see turns
            ai_timer += dt
            if ai_timer >= ai_delay:
                ai_timer = 0.0
                fmto = ai_select_move(state, state.turn, ai_strategy, lookup)
                if fmto is not None:
                    state.apply_move(fmto[0], fmto[1])
                else:
                    # no moves: opponent wins (handled by winner_signed below)
                    pass

        # draw
        screen.fill(WHITE_BG)
        board_rect = pygame.Rect(MARGIN, MARGIN, CELL*BOARD_SIZE, CELL*BOARD_SIZE)
        pygame.draw.rect(screen, BOARD_COLOR, board_rect)
        # grid
        for i in range(BOARD_SIZE+1):
            x = MARGIN + i*CELL
            y0 = MARGIN; y1 = MARGIN + CELL*BOARD_SIZE
            pygame.draw.line(screen, GRID_COLOR, (x,y0), (x,y1), 2)
            y = MARGIN + i*CELL
            x0 = MARGIN; x1 = MARGIN + CELL*BOARD_SIZE
            pygame.draw.line(screen, GRID_COLOR, (x0,y), (x1,y), 2)

        # highlight selected
        if selected is not None:
            sr,sc = selected
            srect = pygame.Rect(MARGIN+sc*CELL, MARGIN+sr*CELL, CELL, CELL)
            pygame.draw.rect(screen, HIGHLIGHT, srect, width=4)

        # highlight legal dests
        for (r,c) in legal_dests:
            crect = pygame.Rect(MARGIN+c*CELL+10, MARGIN+r*CELL+10, CELL-20, CELL-20)
            pygame.draw.rect(screen, (255,255,200), crect)
        # draw pieces
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                v = state.board[r][c]
                cx = MARGIN + c*CELL + CELL//2
                cy = MARGIN + r*CELL + CELL//2
                if v == 1:
                    pygame.draw.circle(screen, BLACK_COLOR, (cx,cy), CELL//2 - 12)
                elif v == 2:
                    pygame.draw.circle(screen, WHITE_COLOR, (cx,cy), CELL//2 - 12)
                    pygame.draw.circle(screen, GRID_COLOR, (cx,cy), CELL//2 - 12, 2)

        # show status texts
        status_y = MARGIN + CELL*BOARD_SIZE + 6
        turn_text = "Black" if state.turn==1 else "White"
        txt = bigfont.render(f"Turn: {turn_text}", True, TEXT_COLOR)
        screen.blit(txt, (MARGIN, status_y))

        # draw buttons
        mouse_pos = pygame.mouse.get_pos()
        draw_button(screen, btn_toggle_ai, f"AI strategy: {ai_strategy}", font, btn_toggle_ai.collidepoint(mouse_pos))
        human_side_text = "Human: Black" if human_side==1 else "Human: White"
        draw_button(screen, btn_toggle_side, human_side_text, font, btn_toggle_side.collidepoint(mouse_pos))
        draw_button(screen, btn_restart, "Restart", font, btn_restart.collidepoint(mouse_pos))

        # winner check
        w = state.winner_signed()
        if w != 0:
            # draw overlay
            s = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            s.fill((0,0,0,140))
            screen.blit(s, (0,0))
            if w == 1:
                msg = "Black wins!"
            else:
                msg = "White wins!"
            txt = bigfont.render(msg, True, (255,255,255))
            screen.blit(txt, txt.get_rect(center=(WIDTH//2, HEIGHT//2 - 20)))
            sub = font.render("Press Restart to play again", True, (255,255,255))
            screen.blit(sub, sub.get_rect(center=(WIDTH//2, HEIGHT//2 + 16)))

        pygame.display.flip()

    # cleanup
    try:
        if hasattr(lookup, "close"):
            lookup.close()  # type: ignore
    except Exception:
        pass
    pygame.quit()
    sys.exit(0)

if __name__ == "__main__":
    main()