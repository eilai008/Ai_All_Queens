let selectedCell = null;
let gameId = null;
let aiThinking = false;
let selectLock = false;

function getModelIndex() {
    return parseInt(document.getElementById("modelSelect").value);
}
function getDifficulty() {
    return parseInt(document.getElementById("difficultySelect").value);
}

function setAiThinking(thinking) {
    aiThinking = thinking;
    const indicator = document.getElementById("thinkingIndicator");
    if (indicator) indicator.textContent = thinking ? "AI is thinking..." : "";
    document.querySelectorAll("button, select").forEach(el => {
        if (el.classList.contains("rules-exempt")) return;
        el.style.opacity = thinking ? "0.45" : "";
    });
    const board = document.getElementById("board");
    if (board) board.style.opacity = thinking ? "0.7" : "";
}

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("restartBtn").addEventListener("click", () => {
        if (!aiThinking) restartGame();
    });
    document.getElementById("rulesBtn").addEventListener("click", () => {
        document.getElementById("rulesModal").classList.add("open");
    });
    document.getElementById("rulesCloseBtn").addEventListener("click", () => {
        document.getElementById("rulesModal").classList.remove("open");
    });
    document.getElementById("devSignBtn").addEventListener("click", () => {
        document.getElementById("devsign").classList.add("open");
    });
    document.getElementById("dev").addEventListener("click", () => {
        document.getElementById("devsign").classList.remove("open");
    });
    document.getElementById("sign").addEventListener("click", () => {
        const username = document.getElementById("user").value
        const password = document.getElementById("pass").value
        sign(username, password);
    });
     document.getElementById("refreshBtn").addEventListener("click", () => {
        refreshStats();
    });
    document.getElementById("modelSelect").addEventListener("change", () => {
        if (!aiThinking) loadStats();
    });
    document.getElementById("board").addEventListener("click", (e) => {
        if (aiThinking) return;
        const cell = e.target.closest(".cell");
        if (!cell) return;
        selectCell(parseInt(cell.dataset.row), parseInt(cell.dataset.col));
    });
    loadStats();
    initGame();
});
async  function sign(username, password) {
    try {

        const res = await fetch("/sign", {
            method: "POST",
            headers: { "Content-Type": "application/json"},
            body: JSON.stringify({ username, password })
        });
        const data = await res.json();
        if(data.ok){
            window.location.href = "/admin"
        }
        else {
            alert("Wrong credentials")
        }
    } catch (e) {
        alert("Failed to sign. Please refresh.");
    }
}
async function refreshStats() {
    await loadStats();
    alert("Stats refreshed!");
}
async function initGame() {
    try {
        const res = await fetch("/new_game", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" }
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            alert("Failed to create game: " + (err.detail || res.status));
            return;
        }
        const data = await res.json();
        gameId = data.game_id;
        await loadBoard();
    } catch (e) {
        alert("Failed to create game. Please refresh.");
    }
}

async function loadBoard() {
    if (!gameId) return;
    try {
        const res = await fetch(`/state/${gameId}`, {
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" }
        });
        const data = await res.json();
        const boardDiv = document.getElementById("board");
        boardDiv.innerHTML = "";
        document.getElementById("turnIndicator").innerText =
            `Turn: ${data.turn === 1 ? "AI (White)" : "Player (Black)"}`;
        data.board.forEach((row, r) => {
            row.forEach((cell, c) => {
                const div = document.createElement("div");
                div.className = "cell";
                div.dataset.row = r;
                div.dataset.col = c;
                div.textContent = cell === 1 ? "⚪" : cell === 2 ? "⚫" : "";
                boardDiv.appendChild(div);
            });
        });
        if (data.turn === 1 && data.winner === 0) {
            setTimeout(() => aiMove(), 100);
        }
    } catch (e) {
        console.error("loadBoard:", e);
    }
}

async function selectCell(row, col) {
    if (aiThinking || selectLock) return;
    selectLock = true;
    try {
        const res = await fetch(`/state/${gameId}`, {
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" }
        });
        const state = await res.json();
        if (state.turn !== 2 || state.winner !== 0) return;
        const val = state.board[row][col];
        if (selectedCell) {
            if (val === 0) {
                const from = selectedCell;
                selectedCell = null;
                removeHighlights();
                await makeMove(from.row, from.col, row, col);
            } else if (val === 2) {
                removeHighlights();
                await showLegalMoves(row, col);
            } else {
                selectedCell = null;
                removeHighlights();
            }
        } else {
            if (val !== 2) return;
            await showLegalMoves(row, col);
        }
    } catch (e) {
        console.error("selectCell:", e);
    } finally {
        selectLock = false;
    }
}

async function showLegalMoves(row, col) {
    const res = await fetch(`/legal_moves/${gameId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" },
        body: JSON.stringify({ row, col })
    });
    const data = await res.json();
    if (!data.moves.length) { selectedCell = null; return; }
    selectedCell = { row, col };
    highlightMoves(data.moves);
}

function highlightMoves(moves) {
    moves.forEach(([r, c]) => {
        const cell = document.querySelector(`.cell[data-row='${r}'][data-col='${c}']`);
        if (cell) cell.style.backgroundColor = "lightgreen";
    });
}
function removeHighlights() {
    document.querySelectorAll(".cell").forEach(c => c.style.backgroundColor = "");
}

async function makeMove(fr, fc, tr, tc) {
    try {
        const res = await fetch(`/move/${gameId}`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" },
            body: JSON.stringify({ from_row: fr, from_col: fc, to_row: tr, to_col: tc })
        });
        if (res.status === 400) { alert("Illegal move!"); return; }
        if (!res.ok) { alert("Move failed. Try again."); return; }
        await loadBoard();
        await checkWinner();
    } catch (e) {
        alert("Move failed. Try again.");
    }
}

async function aiMove() {
    setAiThinking(true);
    try {
        const res = await fetch(`/ai_move/${gameId}`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" },
            body: JSON.stringify({
                strategy: "smart",
                model_index: getModelIndex(),
                difficulty: getDifficulty()
            })
        });
        if (!res.ok) return;
        await loadBoard();
        await checkWinner();
    } catch (e) {
        console.error("aiMove:", e);
    } finally {
        setAiThinking(false);
    }
}

async function checkWinner() {
    try {
        const res = await fetch(`/state/${gameId}`, {
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" }
        });
        const data = await res.json();
        if (data.winner !== 0) {
            await loadStats();
            alert(data.winner === 1 ? "AI (White) wins!" :
                  data.winner === 2 ? "Player (Black) wins!" : "It's a draw!");
        }
    } catch (e) {
        console.error("checkWinner:", e);
    }
}

async function restartGame() {
    if (aiThinking) return;
    try {
        const res = await fetch(`/restart/${gameId}`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-KEY": "my-secret-key" }
        });
        if (!res.ok) { alert("Failed to restart. Please refresh."); return; }
        selectedCell = null;
        removeHighlights();
        await loadBoard();
    } catch (e) {
        alert("Failed to restart. Please refresh.");
    }
}

async function loadStats() {
    try {
        const res = await fetch(window.location.origin + "/stats");
        if (!res.ok) return;
        renderStats(await res.json());
    } catch (e) {
        const tbody = document.getElementById("statsBody");
        if (tbody) tbody.innerHTML =
            '<tr><td colspan="5" style="color:#a33;padding:8px;">Could not load stats</td></tr>';
    }
}

function renderStats(stats) {
    const activeModel = getModelIndex();
    const tbody = document.getElementById("statsBody");
    if (!tbody) return;
    const names = ["Model 1", "Model 2", "Model 3", "Model 4", "Model 5"];
    tbody.innerHTML = "";
    for (let i = 0; i < 5; i++) {
        const d = stats[String(i)] || { wins: 0, losses: 0, draws: 0 };
        const total = d.wins + d.losses + (d.draws || 0);
        const pct = total === 0 ? "—" : Math.round((d.wins / total) * 100) + "%";
        const tr = document.createElement("tr");
        if (i === activeModel) tr.classList.add("active-model");
        tr.innerHTML = `
            <td>${names[i]}${i === activeModel ? " ◀" : ""}</td>
            <td class="win-cell">${d.wins}</td>
            <td class="loss-cell">${d.losses}</td>
            <td class="draw-cell">${d.draws || 0}</td>
            <td>${pct}</td>`;
        tbody.appendChild(tr);
    }
}