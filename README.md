# All-Queens AI — 5×5 Board Game with Neural Network Player

A 5×5 strategic board game where the goal is to form a line of 4 pieces. Includes a neural network AI trained via self-play, a Pygame GUI, and a full data pipeline.

---

## Project Structure

| File | Description |
|---|---|
| `aiplay.py` | Pygame GUI — play against the AI |
| `ai.py` | Train the neural network model |
| `ggnotuo.py` | Self-play game engine — generates training data into SQLite |
| `decompress.py` | Exports SQLite DB → numpy arrays (X.npy, Y.npy) |
| `gg.py` | Converts board values (2 → -1) in X.npy |
| `chang.py` | Multi-threaded version of gg.py for large datasets |
| `inspet.py` | Prints database statistics and score distribution summary |
| `inser.py` | Plots score distribution histogram from the DB |
| `create_json.py` | Exports SQLite DB to JSON |
| `des.py` | Prints a detailed description of a saved Keras model |
| `con.py` | Converts a SavedModel to a clean inference-only model |
| `ff.py` | Utility script |
| `website.py` | Web interface (Flask) |
| `ai_vs_ai.py` | Run AI vs AI matches |

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/youruser/your-repo.git
cd your-repo
```

### 2. Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## How to Use

### Play against the AI
```bash
python aiplay.py
```
- Click a piece to select it, then click a highlighted square to move
- Toggle AI strategy (random / smart) with the button
- Press Restart to start a new game

> Requires a trained model saved as `model2` in the project directory.

---

### Generate Training Data
```bash
python ggnotuo.py
```
Runs self-play games and stores board states + scores into `data.db`.

---

### Train the Neural Network
```bash
# Step 1: Export DB to numpy arrays
python decompress.py

# Step 2: Convert board values
python gg.py

# Step 3: Train the model
python ai.py
```
The trained model is saved as `model5` (configurable via `MODEL_NAME` in `ai.py`).

---

### Inspect the Database
```bash
python inspet.py          # print statistics
python inser.py           # plot score distribution histogram
```

---

## Game Rules

- Played on a 5×5 board
- Each player has pieces that move like queens in chess (any number of squares in 8 directions)
- **First player to align 4 pieces in a row (horizontal, vertical, or diagonal) wins**
- Black moves first

---

## Model

The neural network takes a 5×5 board state as input and outputs a score in `[-1, +1]`:
- `+1` = strong advantage for Black
- `-1` = strong advantage for White

Architecture: `Conv2D → Flatten → Dense layers → tanh output`  
Training uses a custom weighted MSE loss that penalises neutral positions less.

---

## Requirements

- Python 3.9+
- See `requirements.txt`
