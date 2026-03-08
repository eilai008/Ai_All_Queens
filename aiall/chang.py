import numpy as np
from concurrent.futures import ThreadPoolExecutor
import os

# ---------- config ----------
INPUT_FILE = "X_Old.npy"
OUTPUT_FILE = "X_new.npy"
NUM_THREADS = os.cpu_count() or 8
# ----------------------------

def process_chunk(x, start, end):
    x[start:end][x[start:end] == 2] = -1

def main():
    print("Loading X.npy (memory-mapped)...")
    X = np.load(INPUT_FILE, mmap_mode="r")
    N = X.shape[0]
    print(f"Total samples: {N}")
    print(f"Using {NUM_THREADS} threads")

    X_new = np.memmap(
        OUTPUT_FILE,
        dtype=X.dtype,
        mode="w+",
        shape=X.shape
    )

    X_new[:] = X[:]

    chunk_size = N // NUM_THREADS + 1

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = []
        for i in range(NUM_THREADS):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, N)
            if start >= end:
                continue
            futures.append(executor.submit(process_chunk, X_new, start, end))
        for f in futures:
            f.result()

    X_new.flush()
    print("Conversion complete ✅")
    print(f"Saved as {OUTPUT_FILE}")

if __name__ == "__main__":
    main()