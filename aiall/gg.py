import numpy as np

# Load original numeric X.npy
X = np.load("X_Old.npy", mmap_mode='r')  # memory-map for large arrays

# Convert 2 → -1
X_new = np.array(X, dtype=np.int8)  # make a copy in memory
X_new[X_new == 2] = -1

# Save clean, numeric .npy (no pickle, fully compatible)
np.save("X_n.npy", X_new)

print("Saved X_new.npy successfully (numeric, not pickled).")