import tensorflow as tf
from keras.optimizers import Adam
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import mixed_precision


@tf.keras.utils.register_keras_serializable()
def weighted_mse(y_true, y_pred):
    # weights = tf.where(y_true > 0, 0.3, 1.0)
    weights = tf.where(y_true == 0, 0.4, 1.0)
    weights = tf.cast(weights, y_true.dtype)  # cast to float16 if using mixed precision
    loss = weights * tf.square(y_true - y_pred)
    return tf.reduce_mean(loss)


# -------------------------------
# Mixed precision
# -------------------------------
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# -------------------------------
# GPU memory growth
# -------------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

print("Devices available:", tf.config.list_physical_devices())

# -------------------------------
# Parameters
# -------------------------------
LR = 0.005
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
BATCH_SIZE = 65536
EPOCHS = 12
MODEL_NAME = "model5"

# Load datasets (memory-mapped)
X = np.load("X_n.npy", mmap_mode='r')
Y = np.load("Y.npy", mmap_mode='r')
N = X.shape[0]


# -------------------------------
# Generators
# -------------------------------
def data_generator(x_file, y_file, indices, batch_size):
    x_memmap = np.load(x_file, mmap_mode='r')
    y_memmap = np.load(y_file, mmap_mode='r')

    while True:
        np.random.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            end = start + batch_size
            batch_idx = indices[start:end]

            x_batch = x_memmap[batch_idx].astype(np.float32)
            y_batch = y_memmap[batch_idx].astype(np.float32)

            # Replace 2 -> -1
            x_batch[x_batch == 2] = -1

            # Reshape per batch for Conv2D
            if x_batch.ndim == 3:  # (batch, 5, 5)
                x_batch = np.expand_dims(x_batch, -1)  # (batch, 5, 5, 1)

            yield x_batch, y_batch


# -------------------------------
# Save description
# -------------------------------
def save_description(model, train_steps, val_steps):
    output_file = f"des_{MODEL_NAME}.txt"
    lines = []

    def section(title):
        lines.append("\n" + "-" * 40)
        lines.append(f"  {title}")
        lines.append("-" * 40)

    section("MODEL OVERVIEW")
    lines.append(f"Name         : {MODEL_NAME}")
    lines.append(f"Type         : {model.__class__.__name__}")
    lines.append(f"Total params : {model.count_params():,}")
    try:
        lines.append(f"Input shape  : {model.input_shape}")
        lines.append(f"Output shape : {model.output_shape}")
    except Exception:
        lines.append("Input/Output : (dynamic)")

    section("TRAINING SETTINGS")
    lines.append(f"Optimizer    : Adam")
    lines.append(f"Learning rate: {LR}")
    lines.append(f"Loss         : weighted_mse  (weight 0.2 for y==0, 1.0 otherwise)")
    lines.append(f"Epochs       : {EPOCHS}")
    lines.append(f"Batch size   : {BATCH_SIZE:,}")
    lines.append(f"Steps/epoch  : {train_steps}")
    lines.append(f"Val steps    : {val_steps}")
    lines.append(f"TRAIN_RATIO  : {TRAIN_RATIO}")
    lines.append(f"VAL_RATIO    : {VAL_RATIO}")
    lines.append(f"TEST_RATIO   : {TEST_RATIO}")
    lines.append(f"Dataset size : {N:,}")
    lines.append(f"Precision    : mixed_float16")
    lines.append(f"Metrics      : loss, mse")

    section("LAYERS")
    for i, layer in enumerate(model.layers):
        cfg = {}
        try:
            cfg = layer.get_config()
        except Exception:
            pass

        info = f"[{i:02d}] {layer.__class__.__name__:<20} | params: {layer.count_params():>8,}"
        details = []
        for key in ["units", "filters", "kernel_size", "pool_size", "rate",
                    "axis", "target_shape", "activation", "return_sequences", "padding"]:
            if key in cfg:
                details.append(f"{key}={cfg[key]}")
        if details:
            info += f" | {', '.join(details)}"
        try:
            info += f" | out={layer.output_shape}"
        except Exception:
            pass
        lines.append(info)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Description saved to: {output_file}")


def train():
    # Split indices
    indices = np.arange(N)
    np.random.shuffle(indices)

    train_end = int(TRAIN_RATIO * N)
    val_end = int((TRAIN_RATIO + VAL_RATIO) * N)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    # -------------------------------
    # tf.data datasets
    # -------------------------------
    train_ds = tf.data.Dataset.from_generator(
        lambda: data_generator("X_n.npy", "Y.npy", train_indices, BATCH_SIZE),
        output_signature=(
            tf.TensorSpec(shape=(None, *X.shape[1:], 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_generator(
        lambda: data_generator("X_n.npy", "Y.npy", val_indices, BATCH_SIZE),
        output_signature=(
            tf.TensorSpec(shape=(None, *X.shape[1:], 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_generator(
        lambda: data_generator("X_n.npy", "Y.npy", test_indices, BATCH_SIZE),
        output_signature=(
            tf.TensorSpec(shape=(None, *X.shape[1:], 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.float32)
        )
    ).prefetch(tf.data.AUTOTUNE)

    # -------------------------------
    # Build the model
    # -------------------------------
    input_shape = (*X.shape[1:], 1) if X.ndim == 3 else X.shape[1:]

    model = models.Sequential([
        layers.Conv2D(64, (4, 4), activation='relu', input_shape=input_shape, padding='same'),
        layers.Flatten(),
        layers.Dense(64, activation='tanh'),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='sigmoid'),
        layers.Dense(8, activation='sigmoid'),
        layers.Dense(1, activation='tanh')
    ])
    """
    model = models.Sequential([
        layers.Conv2D(32, (3,3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('tanh'),

        layers.Conv2D(64, (3,3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('tanh'),

        layers.Flatten(),
        layers.Dense(64),
        layers.BatchNormalization(),
        layers.Activation('tanh'),

        layers.Dense(16),
        layers.BatchNormalization(),
        layers.Activation('tanh'),

        layers.Dense(8, activation='tanh'),
        layers.Dense(1, activation='tanh')
    ])
    """

    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss=weighted_mse,
        #loss='mse',
        metrics=['mse']
    )

    train_steps = len(train_indices) // BATCH_SIZE
    val_steps = len(val_indices) // BATCH_SIZE

    # -------------------------------
    # Train
    # -------------------------------
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        steps_per_epoch=train_steps,
        validation_steps=val_steps
    )

    # -------------------------------
    # Evaluate and plot
    # -------------------------------
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(1, len(loss) + 1)

    plt.figure()
    plt.plot(epochs_range, loss)
    plt.plot(epochs_range, val_loss)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training vs Validation Loss")
    plt.legend(["Train", "Validation"])
    plt.savefig(f"{MODEL_NAME}_loss.png", dpi=150, bbox_inches='tight')
    plt.show()

    # -------------------------------
    # Save model + description
    # -------------------------------
    model.save(MODEL_NAME)
    save_description(model, train_steps, val_steps)

    # -------------------------------
    # Evaluate on test set
    # -------------------------------
    test_steps = len(test_indices) // BATCH_SIZE
    test_loss, test_mse = model.evaluate(test_ds, steps=test_steps)
    print(f"Test MSE: {test_mse}")


if __name__ == "__main__":
    train()