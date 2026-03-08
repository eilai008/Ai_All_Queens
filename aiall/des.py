import tensorflow as tf
import json
import os

# ── Set your model path here ─────────────────────────────────────
MODEL_PATH = "modle6"
# ─────────────────────────────────────────────────────────────────

@tf.keras.utils.register_keras_serializable()
def weighted_mse(y_true, y_pred):
    weights = tf.where(y_true == 0, 0.2, 1.0)
    weights = tf.cast(weights, y_true.dtype)
    loss = weights * tf.square(y_true - y_pred)
    return tf.reduce_mean(loss)

CUSTOM_OBJECTS = {"weighted_mse": weighted_mse}


def describe_model():
    output_file = f"des_{MODEL_PATH}.txt"

    print(f"Loading model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, custom_objects=CUSTOM_OBJECTS)
    print("Loaded.\n")

    lines = []

    def section(title):
        lines.append("\n" + "-" * 40)
        lines.append(f"  {title}")
        lines.append("-" * 40)

    # Overview
    section("MODEL OVERVIEW")
    lines.append(f"Name         : {MODEL_PATH}")
    lines.append(f"Type         : {model.__class__.__name__}")
    lines.append(f"Total params : {model.count_params():,}")
    try:
        lines.append(f"Input shape  : {model.input_shape}")
        lines.append(f"Output shape : {model.output_shape}")
    except Exception:
        lines.append("Input/Output : (dynamic)")

    # Training settings
    section("TRAINING SETTINGS")
    if model.optimizer:
        opt_cfg = model.optimizer.get_config()
        lines.append(f"Optimizer    : {model.optimizer.__class__.__name__}")
        lines.append(f"Learning rate: {opt_cfg.get('learning_rate', 'N/A')}")
    else:
        lines.append("Optimizer    : Not saved with model")

    try:
        loss_name = model.loss if isinstance(model.loss, str) else getattr(model.loss, '__name__', str(model.loss))
        lines.append(f"Loss         : {loss_name}  (weight 0.2 for y==0, 1.0 otherwise)")
    except Exception:
        lines.append("Loss         : Not available")

    lines.append("Epochs       : Not stored in model file (set at fit() time)")
    lines.append("Batch size   : Not stored in model file (set at fit() time)")
    lines.append("Steps/epoch  : Not stored in model file (set at fit() time)")

    try:
        metrics = [m.name for m in model.metrics]
        lines.append(f"Metrics      : {', '.join(metrics) if metrics else 'None'}")
    except Exception:
        pass

    # Layers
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

    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"Error: '{MODEL_PATH}' not found. Update MODEL_PATH in the script.")
    else:
        describe_model()