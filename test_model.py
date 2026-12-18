import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import numpy as np
import tensorflow as tf

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "brain_tumor_model.keras"
)

CONFIG_PATH = BASE_DIR / "model_config.json"

# Check model availability
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

# Load model configuration
with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

print("=" * 55)
print("BRAIN TUMOR MODEL VERIFICATION")
print("=" * 55)

print("TensorFlow Version:", tf.__version__)

print("Loading trained model...")

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

print("[SUCCESS] Model loaded successfully")

print("Input Shape:", model.input_shape)

print("Output Names:", model.output_names)

print("Classes:", config["class_names"])

# Create a dummy image for compatibility testing
image_size = config["image_size"]

dummy_image = np.zeros(
    (1, image_size, image_size, 3),
    dtype=np.float32
)

# Test model inference
binary_output, multiclass_output = model.predict(
    dummy_image,
    verbose=0
)

print("[SUCCESS] Model prediction working")

print("Binary Output Shape:", binary_output.shape)

print(
    "Multiclass Output Shape:",
    multiclass_output.shape
)

print(
    "Binary Testing Accuracy:",
    f"{config['binary_accuracy'] * 100:.2f}%"
)

print(
    "Multiclass Testing Accuracy:",
    f"{config['multiclass_accuracy'] * 100:.2f}%"
)

print("=" * 55)
print("MODEL IS READY FOR FLASK INTEGRATION")
print("=" * 55)