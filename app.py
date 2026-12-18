import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import base64
import threading
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path
from flask import (
    Flask,
    render_template,
    request,
    send_from_directory
)

app = Flask(__name__)

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

CONFIG_PATH = BASE_DIR / "model_config.json"

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg", "webp", "bmp"
}

# =====================================
# LOAD MODEL CONFIGURATION
# =====================================

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

IMG_SIZE = config["image_size"]
CLASS_NAMES = config["class_names"]
NO_TUMOR_INDEX = config["no_tumor_index"]

BINARY_THRESHOLD = config.get(
    "binary_threshold", 0.5
)

BINARY_ACCURACY = (
    config["binary_accuracy"] * 100
)

MULTICLASS_ACCURACY = (
    config["multiclass_accuracy"] * 100
)

DISPLAY_NAMES = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor"
}

DISEASE_INFORMATION = {
    "glioma": (
        "Gliomas are tumors that originate "
        "from glial cells in the brain."
    ),

    "meningioma": (
        "Meningiomas develop from the membranes "
        "surrounding the brain and spinal cord."
    ),

    "notumor": (
        "The model classified this image into "
        "the no-tumor category. This does not "
        "rule out a medical condition."
    ),

    "pituitary": (
        "Pituitary tumors develop in or near "
        "the pituitary gland."
    )
}

# =====================================
# LOAD TRAINED MODEL
# =====================================

MODEL_PATH = (
    MODEL_DIR / "brain_tumor_model.keras"
)

print("Loading Brain Tumor Model...")

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

prediction_lock = threading.Lock()

print("[SUCCESS] Model loaded successfully")
print("Input Shape:", model.input_shape)
print("Output Names:", model.output_names)
print("Classes:", CLASS_NAMES)

# =====================================
# IMAGE VALIDATION
# =====================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(
            ".", 1
        )[1].lower() in ALLOWED_EXTENSIONS
    )

# =====================================
# STEP 1: IMAGE PREPROCESSING
# =====================================

def preprocess_mri(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(
        gray,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    gaussian = cv2.GaussianBlur(
        resized,
        (3, 3),
        0
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gaussian)

    rgb = cv2.cvtColor(
        enhanced,
        cv2.COLOR_GRAY2RGB
    )

    input_image = np.expand_dims(
        rgb.astype(np.float32),
        axis=0
    )

    return input_image, resized, gaussian, enhanced

# =====================================
# IMAGE DISPLAY FUNCTION
# =====================================

def image_to_base64(image):

    success, encoded_image = cv2.imencode(
        ".png",
        image
    )

    if not success:
        raise ValueError("Image encoding failed")

    encoded_string = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return "data:image/png;base64," + encoded_string

# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        binary_accuracy=BINARY_ACCURACY,
        multiclass_accuracy=MULTICLASS_ACCURACY
    )

# =====================================
# PREDICTION ROUTE
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return render_template(
            "index.html",
            error="Please upload an MRI image.",
            binary_accuracy=BINARY_ACCURACY,
            multiclass_accuracy=MULTICLASS_ACCURACY
        ), 400

    file = request.files["image"]

    if not file.filename or not allowed_file(file.filename):

        return render_template(
            "index.html",
            error="Please select a valid image file.",
            binary_accuracy=BINARY_ACCURACY,
            multiclass_accuracy=MULTICLASS_ACCURACY
        ), 400

    try:

        file_bytes = np.frombuffer(
            file.read(),
            dtype=np.uint8
        )

        original = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if original is None:
            raise ValueError("Invalid image file")

        if original.shape[0] * original.shape[1] > 20000000:
            raise ValueError("Image dimensions are too large")

        input_image, resized, gaussian, enhanced = (
            preprocess_mri(original)
        )

        # STEP 2: FEATURE EXTRACTION
        # EfficientNetB3 extracts features internally.

        with prediction_lock:

            predictions = model.predict(
                input_image,
                verbose=0
            )

        if isinstance(predictions, dict):

            binary_output = predictions["binary_output"]

            multiclass_output = predictions[
                "multiclass_output"
            ]

        else:

            outputs = dict(
                zip(model.output_names, predictions)
            )

            binary_output = outputs["binary_output"]

            multiclass_output = outputs[
                "multiclass_output"
            ]

        # STEP 3: BINARY CLASSIFICATION

        tumor_probability = float(
            binary_output[0][0]
        )

        binary_has_tumor = (
            tumor_probability >= BINARY_THRESHOLD
        )

        binary_result = (
            "Tumor Detected"
            if binary_has_tumor
            else "No Tumor Detected"
        )

        # STEP 4: MULTICLASS CLASSIFICATION

        probabilities = multiclass_output[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index] * 100
        )

        multiclass_has_tumor = (
            predicted_index != NO_TUMOR_INDEX
        )

        disagreement = (
            binary_has_tumor != multiclass_has_tumor
        )

        class_probabilities = []

        for index, class_name in enumerate(CLASS_NAMES):

            class_probabilities.append({
                "name": DISPLAY_NAMES.get(
                    class_name, class_name
                ),
                "value": round(
                    float(probabilities[index] * 100),
                    2
                )
            })

        original_preview = cv2.resize(
            original,
            (IMG_SIZE, IMG_SIZE)
        )

        return render_template(
            "result.html",

            filename=file.filename,

            original_image=image_to_base64(
                original_preview
            ),

            resized_image=image_to_base64(resized),

            gaussian_image=image_to_base64(gaussian),

            enhanced_image=image_to_base64(enhanced),

            binary_result=binary_result,

            predicted_class=DISPLAY_NAMES.get(
                predicted_class, predicted_class
            ),

            confidence=round(confidence, 2),

            tumor_probability=round(
                tumor_probability * 100, 2
            ),

            class_probabilities=class_probabilities,

            disease_information=DISEASE_INFORMATION.get(
                predicted_class, ""
            ),

            disagreement=disagreement,

            binary_accuracy=BINARY_ACCURACY,

            multiclass_accuracy=MULTICLASS_ACCURACY
        )

    except Exception:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error=(
                "Unable to analyze the image. "
                "Check the image format and server terminal."
            ),
            binary_accuracy=BINARY_ACCURACY,
            multiclass_accuracy=MULTICLASS_ACCURACY
        ), 400

# =====================================
# PERFORMANCE REPORTS
# =====================================

@app.route("/reports/<filename>")
def reports(filename):

    allowed_reports = {
        "accuracy_graph.png",
        "loss_graph.png",
        "binary_confusion_matrix.png",
        "multiclass_confusion_matrix.png",
        "feature_extraction_graph.png",
        "multiclass_classification_report.csv"
    }

    if filename not in allowed_reports:
        return "Report not found", 404

    return send_from_directory(
        REPORT_DIR,
        filename
    )

# =====================================
# UPLOAD SIZE ERROR
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Maximum allowed image size is 10 MB.",
        binary_accuracy=BINARY_ACCURACY,
        multiclass_accuracy=MULTICLASS_ACCURACY
    ), 413

# =====================================
# RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":

    print("=" * 50)
    print("BRAIN TUMOR DETECTION WEB APPLICATION")
    print("Server: http://127.0.0.1:5000")
    print("=" * 50)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )