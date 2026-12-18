
import cv2
import numpy as np

IMG_SIZE = 300

def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Invalid MRI image")

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(
        gray,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    filtered = cv2.GaussianBlur(
        resized, (3, 3), 0
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(filtered)

    rgb = cv2.cvtColor(
        enhanced,
        cv2.COLOR_GRAY2RGB
    )

    return np.expand_dims(
        rgb.astype(np.float32),
        axis=0
    )
