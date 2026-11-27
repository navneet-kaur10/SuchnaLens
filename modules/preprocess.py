# preprocess.py
# Computer Vision step 1: load the image and clean it before OCR.

import cv2
import numpy as np


def load_image(file_bytes):
    """Convert uploaded file bytes into an OpenCV image (BGR colour)."""
    data = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the image. Please upload a valid JPG or PNG file.")
    return image


def resize_image(image, max_side=1600):
    """Shrink very large photos so processing stays fast on an 8 GB laptop."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def preprocess_image(image):
    """
    Run the cleaning steps and return every stage,
    so the app can show them and the OCR step can pick one.
    """
    image = resize_image(image)

    # 1. Grayscale: colour is not needed to read text
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Noise removal: smooths grain from phone cameras
    denoised = cv2.fastNlMeansDenoising(gray, None, 10)

    # 3. CLAHE: improves contrast in small regions (helps with uneven lighting)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 4. Adaptive threshold: pure black-and-white version
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        31, 15,
    )

    return {"original": image, "gray": gray, "enhanced": enhanced, "binary": binary}
