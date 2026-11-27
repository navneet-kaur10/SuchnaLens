# ocr_reader.py
# Computer Vision step 2: detect and read text using a pretrained OCR engine.

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

_engine = None  # created once, because loading the models takes a few seconds


def get_engine():
    global _engine
    if _engine is None:
        _engine = RapidOCR()
    return _engine


def read_text(image, min_confidence=0.5):
    """
    Read text from an image.
    Returns a list of dictionaries, one per text line, with the text,
    the OCR confidence and the position/size of the text in the image.
    """
    # The OCR engine expects a 3-channel image
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    result, _ = get_engine()(image)
    lines = []
    if not result:
        return lines

    for box, text, score in result:
        confidence = float(score)
        text = text.strip()
        if not text or confidence < min_confidence:
            continue  # ignore empty or doubtful detections

        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        lines.append({
            "text": text,
            "confidence": confidence,
            "top": min(ys),
            "left": min(xs),
            "height": max(ys) - min(ys),   # text height, used later to find the title
            "box": box,
        })

    # Reading order: top to bottom, then left to right
    lines.sort(key=lambda line: (line["top"], line["left"]))
    return lines


def draw_boxes(color_image, lines):
    """Draw a rectangle around every detected text line (for the demo)."""
    output = color_image.copy()
    for line in lines:
        points = np.array(line["box"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(output, [points], True, (0, 120, 255), 2)
    return output
