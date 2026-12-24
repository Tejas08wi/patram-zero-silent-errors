import cv2
import numpy as np
from PIL import Image


def _deskew(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return bgr
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    # Ignore tiny jitter or 90-degree flips
    if abs(angle) < 0.5 or abs(angle) > 15:
        return bgr
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def enhance_and_crop_totals(image: Image.Image) -> Image.Image:
    """Deskew, boost contrast (CLAHE), upscale, sharpen, and crop the lower 58% totals area."""
    bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    bgr = _deskew(bgr)
    h, w = bgr.shape[:2]

    crop = bgr[int(h * 0.42):h, 0:w]
    crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # Boost contrast on faded/photocopied scans via CLAHE on luminance channel
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # Unsharp mask to restore blurred digits
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.6)
    sharpened = cv2.addWeighted(enhanced, 1.7, blurred, -0.7, 0)
    return Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))