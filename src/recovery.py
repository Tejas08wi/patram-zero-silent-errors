import cv2
import numpy as np
from PIL import Image


def enhance_and_crop_totals(image: Image.Image) -> Image.Image:
    """Upscale, denoise, sharpen, and crop the lower 55% where invoice totals live."""
    img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    # Crop lower 55% (totals block) and upscale 2x
    crop = img[int(h * 0.45):h, 0:w]
    crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # Unsharp mask to recover blurred digits
    blurred = cv2.GaussianBlur(crop, (0, 0), 2.0)
    sharpened = cv2.addWeighted(crop, 1.6, blurred, -0.6, 0)
    return Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))