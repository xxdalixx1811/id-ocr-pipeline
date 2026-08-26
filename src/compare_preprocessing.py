"""
Demonstrates WHY the preprocessing step exists: runs the same image through
Tesseract twice -- once completely raw, once through our preprocess() -- and
counts how many of the known fields come out correctly.
"""

from pathlib import Path

import cv2
import pytesseract
from ocr_pipeline import preprocess, parse_fields

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
IMAGE_PATH = str(ASSETS_DIR / "sample_id_scanned.png")  # a deliberately tilted, noisy, dim "photo"


def count_recovered(fields: dict) -> int:
    return sum(1 for v in fields.values() if v)


def main():
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(
            f"{IMAGE_PATH} not found - run generate_mock_id.py first"
        )

    # --- No preprocessing at all ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw_text = pytesseract.image_to_string(gray, config="--psm 6")
    raw_fields = parse_fields(raw_text)

    # --- Our deskew + denoise + adaptive-threshold pipeline ---
    processed = preprocess(image)
    clean_text = pytesseract.image_to_string(processed, config="--psm 6")
    clean_fields = parse_fields(clean_text)

    print(f"Image: {IMAGE_PATH} (rotated ~10°, noisy, underexposed)\n")
    print(f"{'Field':<15} {'No preprocessing':<20} {'With preprocessing'}")
    print("-" * 60)
    for key in raw_fields:
        print(f"{key:<15} {str(raw_fields[key]):<20} {clean_fields[key]}")

    total = len(raw_fields)
    raw_n, clean_n = count_recovered(raw_fields), count_recovered(clean_fields)
    print(f"\nFields recovered — no preprocessing: {raw_n}/{total}")
    print(f"Fields recovered — with preprocessing: {clean_n}/{total}")


if __name__ == "__main__":
    main()


