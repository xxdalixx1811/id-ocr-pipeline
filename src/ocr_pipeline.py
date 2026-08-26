"""
OCR pipeline from scratch.

The four steps every document-verification pipeline (DESKO's included) does
before any ML model ever sees the data:

    1. LOAD       - get the raw pixels into memory
    2. PREPROCESS - clean the image up (this is the part people underrate)
    3. OCR        - pixels -> raw text
    4. PARSE      - raw text -> structured fields (name, DOB, ID number...)

Steps 1-3 are "vision", step 4 is closer to classic text processing, but in
a real pipeline it's just as important: a model that reads perfect text but
can't tell you *which field* it belongs to isn't useful yet.
"""

import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# --- Windows only ---
# Uncomment the line below if `tesseract` isn't on your PATH (the default
# UB-Mannheim installer location). Not needed on Linux/Mac.
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ---------------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------------
def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return image


# ---------------------------------------------------------------------------
# 2. PREPROCESS
# ---------------------------------------------------------------------------
def deskew(gray: np.ndarray) -> np.ndarray:
    """
    Straighten a rotated scan.

    Idea: threshold the image so text/edges become white pixels on a black
    background, then find the minimum-area rectangle that encloses all
    those white pixels. That rectangle's angle tells us how far the whole
    page is tilted, so we rotate the image back by the opposite amount.
    """
    inverted = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    angle = cv2.minAreaRect(coords)[-1]

    # cv2.minAreaRect returns an angle in [-90, 0); convert to the actual
    # rotation needed to make the text horizontal.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = gray.shape
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, rot_mat, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return rotated


def preprocess(image: np.ndarray) -> np.ndarray:
    """Raw BGR photo -> clean black-on-white image ready for OCR."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Straighten first, while we still have a full grayscale image to work with.
    straightened = deskew(gray)

    # Denoise (removes sensor/JPEG noise without blurring edges too much).
    denoised = cv2.fastNlMeansDenoising(straightened, h=10)

    # Adaptive threshold: unlike a single global cutoff, this recomputes the
    # black/white cutoff per local region, so it copes with uneven lighting
    # across the card (a single fixed threshold breaks the moment part of
    # the image is dimmer than the rest, which is exactly what happens with
    # a real phone photo).
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        blockSize=31, C=15,
    )

    return thresh


# ---------------------------------------------------------------------------
# 3. OCR
# ---------------------------------------------------------------------------
def extract_text(image: np.ndarray) -> str:
    # --psm 6 tells Tesseract "assume a single uniform block of text",
    # which fits a card layout better than its default page-layout guessing.
    config = "--psm 6"
    return pytesseract.image_to_string(image, config=config)


# ---------------------------------------------------------------------------
# 4. PARSE raw text -> structured fields
# ---------------------------------------------------------------------------
FIELD_PATTERNS = {
    "document_type": r"DOCUMENT TYPE\s*\n?\s*([A-Z0-9 ]+)",
    "surname":       r"SURNAME\s*\n?\s*([A-Z\-' ]+)",
    "given_names":   r"GIVEN NAMES\s*\n?\s*([A-Z\-' ]+)",
    "date_of_birth": r"DATE OF BIRTH\s*\n?\s*([0-9A-Z ]+)",
    "place_of_birth": r"PLACE OF BIRTH\s*\n?\s*([A-Z\-' ]+)",
    "id_number":     r"ID NUMBER\s*\n?\s*([A-Z0-9]+)",
    "nationality":   r"NATIONALITY\s*\n?\s*([A-Z]+)",
    "date_of_expiry":r"DATE OF EXPIRY\s*\n?\s*([0-9A-Z ]+)",
}


def parse_fields(raw_text: str) -> dict:
    """
    Turn a blob of OCR'd text into a dict of named fields using regex.

    This is deliberately simple (real systems use the MRZ's fixed-width
    format or a trained NER model instead of regex on free text) but the
    shape is the same: know *where* to look for each field, then extract it.
    """
    fields = {}
    for name, pattern in FIELD_PATTERNS.items():
        match = re.search(pattern, raw_text, re.IGNORECASE)
        fields[name] = match.group(1).strip() if match else None
    return fields


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------
def run_pipeline(path: str, verbose: bool = True) -> dict:
    image = load_image(path)
    processed = preprocess(image)
    raw_text = extract_text(processed)
    fields = parse_fields(raw_text)

    if verbose:
        print(f"\n=== {path} ===")
        print("--- Raw OCR text ---")
        print(raw_text.strip() or "(nothing extracted)")
        print("--- Parsed fields ---")
        for k, v in fields.items():
            print(f"  {k:15s}: {v}")

    return fields


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(ASSETS_DIR / "sample_id_scanned.png")
    run_pipeline(target)
