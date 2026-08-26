"""
Quick comparison: how does EasyOCR do on the same degraded test image,
with none of the manual deskew/denoise/threshold preprocessing from
ocr_pipeline.py? Not wired into the main pipeline -- see README for why.
"""

from pathlib import Path

import easyocr

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

reader = easyocr.Reader(['en'], gpu=False)  # gpu=False: your CPU-only setup
result = reader.readtext(str(ASSETS_DIR / "sample_id_scanned.png"))

for (bbox, text, confidence) in result:
    print(f"{text}  (confidence: {confidence:.2f})")