"""
Generates a synthetic "specimen" ID card image to practice OCR on.
We build our own mock document instead of using a real ID/passport:
 - no privacy/copyright concerns
 - we control exactly what text is where, so we can check OCR accuracy
 - this mirrors the real workflow: DESKO-style pipelines are trained/tested
   on annotated sample documents, not employees' real IDs

Produces two files:
 - sample_id_clean.png   : crisp, straight, high-contrast (best case)
 - sample_id_scanned.png : rotated slightly, noisy, lower contrast
                           (mimics a phone photo / cheap scanner)
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

W, H = 900,650 # roughly a credit-card-ish aspect ratio, scaled up for legibility

FIELDS = {
    "DOCUMENT TYPE": "SPECIMEN ID CARD",
    "SURNAME": "MUSTERMANN",
    "GIVEN NAMES": "ERIKA",
    "DATE OF BIRTH": "12 MAR 1998",
    "PLACE OF BIRTH": "BERLIN",
    "ID NUMBER": "X7YT4KX39",
    "NATIONALITY": "DEUTSCH",
    "DATE OF EXPIRY": "04 JUL 2029",
}

def build_clean_card():
    img = Image.new("RGB", (W, H), color=(235, 238, 232))  # pale card background
    draw = ImageDraw.Draw(img)

    # Try a couple of common system fonts; fall back to default if unavailable.
    def load_font(size):
        for path in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]:
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
        return ImageFont.load_default()

    title_font = load_font(30)
    label_font = load_font(18)
    value_font = load_font(26)

    # Header band
    draw.rectangle([0, 0, W, 70], fill=(30, 60, 110))
    draw.text((30, 18), "BUNDESREPUBLIK — SPECIMEN (NOT A REAL DOCUMENT)",
              font=title_font, fill=(255, 255, 255))

    # Photo placeholder box (top-left of body)
    draw.rectangle([30, 100, 220, 320], outline=(90, 90, 90), width=3)
    draw.text((55, 195), "PHOTO", font=title_font, fill=(140, 140, 140))

    # Text fields (right of photo)
    y = 95
    for label, value in FIELDS.items():
        draw.text((250, y), label, font=label_font, fill=(90, 90, 90))
        draw.text((250, y + 20), value, font=value_font, fill=(20, 20, 20))
        y += 52

    # Fake MRZ strip at the bottom (two monospaced-looking lines, like a passport)
    mrz_font = load_font(24)
    draw.rectangle([0, H - 90, W, H], fill=(225, 225, 225))
    draw.text((30, H - 75), "IDDEU MUSTERMANN<<ERIKA<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
              font=mrz_font, fill=(10, 10, 10))
    draw.text((30, H - 42), "X7YT4KX399DEU9803124F2907048<<<<<<<<<<<<<<<02",
              font=mrz_font, fill=(10, 10, 10))

    return img


def degrade(img: Image.Image, angle=10.0, noise_sigma=20, brightness_drop=0.7,
            seed=42) -> Image.Image:
    """Simulate a phone photo of the card: slight rotation, noise, dimmer light."""
    rng = np.random.default_rng(seed)  # fixed seed -> reproducible results
    arr = np.array(img).astype(np.float32)

    # Dim it slightly (bad lighting)
    arr *= brightness_drop

    # Add Gaussian noise (sensor noise / low quality camera)
    noise = rng.normal(0, noise_sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    # Rotate a few degrees (nobody photographs a card perfectly straight)
    center = (arr.shape[1] // 2, arr.shape[0] // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(arr, rot_mat, (arr.shape[1], arr.shape[0]),
                              borderValue=(235, 238, 232))

    # Slight blur (focus isn't perfect)
    blurred = cv2.GaussianBlur(rotated, (3, 3), 0)

    return Image.fromarray(blurred)


if __name__ == "__main__":
    ASSETS_DIR.mkdir(exist_ok=True)

    clean = build_clean_card()
    clean.save(ASSETS_DIR / "sample_id_clean.png")

    scanned = degrade(clean)
    scanned.save(ASSETS_DIR / "sample_id_scanned.png")

    print(f"Wrote sample_id_clean.png and sample_id_scanned.png to {ASSETS_DIR}/")
