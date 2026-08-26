# ID OCR Pipeline

A from-scratch document OCR pipeline, built on a synthetic specimen ID card
(no real documents involved). Same four steps a real ID/passport verification
system uses:

```
LOAD  ->  PREPROCESS  ->  OCR  ->  PARSE INTO FIELDS
```

Built while learning OCR and computer vision, working through the design and
debugging with Claude . 

## Structure

```
src/
  generate_mock_id.py       creates the synthetic ID card + a degraded "phone photo" version
  ocr_pipeline.py            the pipeline: load -> preprocess (deskew, denoise, threshold) -> Tesseract -> regex parse
  compare_preprocessing.py   runs the same image through Tesseract with/without preprocessing, side by side

experiments/
  generate_dataset.py         synthetic dataset for a straight-vs-rotated classifier
  train_classifier.py         trains that classifier (linear model)
  probe_generalization.py     checks if the classifier learned "rotation" or just memorized the two training angle ranges
  generate_bbox_dataset.py    synthetic dataset for a bounding-box regressor
  train_bbox_regressor.py     trains a linear regressor to predict box coordinates
  train_bbox_cnn.py           same task, small CNN instead of a flat linear model
  test_on_real_card.py        tests the bbox CNN on the real ID card layout it was never trained on
  easyocr.py                  side comparison: EasyOCR instead of Tesseract, no manual preprocessing

assets/
  sample_id_clean.png         generated ID card, straight and high-contrast
  sample_id_scanned.png       same card, degraded to look like a phone photo (rotated, noisy, dim)
  real_card_box_test.png      the bbox CNN's failed prediction on a real card layout (see Known limitations)
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # or `source venv/bin/activate` on Linux/Mac
pip install -r requirements.txt
```

Also needs Tesseract installed separately (it's not a Python package):

```bash
# Windows: https://github.com/UB-Mannheim/tesseract/wiki
# Linux:
sudo apt install tesseract-ocr
```

`src/ocr_pipeline.py` hardcodes the Windows Tesseract path
(`C:\Program Files\Tesseract-OCR\tesseract.exe`). Comment that line out if
Tesseract is already on your PATH.

Note: install torch separately with the CPU-only build first, or `pip install -r requirements.txt`
will pull a multi-GB CUDA version:
    pip install torch --index-url https://download.pytorch.org/whl/cpu


## Run it

```bash
python src/generate_mock_id.py            # regenerates the two sample images
python src/ocr_pipeline.py                # runs the full pipeline on sample_id_scanned.png
python src/compare_preprocessing.py       # accuracy with vs without preprocessing
```

## Result (measured, not estimated)

Running `compare_preprocessing.py` on the degraded test image (rotated ~10°,
noisy, underexposed):

| | Fields recovered |
|---|---|
| No preprocessing | 3 / 8 |
| With preprocessing (deskew + denoise + adaptive threshold) | 8 / 8 |

Tesseract itself never changes between the two runs — the only thing that
changes is what gets fed into it. Preprocessing isn't optional polish, it's
most of the actual work.

The specific reason it matters here: `place_of_birth` and similar fields sit
in dim, unevenly lit parts of the "photo." A single global brightness
threshold collapses those regions to solid black or white and Tesseract
reads nothing. `adaptiveThreshold` recomputes the cutoff per local region
instead of once for the whole image, which is what actually saves it.

### EasyOCR comparison

I also tried EasyOCR (`experiments/easyocr.py`) on the same degraded image,
with none of the manual deskew/denoise/threshold steps. It picked up several
fields Tesseract got wrong on the raw image, including the ID number
Tesseract misread. But EasyOCR returns one detection per word with no
guaranteed line grouping, so its output doesn't fit `parse_fields()` as
written — it expects labeled lines followed by a value line. Wiring EasyOCR
into the actual pipeline would mean rewriting the parsing step around
per-word boxes instead of line text, which I haven't done. Keeping it as a
separate comparison script for now.

## Known limitations

- **The bounding-box CNN does not generalize to a real ID card.**
  `train_bbox_cnn.py` trains only on a plain grey 64x64 canvas with a single
  random rectangle drawn on it — that's the entire training distribution.
  `experiments/test_on_real_card.py` runs that same model on the actual
  scanned ID card (dense text, a photo placeholder box, an MRZ strip) and
  the predicted box is close to meaningless — it lands roughly over the
  center-left of the card with no relation to any real field or region. See
  `assets/real_card_box_test.png`. This is a textbook domain mismatch: the
  model only knows what it was shown during training, and "one rectangle on
  a grey background" looks nothing like a real document. A real
  field-detection model would need training data that looks like the real
  input, not abstract synthetic boxes.
- **Field parsing is regex against a fixed layout**, not a learned model. It
  knows where each field lives because I told it, via `FIELD_PATTERNS`. A
  document with a different layout would need new patterns written by hand.
- **The rotation classifier was only checked for smooth generalization
  across angles** (`probe_generalization.py`), not against noise types, blur
  levels, or lighting conditions outside the ranges used in
  `generate_dataset.py`.
- The MRZ line at the bottom of the mock card
  (`IDDEU MUSTERMANN<<ERIKA...`) has a fixed-width checksum format that
  would actually be more reliable to parse than the free-text fields above
  it. Never got to building that.

## What's still missing

- Real object detection for field regions, instead of a fixed layout + regex
- A bbox model trained on realistic document layouts (see limitations above)
- Wiring EasyOCR's word-level output into the field parser as an alternative
  to Tesseract
