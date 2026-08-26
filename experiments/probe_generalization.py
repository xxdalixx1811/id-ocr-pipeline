"""
Sanity check: did the model learn "rotation" in general, or did it latch
onto some incidental artifact of how we generated the data (e.g. the
stretched-corner pattern from BORDER_REPLICATE)?

We only ever trained on two angle ranges: -2..2 (label 0) and 8..20 (label 1).
Here we test on a smooth sweep from 0 to 20 degrees, including angles the
model has NEVER seen in either bin (e.g. 4, 5, 6 degrees). A model that
truly understands "how tilted is this" should show confidence rising
smoothly as the angle increases. A model that latched onto a shortcut
is more likely to jump around unpredictably.
"""

import sys
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate_mock_id import build_clean_card, degrade

DATA_DIR = Path(__file__).resolve().parent
IMG_SIZE = 64

# --- Rebuild the same model shape and load the trained weights ---
# (Quick way for now: just retrain in this script so it's self-contained.
#  Once this matters for real, we'd save/load weights with torch.save.)
train_images = np.load(DATA_DIR / "train_images.npy")
train_labels = np.load(DATA_DIR / "train_labels.npy")
X_train = torch.tensor(train_images / 255.0, dtype=torch.float32).reshape(-1, 64 * 64)
y_train = torch.tensor(train_labels, dtype=torch.float32)

model = nn.Sequential(nn.Linear(64 * 64, 32), nn.ReLU(), nn.Linear(32, 1))
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(300):
    predictions = model(X_train).squeeze()
    loss = loss_fn(predictions, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(f"(re-trained, final training loss: {loss.item():.4f})\n")

# --- Now sweep across angles the model never explicitly trained on ---
print(f"{'angle':>6}  {'confidence (rotated)':>22}")
for angle in range(0, 21, 2):
    card = build_clean_card()
    img = degrade(card, angle=float(angle), noise_sigma=10, brightness_drop=0.8, seed=1)
    gray = np.array(img.convert("L"))
    small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

    x = torch.tensor(small / 255.0, dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        logit = model(x).item()
        confidence = torch.sigmoid(torch.tensor(logit)).item()

    print(f"{angle:>6}  {confidence:>22.3f}")
