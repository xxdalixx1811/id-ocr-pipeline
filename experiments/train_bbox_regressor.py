"""
Same 4-step loop as train_classifier.py:
    prediction = model(input)
    loss = how_wrong(prediction, target)
    loss.backward()
    update every weight
    repeat

What's different from the straight/rotated classifier:
  - Output layer has 4 numbers (x, y, w, h) instead of 1 (yes/no)
  - Loss function is MSELoss (mean squared error across all 4 numbers)
    instead of BCEWithLogitsLoss (which only makes sense for yes/no)
  - Final layer uses Sigmoid to keep outputs in 0-1, matching how we
    normalized the box coordinates when building the dataset
"""

from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn

DATA_DIR = Path(__file__).resolve().parent

train_images = np.load(DATA_DIR / "bbox_train_images.npy")
train_boxes = np.load(DATA_DIR / "bbox_train_boxes.npy")
test_images = np.load(DATA_DIR / "bbox_test_images.npy")
test_boxes = np.load(DATA_DIR / "bbox_test_boxes.npy")

X_train = torch.tensor(train_images / 255.0, dtype=torch.float32).reshape(-1, 64 * 64)
y_train = torch.tensor(train_boxes, dtype=torch.float32)
X_test = torch.tensor(test_images / 255.0, dtype=torch.float32).reshape(-1, 64 * 64)
y_test = torch.tensor(test_boxes, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(64 * 64, 64),
    nn.ReLU(),
    nn.Linear(64, 4),     # 4 outputs now: x, y, w, h
    nn.Sigmoid(),         # squashes outputs to 0-1, matching our normalized labels
)

loss_fn = nn.MSELoss()  # measures average squared distance across all 4 numbers
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)  # regression tends to want a bigger lr than classification here

for epoch in range(500):
    predictions = model(X_train)
    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.5f}")

# --- Evaluate: how close are predicted boxes to true boxes, on unseen data? ---
with torch.no_grad():
    test_predictions = model(X_test)
    avg_error = (test_predictions - y_test).abs().mean().item()
    print(f"\naverage per-coordinate error (0-1 scale): {avg_error:.4f}")
    print(f"  (roughly {avg_error * 64:.1f} pixels off, on a 64x64 image)")

# --- Visualize a few predictions vs ground truth ---
for i in range(3):
    img = test_images[i].astype("uint8").copy()
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    tx, ty, tw, th = (test_boxes[i] * 64).astype(int)
    cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 1)  # green = true

    px, py, pw, ph = (test_predictions[i].numpy() * 64).astype(int)
    cv2.rectangle(vis, (px, py), (px + pw, py + ph), (0, 0, 255), 1)  # red = predicted

    vis = cv2.resize(vis, (256, 256), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(DATA_DIR / f"bbox_prediction_{i}.png"), vis)

print("saved bbox_prediction_0/1/2.png -- green = true box, red = predicted box")
