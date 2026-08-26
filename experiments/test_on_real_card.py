"""
Real test: does our box-regression CNN, trained only on random boxes on a
plain grey canvas, do anything sensible on an actual ID card -- a totally
different-looking image (dense text, a photo placeholder, an MRZ strip)?

This is the honest, important question production ML always has to answer:
a model only knows what it was shown during training. A different-looking
input is a real, common failure mode called "domain mismatch" or
"distribution shift" -- worth being able to name and explain, since it's
exactly why a production DESKO-style model would need to be trained on
real (or realistic) ID card images, not abstract random boxes.
"""

import sys
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ocr_pipeline import deskew  # reuse the deskew step from the main pipeline

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
DATA_DIR = Path(__file__).resolve().parent


class BoxCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(16 * 16 * 16, 64)
        self.fc2 = nn.Linear(64, 4)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x


model = BoxCNN()
model.load_state_dict(torch.load(DATA_DIR / "bbox_cnn.pt"))
model.eval()  # tells the model "we're testing now, not training"

# --- Load the real card, straighten it, shrink to what the model expects ---
img = cv2.imread(str(ASSETS_DIR / "sample_id_scanned.png"))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
straightened = deskew(gray)
small = cv2.resize(straightened, (64, 64))

x = torch.tensor(small / 255.0, dtype=torch.float32).reshape(1, 1, 64, 64)

with torch.no_grad():
    box = model(x)[0].numpy()

print("predicted box (normalized x,y,w,h):", box)

# --- Draw the prediction on the full-size straightened card so it's visible ---
vis = cv2.cvtColor(straightened, cv2.COLOR_GRAY2BGR)
H, W = straightened.shape
x0, y0, w0, h0 = (box * [W, H, W, H]).astype(int)
cv2.rectangle(vis, (x0, y0), (x0 + w0, y0 + h0), (0, 0, 255), 3)
cv2.imwrite(str(DATA_DIR / "real_card_box_test.png"), vis)
print("saved real_card_box_test.png")
