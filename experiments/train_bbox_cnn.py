"""
Same 4-step training loop as before. The only real change: HOW the model
looks at the image before producing its 4 numbers.

Previous model: flatten the whole image into 4096 loose numbers immediately,
                throwing away which pixels were next to which.

This model:     slide small 3x3 filters across the image FIRST (nn.Conv2d) --
                a small grid of numbers passed across the image, same idea
                as a manual convolution/dilation kernel in classic image
                processing -- except here the numbers INSIDE the filter are
                learned via backprop instead of us guessing them by hand.

                Only after these convolutional layers have extracted
                spatial features do we flatten to a flat list and predict
                the final 4 box numbers.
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

# Shape note: CNNs expect (batch, channels, height, width) -- NOT the flat
# (batch, 4096) shape we used before. 1 channel because our images are
# grayscale (a color image would have 3, for R/G/B).
X_train = torch.tensor(train_images / 255.0, dtype=torch.float32).unsqueeze(1)
y_train = torch.tensor(train_boxes, dtype=torch.float32)
X_test = torch.tensor(test_images / 255.0, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(test_boxes, dtype=torch.float32)


class BoxCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Conv2d(in_channels, out_channels, kernel_size): learns `out_channels`
        # different 3x3 filters, each looking for a different simple pattern
        # (an edge, a corner, ...) -- just like our hand-picked dilation
        # kernel, but the model chooses the numbers, not us.
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)  # shrinks the image by half each time
        self.relu = nn.ReLU()

        # After 2 rounds of pooling: 64 -> 32 -> 16, with 16 channels
        self.fc1 = nn.Linear(16 * 16 * 16, 64)
        self.fc2 = nn.Linear(64, 4)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 64x64 -> 32x32
        x = self.pool(self.relu(self.conv2(x)))  # 32x32 -> 16x16
        x = x.view(x.size(0), -1)                # NOW flatten, after spatial features are extracted
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x


model = BoxCNN()
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(500):
    predictions = model(X_train)
    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.5f}")

with torch.no_grad():
    test_predictions = model(X_test)
    avg_error = (test_predictions - y_test).abs().mean().item()
    print(f"\naverage per-coordinate error (0-1 scale): {avg_error:.4f}")
    print(f"  (roughly {avg_error * 64:.1f} pixels off, on a 64x64 image)")

for i in range(3):
    img = test_images[i].astype("uint8").copy()
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    tx, ty, tw, th = (test_boxes[i] * 64).astype(int)
    cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 1)

    px, py, pw, ph = (test_predictions[i].numpy() * 64).astype(int)
    cv2.rectangle(vis, (px, py), (px + pw, py + ph), (0, 0, 255), 1)

    vis = cv2.resize(vis, (256, 256), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(DATA_DIR / f"cnn_prediction_{i}.png"), vis)

print("saved cnn_prediction_0/1/2.png -- green = true box, red = predicted box")
torch.save(model.state_dict(), DATA_DIR / "bbox_cnn.pt")
print("model weights saved to bbox_cnn.pt")