"""
Trains a small linear classifier for "is this ID card straight or rotated?"
using the standard PyTorch training loop:

    prediction = model(input)
    loss = how_wrong(prediction, target)
    loss.backward()
    update every weight using its .grad
    repeat

Run generate_dataset.py first so the .npy files exist.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DATA_DIR = Path(__file__).resolve().parent

# --- Load the dataset we generated (pure numpy, no torch involved yet) ---
train_images = np.load(DATA_DIR / "train_images.npy")
train_labels = np.load(DATA_DIR / "train_labels.npy")
test_images = np.load(DATA_DIR / "test_images.npy")
test_labels = np.load(DATA_DIR / "test_labels.npy")

# --- Turn numpy arrays into tensors PyTorch can compute gradients through ---
# Pixel values are 0-255; dividing by 255 rescales them to 0-1, which neural
# nets train on far more reliably than raw 0-255 values.
X_train = torch.tensor(train_images / 255.0, dtype=torch.float32).reshape(-1, 64 * 64)
y_train = torch.tensor(train_labels, dtype=torch.float32)
X_test = torch.tensor(test_images / 255.0, dtype=torch.float32).reshape(-1, 64 * 64)
y_test = torch.tensor(test_labels, dtype=torch.float32)

# --- The model: this IS the "w, b" from before, just many more numbers ---
# Linear(4096, 32):  4096 pixel values in -> 32 learned numbers out
# ReLU:              a simple non-linearity (negative values become 0)
# Linear(32, 1):     32 numbers -> 1 final number (our prediction)
model = nn.Sequential(
    nn.Linear(64 * 64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)

# BCEWithLogitsLoss = the "how_wrong" function for yes/no (binary) problems,
# the equivalent of our (prediction - target)**2 from the toy example, just
# built for 0/1 classification instead of a raw number.
loss_fn = nn.BCEWithLogitsLoss()

# SGD = Stochastic Gradient Descent. This does exactly the update line you
# wrote by hand earlier (w -= learning_rate * w.grad) -- but automatically,
# for every single weight in the model, however many there are.
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)  # was 0.1

for epoch in range(300):
    predictions = model(X_train).squeeze()
    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()  # clear old gradients (PyTorch adds new ones on top otherwise)
    loss.backward()        # compute the gradient for every weight
    optimizer.step()       # nudge every weight using its gradient

    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

# --- Test on examples the model never trained on ---
with torch.no_grad():
    test_predictions = model(X_test).squeeze()
    predicted_labels = (test_predictions > 0).float()
    accuracy = (predicted_labels == y_test).float().mean()
    print(f"\ntest accuracy: {accuracy.item() * 100:.1f}%")
