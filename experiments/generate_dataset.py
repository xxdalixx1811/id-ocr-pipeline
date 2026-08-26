"""
Builds a labeled dataset for a simple task: "is this ID card straight or rotated?"

The label is free -- we generate every image ourselves, so we already know
the exact angle we used. No manual annotation needed. This is a real,
legitimate technique (synthetic data generation), not a toy shortcut.

label 0 = straight (small angle, -2 to 2 degrees)
label 1 = rotated   (a noticeable tilt, 8-20 degrees, either direction)
"""

import random
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate_mock_id import build_clean_card, degrade

OUT_DIR = Path(__file__).resolve().parent
IMG_SIZE = 64  # shrink every image down to 64x64 -- keeps the model small and fast


def make_example():
    label = random.randint(0, 1)

    if label == 0:
        angle = random.uniform(-2, 2)
    else:
        angle = random.uniform(8, 20) * random.choice([-1, 1])

    card = build_clean_card()
    noisy = degrade(
        card,
        angle=angle,
        noise_sigma=random.uniform(5, 20),
        brightness_drop=random.uniform(0.6, 1.0),
        seed=random.randint(0, 1_000_000),
    )

    gray = np.array(noisy.convert("L"))          # PIL image -> grayscale numpy array
    small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))  # shrink to keep things small/fast
    return small, label


def make_dataset(n):
    images, labels = [], []
    for _ in range(n):
        img, label = make_example()
        images.append(img)
        labels.append(label)
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.float32)


if __name__ == "__main__":
    train_images, train_labels = make_dataset(400)
    test_images, test_labels = make_dataset(80)

    np.save(OUT_DIR / "train_images.npy", train_images)
    np.save(OUT_DIR / "train_labels.npy", train_labels)
    np.save(OUT_DIR / "test_images.npy", test_images)
    np.save(OUT_DIR / "test_labels.npy", test_labels)

    print("train set:", train_images.shape, "| label balance:", train_labels.mean())
    print("test set: ", test_images.shape, "| label balance:", test_labels.mean())
