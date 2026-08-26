"""
Minimal bounding-box regression dataset.

Instead of a 0/1 label, each example's "answer" is 4 numbers: the box's
(x, y, width, height). Same free-labeling trick as before -- we draw the
box ourselves, so we already know exactly where it is.

Box coordinates are normalized to 0-1 (divided by canvas size) -- same
reasoning as dividing pixel values by 255 earlier: keeps all the numbers
the model deals with in a similar, small range, which trains more reliably.
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent
CANVAS_SIZE = 64


def make_bbox_example():
    img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=230)  # pale background
    draw = ImageDraw.Draw(img)

    box_w = random.randint(15, 30)
    box_h = random.randint(15, 30)
    x = random.randint(0, CANVAS_SIZE - box_w)
    y = random.randint(0, CANVAS_SIZE - box_h)

    draw.rectangle([x, y, x + box_w, y + box_h], outline=0, width=2)

    arr = np.array(img, dtype=np.float32)
    box = np.array(
        [x / CANVAS_SIZE, y / CANVAS_SIZE, box_w / CANVAS_SIZE, box_h / CANVAS_SIZE],
        dtype=np.float32,
    )
    return arr, box


def make_dataset(n):
    images, boxes = [], []
    for _ in range(n):
        img, box = make_bbox_example()
        images.append(img)
        boxes.append(box)
    return np.array(images, dtype=np.float32), np.array(boxes, dtype=np.float32)


if __name__ == "__main__":
    train_images, train_boxes = make_dataset(500)
    test_images, test_boxes = make_dataset(100)

    np.save(OUT_DIR / "bbox_train_images.npy", train_images)
    np.save(OUT_DIR / "bbox_train_boxes.npy", train_boxes)
    np.save(OUT_DIR / "bbox_test_images.npy", test_images)
    np.save(OUT_DIR / "bbox_test_boxes.npy", test_boxes)

    print("train:", train_images.shape, train_boxes.shape)
    print("test: ", test_images.shape, test_boxes.shape)
    print("example box (normalized x,y,w,h):", train_boxes[0])
