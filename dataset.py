"""Load the Kaggle 224x224 Gaussian-filtered retinopathy images.

Expected layout: data/train.csv (id_code, diagnosis) and
data/gaussian_filtered_images/<class folder>/<id_code>.png
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_SIZE = 224
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def prepare_image(image):
    """Resize a BGR image to the size the CNN expects."""
    if image.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return image


def load_dataset(data_dir):
    data_dir = Path(data_dir)
    table = pd.read_csv(data_dir / "train.csv")
    paths = {p.stem: p for p in data_dir.rglob("*.png")}

    images, labels, missing = [], [], 0
    for image_id, label in zip(table["id_code"].astype(str), table["diagnosis"]):
        path = paths.get(image_id)
        image = cv2.imread(str(path)) if path else None
        if image is None:
            missing += 1
            continue
        images.append(prepare_image(image))
        labels.append(int(label))
    if missing:
        print(f"Skipped {missing} missing or unreadable images")
    if not images:
        raise SystemExit(f"No images found under {data_dir}")
    return np.stack(images), np.array(labels)
