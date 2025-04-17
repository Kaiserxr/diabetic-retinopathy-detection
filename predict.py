"""Predict retinopathy severity for one image."""
import argparse

import cv2
import joblib
import numpy as np

from dataset import CLASS_NAMES, prepare_image
from features import FeatureExtractor


class Screener:
    def __init__(self, model_path="artifacts/model.joblib"):
        self.model = joblib.load(model_path)
        self.extractor = FeatureExtractor()

    def predict(self, image):
        features = self.extractor.extract(prepare_image(image)[np.newaxis])
        scores = self.model.predict_proba(features)[0]
        ranked = sorted(zip(self.model.classes_, scores), key=lambda pair: -pair[1])
        return [(CLASS_NAMES[int(label)], float(score)) for label, score in ranked]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--model", default="artifacts/model.joblib")
    args = p.parse_args()
    picture = cv2.imread(args.image)
    if picture is None:
        raise SystemExit(f"Cannot read {args.image}")
    for name, score in Screener(args.model).predict(picture):
        print(f"{name:18} {score:.1%}")
