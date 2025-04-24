"""Train and evaluate Logistic Regression on the CNN features."""
import argparse
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import CLASS_NAMES, load_dataset
from features import FeatureExtractor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--output", default="artifacts/model.joblib")
    args = p.parse_args()

    images, labels = load_dataset(args.data)
    features = FeatureExtractor().extract(images)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=100, max_iter=2000, class_weight="balanced"))
    model.fit(x_train, y_train)

    predicted = model.predict(x_test)
    print(f"Test accuracy: {accuracy_score(y_test, predicted):.3f}")
    print(f"Quadratic kappa: {cohen_kappa_score(y_test, predicted, weights='quadratic'):.3f}")
    print(classification_report(y_test, predicted, labels=range(5),
                                target_names=CLASS_NAMES, zero_division=0))
    print(confusion_matrix(y_test, predicted, labels=range(5)))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    print("Saved", output)


if __name__ == "__main__":
    main()
