# Diabetic Retinopathy Detection Using Machine Learning

Estimates the severity of diabetic retinopathy from a retinal image. A pretrained MobileNetV2 turns each image into 1,280 features, and Logistic Regression sorts them into five classes: No DR, Mild, Moderate, Severe and Proliferative DR.

This is a student research demo, not a medical diagnosis.

## Setup

```
pip install -r requirements.txt
```

The code uses the Kaggle 224x224 Gaussian-filtered retinopathy images. The dataset is not included. Arrange it like this:

```
data/train.csv                                        columns: id_code, diagnosis
data/gaussian_filtered_images/<class folder>/<id_code>.png
```

## Usage

Train the classifier and print the test results:

```
python train.py
```

Predict one image:

```
python predict.py path/to/image.png
```

Start the upload website at http://127.0.0.1:5000:

```
python app.py
```

Train first: prediction and the website both need `artifacts/model.joblib`.

## How it is evaluated

- 20% of the images are held out for testing, with the same class balance as the full set.
- Identical images are reduced to one copy before splitting, so copies cannot appear in both sets. Copies with conflicting labels are dropped.
- Training reports accuracy, quadratic kappa, per-class scores and a confusion matrix.

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Loads images and labels, removes duplicates |
| `features.py` | Extracts MobileNetV2 features |
| `train.py` | Trains and evaluates the classifier |
| `predict.py` | Predicts one image |
| `app.py` | Local upload website |
