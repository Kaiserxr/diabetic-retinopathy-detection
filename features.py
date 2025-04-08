"""Use a pretrained CNN as a fixed feature extractor."""
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input


class FeatureExtractor:
    """Convert 224x224 BGR images into 1,280 features each."""

    def __init__(self):
        self.model = MobileNetV2(weights="imagenet", include_top=False,
                                 pooling="avg", input_shape=(224, 224, 3))
        self.model.trainable = False

    def extract(self, images, batch_size=32):
        batches = []
        for start in range(0, len(images), batch_size):
            # OpenCV loads BGR, but the network was trained on RGB.
            rgb = images[start:start + batch_size][..., ::-1].astype(np.float32)
            batches.append(self.model.predict_on_batch(preprocess_input(rgb)))
        return np.concatenate(batches)
