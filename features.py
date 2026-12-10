import numpy as np
from skimage.feature import hog


def extract_hog_features(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )


def extract_statistical_features(image):
    return np.array([
        np.mean(image),
        np.std(image),
        np.min(image),
        np.max(image),
        np.median(image)
    ])


def extract_combined_features(image):
    hog_features = extract_hog_features(image)
    statistical_features = (
        extract_statistical_features(image)
    )
    return np.concatenate([
        hog_features,
        statistical_features
    ])