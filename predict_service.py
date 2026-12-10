import os
import json
import cv2
import joblib
import numpy as np
import tensorflow as tf

from config import IMG_SIZE
from preprocessing import preprocess_for_ml
from features import extract_combined_features
from database import get_active_model


ML_RESULTS_PATH = (
    "outputs/ml/ml_results.json"
)

CLASS_NAMES = [
    "covid",
    "noncovid"
]

LOADED_MODEL = None
LOADED_MODEL_PATH = None


def center_crop_image(image, crop_fraction):
    height, width = image.shape

    new_height = int(height * crop_fraction)
    new_width = int(width * crop_fraction)

    start_y = (height - new_height) // 2
    start_x = (width - new_width) // 2

    return image[
        start_y:start_y + new_height,
        start_x:start_x + new_width
    ]


def preprocess_for_efficientnet(image_path):
    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = image.astype("float32") / 255.0

    image = np.expand_dims(image, axis=-1)
    image = np.repeat(image, 3, axis=-1)
    image = image * 255.0
    image = np.expand_dims(image, axis=0)

    return image


def preprocess_for_crop_cnn(image_path, crop_fraction=0.90):
    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    image = center_crop_image(
        image,
        crop_fraction
    )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=-1)
    image = np.expand_dims(image, axis=0)

    return image


def preprocess_image_for_cnn(image_path, preprocessing):
    if preprocessing == "resize + grayscale_to_rgb":
        return preprocess_for_efficientnet(image_path)

    if preprocessing == "center_crop_0.90 + resize + grayscale":
        return preprocess_for_crop_cnn(
            image_path,
            crop_fraction=0.90
        )

    if preprocessing == "center_crop_0.82 + resize + grayscale":
        return preprocess_for_crop_cnn(
            image_path,
            crop_fraction=0.82
        )

    raise ValueError(
        f"Unsupported preprocessing type: {preprocessing}"
    )


def load_active_cnn_model(model_path):
    global LOADED_MODEL
    global LOADED_MODEL_PATH

    if (
            LOADED_MODEL is None
            or LOADED_MODEL_PATH != model_path
    ):
        LOADED_MODEL = tf.keras.models.load_model(
            model_path
        )

        LOADED_MODEL_PATH = model_path

    return LOADED_MODEL


def predict_with_cnn(image_path):
    active_model = get_active_model()

    if active_model is None:
        raise ValueError(
            "No active CNN model found in database."
        )

    model_path = active_model["model_path"]
    model_name = active_model["model_name"]
    preprocessing = active_model["preprocessing"]

    model = load_active_cnn_model(
        model_path
    )

    image = preprocess_image_for_cnn(
        image_path=image_path,
        preprocessing=preprocessing
    )

    prediction = model(
        image,
        training=False
    ).numpy()

    predicted_index = int(
        np.argmax(prediction[0])
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        np.max(prediction[0])
    )

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "model_name": model_name,
        "model_path": model_path
    }


def find_best_ml_model():
    with open(
            ML_RESULTS_PATH,
            "r",
            encoding="utf-8"
    ) as file:
        results = json.load(file)

    best_name = max(
        results,
        key=lambda name: results[name]["accuracy"]
    )

    best_result = results[best_name]

    model_path = os.path.join(
        "saved_models",
        f"{best_name}.pkl"
    )

    return best_name, best_result, model_path


def predict_with_ml(image_path):
    best_name, best_result, model_path = find_best_ml_model()

    model = joblib.load(model_path)

    preprocessing_method = best_result["preprocessing"]

    image = preprocess_for_ml(
        image_path,
        method=preprocessing_method,
        img_size=IMG_SIZE
    )

    features = extract_combined_features(image)

    features = np.expand_dims(
        features,
        axis=0
    )

    predicted_index = int(
        model.predict(features)[0]
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(
            features
        )[0]

        confidence = float(
            np.max(probabilities)
        )

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "model_name": f"Best ML: {best_name}",
        "model_path": model_path
    }


def predict_image(
        image_path,
        model_type="cnn"
):
    if model_type == "ml":
        return predict_with_ml(image_path)

    return predict_with_cnn(image_path)


def find_first_test_image():
    valid_extensions = (
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp"
    )

    test_dir = "dataset/test"

    for class_name in os.listdir(test_dir):
        class_dir = os.path.join(
            test_dir,
            class_name
        )

        if not os.path.isdir(class_dir):
            continue

        for file in os.listdir(class_dir):
            if file.lower().endswith(valid_extensions):
                return os.path.join(
                    class_dir,
                    file
                )

    raise FileNotFoundError(
        "No test image found."
    )


def main():
    test_image = find_first_test_image()

    print("Test image:")
    print(test_image)

    result_cnn = predict_image(
        test_image,
        model_type="cnn"
    )

    print("\nCNN prediction:")
    print(result_cnn)

    result_ml = predict_image(
        test_image,
        model_type="ml"
    )

    print("\nML prediction:")
    print(result_ml)


if __name__ == "__main__":
    main()