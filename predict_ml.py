import os
import json
import joblib
import numpy as np

from config import IMG_SIZE
from preprocessing import preprocess_for_ml
from features import extract_combined_features


RESULTS_PATH = "outputs/ml/ml_results.json"

CLASS_NAMES = [
    "covid",
    "noncovid"
]

IMAGE_PATH = "dataset/test/covid/2020.03.04.20031039-p23-97_1%1.png"


def find_best_ml_model():
    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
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


def predict_ml_image(image_path):
    best_name, best_result, model_path = find_best_ml_model()

    model = joblib.load(model_path)

    preprocessing_method = best_result["preprocessing"]

    image = preprocess_for_ml(
        image_path,
        method=preprocessing_method,
        img_size=IMG_SIZE
    )

    features = extract_combined_features(image)
    features = np.expand_dims(features, axis=0)

    predicted_index = int(model.predict(features)[0])
    predicted_class = CLASS_NAMES[predicted_index]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(np.max(probabilities))

    return {
        "model": best_name,
        "accuracy": best_result["accuracy"],
        "preprocessing": preprocessing_method,
        "predicted_class": predicted_class,
        "confidence": confidence
    }


def main():
    result = predict_ml_image(IMAGE_PATH)

    print("ML prediction result:")
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()