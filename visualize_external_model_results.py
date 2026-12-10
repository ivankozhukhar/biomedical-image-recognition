import os
import numpy as np
import tensorflow as tf

from config import IMG_SIZE, BATCH_SIZE, OUTPUT_DIR

from visualization import (
    plot_confusion,
    save_report
)


MODEL_PATH = r"saved_models\external_retrained_model_20260530_212736.keras"

EXTERNAL_TEST_DIR = r"external_trainin_data_split\test"

CLASS_NAMES = [
    "covid",
    "noncovid"
]

OUTPUT_DIR_EXTERNAL = os.path.join(
    OUTPUT_DIR,
    "external_retrained_model"
)


def apply_efficientnet_preprocessing(images, labels):
    images = tf.image.grayscale_to_rgb(images)
    return images, labels


def load_test_dataset():
    dataset = tf.keras.utils.image_dataset_from_directory(
        EXTERNAL_TEST_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        label_mode="int",
        shuffle=False
    )

    dataset = dataset.map(apply_efficientnet_preprocessing)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def get_labels_and_predictions(model, dataset):
    y_true = []
    y_pred = []

    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)
        predicted_labels = np.argmax(predictions, axis=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted_labels)

    return np.array(y_true), np.array(y_pred)


def main():
    os.makedirs(OUTPUT_DIR_EXTERNAL, exist_ok=True)

    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Loading external test dataset...")
    test_dataset = load_test_dataset()

    print("Predicting...")
    y_true, y_pred = get_labels_and_predictions(model, test_dataset)

    confusion_path = os.path.join(
        OUTPUT_DIR_EXTERNAL,
        "external_confusion_matrix.png"
    )

    report_path = os.path.join(
        OUTPUT_DIR_EXTERNAL,
        "external_classification_report.txt"
    )

    plot_confusion(
        y_true,
        y_pred,
        CLASS_NAMES,
        confusion_path,
        "Confusion Matrix - External Retrained EfficientNetB0"
    )

    save_report(
        y_true,
        y_pred,
        CLASS_NAMES,
        report_path
    )

    print("Saved:")
    print(confusion_path)
    print(report_path)


if __name__ == "__main__":
    main()