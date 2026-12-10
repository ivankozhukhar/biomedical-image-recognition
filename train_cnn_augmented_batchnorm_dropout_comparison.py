import os
import json
import numpy as np

from config import (
    IMG_SIZE,
    OUTPUT_DIR,
    MODEL_DIR,
    EPOCH_VARIANTS
)

from nn_dataset_loader import load_nn_datasets
from callbacks import get_callbacks
from models import build_cnn_augmented_batchnorm_model

from visualization import (
    plot_training_curves,
    plot_confusion,
    save_report,
    plot_epoch_comparison
)


EXPERIMENT_GROUP = "cnn_augmented_batchnorm_dropout_comparison"

DROPOUT_CONFIGS = {
    "no_dropout": 0.0,
    "with_dropout": 0.15
}


def get_labels_and_predictions(model, dataset):
    y_true = []
    y_pred = []

    for images, labels in dataset:
        predictions = model(
            images,
            training=False
        ).numpy()

        y_true.extend(
            labels.numpy()
        )

        y_pred.extend(
            np.argmax(
                predictions,
                axis=1
            )
        )

    return (
        np.array(y_true),
        np.array(y_pred)
    )


def train_cnn_augmented_batchnorm_dropout_experiment(
        dropout_name,
        dropout_rate,
        epochs
):
    train_ds, val_ds, test_ds, class_names = load_nn_datasets()

    experiment_name = (
        f"cnn_augmented_batchnorm_{dropout_name}_epochs_{epochs}"
    )

    output_dir = os.path.join(
        OUTPUT_DIR,
        EXPERIMENT_GROUP,
        experiment_name
    )

    model_path = os.path.join(
        MODEL_DIR,
        f"{experiment_name}.keras"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    model = build_cnn_augmented_batchnorm_model(
        input_shape=(
            IMG_SIZE,
            IMG_SIZE,
            1
        ),
        num_classes=len(class_names),
        dropout_rate=dropout_rate
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=get_callbacks(
            model_path
        )
    )

    test_loss, test_accuracy = model.evaluate(
        test_ds,
        verbose=0
    )

    y_true, y_pred = get_labels_and_predictions(
        model,
        test_ds
    )

    plot_training_curves(
        history,
        output_dir,
        experiment_name
    )

    plot_confusion(
        y_true,
        y_pred,
        class_names,
        os.path.join(
            output_dir,
            "confusion_matrix.png"
        ),
        f"Confusion Matrix - {experiment_name}"
    )

    save_report(
        y_true,
        y_pred,
        class_names,
        os.path.join(
            output_dir,
            "classification_report.txt"
        )
    )

    return {
        "model": "CNN + Augmentation + BatchNorm",
        "dropout": dropout_name,
        "dropout_rate": dropout_rate,
        "epochs": epochs,
        "actual_epochs": len(
            history.history["loss"]
        ),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "model_path": model_path
    }


def main():
    results = {}

    for dropout_name, dropout_rate in DROPOUT_CONFIGS.items():
        for epochs in EPOCH_VARIANTS:
            result = train_cnn_augmented_batchnorm_dropout_experiment(
                dropout_name=dropout_name,
                dropout_rate=dropout_rate,
                epochs=epochs
            )

            results[
                f"cnn_augmented_batchnorm_{dropout_name}_epochs_{epochs}"
            ] = result

    output_dir = os.path.join(
        OUTPUT_DIR,
        EXPERIMENT_GROUP
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    with open(
            os.path.join(
                output_dir,
                "cnn_augmented_batchnorm_dropout_comparison.json"
            ),
            "w",
            encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

    plot_epoch_comparison(
        results,
        os.path.join(
            output_dir,
            "cnn_augmented_batchnorm_dropout_comparison.png"
        ),
        "CNN Augmentation + BatchNorm Dropout Comparison"
    )

    print(
        json.dumps(
            results,
            indent=4
        )
    )


if __name__ == "__main__":
    main()