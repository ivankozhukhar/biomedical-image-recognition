import os
import json
import numpy as np
import tensorflow as tf

from config import (
    IMG_SIZE,
    OUTPUT_DIR,
    MODEL_DIR,
    EPOCH_VARIANTS
)

from nn_dataset_loader import load_nn_datasets
from callbacks import get_callbacks

from visualization import (
    plot_training_curves,
    plot_confusion,
    save_report,
    plot_epoch_comparison
)


EXPERIMENT_GROUP = "efficientnetb0_finetuning"


def apply_rgb(dataset):
    return dataset.map(
        lambda x, y: (
            tf.image.grayscale_to_rgb(
                tf.image.resize(
                    x,
                    (
                        IMG_SIZE,
                        IMG_SIZE
                    )
                )
            ) *255.0,
            y
        )
    )


def build_efficientnetb0_model(num_classes):
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base_model.trainable = False

    inputs = tf.keras.layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = inputs

    #x = tf.keras.layers.RandomFlip("horizontal")(x)
   ##x = tf.keras.layers.RandomZoom(0.04)(x)
    #x = tf.keras.layers.RandomContrast(0.1)(x)

    x = base_model(
        x,
        training=False
    )

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.25)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-4
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def fine_tune_model(model):
    base_model = None

    for layer in model.layers:
        if isinstance(
                layer,
                tf.keras.Model
        ):
            base_model = layer
            break

    if base_model is None:
        raise ValueError(
            "EfficientNet backbone not found."
        )

    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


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


def train_efficientnetb0_with_epochs(epochs):
    train_ds, val_ds, test_ds, class_names = load_nn_datasets()

    train_ds = apply_rgb(train_ds)
    val_ds = apply_rgb(val_ds)
    test_ds = apply_rgb(test_ds)

    experiment_name = (
        f"efficientnetb0_epochs_{epochs}"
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

    model = build_efficientnetb0_model(
        num_classes=len(class_names)
    )

    warmup_epochs = max(
        3,
        epochs // 3
    )

    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        callbacks=get_callbacks(
            model_path
        )
    )

    model = fine_tune_model(
        model
    )

    history_2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=warmup_epochs,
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
        history_2,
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
        "model": "EfficientNetB0 pretrained + fine-tuning",
        "preprocessing": "resize + grayscale_to_rgb",
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "actual_epochs": (
            len(history_1.history["loss"])
            + len(history_2.history["loss"])
        ),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "model_path": model_path
    }


def main():
    results = {}

    for epochs in EPOCH_VARIANTS:
        result = train_efficientnetb0_with_epochs(
            epochs
        )

        results[
            f"efficientnetb0_epochs_{epochs}"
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
                "efficientnetb0_results.json"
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
            "efficientnetb0_epoch_comparison.png"
        ),
        "EfficientNetB0 pretrained fine-tuning"
    )

    print(
        json.dumps(
            results,
            indent=4
        )
    )


if __name__ == "__main__":
    main()