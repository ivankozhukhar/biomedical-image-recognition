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


EXPERIMENT_GROUP = "efficientnetb0_last70_warmup3_dropout010"

WARMUP_EPOCHS = 3
DROPOUT_RATE = 0.10
UNFREEZE_LAST_LAYERS = 70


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
            ) * 255.0,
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

    x = base_model(
        inputs,
        training=False
    )

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(
        DROPOUT_RATE
    )(x)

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

    for layer in base_model.layers[:-UNFREEZE_LAST_LAYERS]:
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
        f"efficientnetb0_last70_warmup3_dropout010_epochs_{epochs}"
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

    warmup_epochs = min(
        WARMUP_EPOCHS,
        epochs
    )

    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        callbacks=get_callbacks(
            model_path
        )
    )

    if epochs > warmup_epochs:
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

        actual_epochs = (
            len(history_1.history["loss"])
            + len(history_2.history["loss"])
        )

    else:
        actual_epochs = len(
            history_1.history["loss"]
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
        history_1 if epochs <= warmup_epochs else history_2,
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
        "model": "EfficientNetB0 pretrained + fine-tuning last 70 layers",
        "preprocessing": "resize + grayscale_to_rgb",
        "warmup_epochs": warmup_epochs,
        "dropout_rate": DROPOUT_RATE,
        "unfreeze_last_layers": UNFREEZE_LAST_LAYERS,
        "epochs": epochs,
        "actual_epochs": actual_epochs,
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
            f"efficientnetb0_last70_warmup3_dropout010_epochs_{epochs}"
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
                "efficientnetb0_last70_warmup3_dropout010_results.json"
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
            "efficientnetb0_last70_warmup3_dropout010_epoch_comparison.png"
        ),
        "EfficientNetB0 Last 70 Layers + Warmup 3 + Dropout 0.10"
    )

    print(
        json.dumps(
            results,
            indent=4
        )
    )


if __name__ == "__main__":
    main()