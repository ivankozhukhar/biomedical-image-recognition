import os
import json
import numpy as np
import tensorflow as tf

from config import (
    IMG_SIZE,
    OUTPUT_DIR,
    MODEL_DIR
)

from nn_dataset_loader import load_nn_datasets

from visualization import (
    plot_training_curves,
    plot_confusion,
    save_report,
    plot_epoch_comparison
)


EPOCH_VARIANTS_LONG = [
    30,
    35,
    40
]


def get_long_training_callbacks(model_path):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min"
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6
        )
    ]


def center_crop_tensor(image):
    return tf.image.central_crop(
        image,
        central_fraction=0.82
    )


def apply_center_crop(dataset):
    return dataset.map(
        lambda x, y: (
            tf.image.resize(
                center_crop_tensor(x),
                (IMG_SIZE, IMG_SIZE)
            ),
            y
        )
    )


def get_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.04),
        tf.keras.layers.RandomContrast(0.1)
    ])


def build_cnn_crop_augmented_batchnorm_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),

        get_augmentation(),

        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.15),

        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def get_labels_and_predictions(model, dataset):
    y_true = []
    y_pred = []

    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)

        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(predictions, axis=1))

    return np.array(y_true), np.array(y_pred)


def train_cnn_crop_augmented_batchnorm_long_with_epochs(epochs):
    train_ds, val_ds, test_ds, class_names = load_nn_datasets()

    train_ds = apply_center_crop(train_ds)
    val_ds = apply_center_crop(val_ds)
    test_ds = apply_center_crop(test_ds)

    experiment_name = f"cnn_crop_augmented_batchnorm_long_epochs_{epochs}"

    output_dir = os.path.join(
        OUTPUT_DIR,
        "cnn_crop_augmented_batchnorm_long",
        experiment_name
    )

    model_path = os.path.join(
        MODEL_DIR,
        f"{experiment_name}.keras"
    )

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    model = build_cnn_crop_augmented_batchnorm_model(
        input_shape=(IMG_SIZE, IMG_SIZE, 1),
        num_classes=len(class_names)
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=get_long_training_callbacks(model_path)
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
        os.path.join(output_dir, "confusion_matrix.png"),
        f"Confusion Matrix - {experiment_name}"
    )

    save_report(
        y_true,
        y_pred,
        class_names,
        os.path.join(output_dir, "classification_report.txt")
    )

    return {
        "model": "CNN + Center Crop + Augmentation + BatchNorm Long Training",
        "epochs": epochs,
        "actual_epochs": len(history.history["loss"]),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "model_path": model_path
    }


def main():
    results = {}

    for epochs in EPOCH_VARIANTS_LONG:
        result = train_cnn_crop_augmented_batchnorm_long_with_epochs(
            epochs
        )

        results[
            f"cnn_crop_augmented_batchnorm_long_epochs_{epochs}"
        ] = result

    output_dir = os.path.join(
        OUTPUT_DIR,
        "cnn_crop_augmented_batchnorm_long"
    )

    os.makedirs(output_dir, exist_ok=True)

    with open(
        os.path.join(
            output_dir,
            "cnn_crop_augmented_batchnorm_long_epoch_comparison.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    plot_epoch_comparison(
        results,
        os.path.join(
            output_dir,
            "cnn_crop_augmented_batchnorm_long_epoch_comparison.png"
        ),
        "CNN Center Crop + Augmentation + BatchNorm Long Training"
    )

    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()