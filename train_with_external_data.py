import os
import shutil
import random
import datetime
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config import (
    IMG_SIZE,
    BATCH_SIZE,
    TRAIN_DATA_DIR,
    MODEL_DIR
)


EXTERNAL_ROOT_DIR = "external_trainin_data"

SOURCE_CLASS_DIRS = {
    "covid": "COVID",
    "noncovid": "non-COVID"
}

PREPARED_DIR = "external_trainin_data_split"

BASE_MODEL_PATH = "saved_models/efficientnetb0_last70_dropout0_10_retrained_20260528_224912.keras"

TEST_SPLIT = 0.2
RANDOM_STATE = 42

EPOCHS = 20
LEARNING_RATE = 1e-5

CLASS_NAMES = [
    "covid",
    "noncovid"
]

VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
)


def prepare_external_train_test_split():
    if os.path.exists(PREPARED_DIR):
        shutil.rmtree(PREPARED_DIR)

    for split in ["train", "test"]:
        for class_name in CLASS_NAMES:
            os.makedirs(
                os.path.join(PREPARED_DIR, split, class_name),
                exist_ok=True
            )

    random.seed(RANDOM_STATE)

    for class_name, source_folder in SOURCE_CLASS_DIRS.items():
        source_dir = os.path.join(
            EXTERNAL_ROOT_DIR,
            source_folder
        )

        if not os.path.exists(source_dir):
            raise FileNotFoundError(
                f"External class folder not found: {source_dir}"
            )

        files = [
            file
            for file in os.listdir(source_dir)
            if file.lower().endswith(VALID_EXTENSIONS)
            and os.path.isfile(os.path.join(source_dir, file))
        ]

        random.shuffle(files)

        test_count = int(len(files) * TEST_SPLIT)

        test_files = set(files[:test_count])
        train_files = files[test_count:]

        for file in train_files:
            shutil.copy2(
                os.path.join(source_dir, file),
                os.path.join(PREPARED_DIR, "train", class_name, file)
            )

        for file in test_files:
            shutil.copy2(
                os.path.join(source_dir, file),
                os.path.join(PREPARED_DIR, "test", class_name, file)
            )

        print(
            f"{class_name}: train={len(train_files)}, test={len(test_files)}"
        )

    return (
        os.path.join(PREPARED_DIR, "train"),
        os.path.join(PREPARED_DIR, "test")
    )


def apply_efficientnet_preprocessing(images, labels):
    images = tf.image.grayscale_to_rgb(
        images
    )

    return images, labels


def load_dataset_from_directory(directory, shuffle=True):
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=(
            IMG_SIZE,
            IMG_SIZE
        ),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        label_mode="int",
        shuffle=shuffle,
        seed=RANDOM_STATE
    )

    dataset = dataset.map(
        apply_efficientnet_preprocessing
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


def load_training_dataset(external_train_dir):
    original_train_dataset = load_dataset_from_directory(
        TRAIN_DATA_DIR,
        shuffle=True
    )

    external_train_dataset = load_dataset_from_directory(
        external_train_dir,
        shuffle=True
    )

    train_dataset = original_train_dataset.concatenate(
        external_train_dataset
    )

    train_dataset = train_dataset.shuffle(
        buffer_size=1000,
        seed=RANDOM_STATE
    )

    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return train_dataset


def calculate_metrics(model, test_dataset):
    y_true = []
    y_pred = []

    for images, labels in test_dataset:
        predictions = model.predict(
            images,
            verbose=0
        )

        predicted_labels = np.argmax(
            predictions,
            axis=1
        )

        y_true.extend(
            labels.numpy()
        )

        y_pred.extend(
            predicted_labels
        )

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred
        )
    )

    return precision, recall, f1


def train_with_external_data():
    if not os.path.exists(BASE_MODEL_PATH):
        raise FileNotFoundError(
            f"Base model not found: {BASE_MODEL_PATH}"
        )

    if not os.path.exists(TRAIN_DATA_DIR):
        raise FileNotFoundError(
            f"Train dataset not found: {TRAIN_DATA_DIR}"
        )

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    print("Preparing external train/test split...")
    external_train_dir, external_test_dir = prepare_external_train_test_split()

    print("\nLoading base model...")
    model = tf.keras.models.load_model(
        BASE_MODEL_PATH
    )

    print("Loading training dataset...")
    train_dataset = load_training_dataset(
        external_train_dir
    )

    print("Loading external test dataset...")
    external_test_dataset = load_dataset_from_directory(
        external_test_dir,
        shuffle=False
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7
        )
    ]

    print("\nTraining started...")

    history = model.fit(
        train_dataset,
        validation_data=external_test_dataset,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    test_loss, test_accuracy = model.evaluate(
        external_test_dataset,
        verbose=0
    )

    precision, recall, f1 = calculate_metrics(
        model,
        external_test_dataset
    )

    timestamp = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_model_path = os.path.join(
        MODEL_DIR,
        f"external_retrained_model_{timestamp}.keras"
    )

    model.save(
        output_model_path
    )

    print("\nTraining completed.")
    print(f"Saved model: {output_model_path}")
    print(f"External test accuracy: {test_accuracy:.4f}")
    print(f"External test loss: {test_loss:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Epochs used: {len(history.history['loss'])}")

    return {
        "model_path": output_model_path,
        "external_test_accuracy": float(test_accuracy),
        "external_test_loss": float(test_loss),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "epochs_used": len(history.history["loss"])
    }


if __name__ == "__main__":
    train_with_external_data()