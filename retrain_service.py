import os
import re
import datetime
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from config import (
    IMG_SIZE,
    BATCH_SIZE,
    VERIFIED_DATA_DIR,
    MODEL_DIR,
    TRAIN_DATA_DIR,
    TEST_DATA_DIR
)

from database import (
    get_active_model,
    add_model
)


VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
)

MIN_IMAGES_PER_CLASS = 10


def count_images_in_class_folder(base_dir, class_name):
    class_dir = os.path.join(base_dir, class_name)

    if not os.path.exists(class_dir):
        return 0

    return len([
        file
        for file in os.listdir(class_dir)
        if file.lower().endswith(VALID_EXTENSIONS)
    ])


def count_verified_images():
    counts = {
        "covid": count_images_in_class_folder(
            VERIFIED_DATA_DIR,
            "covid"
        ),
        "noncovid": count_images_in_class_folder(
            VERIFIED_DATA_DIR,
            "noncovid"
        )
    }

    counts["total"] = counts["covid"] + counts["noncovid"]

    return counts


def get_test_filenames():
    test_filenames = set()

    for class_name in ["covid", "noncovid"]:
        class_dir = os.path.join(
            TEST_DATA_DIR,
            class_name
        )

        if not os.path.exists(class_dir):
            continue

        for file in os.listdir(class_dir):
            if file.lower().endswith(VALID_EXTENSIONS):
                test_filenames.add(file.lower())

    return test_filenames


def remove_test_leakage_from_verified_data():
    test_filenames = get_test_filenames()

    removed_count = 0

    for class_name in ["covid", "noncovid"]:
        class_dir = os.path.join(
            VERIFIED_DATA_DIR,
            class_name
        )

        if not os.path.exists(class_dir):
            continue

        for file in os.listdir(class_dir):
            if not file.lower().endswith(VALID_EXTENSIONS):
                continue

            if file.lower() in test_filenames:
                file_path = os.path.join(
                    class_dir,
                    file
                )

                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        removed_count += 1

                        print(
                            f"Removed leaked test image from verified data: {file_path}"
                        )

                except Exception as error:
                    print(
                        f"Error removing leaked image {file_path}:",
                        error
                    )

    return removed_count


def sanitize_filename(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)

    return text.strip("_")


def apply_efficientnet_preprocessing(images, labels):
    images = tf.image.grayscale_to_rgb(images)

    return images, labels


def apply_crop_cnn_preprocessing(images, labels, crop_fraction):
    images = tf.image.central_crop(
        images,
        central_fraction=crop_fraction
    )

    images = tf.image.resize(
        images,
        (IMG_SIZE, IMG_SIZE)
    )

    images = images / 255.0

    return images, labels


def apply_preprocessing(dataset, preprocessing):
    if preprocessing == "resize + grayscale_to_rgb":
        dataset = dataset.map(
            apply_efficientnet_preprocessing
        )

    elif preprocessing == "center_crop_0.90 + resize + grayscale":
        dataset = dataset.map(
            lambda x, y: apply_crop_cnn_preprocessing(
                x,
                y,
                crop_fraction=0.90
            )
        )

    elif preprocessing == "center_crop_0.82 + resize + grayscale":
        dataset = dataset.map(
            lambda x, y: apply_crop_cnn_preprocessing(
                x,
                y,
                crop_fraction=0.82
            )
        )

    else:
        raise ValueError(
            f"Unsupported preprocessing type: {preprocessing}"
        )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


def load_dataset_from_directory(directory, preprocessing, shuffle=True):
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        label_mode="int",
        shuffle=shuffle,
        seed=42
    )

    dataset = apply_preprocessing(
        dataset,
        preprocessing
    )

    return dataset


def load_training_dataset(preprocessing):
    original_train_dataset = load_dataset_from_directory(
        TRAIN_DATA_DIR,
        preprocessing,
        shuffle=True
    )

    verified_dataset = load_dataset_from_directory(
        VERIFIED_DATA_DIR,
        preprocessing,
        shuffle=True
    )

    train_dataset = original_train_dataset.concatenate(
        verified_dataset
    )

    train_dataset = train_dataset.shuffle(
        buffer_size=1000,
        seed=42
    )

    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return train_dataset


def load_test_dataset(preprocessing):
    test_dataset = load_dataset_from_directory(
        TEST_DATA_DIR,
        preprocessing,
        shuffle=False
    )

    return test_dataset


def calculate_classification_metrics(model, test_dataset):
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

    return (
        float(precision),
        float(recall),
        float(f1)
    )


def retrain_model(epochs=5):
    if not os.path.exists(TRAIN_DATA_DIR):
        raise FileNotFoundError(
            f"Original train dataset not found: {TRAIN_DATA_DIR}"
        )

    if not os.path.exists(TEST_DATA_DIR):
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DATA_DIR}"
        )

    removed_leaked_images = remove_test_leakage_from_verified_data()

    counts = count_verified_images()

    if (
            counts["covid"] < MIN_IMAGES_PER_CLASS
            or counts["noncovid"] < MIN_IMAGES_PER_CLASS
    ):
        raise ValueError(
            "Not enough verified images for retraining.\n"
            f"Need at least {MIN_IMAGES_PER_CLASS} covid "
            f"and {MIN_IMAGES_PER_CLASS} noncovid images.\n"
            f"Current after leakage cleanup: covid={counts['covid']}, "
            f"noncovid={counts['noncovid']}.\n"
            f"Removed leaked test images: {removed_leaked_images}."
        )

    active_model = get_active_model()

    if active_model is None:
        raise ValueError(
            "No active model found in database."
        )

    base_model_path = active_model["model_path"]
    base_model_name = active_model["model_name"]
    preprocessing = active_model["preprocessing"]

    if not os.path.exists(base_model_path):
        raise FileNotFoundError(
            f"Base model not found: {base_model_path}"
        )

    model = tf.keras.models.load_model(
        base_model_path
    )

    train_dataset = load_training_dataset(
        preprocessing
    )

    test_dataset = load_test_dataset(
        preprocessing
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=test_dataset
    )

    train_loss = float(
        history.history["loss"][-1]
    )

    train_accuracy = float(
        history.history["accuracy"][-1]
    )

    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        verbose=0
    )

    test_loss = float(test_loss)
    test_accuracy = float(test_accuracy)

    precision, recall, f1 = calculate_classification_metrics(
        model,
        test_dataset
    )

    active_accuracy = active_model.get("accuracy")
    active_loss = active_model.get("loss")
    active_f1 = active_model.get("f1_score")

    should_activate = False

    if active_f1 is None:
        if active_accuracy is None:
            should_activate = True

        elif test_accuracy > float(active_accuracy):
            should_activate = True

        elif (
                test_accuracy == float(active_accuracy)
                and active_loss is not None
                and test_loss < float(active_loss)
        ):
            should_activate = True

    else:
        if f1 > float(active_f1):
            should_activate = True

        elif (
                f1 == float(active_f1)
                and test_accuracy > float(active_accuracy or 0)
        ):
            should_activate = True

        elif (
                f1 == float(active_f1)
                and test_accuracy == float(active_accuracy or 0)
                and active_loss is not None
                and test_loss < float(active_loss)
        ):
            should_activate = True

    timestamp = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    safe_model_name = sanitize_filename(
        base_model_name
    )

    new_model_filename = (
        f"{safe_model_name}_retrained_{timestamp}.keras"
    )

    new_model_path = os.path.join(
        MODEL_DIR,
        new_model_filename
    )

    model.save(
        new_model_path
    )

    add_model(
        model_name=(
            f"{base_model_name} Retrained {timestamp}"
        ),
        model_type=active_model.get(
            "model_type",
            "cnn"
        ),
        model_path=new_model_path,
        accuracy=test_accuracy,
        loss=test_loss,
        precision_score=precision,
        recall_score=recall,
        f1_score=f1,
        epochs=epochs,
        dropout_rate=active_model.get(
            "dropout_rate"
        ),
        preprocessing=preprocessing,
        is_active=should_activate
    )

    return {
        "new_model_path": new_model_path,
        "verified_images": counts["total"],
        "covid_images": counts["covid"],
        "noncovid_images": counts["noncovid"],
        "removed_leaked_test_images": removed_leaked_images,
        "epochs": epochs,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "precision_score": precision,
        "recall_score": recall,
        "f1_score": f1,
        "previous_active_model": base_model_name,
        "previous_accuracy": active_accuracy,
        "previous_loss": active_loss,
        "previous_f1_score": active_f1,
        "became_active": should_activate
    }


if __name__ == "__main__":
    result = retrain_model(
        epochs=5
    )

    print(result)