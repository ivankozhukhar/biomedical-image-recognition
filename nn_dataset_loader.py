import tensorflow as tf
from config import (
    IMG_SIZE,
    BATCH_SIZE,
    RANDOM_STATE,
    DATASET_DIR
)


def load_nn_datasets():
    train_ds = (
        tf.keras.utils.image_dataset_from_directory(
            f"{DATASET_DIR}/train",
            seed=RANDOM_STATE,
            image_size=(
                IMG_SIZE,
                IMG_SIZE
            ),
            batch_size=BATCH_SIZE,
            color_mode="grayscale"
        )
    )
    val_ds = (
        tf.keras.utils.image_dataset_from_directory(
            f"{DATASET_DIR}/val",
            seed=RANDOM_STATE,
            image_size=(
                IMG_SIZE,
                IMG_SIZE
            ),
            batch_size=BATCH_SIZE,
            color_mode="grayscale"
        )
    )
    test_ds = (
        tf.keras.utils.image_dataset_from_directory(
            f"{DATASET_DIR}/test",
            seed=RANDOM_STATE,
            image_size=(
                IMG_SIZE,
                IMG_SIZE
            ),
            batch_size=BATCH_SIZE,
            color_mode="grayscale",
            shuffle=False
        )
    )

    class_names = train_ds.class_names
    normalization_layer = (
        tf.keras.layers.Rescaling(1.0 / 255)
    )
    train_ds = train_ds.map(
        lambda x, y:
        (normalization_layer(x), y)
    )
    val_ds = val_ds.map(
        lambda x, y:
        (normalization_layer(x), y)
    )
    test_ds = test_ds.map(
        lambda x, y:
        (normalization_layer(x), y)
    )
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(
        AUTOTUNE
    )
    val_ds = val_ds.prefetch(
        AUTOTUNE
    )
    test_ds = test_ds.prefetch(
        AUTOTUNE
    )
    return (
        train_ds,
        val_ds,
        test_ds,
        class_names
    )