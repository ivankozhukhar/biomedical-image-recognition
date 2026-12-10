import tensorflow as tf


def compile_model(model):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def add_dropout(layers, dropout_rate):
    if dropout_rate is not None and dropout_rate > 0:
        layers.append(
            tf.keras.layers.Dropout(dropout_rate)
        )


def get_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.04),
        tf.keras.layers.RandomContrast(0.1)
    ])


def build_dense_model(
        input_shape,
        num_classes,
        dropout_rate=0.15
):
    layers = [
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            256,
            activation="relu"
        )
    ]

    add_dropout(
        layers,
        dropout_rate
    )

    layers.extend([
        tf.keras.layers.Dense(
            128,
            activation="relu"
        )
    ])

    add_dropout(
        layers,
        dropout_rate
    )

    layers.append(
        tf.keras.layers.Dense(
            num_classes,
            activation="softmax"
        )
    )

    model = tf.keras.Sequential(
        layers
    )

    return compile_model(model)


def build_basic_cnn_model(
        input_shape,
        num_classes,
        dropout_rate=0.15
):
    layers = [
        tf.keras.layers.Input(
            shape=input_shape
        ),

        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        )
    ]

    add_dropout(
        layers,
        dropout_rate
    )

    layers.append(
        tf.keras.layers.Dense(
            num_classes,
            activation="softmax"
        )
    )

    model = tf.keras.Sequential(
        layers
    )

    return compile_model(model)


def build_cnn_augmented_model(
        input_shape,
        num_classes,
        dropout_rate=0.15
):
    layers = [
        tf.keras.layers.Input(
            shape=input_shape
        ),

        get_augmentation(),

        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        )
    ]

    add_dropout(
        layers,
        dropout_rate
    )

    layers.append(
        tf.keras.layers.Dense(
            num_classes,
            activation="softmax"
        )
    )

    model = tf.keras.Sequential(
        layers
    )

    return compile_model(model)


def build_cnn_augmented_batchnorm_model(
        input_shape,
        num_classes,
        dropout_rate=0.15
):
    layers = [
        tf.keras.layers.Input(
            shape=input_shape
        ),

        get_augmentation(),

        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Conv2D(
            256,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        )
    ]

    add_dropout(
        layers,
        dropout_rate
    )

    layers.append(
        tf.keras.layers.Dense(
            num_classes,
            activation="softmax"
        )
    )

    model = tf.keras.Sequential(
        layers
    )

    return compile_model(model)


def build_cnn_crop_082_augmented_batchnorm_model(
        input_shape,
        num_classes,
        dropout_rate=0.15
):
    return build_cnn_augmented_batchnorm_model(
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )


def build_cnn_crop_090_augmented_batchnorm_model(
        input_shape,
        num_classes,
        dropout_rate=0.15
):
    return build_cnn_augmented_batchnorm_model(
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )