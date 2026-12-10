import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from preprocessing import preprocess_for_ml
from features import extract_combined_features


VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


def get_class_names(split_dir):
    return sorted([
        folder
        for folder in os.listdir(split_dir)
        if os.path.isdir(
            os.path.join(split_dir, folder)
        )
    ])


def load_ml_dataset_split(
        split_dir,
        preprocessing_method,
        img_size
):
    x_data = []
    y_data = []

    class_names = get_class_names(split_dir)
    for class_name in class_names:
        class_dir = os.path.join(
            split_dir,
            class_name
        )

        for filename in os.listdir(class_dir):
            if filename.lower().endswith(
                    VALID_EXTENSIONS
            ):
                path = os.path.join(
                    class_dir,
                    filename
                )
                image = preprocess_for_ml(
                    path,
                    method=preprocessing_method,
                    img_size=img_size
                )
                features = (
                    extract_combined_features(image)
                )
                x_data.append(features)
                y_data.append(class_name)
    return (
        np.array(x_data),
        np.array(y_data),
        class_names
    )


def load_full_ml_dataset(
        dataset_dir,
        preprocessing_method,
        img_size
):
    train_dir = os.path.join(
        dataset_dir,
        "train"
    )
    test_dir = os.path.join(
        dataset_dir,
        "test"
    )
    x_train, y_train, class_names = (
        load_ml_dataset_split(
            train_dir,
            preprocessing_method,
            img_size
        )
    )
    x_test, y_test, _ = (
        load_ml_dataset_split(
            test_dir,
            preprocessing_method,
            img_size
        )
    )
    encoder = LabelEncoder()
    encoder.fit(class_names)
    y_train = encoder.transform(y_train)
    y_test = encoder.transform(y_test)
    return (
        x_train,
        y_train,
        x_test,
        y_test,
        class_names
    )