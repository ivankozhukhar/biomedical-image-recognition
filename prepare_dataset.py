import os
import shutil
import random
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATASET_DIR = "dataset"
CLASSES = {
    "covid": "data/CT_COVID",
    "noncovid": "data/CT_NonCOVID"
}
VALID_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
)


def collect_images(folder):
    images = []
    for root, _, files in os.walk(folder):
        for file in files:
            if "__MACOSX" in root:
                continue
            if file.startswith("._"):
                continue
            if file.lower().endswith(VALID_EXTENSIONS):
                images.append(
                    os.path.join(root, file)
                )
    return images


def create_dataset_structure():
    for split in ["train", "val", "test"]:
        for class_name in CLASSES.keys():
            os.makedirs(
                os.path.join(
                    DATASET_DIR,
                    split,
                    class_name
                ),
                exist_ok=True
            )


def copy_images(images, split, class_name):
    target_dir = os.path.join(
        DATASET_DIR,
        split,
        class_name
    )
    for image_path in images:
        filename = os.path.basename(image_path)
        destination = os.path.join(
            target_dir,
            filename
        )
        shutil.copy(
            image_path,
            destination
        )


def split_and_copy(images, class_name):
    train_images, temp_images = train_test_split(
        images,
        test_size=0.20,
        random_state=RANDOM_STATE,
        shuffle=True
    )
    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.50,
        random_state=RANDOM_STATE,
        shuffle=True
    )
    print(f"{class_name}:")
    print(f"Train: {len(train_images)}")
    print(f"Validation: {len(val_images)}")
    print(f"Test: {len(test_images)}")
    print()

    copy_images(
        train_images,
        "train",
        class_name
    )

    copy_images(
        val_images,
        "val",
        class_name
    )

    copy_images(
        test_images,
        "test",
        class_name
    )


def main():
    random.seed(RANDOM_STATE)
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    create_dataset_structure()
    for class_name, folder_name in CLASSES.items():
        if not os.path.exists(folder_name):
            raise FileNotFoundError(
                f"Folder not found: {folder_name}"
            )
        images = collect_images(folder_name)
        print(
            f"Found {len(images)} images for class '{class_name}'"
        )
        split_and_copy(
            images,
            class_name
        )
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()