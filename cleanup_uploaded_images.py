import os
import time

from config import UPLOAD_DIR


IMAGE_RETENTION_DAYS = 30

SECONDS_IN_DAY = 86400


def delete_old_uploaded_images():
    if not os.path.exists(UPLOAD_DIR):
        print("Upload directory does not exist.")
        return

    now = time.time()

    deleted_count = 0

    for root, dirs, files in os.walk(UPLOAD_DIR):

        for file in files:

            file_path = os.path.join(
                root,
                file
            )

            try:

                # Проверяем существует ли файл
                if not os.path.exists(file_path):
                    continue

                file_modified_time = os.path.getmtime(
                    file_path
                )

                age_seconds = (
                    now - file_modified_time
                )

                age_days = (
                    age_seconds / SECONDS_IN_DAY
                )

                if age_days > IMAGE_RETENTION_DAYS:

                    # Дополнительная защита
                    if os.path.exists(file_path):

                        os.remove(file_path)

                        deleted_count += 1

                        print(
                            f"Deleted: {file_path}"
                        )

            except Exception as error:

                print(
                    f"Error deleting {file_path}:",
                    error
                )

    print(
        f"\nCleanup completed. "
        f"Deleted files: {deleted_count}"
    )


if __name__ == "__main__":
    delete_old_uploaded_images()