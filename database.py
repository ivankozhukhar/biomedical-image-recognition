import os
import bcrypt
import mysql.connector
import shutil
from pathlib import Path
from dotenv import load_dotenv
from mysql.connector import Error


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME", "ct_diagnosis")
}


def hash_password(password):
    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")


def check_password(password, password_hash):
    return bcrypt.checkpw(
        password.encode("utf-8"),
        password_hash.encode("utf-8")
    )


def get_connection():
    try:
        return mysql.connector.connect(**DB_CONFIG)

    except Error as error:
        print("Database connection error:", error)
        return None


def create_tables():
    connection = get_connection()

    if connection is None:
        return

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(50) UNIQUE NOT NULL,
            password_hash VARCHAR(255) NOT NULL,
            role VARCHAR(20) NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT,
            patient_first_name VARCHAR(100),
            patient_last_name VARCHAR(100),
            image_path TEXT,
            predicted_class VARCHAR(20),
            confidence FLOAT,
            model_name VARCHAR(150),
            true_class VARCHAR(20),
            is_verified BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INT AUTO_INCREMENT PRIMARY KEY,
            model_name VARCHAR(150) NOT NULL,
            model_type VARCHAR(50) NOT NULL,
            model_path TEXT NOT NULL,
            accuracy FLOAT,
            loss FLOAT,
            precision_score FLOAT,
            recall_score FLOAT,
            f1_score FLOAT,
            epochs INT,
            dropout_rate FLOAT,
            preprocessing TEXT,
            is_active BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    cursor.close()
    connection.close()


def add_user(username, password, role="doctor"):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()
    password_hash = hash_password(password)

    try:
        cursor.execute(
            """
            INSERT INTO users (
                username,
                password_hash,
                role
            )
            VALUES (%s, %s, %s)
            """,
            (
                username,
                password_hash,
                role
            )
        )

        connection.commit()
        return True

    except Error as error:
        print("Add user error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def get_user_by_username(username):
    connection = get_connection()

    if connection is None:
        return None

    cursor = connection.cursor(dictionary=True)

    cursor.execute(
        """
        SELECT *
        FROM users
        WHERE username = %s
        """,
        (username,)
    )

    user = cursor.fetchone()

    cursor.close()
    connection.close()

    return user


def verify_user(username, password):
    user = get_user_by_username(username)

    if user is None:
        return None

    if check_password(password, user["password_hash"]):
        return user

    return None


def get_all_users():
    connection = get_connection()

    if connection is None:
        return []

    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT
            id,
            username,
            role
        FROM users
        ORDER BY id ASC
    """)

    users = cursor.fetchall()

    cursor.close()
    connection.close()

    return users


def delete_user(user_id):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT username
            FROM users
            WHERE id = %s
            """,
            (user_id,)
        )

        user = cursor.fetchone()

        if user is None:
            return False

        username = user["username"]
        safe_username = username.replace(" ", "_")

        user_upload_dir = os.path.join(
            "uploaded_images",
            f"user_{user_id}_{safe_username}"
        )

        if os.path.exists(user_upload_dir):
            shutil.rmtree(user_upload_dir)

        cursor.execute(
            """
            DELETE FROM predictions
            WHERE user_id = %s
            """,
            (user_id,)
        )

        cursor.execute(
            """
            DELETE FROM users
            WHERE id = %s
            """,
            (user_id,)
        )

        connection.commit()
        return True

    except Error as error:
        print("Delete user error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def save_prediction(
        user_id,
        patient_first_name,
        patient_last_name,
        image_path,
        predicted_class,
        confidence,
        model_name
):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO predictions (
                user_id,
                patient_first_name,
                patient_last_name,
                image_path,
                predicted_class,
                confidence,
                model_name
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                patient_first_name,
                patient_last_name,
                image_path,
                predicted_class,
                confidence,
                model_name
            )
        )

        connection.commit()
        return True

    except Error as error:
        print("Save prediction error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def update_patient_name(
        prediction_id,
        patient_first_name,
        patient_last_name
):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            UPDATE predictions
            SET
                patient_first_name = %s,
                patient_last_name = %s
            WHERE id = %s
            """,
            (
                patient_first_name,
                patient_last_name,
                prediction_id
            )
        )

        connection.commit()
        return True

    except Error as error:
        print("Update patient name error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def verify_prediction_label(
        prediction_id,
        true_class
):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            UPDATE predictions
            SET
                true_class = %s,
                is_verified = TRUE
            WHERE id = %s
            """,
            (
                true_class,
                prediction_id
            )
        )

        connection.commit()
        return True

    except Error as error:
        print("Verify prediction label error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def get_prediction_history(sort_by="created_at",sort_order="DESC"):
    connection = get_connection()
    if connection is None:
        return []
    allowed_sort_fields = {
        "created_at": "predictions.created_at",
        "patient_first_name": "predictions.patient_first_name",
        "patient_last_name": "predictions.patient_last_name",
        "confidence": "predictions.confidence",
        "predicted_class": "predictions.predicted_class",
        "username": "users.username"
    }
    allowed_sort_orders = [
        "ASC",
        "DESC"
    ]
    sort_column = allowed_sort_fields.get(
        sort_by,
        "predictions.created_at"
    )
    if sort_order not in allowed_sort_orders:
        sort_order = "DESC"
    cursor = connection.cursor(dictionary=True)
    query = f"""
        SELECT
            predictions.id,
            users.username,
            predictions.patient_first_name,
            predictions.patient_last_name,
            predictions.image_path,
            predictions.predicted_class,
            predictions.confidence,
            predictions.model_name,
            predictions.true_class,
            predictions.is_verified,
            predictions.created_at
        FROM predictions
        LEFT JOIN users
        ON predictions.user_id = users.id
        ORDER BY {sort_column} {sort_order}
    """
    cursor.execute(query)
    history = cursor.fetchall()
    cursor.close()
    connection.close()

    return history


def get_prediction_history_by_user(user_id,sort_by="created_at",sort_order="DESC"):
    connection = get_connection()
    if connection is None:
        return []
    allowed_sort_fields = {
        "created_at": "created_at",
        "patient_first_name": "patient_first_name",
        "patient_last_name": "patient_last_name",
        "confidence": "confidence",
        "predicted_class": "predicted_class"
    }

    allowed_sort_orders = [
        "ASC",
        "DESC"
    ]

    sort_column = allowed_sort_fields.get(
        sort_by,
        "created_at"
    )

    if sort_order not in allowed_sort_orders:
        sort_order = "DESC"

    cursor = connection.cursor(dictionary=True)

    query = f"""
        SELECT
            id,
            patient_first_name,
            patient_last_name,
            image_path,
            predicted_class,
            confidence,
            model_name,
            true_class,
            is_verified,
            created_at
        FROM predictions
        WHERE user_id = %s
        ORDER BY {sort_column} {sort_order}
    """

    cursor.execute(
        query,
        (user_id,)
    )

    history = cursor.fetchall()

    cursor.close()
    connection.close()

    return history


def get_verified_predictions():
    connection = get_connection()

    if connection is None:
        return []

    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT
            id,
            image_path,
            true_class
        FROM predictions
        WHERE is_verified = TRUE
        AND true_class IS NOT NULL
    """)

    verified_predictions = cursor.fetchall()

    cursor.close()
    connection.close()

    return verified_predictions


def add_model(
        model_name,
        model_type,
        model_path,
        accuracy=None,
        loss=None,
        precision_score=None,
        recall_score=None,
        f1_score=None,
        epochs=None,
        dropout_rate=None,
        preprocessing=None,
        is_active=False
):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()

    try:
        if is_active:
            cursor.execute("""
                UPDATE models
                SET is_active = FALSE
            """)

        cursor.execute(
            """
            INSERT INTO models (
                model_name,
                model_type,
                model_path,
                accuracy,
                loss,
                precision_score,
                recall_score,
                f1_score,
                epochs,
                dropout_rate,
                preprocessing,
                is_active
            )
            VALUES (
                %s, %s, %s,
                %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s
            )
            """,
            (
                model_name,
                model_type,
                model_path,
                accuracy,
                loss,
                precision_score,
                recall_score,
                f1_score,
                epochs,
                dropout_rate,
                preprocessing,
                is_active
            )
        )

        connection.commit()
        return True

    except Error as error:
        print("Add model error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def get_models():
    connection = get_connection()

    if connection is None:
        return []

    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT *
        FROM models
        ORDER BY accuracy DESC
    """)

    models = cursor.fetchall()

    cursor.close()
    connection.close()

    return models


def get_active_model():
    connection = get_connection()

    if connection is None:
        return None

    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT *
        FROM models
        WHERE is_active = TRUE
        ORDER BY
            COALESCE(f1_score, 0) DESC,
            COALESCE(accuracy, 0) DESC,
            COALESCE(loss, 999999) ASC,
            created_at DESC
        LIMIT 1
    """)

    model = cursor.fetchone()

    cursor.close()
    connection.close()

    return model


def set_active_model(model_id):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()

    try:
        cursor.execute("""
            UPDATE models
            SET is_active = FALSE
        """)

        cursor.execute(
            """
            UPDATE models
            SET is_active = TRUE
            WHERE id = %s
            """,
            (model_id,)
        )

        connection.commit()
        return True

    except Error as error:
        print("Set active model error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def delete_model(model_id):
    connection = get_connection()

    if connection is None:
        return False

    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            DELETE FROM models
            WHERE id = %s
            """,
            (model_id,)
        )

        connection.commit()
        return True

    except Error as error:
        print("Delete model error:", error)
        return False

    finally:
        cursor.close()
        connection.close()


def initialize_database():
    connection = get_connection()

    if connection is None:
        print("Database initialization failed.")
        return

    connection.close()
    create_tables()
    admin = get_user_by_username("admin")

    if admin is None:
        admin_password = os.getenv("ADMIN_PASSWORD")
        if not admin_password:
            raise RuntimeError("ADMIN_PASSWORD is not configured.")

        add_user(
            username="admin",
            password=admin_password,
            role="admin"
        )
        print("Default admin created.")

    print("Database initialized successfully.")


def main():
    initialize_database()


if __name__ == "__main__":
    main()