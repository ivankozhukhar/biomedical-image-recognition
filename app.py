import sys
import os
import shutil
from datetime import datetime
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QMainWindow,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QComboBox,
    QTabWidget,
    QFormLayout,
    QInputDialog,
    QDialog
)
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import Qt
from config import (
    UPLOAD_DIR,
    VERIFIED_DATA_DIR
)
from database import (
    verify_user,
    save_prediction,
    initialize_database,
    get_prediction_history,
    get_prediction_history_by_user,
    add_user,
    delete_user,
    get_all_users,
    update_patient_name,
    verify_prediction_label
)
from predict_service import predict_image
from gradcam import generate_gradcam
from retrain_service import (
    retrain_model,
    count_verified_images
)
from cleanup_uploaded_images import delete_old_uploaded_images


class LoginWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Login")
        self.setFixedSize(350, 220)
        self.username_input = QLineEdit()
        self.username_input.setPlaceholderText("Username")

        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("Password")
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)

        self.login_button = QPushButton("Login")
        self.login_button.clicked.connect(self.login)

        layout = QVBoxLayout()
        layout.addWidget(QLabel("CT Diagnosis System"))
        layout.addWidget(self.username_input)
        layout.addWidget(self.password_input)
        layout.addWidget(self.login_button)

        self.setLayout(layout)

    def login(self):
        username = self.username_input.text().strip()
        password = self.password_input.text().strip()
        user = verify_user(username, password)
        if user is None:
            QMessageBox.warning(
                self,
                "Login failed",
                "Invalid username or password"
            )
            return

        self.main_window = MainWindow(user)
        self.main_window.show()
        self.close()


class MainWindow(QMainWindow):
    def __init__(self, user):
        super().__init__()

        self.user = user
        self.image_path = None
        self.history_records = []
        self.hidden_history_cutoff = None
        self.setWindowTitle("Biomedical Image Recognition")
        self.setMinimumSize(1250, 780)

        self.tabs = QTabWidget()

        self.prediction_tab = QWidget()
        self.history_tab = QWidget()

        self.tabs.addTab(self.prediction_tab, "Prediction")
        self.tabs.addTab(self.history_tab, "History")

        if self.user["role"] == "admin":
            self.admin_tab = QWidget()
            self.tabs.addTab(self.admin_tab, "Admin panel")
            self.setup_admin_tab()

        self.setup_prediction_tab()
        self.setup_history_tab()

        self.setCentralWidget(self.tabs)

    def setup_prediction_tab(self):
        self.user_label = QLabel(
            f"Logged in as: {self.user['username']} ({self.user['role']})"
        )

        self.first_name_input = QLineEdit()
        self.first_name_input.setPlaceholderText("Patient first name")

        self.last_name_input = QLineEdit()
        self.last_name_input.setPlaceholderText("Patient last name")

        self.model_choice_combo = None

        if self.user["role"] == "admin":
            self.model_choice_combo = QComboBox()
            self.model_choice_combo.addItems([
                "Final model",
                "ML"
            ])

        self.image_label = QLabel("No image selected")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setFixedHeight(350)

        self.result_label = QLabel("Prediction: -")
        self.confidence_label = QLabel("Confidence: -")
        self.model_label = QLabel("Model: -")

        self.upload_button = QPushButton("Upload CT Image")
        self.upload_button.clicked.connect(self.upload_image)

        self.predict_button = QPushButton("Predict")
        self.predict_button.clicked.connect(self.run_prediction)

        self.explanation_button = QPushButton("Show AI explanation")
        self.explanation_button.clicked.connect(self.show_ai_explanation)

        self.logout_button = QPushButton("Logout")
        self.logout_button.clicked.connect(self.logout)

        patient_layout = QHBoxLayout()
        patient_layout.addWidget(self.first_name_input)
        patient_layout.addWidget(self.last_name_input)

        model_layout = QHBoxLayout()

        if self.user["role"] == "admin":
            model_layout.addWidget(QLabel("Model type:"))
            model_layout.addWidget(self.model_choice_combo)
        else:
            model_layout.addWidget(
                QLabel("Model: EfficientNetB0 final model")
            )

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.upload_button)
        button_layout.addWidget(self.predict_button)
        button_layout.addWidget(self.explanation_button)
        button_layout.addWidget(self.logout_button)

        layout = QVBoxLayout()
        layout.addWidget(self.user_label)
        layout.addLayout(patient_layout)
        layout.addLayout(model_layout)
        layout.addWidget(self.image_label)
        layout.addLayout(button_layout)
        layout.addWidget(self.result_label)
        layout.addWidget(self.confidence_label)
        layout.addWidget(self.model_label)

        self.prediction_tab.setLayout(layout)

    def setup_history_tab(self):
        self.sort_by_combo = QComboBox()
        self.sort_by_combo.addItems([
            "created_at",
            "patient_first_name",
            "patient_last_name",
            "confidence",
            "predicted_class"
        ])

        self.sort_order_combo = QComboBox()
        self.sort_order_combo.addItems([
            "DESC",
            "ASC"
        ])

        self.refresh_history_button = QPushButton("Refresh history")
        self.refresh_history_button.clicked.connect(self.load_history)

        self.hide_old_history_button = QPushButton("Hide old history")
        self.hide_old_history_button.clicked.connect(self.hide_old_history)

        self.view_full_history_button = QPushButton("View full history")
        self.view_full_history_button.clicked.connect(self.view_full_history)

        self.edit_patient_button = QPushButton("Edit patient name")
        self.edit_patient_button.clicked.connect(self.edit_patient_name)

        self.view_image_button = QPushButton("View image")
        self.view_image_button.clicked.connect(self.view_selected_image)

        self.true_class_combo = QComboBox()
        self.true_class_combo.addItems([
            "covid",
            "noncovid"
        ])

        self.confirm_label_button = QPushButton("Confirm label")
        self.confirm_label_button.clicked.connect(self.confirm_selected_label)

        sort_layout = QHBoxLayout()
        sort_layout.addWidget(QLabel("Sort by:"))
        sort_layout.addWidget(self.sort_by_combo)
        sort_layout.addWidget(QLabel("Order:"))
        sort_layout.addWidget(self.sort_order_combo)
        sort_layout.addWidget(self.refresh_history_button)
        sort_layout.addWidget(self.hide_old_history_button)
        sort_layout.addWidget(self.view_full_history_button)
        sort_layout.addWidget(self.edit_patient_button)
        sort_layout.addWidget(self.view_image_button)
        sort_layout.addWidget(QLabel("True class:"))
        sort_layout.addWidget(self.true_class_combo)
        sort_layout.addWidget(self.confirm_label_button)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(
            "Search by patient name, username or class"
        )

        self.search_button = QPushButton("Search")
        self.search_button.clicked.connect(self.load_history)

        self.clear_search_button = QPushButton("Clear")
        self.clear_search_button.clicked.connect(self.clear_search)

        search_layout = QHBoxLayout()
        search_layout.addWidget(QLabel("Search:"))
        search_layout.addWidget(self.search_input)
        search_layout.addWidget(self.search_button)
        search_layout.addWidget(self.clear_search_button)

        self.history_table = QTableWidget()
        self.history_table.setColumnCount(10)

        self.history_table.setHorizontalHeaderLabels([
            "Image",
            "Username",
            "Patient first name",
            "Patient last name",
            "Prediction",
            "Confidence",
            "True class",
            "Verified",
            "Model",
            "Date"
        ])

        self.history_table.setColumnWidth(0, 120)
        self.history_table.setColumnWidth(1, 120)
        self.history_table.setColumnWidth(2, 140)
        self.history_table.setColumnWidth(3, 140)
        self.history_table.setColumnWidth(4, 100)
        self.history_table.setColumnWidth(5, 100)
        self.history_table.setColumnWidth(6, 100)
        self.history_table.setColumnWidth(7, 90)
        self.history_table.setColumnWidth(8, 260)
        self.history_table.setColumnWidth(9, 160)

        layout = QVBoxLayout()
        layout.addLayout(sort_layout)
        layout.addLayout(search_layout)
        layout.addWidget(self.history_table)

        self.history_tab.setLayout(layout)

        self.load_history()

    def setup_admin_tab(self):
        self.new_username_input = QLineEdit()
        self.new_username_input.setPlaceholderText("New username")

        self.new_password_input = QLineEdit()
        self.new_password_input.setPlaceholderText("New password")
        self.new_password_input.setEchoMode(QLineEdit.EchoMode.Password)

        self.new_role_combo = QComboBox()
        self.new_role_combo.addItems([
            "doctor",
            "admin"
        ])

        self.add_user_button = QPushButton("Add user")
        self.add_user_button.clicked.connect(self.add_new_user)

        form = QFormLayout()
        form.addRow("Username:", self.new_username_input)
        form.addRow("Password:", self.new_password_input)
        form.addRow("Role:", self.new_role_combo)
        form.addRow(self.add_user_button)

        self.users_table = QTableWidget()

        # 4 колонки
        self.users_table.setColumnCount(4)

        # Добавили №
        self.users_table.setHorizontalHeaderLabels([
            "№",
            "ID",
            "Username",
            "Role"
        ])

        self.users_table.setColumnWidth(0, 60)
        self.users_table.setColumnWidth(1, 80)
        self.users_table.setColumnWidth(2, 180)
        self.users_table.setColumnWidth(3, 120)

        self.users_table.setColumnHidden(1, True)

        self.delete_user_button = QPushButton("Delete selected user")
        self.delete_user_button.clicked.connect(self.delete_selected_user)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.delete_user_button)

        self.verified_count_label = QLabel(
            f"Verified images: {count_verified_images()}"
        )

        self.retrain_button = QPushButton("Retrain active model")
        self.retrain_button.clicked.connect(self.retrain_cnn_model)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addWidget(self.users_table)
        layout.addLayout(button_layout)
        layout.addWidget(self.verified_count_label)
        layout.addWidget(self.retrain_button)

        self.admin_tab.setLayout(layout)

        self.load_users()

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select CT Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
        )

        if not file_path:
            return

        self.image_path = file_path

        pixmap = QPixmap(file_path)

        if pixmap.isNull():
            self.image_label.setText(file_path)
            return

        pixmap = pixmap.scaled(
            500,
            350,
            Qt.AspectRatioMode.KeepAspectRatio
        )

        self.image_label.setPixmap(pixmap)

    def copy_uploaded_image(self, source_path):
        safe_username = self.user["username"].replace(" ", "_")

        user_folder = os.path.join(
            UPLOAD_DIR,
            f"user_{self.user['id']}_{safe_username}"
        )

        os.makedirs(user_folder, exist_ok=True)

        original_name = os.path.basename(source_path)

        timestamp = datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )

        destination_path = os.path.join(
            user_folder,
            f"{timestamp}_{original_name}"
        )

        shutil.copy(
            source_path,
            destination_path
        )

        return destination_path

    def copy_verified_image(self, source_path, true_class):
        filename = os.path.basename(source_path)

        for class_name in ["covid", "noncovid"]:
            class_folder = os.path.join(
                VERIFIED_DATA_DIR,
                class_name
            )

            old_path = os.path.join(
                class_folder,
                filename
            )

            if os.path.exists(old_path):
                os.remove(old_path)

        target_folder = os.path.join(
            VERIFIED_DATA_DIR,
            true_class
        )

        os.makedirs(target_folder, exist_ok=True)

        destination_path = os.path.join(
            target_folder,
            filename
        )

        shutil.copy(
            source_path,
            destination_path
        )

        return destination_path

    def run_prediction(self):
        if self.image_path is None:
            QMessageBox.warning(
                self,
                "No image",
                "Please upload an image first."
            )
            return

        patient_first_name = self.first_name_input.text().strip()
        patient_last_name = self.last_name_input.text().strip()

        if not patient_first_name or not patient_last_name:
            QMessageBox.warning(
                self,
                "Patient data missing",
                "Please enter patient first name and last name."
            )
            return

        try:
            if (
                    self.user["role"] == "admin"
                    and self.model_choice_combo is not None
            ):
                model_type = (
                    "ml"
                    if self.model_choice_combo.currentText() == "ML"
                    else "cnn"
                )
            else:
                model_type = "cnn"

            result = predict_image(
                self.image_path,
                model_type=model_type
            )

            predicted_class = result["predicted_class"]
            confidence = result.get("confidence")
            model_name = result["model_name"]

            saved_image_path = self.copy_uploaded_image(
                self.image_path
            )

            confidence_text = (
                f"{confidence:.4f}"
                if confidence is not None
                else "N/A"
            )

            self.result_label.setText(
                f"Prediction: {predicted_class}"
            )

            self.confidence_label.setText(
                f"Confidence: {confidence_text}"
            )

            self.model_label.setText(
                f"Model: {model_name}"
            )

            save_prediction(
                user_id=self.user["id"],
                patient_first_name=patient_first_name,
                patient_last_name=patient_last_name,
                image_path=saved_image_path,
                predicted_class=predicted_class,
                confidence=confidence if confidence is not None else 0.0,
                model_name=model_name
            )

            self.load_history()

            QMessageBox.information(
                self,
                "Prediction saved",
                "Prediction and image were successfully saved."
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Prediction error",
                str(error)
            )

    def load_history(self):
        sort_by = self.sort_by_combo.currentText()
        sort_order = self.sort_order_combo.currentText()
        if self.user["role"] == "admin":
            history = get_prediction_history(
                sort_by=sort_by,
                sort_order=sort_order
            )
        else:
            history = get_prediction_history_by_user(
                user_id=self.user["id"],
                sort_by=sort_by,
                sort_order=sort_order
            )
        if self.hidden_history_cutoff is not None:
            filtered_history = []
            for item in history:
                created_at = item.get("created_at")
                if created_at is not None and created_at >= self.hidden_history_cutoff:
                    filtered_history.append(item)
            history = filtered_history
        search_text = self.search_input.text().strip().lower()
        if search_text:
            history = self.filter_history(
                history,
                search_text
            )
        self.history_records = history
        self.history_table.setRowCount(len(history))

        for row, item in enumerate(history):
            self.set_history_image_cell(row, item)
            self.set_history_text_cells(row, item)
            self.history_table.setRowHeight(row, 100)

    def hide_old_history(self):
        self.hidden_history_cutoff = datetime.now()
        self.load_history()

        QMessageBox.information(
            self,
            "History hidden",
            "Old predictions were hidden."
        )

    def view_full_history(self):
        self.hidden_history_cutoff = None
        self.load_history()

    def filter_history(self, history, search_text):
        filtered_history = []
        for item in history:
            username = str(item.get("username", self.user["username"])).lower()
            first_name = str(item.get("patient_first_name", "")).lower()
            last_name = str(item.get("patient_last_name", "")).lower()
            predicted_class = str(item.get("predicted_class", "")).lower()
            true_class = str(item.get("true_class", "")).lower()
            if (
                    search_text in username
                    or search_text in first_name
                    or search_text in last_name
                    or search_text == predicted_class
            ):
                filtered_history.append(item)

        return filtered_history

    def set_history_image_cell(self, row, item):
        image_path = item.get("image_path")

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        pixmap = QPixmap(image_path)

        if not pixmap.isNull():
            pixmap = pixmap.scaled(
                90,
                90,
                Qt.AspectRatioMode.KeepAspectRatio
            )

            image_label.setPixmap(pixmap)

        else:
            image_label.setText("No image")

        self.history_table.setCellWidget(
            row,
            0,
            image_label
        )

    def set_history_text_cells(self, row, item):
        username = item.get(
            "username",
            self.user["username"]
        )

        confidence = item.get("confidence")

        confidence_text = (
            f"{confidence:.4f}"
            if confidence is not None
            else "-"
        )

        verified_text = (
            "Yes"
            if item.get("is_verified")
            else "No"
        )

        values = [
            username,
            item.get("patient_first_name"),
            item.get("patient_last_name"),
            item.get("predicted_class"),
            confidence_text,
            item.get("true_class"),
            verified_text,
            item.get("model_name"),
            str(item.get("created_at"))
        ]

        for col, value in enumerate(values, start=1):
            self.history_table.setItem(
                row,
                col,
                QTableWidgetItem(str(value))
            )

    def confirm_selected_label(self):
        selected_row = self.history_table.currentRow()

        if selected_row < 0:
            QMessageBox.warning(
                self,
                "No record selected",
                "Please select a prediction record."
            )
            return

        item = self.history_records[selected_row]

        prediction_id = item.get("id")
        image_path = item.get("image_path")
        true_class = self.true_class_combo.currentText()

        success = verify_prediction_label(
            prediction_id=prediction_id,
            true_class=true_class
        )

        if not success:
            QMessageBox.warning(
                self,
                "Error",
                "Could not verify prediction label."
            )
            return

        self.copy_verified_image(
            image_path,
            true_class
        )

        if hasattr(self, "verified_count_label"):
            self.verified_count_label.setText(
                f"Verified images: {count_verified_images()}"
            )

        QMessageBox.information(
            self,
            "Label confirmed",
            "Image was added to verified training data."
        )

        self.load_history()

    def retrain_cnn_model(self):
        try:
            result = retrain_model(
                epochs=5
            )

            self.verified_count_label.setText(
                f"Verified images: {count_verified_images()}"
            )

            QMessageBox.information(
                self,
                "Retraining completed",
                (
                    f"New model saved:\n"
                    f"{result['new_model_path']}\n\n"

                    f"Verified images used: "
                    f"{result['verified_images']}\n"

                    f"COVID images: "
                    f"{result['covid_images']}\n"

                    f"Non-COVID images: "
                    f"{result['noncovid_images']}\n"

                    f"Removed leaked test images: "
                    f"{result['removed_leaked_test_images']}\n\n"

                    f"Train accuracy: "
                    f"{result['train_accuracy']:.4f}\n"

                    f"Train loss: "
                    f"{result['train_loss']:.4f}\n"

                    f"Test accuracy: "
                    f"{result['test_accuracy']:.4f}\n"

                    f"Test loss: "
                    f"{result['test_loss']:.4f}\n\n"

                    f"Precision: "
                    f"{result['precision_score']:.4f}\n"

                    f"Recall: "
                    f"{result['recall_score']:.4f}\n"

                    f"F1-score: "
                    f"{result['f1_score']:.4f}\n\n"

                    f"Previous active model:\n"
                    f"{result['previous_active_model']}\n\n"

                    f"Previous accuracy: "
                    f"{result['previous_accuracy']}\n"

                    f"Previous loss: "
                    f"{result['previous_loss']}\n\n"

                    f"Previous F1-score: "
                    f"{result['previous_f1_score']}\n\n"

                    f"Became active: "
                    f"{result['became_active']}"
                )
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Retraining error",
                str(error)
            )

    def clear_search(self):
        self.search_input.clear()
        self.load_history()

    def view_selected_image(self):
        selected_row = self.history_table.currentRow()

        if selected_row < 0:
            QMessageBox.warning(
                self,
                "No record selected",
                "Please select a prediction record."
            )
            return

        item = self.history_records[selected_row]
        image_path = item.get("image_path")

        pixmap = QPixmap(image_path)

        if pixmap.isNull():
            QMessageBox.warning(
                self,
                "Image error",
                "Could not open saved image."
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Prediction image")
        dialog.setMinimumSize(750, 550)

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        pixmap = pixmap.scaled(
            700,
            500,
            Qt.AspectRatioMode.KeepAspectRatio
        )

        image_label.setPixmap(pixmap)

        layout = QVBoxLayout()
        layout.addWidget(image_label)

        dialog.setLayout(layout)
        dialog.exec()

    def edit_patient_name(self):
        selected_row = self.history_table.currentRow()

        if selected_row < 0:
            QMessageBox.warning(
                self,
                "No record selected",
                "Please select a prediction record."
            )
            return

        item = self.history_records[selected_row]

        prediction_id = item.get("id")
        first_name = item.get("patient_first_name", "")
        last_name = item.get("patient_last_name", "")

        new_first_name, ok_first = QInputDialog.getText(
            self,
            "Edit first name",
            "Patient first name:",
            text=first_name
        )

        if not ok_first:
            return

        new_last_name, ok_last = QInputDialog.getText(
            self,
            "Edit last name",
            "Patient last name:",
            text=last_name
        )

        if not ok_last:
            return

        success = update_patient_name(
            prediction_id=prediction_id,
            patient_first_name=new_first_name.strip(),
            patient_last_name=new_last_name.strip()
        )

        if success:
            QMessageBox.information(
                self,
                "Updated",
                "Patient name was updated successfully."
            )

            self.load_history()

        else:
            QMessageBox.warning(
                self,
                "Error",
                "Could not update patient name."
            )

    def load_users(self):
        users = get_all_users()

        self.users_table.setRowCount(len(users))

        for row, user in enumerate(users):
            self.users_table.setItem(
                row,
                0,
                QTableWidgetItem(str(row + 1))
            )
            self.users_table.setItem(
                row,
                1,
                QTableWidgetItem(str(user["id"]))
            )
            self.users_table.setItem(
                row,
                2,
                QTableWidgetItem(user["username"])
            )
            self.users_table.setItem(
                row,
                3,
                QTableWidgetItem(user["role"])
        )

    def add_new_user(self):
        username = self.new_username_input.text().strip()
        password = self.new_password_input.text().strip()
        role = self.new_role_combo.currentText()

        if not username or not password:
            QMessageBox.warning(
                self,
                "Missing data",
                "Please enter username and password."
            )
            return

        success = add_user(
            username=username,
            password=password,
            role=role
        )

        if success:
            QMessageBox.information(
                self,
                "User added",
                "User was added successfully."
            )

            self.new_username_input.clear()
            self.new_password_input.clear()
            self.load_users()

        else:
            QMessageBox.warning(
                self,
                "Error",
                "Could not add user."
            )

    def delete_selected_user(self):
        selected_row = self.users_table.currentRow()

        if selected_row < 0:
            QMessageBox.warning(
                self,
                "No user selected",
                "Please select a user."
            )
            return

        user_id = int(
            self.users_table.item(selected_row, 1).text()
        )

        if user_id == self.user["id"]:
            QMessageBox.warning(
                self,
                "Action denied",
                "You cannot delete your own account."
            )
            return

        success = delete_user(user_id)

        if success:
            QMessageBox.information(
                self,
                "User deleted",
                "User was deleted successfully."
            )

            self.load_users()
            self.load_history()

        else:
            QMessageBox.warning(
                self,
                "Error",
                "Could not delete user."
            )

    def show_ai_explanation(self):
        if self.image_path is None:
            QMessageBox.warning(
                self,
                "No image",
                "Please upload an image first."
            )
            return

        try:
            result = generate_gradcam(
                self.image_path
            )

            gradcam_path = result[
                "gradcam_path"
            ]

            pixmap = QPixmap(
                gradcam_path
            )

            if pixmap.isNull():
                QMessageBox.warning(
                    self,
                    "Grad-CAM error",
                    "Could not open explanation image."
                )
                return

            dialog = QDialog(self)
            dialog.setWindowTitle("AI explanation")
            dialog.setMinimumSize(850, 700)

            image_label = QLabel()
            image_label.setAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            pixmap = pixmap.scaled(
                800,
                600,
                Qt.AspectRatioMode.KeepAspectRatio
            )

            image_label.setPixmap(
                pixmap
            )

            info_label = QLabel(
                (
                    f"Predicted class: "
                    f"{result['predicted_class']}\n"
                    f"Confidence: "
                    f"{result['service_confidence']:.4f}\n"
                    f"Last conv layer: "
                    f"{result['last_conv_layer']}"
                )
            )

            layout = QVBoxLayout()
            layout.addWidget(image_label)
            layout.addWidget(info_label)

            dialog.setLayout(layout)
            dialog.exec()

        except Exception as error:
            QMessageBox.critical(
                self,
                "AI explanation error",
                str(error)
            )

    def logout(self):
        self.login_window = LoginWindow()
        self.login_window.show()
        self.close()


def main():
    initialize_database()
    delete_old_uploaded_images()
    app = QApplication(sys.argv)

    login_window = LoginWindow()
    login_window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()