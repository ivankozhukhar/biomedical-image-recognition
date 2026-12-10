
# Biomedical Image Recognition System

A desktop application for biomedical CT image classification developed as a bachelor's thesis project.

The system uses machine learning and deep learning algorithms to classify chest CT images into COVID and NON-COVID categories. It integrates image preprocessing, model training, prediction management, explainable AI, and database technologies into a single application.

## Features
- Binary classification of chest CT images.
- User authentication and role-based access control.
- Image preprocessing and feature extraction.
- Prediction history with filtering and sorting.
- Prediction confidence scores.
- Manual verification of predicted classes.
- Model retraining using verified images.
- Automatic selection of improved models.
- Grad-CAM visualization for model interpretability.
- MySQL database integration.
- Automatic cleanup of outdated uploaded images.

## Tech Stack
| Category | Technologies |

| Programming Language | Python 3.11.9 |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Scikit-image |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib |
| GUI | PyQt6 |
| Database | MySQL |
| Security | bcrypt, python-dotenv |

## Machine Learning Models

The project investigates and compares several machine learning and deep learning approaches:

- Support Vector Machine (SVM)
- Random Forest
- Dense Neural Network
- Convolutional Neural Network (CNN)
- CNN with Dropout
- CNN with Data Augmentation
- CNN with Batch Normalization
- EfficientNetB0 with Transfer Learning and Fine-Tuning

Various preprocessing techniques were evaluated, including Canny, Sobel, Laplacian, Prewitt, and Otsu thresholding.

## Experimental Results

| Model | Accuracy |

| Classical Machine Learning | 84.21% |
| Dense Neural Network | 68.42% |
| CNN | 88.16% |
| CNN + Augmentation | 85.53% |
| CNN + Augmentation + BatchNorm | 61.84% |
| CNN + Crop + Augmentation + BatchNorm | 81.58% |

![Model Comparison](docs/results/final_model_comparison.png)

[Detailed Comparison Results](docs/results/final_comparison.json)

### EfficientNetB0

An additional experiment was conducted using EfficientNetB0 with transfer learning and fine-tuning on an expanded dataset.

| Metric | Recorded Result |

| Accuracy | 95.76% |
| Precision (macro average) | 0.96 |
| Recall (macro average) | 0.96 |
| F1-score (macro average) | 0.96 |
| Evaluation Images | 495 |
| Training Epochs | 18 |
| Dropout Rate | 0.10 |

![Confusion Matrix](docs/results/external_confusion_matrix.png)

[Classification Report](docs/results/external_classification_report.txt)

The EfficientNetB0 experiment was conducted under a different evaluation setup and is reported separately.

## Installation
### Prerequisites

- Python 3.11
- MySQL Server
- Git

### 1. Clone the repository

```bash
git clone https://github.com/ivankozhukhar/biomedical-image-recognition.git
cd biomedical-image-recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows (CMD):

```cmd
.venv\Scripts\activate.bat
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a copy of `.env.example` named `.env` and configure your database credentials:

```ini
DB_HOST=localhost
DB_USER=your_database_user
DB_PASSWORD=your_database_password
DB_NAME=ct_diagnosis
ADMIN_PASSWORD=your_admin_password
```

### 5. Set up the database

Create a MySQL database:

```sql
CREATE DATABASE ct_diagnosis;
```

Initialize the database tables:

```bash
python database.py
```

## Usage

Launch the application:

```bash
python app.py
```

The application supports two user roles:

- **Doctor:** upload images, perform classification, view prediction history, and verify predicted classes.
- **Administrator:** manage users, access prediction records, and initiate model retraining.

A compatible trained model must be available in the `saved_models/` directory and registered in the database to perform image classification.

## Screenshots

### Login Window

![Login Window](docs/screenshots/login.png)

### Prediction Window

![Prediction Window](docs/screenshots/prediction.png)

### Prediction History

![Prediction History](docs/screenshots/history.png)

### Administration Panel

![Administration Panel](docs/screenshots/admin_panel.png)

## Datasets and Trained Models

The project uses chest CT images for binary classification of COVID and NON-COVID cases.

The additional dataset is believed to be the SARS-CoV-2 CT-Scan Dataset containing 2,481 images.

[Kaggle — SARS-CoV-2 CT-Scan Dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset)

The original dataset's provenance and redistribution permissions require further confirmation.

Medical images and trained model files are not included in this repository. Training scripts and model architectures are provided in the source code.

## Limitations

- The application is intended for educational and research purposes.
- The system has not been clinically validated.
- The external evaluation dataset was also used for validation during training. Therefore, the reported accuracy of 95.76% does not represent a fully independent test result.
- Trained model weights and medical datasets are not included.
- Installation in a clean environment has not yet been fully verified.
- The application must not be used for clinical diagnosis.

## License

A public software license has not yet been assigned to this project.

Third-party datasets and libraries are subject to their respective licenses and terms of use.

## Author

**Ivan Kozhukhar**

Developed as a bachelor's thesis project.

Interests: Data Science, Machine Learning, Deep Learning, Computer Vision, and Artificial Intelligence.

# Biomedical Image Recognition System

A desktop application for biomedical CT image classification developed as a bachelor's thesis project.

The system uses machine learning and deep learning algorithms to classify chest CT images into COVID and NON-COVID categories. It integrates image preprocessing, model training, prediction management, explainable AI, and database technologies into a single application.

## Features

- Binary classification of chest CT images.
- User authentication and role-based access control.
- Image preprocessing and feature extraction.
- Prediction history with filtering and sorting.
- Prediction confidence scores.
- Manual verification of predicted classes.
- Model retraining using verified images.
- Automatic selection of improved models.
- Grad-CAM visualization for model interpretability.
- MySQL database integration.
- Automatic cleanup of outdated uploaded images.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11.9 |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Scikit-image |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib |
| GUI | PyQt6 |
| Database | MySQL |
| Security | bcrypt, python-dotenv |

## Machine Learning Models

The project investigates and compares several machine learning and deep learning approaches:

- Support Vector Machine (SVM)
- Random Forest
- Dense Neural Network
- Convolutional Neural Network (CNN)
- CNN with Dropout
- CNN with Data Augmentation
- CNN with Batch Normalization
- EfficientNetB0 with Transfer Learning and Fine-Tuning

Various preprocessing techniques were evaluated, including Canny, Sobel, Laplacian, Prewitt, and Otsu thresholding.

## Experimental Results

| Model | Accuracy |
|---|---:|
| Classical Machine Learning | 84.21% |
| Dense Neural Network | 68.42% |
| CNN | 88.16% |
| CNN + Augmentation | 85.53% |
| CNN + Augmentation + BatchNorm | 61.84% |
| CNN + Crop + Augmentation + BatchNorm | 81.58% |

![Model Comparison](docs/results/final_model_comparison.png)

[Detailed Comparison Results](docs/results/final_comparison.json)

### EfficientNetB0

An additional experiment was conducted using EfficientNetB0 with transfer learning and fine-tuning on an expanded dataset.

| Metric | Recorded Result |
|---|---:|
| Accuracy | 95.76% |
| Precision (macro average) | 0.96 |
| Recall (macro average) | 0.96 |
| F1-score (macro average) | 0.96 |
| Evaluation Images | 495 |
| Training Epochs | 18 |
| Dropout Rate | 0.10 |

![Confusion Matrix](docs/results/external_confusion_matrix.png)

[Classification Report](docs/results/external_classification_report.txt)

The EfficientNetB0 experiment was conducted under a different evaluation setup and is reported separately.

## Installation

### Prerequisites

- Python 3.11
- MySQL Server
- Git

### 1. Clone the repository

```bash
git clone <repository-url>
cd biomedical-image-recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows (CMD):

```cmd
.venv\Scripts\activate.bat
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a copy of `.env.example` named `.env` and configure your database credentials:

```ini
DB_HOST=localhost
DB_USER=your_database_user
DB_PASSWORD=your_database_password
DB_NAME=ct_diagnosis
ADMIN_PASSWORD=your_admin_password
```

### 5. Set up the database

Create a MySQL database:

```sql
CREATE DATABASE ct_diagnosis;
```

Initialize the database tables:

```bash
python database.py
```

## Usage

Launch the application:

```bash
python app.py
```

The application supports two user roles:

- **Doctor:** upload images, perform classification, view prediction history, and verify predicted classes.
- **Administrator:** manage users, access prediction records, and initiate model retraining.

A compatible trained model must be available in the `saved_models/` directory and registered in the database to perform image classification.

## Screenshots

### Login Window

![Login Window](docs/screenshots/login.png)

### Prediction Window

![Prediction Window](docs/screenshots/prediction.png)

### Prediction History

![Prediction History](docs/screenshots/history.png)

### Administration Panel

![Administration Panel](docs/screenshots/admin_panel.png)

## Datasets and Trained Models

The project uses chest CT images for binary classification of COVID and NON-COVID cases.

The additional dataset is believed to be the SARS-CoV-2 CT-Scan Dataset containing 2,481 images.

[Kaggle — SARS-CoV-2 CT-Scan Dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset)

The original dataset's provenance and redistribution permissions require further confirmation.

Medical images and trained model files are not included in this repository. Training scripts and model architectures are provided in the source code.

## Limitations

- The application is intended for educational and research purposes.
- The system has not been clinically validated.
- The external evaluation dataset was also used for validation during training. Therefore, the reported accuracy of 95.76% does not represent a fully independent test result.
- Trained model weights and medical datasets are not included.
- Installation in a clean environment has not yet been fully verified.
- The application must not be used for clinical diagnosis.

## License

A public software license has not yet been assigned to this project.

Third-party datasets and libraries are subject to their respective licenses and terms of use.

## Author

**Ivan Kozhukhar**

Developed as a bachelor's thesis project.

Interests: Data Science, Machine Learning, Deep Learning, Computer Vision, and Artificial Intelligence.
