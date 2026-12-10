IMG_SIZE = 224
BATCH_SIZE = 16
DATASET_DIR = "dataset"
OUTPUT_DIR = "outputs"
MODEL_DIR = "saved_models"
UPLOAD_DIR = "uploaded_images"
VERIFIED_DATA_DIR = "verified_training_data"
RANDOM_STATE = 42
EPOCH_VARIANTS = [5,10,15,20,25]

ML_PREPROCESSING_VARIANTS = ["raw", "canny", "sobel", "laplacian", "prewitt", "otsu"]

ML_CLASSIFIERS = ["svm", "random_forest"]
TRAIN_DATA_DIR = "dataset/train"
TEST_DATA_DIR = "dataset/test"