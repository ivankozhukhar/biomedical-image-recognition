import os
import json
import joblib

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from config import (
    IMG_SIZE,
    DATASET_DIR,
    OUTPUT_DIR,
    MODEL_DIR,
    RANDOM_STATE,
    ML_PREPROCESSING_VARIANTS,
    ML_CLASSIFIERS
)

from dataset_loader import (
    load_full_ml_dataset
)

from visualization import (
    plot_confusion,
    save_report,
    plot_ml_comparison
)

def train_ml_model(preprocessing_method, classifier_name):
    x_train, y_train, x_test, y_test, class_names = (
        load_full_ml_dataset(
            DATASET_DIR,
            preprocessing_method,
            IMG_SIZE
        )
    )

    # SVM

    if classifier_name == "svm":
        model = SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE
        )

    # RANDOM FOREST
    elif classifier_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE
        )

    else:
        raise ValueError(
            "Unknown classifier"
        )

    # TRAIN
    model.fit(
        x_train,
        y_train
    )

    # PREDICT
    y_pred = model.predict(
        x_test
    )

    # ACCURACY
    accuracy = accuracy_score(
        y_test,
        y_pred
    )
    experiment_name = (
        f"{classifier_name}_{preprocessing_method}"
    )
    output_dir = os.path.join(
        OUTPUT_DIR,
        "ml",
        experiment_name
    )
    os.makedirs(
        output_dir,
        exist_ok=True
    )
    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )
    # SAVE MODEL

    joblib.dump(
        model,
        os.path.join(
            MODEL_DIR,
            f"{experiment_name}.pkl"
        )
    )

    # CONFUSION MATRIX
    plot_confusion(

        y_test,
        y_pred,
        class_names,
        os.path.join(
            output_dir,
            "confusion_matrix.png"
        ),
        f"Confusion Matrix - {experiment_name}"
    )

    # CLASSIFICATION REPORT
    save_report(
        y_test,
        y_pred,
        class_names,
        os.path.join(
            output_dir,
            "classification_report.txt"
        )
    )

    return {
        "accuracy": float(accuracy),
        "classifier": classifier_name,
        "preprocessing": preprocessing_method
    }


def main():
    results = {}
    # ALL EXPERIMENTS
    for classifier in ML_CLASSIFIERS:
        for method in ML_PREPROCESSING_VARIANTS:
            experiment_name = (
                f"{classifier}_{method}"
            )
            print(
                f"Training: {experiment_name}"
            )
            results[experiment_name] = (
                train_ml_model(
                    preprocessing_method=method,
                    classifier_name=classifier
                )
            )
    output_dir = os.path.join(
        OUTPUT_DIR,
        "ml"
    )
    os.makedirs(
        output_dir,
        exist_ok=True
    )
    # SAVE JSON

    with open(
            os.path.join(
                output_dir,
                "ml_results.json"
            ),
            "w",
            encoding="utf-8"

    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

    # COMPARISON GRAPH
    plot_ml_comparison(
        results,
        os.path.join(
            output_dir,
            "ml_preprocessing_comparison.png"
        )
    )
    print(
        json.dumps(
            results,
            indent=4
        )
    )


if __name__ == "__main__":
    main()