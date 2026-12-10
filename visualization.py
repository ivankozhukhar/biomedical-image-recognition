import os
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


def plot_training_curves(history, output_dir, model_name):
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.plot(
        history.history["accuracy"],
        marker="o",
        label="Training accuracy"
    )
    plt.plot(
        history.history["val_accuracy"],
        marker="o",
        label="Validation accuracy"
    )
    plt.title(f"Accuracy - {model_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.savefig(
        os.path.join(output_dir, f"{model_name}_accuracy.png"),
        bbox_inches="tight"
    )
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(
        history.history["loss"],
        marker="o",
        label="Training loss"
    )
    plt.plot(
        history.history["val_loss"],
        marker="o",
        label="Validation loss"
    )
    plt.title(f"Loss - {model_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.savefig(
        os.path.join(output_dir, f"{model_name}_loss.png"),
        bbox_inches="tight"
    )
    plt.close()


def plot_confusion(y_true, y_pred, class_names, output_path, title):
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    display.plot(
        ax=ax,
        xticks_rotation=45
    )

    plt.title(title)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def save_report(y_true, y_pred, class_names, output_path):
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(report)


def plot_ml_comparison(results, output_path):
    names = list(results.keys())
    accuracies = [
        results[name]["accuracy"]
        for name in names
    ]

    plt.figure(figsize=(12, 5))
    plt.plot(
        names,
        accuracies,
        marker="o"
    )
    plt.title("Classical ML Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=35, ha="right")
    plt.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_epoch_comparison(results, output_path, title):
    names = list(results.keys())
    accuracies = [
        results[name]["test_accuracy"]
        for name in names
    ]
    losses = [
        results[name]["test_loss"]
        for name in names
    ]
    actual_epochs = [
        results[name]["actual_epochs"]
        for name in names
    ]
    plt.figure(figsize=(10, 5))
    plt.plot(
        names,
        accuracies,
        marker="o"
    )
    plt.title(title + " - Test Accuracy")
    plt.xlabel("Experiment")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.grid(True)
    plt.savefig(
        output_path.replace(".png", "_accuracy.png"),
        bbox_inches="tight"
    )
    plt.close()
    plt.figure(figsize=(10, 5))
    plt.plot(
        names,
        losses,
        marker="o"
    )
    plt.title(title + " - Test Loss")
    plt.xlabel("Experiment")
    plt.ylabel("Loss")
    plt.xticks(rotation=30, ha="right")
    plt.grid(True)
    plt.savefig(
        output_path.replace(".png", "_loss.png"),
        bbox_inches="tight"
    )
    plt.close()
    plt.figure(figsize=(10, 5))
    plt.plot(
        names,
        actual_epochs,
        marker="o"
    )
    plt.title(title + " - Actual Epochs")
    plt.xlabel("Experiment")
    plt.ylabel("Epochs")
    plt.xticks(rotation=30, ha="right")
    plt.grid(True)
    plt.savefig(
        output_path.replace(".png", "_epochs.png"),
        bbox_inches="tight"
    )
    plt.close()


def plot_final_comparison(results, output_path):
    names = list(results.keys())
    accuracies = [
        results[name]
        for name in names
    ]

    plt.figure(figsize=(9, 5))
    plt.plot(
        names,
        accuracies,
        marker="o"
    )
    plt.title("Final Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("Best Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()