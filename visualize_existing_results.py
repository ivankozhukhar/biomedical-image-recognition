import os
import json

from config import OUTPUT_DIR

from visualization import (
    plot_ml_comparison,
    plot_epoch_comparison,
    plot_final_comparison
)


def load_json(path):

    with open(
            path,
            "r",
            encoding="utf-8"
    ) as file:

        return json.load(file)


def main():

    final_results = {}

    # =====================================================
    # CLASSICAL ML
    # =====================================================

    ml_path = os.path.join(
        OUTPUT_DIR,
        "ml",
        "ml_results.json"
    )

    if os.path.exists(ml_path):

        print(
            "Loading ML results..."
        )

        ml_results = load_json(
            ml_path
        )

        plot_ml_comparison(

            ml_results,

            os.path.join(

                OUTPUT_DIR,
                "ml",

                "ml_preprocessing_comparison.png"
            )
        )

        final_results[
            "Classical ML"
        ] = max(

            item["accuracy"]

            for item in ml_results.values()
        )

    # =====================================================
    # DENSE NN
    # =====================================================

    dense_path = os.path.join(

        OUTPUT_DIR,

        "dense",

        "dense_epoch_comparison.json"
    )

    if os.path.exists(
            dense_path
    ):

        print(
            "Loading Dense NN results..."
        )

        dense_results = load_json(
            dense_path
        )

        plot_epoch_comparison(

            dense_results,

            os.path.join(

                OUTPUT_DIR,

                "dense",

                "dense_epoch_comparison.png"
            ),

            "Dense Neural Network Epoch Comparison"
        )

        final_results[
            "Dense NN"
        ] = max(

            item["test_accuracy"]

            for item in dense_results.values()
        )

    # =====================================================
    # CNN BASELINE
    # =====================================================

    cnn_path = os.path.join(

        OUTPUT_DIR,

        "cnn",

        "cnn_epoch_comparison.json"
    )

    if os.path.exists(
            cnn_path
    ):

        print(
            "Loading CNN results..."
        )

        cnn_results = load_json(
            cnn_path
        )

        plot_epoch_comparison(

            cnn_results,

            os.path.join(

                OUTPUT_DIR,

                "cnn",

                "cnn_epoch_comparison.png"
            ),

            "CNN Epoch Comparison"
        )

        final_results[
            "CNN"
        ] = max(

            item["test_accuracy"]

            for item in cnn_results.values()
        )

    # =====================================================
    # CNN + AUGMENTATION
    # =====================================================

    cnn_augmented_path = os.path.join(

        OUTPUT_DIR,

        "cnn_augmented",

        "cnn_augmented_epoch_comparison.json"
    )

    if os.path.exists(
            cnn_augmented_path
    ):

        print(
            "Loading CNN Augmented results..."
        )

        cnn_augmented_results = load_json(
            cnn_augmented_path
        )

        plot_epoch_comparison(

            cnn_augmented_results,

            os.path.join(

                OUTPUT_DIR,

                "cnn_augmented",

                "cnn_augmented_epoch_comparison.png"
            ),

            "CNN Augmentation Epoch Comparison"
        )

        final_results[
            "CNN + Augmentation"
        ] = max(

            item["test_accuracy"]

            for item in cnn_augmented_results.values()
        )

    # =====================================================
    # CNN + AUGMENTATION + BATCHNORM
    # =====================================================

    cnn_augmented_batchnorm_path = os.path.join(

        OUTPUT_DIR,

        "cnn_augmented_batchnorm",

        "cnn_augmented_batchnorm_epoch_comparison.json"
    )

    if os.path.exists(
            cnn_augmented_batchnorm_path
    ):

        print(
            "Loading CNN Augmented + BatchNorm results..."
        )

        cnn_augmented_batchnorm_results = load_json(
            cnn_augmented_batchnorm_path
        )

        plot_epoch_comparison(

            cnn_augmented_batchnorm_results,

            os.path.join(

                OUTPUT_DIR,

                "cnn_augmented_batchnorm",

                "cnn_augmented_batchnorm_epoch_comparison.png"
            ),

            "CNN Augmented + BatchNorm Epoch Comparison"
        )

        final_results[
            "CNN + Augmentation + BatchNorm"
        ] = max(

            item["test_accuracy"]

            for item in cnn_augmented_batchnorm_results.values()
        )

    # =====================================================
    # CNN + CROP + AUGMENTATION + BATCHNORM
    # =====================================================

    cnn_crop_augmented_batchnorm_path = os.path.join(

        OUTPUT_DIR,

        "cnn_crop_augmented_batchnorm",

        "cnn_crop_augmented_batchnorm_epoch_comparison.json"
    )

    if os.path.exists(
            cnn_crop_augmented_batchnorm_path
    ):

        print(
            "Loading CNN Crop + Augmentation + BatchNorm results..."
        )

        cnn_crop_augmented_batchnorm_results = load_json(
            cnn_crop_augmented_batchnorm_path
        )

        plot_epoch_comparison(

            cnn_crop_augmented_batchnorm_results,

            os.path.join(

                OUTPUT_DIR,

                "cnn_crop_augmented_batchnorm",

                "cnn_crop_augmented_batchnorm_epoch_comparison.png"
            ),

            "CNN Crop + Augmentation + BatchNorm Epoch Comparison"
        )

        final_results[
            "CNN + Crop + Aug + BatchNorm"
        ] = max(

            item["test_accuracy"]

            for item in cnn_crop_augmented_batchnorm_results.values()
        )

    # =====================================================
    # FINAL COMPARISON
    # =====================================================

    if final_results:

        print(
            "Generating final comparison..."
        )

        plot_final_comparison(

            final_results,

            os.path.join(

                OUTPUT_DIR,

                "final_model_comparison.png"
            )
        )

        with open(

                os.path.join(

                    OUTPUT_DIR,

                    "final_comparison.json"
                ),

                "w",

                encoding="utf-8"

        ) as file:

            json.dump(
                final_results,
                file,
                indent=4
            )

        print(
            "\nFinal Results:"
        )

        print(
            json.dumps(
                final_results,
                indent=4
            )
        )

    else:

        print(
            "No result files found."
        )


if __name__ == "__main__":
    main()