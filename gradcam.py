import os
import cv2
import numpy as np
import tensorflow as tf

from config import (
    IMG_SIZE,
    OUTPUT_DIR
)

from database import get_active_model

from predict_service import (
    CLASS_NAMES,
    preprocess_image_for_cnn,
    predict_with_cnn,
    load_active_cnn_model
)


OUTPUT_GRADCAM_DIR = os.path.join(
    OUTPUT_DIR,
    "gradcam"
)


def load_original_image_for_overlay(image_path):
    original_image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if original_image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    resized_image = cv2.resize(
        original_image,
        (IMG_SIZE, IMG_SIZE)
    )

    return resized_image


def find_last_conv_layer(model):
    for layer in reversed(model.layers):

        if isinstance(layer, tf.keras.Model):
            for inner_layer in reversed(layer.layers):
                if isinstance(
                        inner_layer,
                        tf.keras.layers.Conv2D
                ):
                    return inner_layer.name

        if isinstance(
                layer,
                tf.keras.layers.Conv2D
        ):
            return layer.name

    raise ValueError(
        "No Conv2D layer found."
    )


def make_gradcam_heatmap(
        image_array,
        model,
        last_conv_layer_name,
        class_index
):
    base_model = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("EfficientNet backbone not found.")

    grad_base_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer(last_conv_layer_name).output,
            base_model.output
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, x = grad_base_model(
            image_array,
            training=False
        )

        base_model_found = False

        for layer in model.layers:
            if layer == base_model:
                base_model_found = True
                continue

            if base_model_found:
                if isinstance(layer, tf.keras.layers.Dropout):
                    x = layer(x, training=False)
                else:
                    x = layer(x)

        predictions = x

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.math.reduce_max(heatmap)

    if max_value == 0:
        return heatmap.numpy(), predictions.numpy()

    heatmap = heatmap / max_value

    return heatmap.numpy(), predictions.numpy()

def overlay_heatmap(
        original_image,
        heatmap,
        output_path,
        alpha=0.4
):
    heatmap = cv2.resize(
        heatmap,
        (
            original_image.shape[1],
            original_image.shape[0]
        )
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original_color = cv2.cvtColor(
        original_image,
        cv2.COLOR_GRAY2BGR
    )

    superimposed_image = cv2.addWeighted(
        heatmap_color,
        alpha,
        original_color,
        1 - alpha,
        0
    )

    cv2.imwrite(
        output_path,
        superimposed_image
    )


def generate_gradcam(image_path):
    os.makedirs(
        OUTPUT_GRADCAM_DIR,
        exist_ok=True
    )

    active_model = get_active_model()

    if active_model is None:
        raise ValueError(
            "No active model found."
        )

    model_path = active_model[
        "model_path"
    ]

    preprocessing = active_model[
        "preprocessing"
    ]

    service_result = predict_with_cnn(
        image_path
    )

    predicted_class = service_result[
        "predicted_class"
    ]

    service_confidence = service_result[
        "confidence"
    ]

    class_index = CLASS_NAMES.index(
        predicted_class
    )

    model = load_active_cnn_model(
        model_path
    )

    image_array = preprocess_image_for_cnn(
        image_path=image_path,
        preprocessing=preprocessing
    )

    original_image = load_original_image_for_overlay(
        image_path
    )

    last_conv_layer_name = find_last_conv_layer(
        model
    )

    heatmap, predictions = make_gradcam_heatmap(
        image_array=image_array,
        model=model,
        last_conv_layer_name=last_conv_layer_name,
        class_index=class_index
    )

    gradcam_confidence = float(
        predictions[0][class_index]
    )

    output_path = os.path.join(
        OUTPUT_GRADCAM_DIR,
        "latest_gradcam.png"
    )

    overlay_heatmap(
        original_image,
        heatmap,
        output_path
    )

    return {
        "image_path": image_path,
        "gradcam_path": output_path,
        "predicted_class": predicted_class,
        "service_confidence": service_confidence,
        "gradcam_confidence": gradcam_confidence,
        "last_conv_layer": last_conv_layer_name
    }


def main():
    image_path = (
        "dataset/test/covid/"
        "2020.03.26.20041426-p11-122.png"
    )

    result = generate_gradcam(
        image_path
    )

    print(
        "Image path:",
        result["image_path"]
    )

    print(
        "Grad-CAM saved to:",
        result["gradcam_path"]
    )

    print(
        "Predicted class:",
        result["predicted_class"]
    )

    print(
        "Prediction confidence:",
        result["service_confidence"]
    )

    print(
        "Grad-CAM confidence:",
        result["gradcam_confidence"]
    )

    print(
        "Last conv layer:",
        result["last_conv_layer"]
    )


if __name__ == "__main__":
    main()