import cv2
import numpy as np


def load_grayscale_image(path, img_size=224):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    image = cv2.resize(image, (img_size, img_size))
    return image


def apply_canny(image):
    return cv2.Canny(image, 50, 150)


def apply_sobel(image):
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    if np.max(magnitude) == 0:
        return np.zeros_like(image)
    return np.uint8(255 * magnitude / np.max(magnitude))


def apply_laplacian(image):
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    return np.uint8(np.absolute(laplacian))


def apply_prewitt(image):
    kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ])

    kernel_y = np.array([
        [1, 1, 1],
        [0, 0, 0],
        [-1, -1, -1]
    ])
    prewitt_x = cv2.filter2D(image, -1, kernel_x)
    prewitt_y = cv2.filter2D(image, -1, kernel_y)

    return cv2.addWeighted(prewitt_x, 0.5, prewitt_y, 0.5, 0)


def apply_otsu(image):
    _, thresholded = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresholded


def preprocess_for_ml(path, method, img_size=224):
    image = load_grayscale_image(path, img_size)

    if method == "raw":
        return image
    if method == "canny":
        return apply_canny(image)
    if method == "sobel":
        return apply_sobel(image)
    if method == "laplacian":
        return apply_laplacian(image)
    if method == "prewitt":
        return apply_prewitt(image)
    if method == "otsu":
        return apply_otsu(image)

    raise ValueError("Unknown preprocessing method")