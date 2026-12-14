from __future__ import annotations

from typing import Union

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter
from pathlib import Path


def calculate_otsu_threshold(image: np.ndarray) -> int:
    pixels = np.asarray(image)
    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError("image must be a non-empty two-dimensional array")

    histogram, _ = np.histogram(
        pixels.astype(np.float64),
        bins=256,
        range=(0.0, 256.0),
    )
    probabilities = histogram.astype(np.float64) / pixels.size
    cumulative_probabilities = np.cumsum(probabilities)
    brightness_levels = np.arange(256, dtype=np.float64)
    cumulative_brightness = np.cumsum(probabilities * brightness_levels)

    total_brightness = cumulative_brightness[-1]
    background_probabilities = cumulative_probabilities
    foreground_probabilities = 1.0 - background_probabilities

    with np.errstate(divide="ignore", invalid="ignore"):
        background_means = np.divide(
            cumulative_brightness,
            background_probabilities,
            out=np.zeros(256, dtype=np.float64),
            where=background_probabilities > 0,
        )
        foreground_means = np.divide(
            total_brightness - cumulative_brightness,
            foreground_probabilities,
            out=np.zeros(256, dtype=np.float64),
            where=foreground_probabilities > 0,
        )

    variance = background_probabilities * foreground_probabilities * (background_means - foreground_means) ** 2
    return int(np.argmax(variance))


def otsu_binarization(source_path: str, destination_path: str, smoothing: float = 1.0, kernel_size: int = 3) -> int:
    with Image.open(source_path) as source:
        grayscale = source.convert("L")
        image = np.asarray(grayscale, dtype=np.uint8)

    prepared = image
    if smoothing > 0:
        prepared = np.asarray(
            np.clip(gaussian_filter(image, sigma=smoothing), 0, 255),
            dtype=np.uint8,
        )

    threshold = calculate_otsu_threshold(prepared)
    mask = (prepared > threshold).astype(np.uint8)

    if kernel_size > 0:
        kernel = np.ones((int(kernel_size), int(kernel_size)), dtype=bool)
        mask = binary_opening(mask.astype(bool), structure=kernel)
        mask = binary_closing(mask, structure=kernel)

    output = (mask.astype(np.uint8) * 255)
    Image.fromarray(output, mode="L").save(destination_path)
    return threshold


def main() -> None:
    image_path = Path(__file__).with_name("face.jpg")
    output_path = Path(__file__).with_name("assignment4_output.png")

    threshold = otsu_binarization(
        str(image_path),
        str(output_path),
        smoothing=1.0,
        kernel_size=3,
    )

    print(f"Otsu threshold: {threshold}")
    print(f"Binary image saved to: {output_path}")


if __name__ == "__main__":
    main()
