import numpy as np

from .matlab_functions import imresize


def modcrop(image: np.ndarray, scale: int) -> np.ndarray:
    h, w = image.shape[:2]

    return image[:h - h % scale, :w - w % scale]


def degrade(image: np.ndarray, scale: int) -> np.ndarray:
    image = modcrop(image, scale)

    image = image.astype(np.float32) / 255.0

    lr = imresize(
        image,
        scale=1 / scale,
        antialiasing=True
    )

    return np.round(np.clip(lr, 0, 1) * 255).astype(np.uint8)