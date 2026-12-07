import numpy as np
import torch
import lpips as lpips_lib

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


_lpips_model = None


def _rgb_to_y(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float64)

    return (
        16.0
        + 65.481 * image[:, :, 0] / 255.0
        + 128.553 * image[:, :, 1] / 255.0
        + 24.966 * image[:, :, 2] / 255.0
    )


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(image.astype(np.float32))

    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    return tensor / 127.5 - 1.0


def psnr(image1: np.ndarray, image2: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(
        _rgb_to_y(image1),
        _rgb_to_y(image2),
        data_range=255
    ))


def ssim(image1: np.ndarray, image2: np.ndarray) -> float:
    return float(structural_similarity(
        _rgb_to_y(image1),
        _rgb_to_y(image2),
        data_range=255,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False
    ))


def lpips(image1: np.ndarray, image2: np.ndarray) -> float:
    global _lpips_model

    if _lpips_model is None:
        _lpips_model = lpips_lib.LPIPS(net="alex")
        _lpips_model.eval()

    with torch.no_grad():
        result = _lpips_model(
            _to_tensor(image1),
            _to_tensor(image2)
        )

    return float(result.item())