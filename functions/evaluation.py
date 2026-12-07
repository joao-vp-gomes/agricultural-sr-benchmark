from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from .degradation import degrade, modcrop
from .metrics import psnr, ssim, lpips


ROOT = Path(__file__).resolve().parents[1]


def evaluate(
    model,
    dataset: str,
    category: str,
    seed: int = 42,
    limit: int = None,
    crop_size: int = None
):

    dataset_path = ROOT / "datasets" / category / dataset

    if category == "benchmark":

        hr_paths = sorted(
            (dataset_path / "HR").glob("*.png")
        )

        lr_paths = sorted(
            (dataset_path / f"X{model.scale}").glob("*.png")
        )

        if len(hr_paths) != len(lr_paths):
            raise ValueError("Different HR and LR image counts")

    elif category == "agricultural":

        hr_paths = sorted(
            (dataset_path / "test").glob("*.png")
        )

    else:
        raise ValueError("Invalid dataset category")

    if not hr_paths:
        raise ValueError("Empty evaluation dataset")
    
    if limit is not None:
        hr_paths = hr_paths[:limit]

        if category == "benchmark":
            lr_paths = lr_paths[:limit]

    torch.manual_seed(seed)

    psnr_scores = []
    ssim_scores = []
    lpips_scores = []

    start = time.perf_counter()

    for i, path in enumerate(hr_paths):

        hr = np.array(
            Image.open(path).convert("RGB")
        )

        hr = modcrop(hr, model.scale)

        if category == "benchmark":

            lr = np.array(
                Image.open(lr_paths[i]).convert("RGB")
            )

        else:

            lr = degrade(hr, model.scale)

        if crop_size is not None:
            lr_size = crop_size // model.scale
            hr = hr[:crop_size, :crop_size]
            lr = lr[:lr_size, :lr_size]
            
        sr = model.sr(lr)

        if sr.shape != hr.shape:
            raise ValueError(
                f"Incompatible SR and HR dimensions: {path.name}"
            )

        p = psnr(hr, sr)
        s = ssim(hr, sr)
        l = lpips(hr, sr)

        psnr_scores.append(p)
        ssim_scores.append(s)
        lpips_scores.append(l)

        print(
            f"Image {i + 1}/{len(hr_paths)} | "
            f"PSNR: {p:.4f} | "
            f"SSIM: {s:.4f} | "
            f"LPIPS: {l:.4f}"
        )

    results = {
        "psnr": float(np.mean(psnr_scores)),
        "ssim": float(np.mean(ssim_scores)),
        "lpips": float(np.mean(lpips_scores)),
        "images": len(hr_paths),
        "time": time.perf_counter() - start
    }

    print("------------------------------")
    print(f"Dataset: {dataset}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Scale: X{model.scale}")
    print(f"Average PSNR: {results['psnr']:.4f}")
    print(f"Average SSIM: {results['ssim']:.4f}")
    print(f"Average LPIPS: {results['lpips']:.4f}")
    print(f"Time: {results['time']:.2f}s")

    return results