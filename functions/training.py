
from pathlib import Path
import random
import time
import torch

import numpy as np
from PIL import Image

from .degradation import degrade, modcrop
from .metrics import psnr


ROOT = Path(__file__).resolve().parents[1]


def train(
    model,
    dataset: str,
    N: int,
    patch_size: int = 128,
    val_interval: int = 100,
    seed: int = 42,
    val_limit: int = None,
    val_crop_size: int = None,
    test_mode: bool = False
):

    rng = random.Random(seed)

    dataset_path = ROOT / "datasets" / "agricultural" / dataset

    train_paths = sorted(
        (dataset_path / "train").glob("*.png")
    )

    val_paths = sorted(
        (dataset_path / "val").glob("*.png")
    )

    if val_limit is not None:
        val_paths = val_paths[:val_limit]

    if not train_paths or not val_paths:
        raise ValueError("Empty training or validation dataset")

    if N <= 0 or val_interval <= 0:
        raise ValueError("Invalid number of iterations")

    if patch_size < 32 or patch_size % 8 != 0:
        raise ValueError("Invalid patch size")

    model_name = model.__class__.__name__.lower()

    weights_dir = (
        "test_weights" if test_mode
        else "trained_weights"
    )

    save_path = (
        ROOT / weights_dir / model_name
        / dataset / f"X{model.scale}.pth"
    )
    best_psnr = validate(model, val_paths, crop_size=val_crop_size)

    model.save(str(save_path))

    print(f"Initial validation PSNR: {best_psnr:.4f}")

    start = time.perf_counter()

    for i in range(1, N + 1):

        path = rng.choice(train_paths)

        image = np.array(
            Image.open(path).convert("RGB")
        )

        h, w = image.shape[:2]

        y = rng.randint(0, h - patch_size)
        x = rng.randint(0, w - patch_size)

        hr = image[
            y:y + patch_size,
            x:x + patch_size
        ]

        lr = degrade(hr, model.scale)

        loss = model.learn(lr, hr)

        print(f"Iteration {i}/{N} | Loss: {loss:.6f}")

        if i % val_interval == 0 or i == N:

            score = validate(model, val_paths, crop_size=val_crop_size)

            print(f"Validation PSNR: {score:.4f}")

            if score > best_psnr:

                best_psnr = score

                model.save(str(save_path))

                print("New best checkpoint saved")

    model.load(str(save_path))

    print("------------------------------")
    print(f"Best PSNR: {best_psnr:.4f}")
    print(f"Time: {time.perf_counter() - start:.2f}s")
    print(f"Checkpoint: {save_path}")

    return best_psnr


def validate(
    model,
    paths,
    seed: int = 42,
    crop_size: int = None
):

    scores = []

    cpu_state = torch.get_rng_state()

    device_state = None

    if model.device.type == "mps":
        device_state = torch.mps.get_rng_state()

    elif model.device.type == "cuda":
        device_state = torch.cuda.get_rng_state(model.device)

    try:

        torch.manual_seed(seed)

        for path in paths:

            hr = np.array(Image.open(path).convert("RGB"))

            if crop_size is not None:
                hr = hr[:crop_size, :crop_size]
                
            hr = modcrop(hr, model.scale)

            lr = degrade(hr, model.scale)

            sr = model.sr(lr)

            scores.append(psnr(hr, sr))

    finally:

        torch.set_rng_state(cpu_state)

        if model.device.type == "mps":
            torch.mps.set_rng_state(device_state)

        elif model.device.type == "cuda":
            torch.cuda.set_rng_state(device_state, model.device)

    return float(np.mean(scores))