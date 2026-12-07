import csv
import gc
import argparse
from pathlib import Path

import torch

from models import RealESRGAN, SwinIR, SRDiff
from functions import train, evaluate


ROOT = Path(__file__).resolve().parent

MODELS = {
    RealESRGAN: [2, 4],
    SwinIR: [2, 4],
    SRDiff: [4]
}

BENCHMARKS = [
    "Set14",
    "bsd100",
    "Urban100"
]

AGRICULTURAL = [
    "WeedsGalore",
    "WeedMap",
    "Agriculture-Vision"
]

SEED = 42

FIELDS = [
    "experiment",
    "dataset",
    "scale",
    "model",
    "psnr",
    "ssim",
    "lpips",
    "images",
    "time"
]


def save_result(path, result):

    path.parent.mkdir(parents=True, exist_ok=True)

    new_file = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if new_file:
            writer.writeheader()

        writer.writerow(result)


def load_completed(path):

    completed = set()

    if not path.exists():
        return completed

    with open(path, "r", newline="") as file:

        for row in csv.DictReader(file):

            completed.add((
                int(row["experiment"]),
                row["dataset"],
                int(row["scale"]),
                row["model"]
            ))

    return completed


def clear_memory():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run(mode, N, val_interval):

    test_mode = mode == "test"

    result_path = ROOT / "results" / (
        "test_results.csv" if test_mode
        else "results.csv"
    )

    limit = 1 if test_mode else None
    crop_size = 128 if test_mode else None

    iterations = 5 if test_mode else N
    interval = 5 if test_mode else val_interval

    completed = load_completed(result_path)

    print(f"Mode: {mode}")
    print(f"Completed combinations: {len(completed)}")

    for experiment in [1, 2, 3]:

        category = (
            "benchmark" if experiment == 1
            else "agricultural"
        )

        datasets = (
            BENCHMARKS if experiment == 1
            else AGRICULTURAL
        )

        for dataset in datasets:

            for scale in [2, 4]:

                for model_class, scales in MODELS.items():

                    model_name = model_class.__name__

                    key = (
                        experiment,
                        dataset,
                        scale,
                        model_name
                    )

                    if key in completed:
                        print(f"Skipping: {key}")
                        continue

                    print("\n" + "=" * 50)
                    print(f"Experiment: {experiment}")
                    print(f"Dataset: {dataset}")
                    print(f"Model: {model_name}")
                    print(f"Scale: X{scale}")
                    print("=" * 50)

                    result = {
                        "experiment": experiment,
                        "dataset": dataset,
                        "scale": scale,
                        "model": model_name
                    }

                    if scale not in scales:

                        result.update({
                            "psnr": "N/A",
                            "ssim": "N/A",
                            "lpips": "N/A",
                            "images": "N/A",
                            "time": "N/A"
                        })

                        save_result(result_path, result)
                        completed.add(key)
                        continue

                    torch.manual_seed(SEED)

                    model = model_class(
                        scale=scale,
                        training=experiment == 3
                    )

                    try:

                        if experiment == 3:

                            train(
                                model,
                                dataset,
                                N=iterations,
                                patch_size=128,
                                val_interval=interval,
                                seed=SEED,
                                val_limit=limit,
                                val_crop_size=crop_size,
                                test_mode=test_mode
                            )

                        evaluation = evaluate(
                            model,
                            dataset,
                            category,
                            seed=SEED,
                            limit=limit,
                            crop_size=crop_size
                        )

                        result.update(evaluation)

                        save_result(result_path, result)
                        completed.add(key)

                        print(
                            f"Saved: {len(completed)}/54"
                        )

                    finally:

                        del model
                        clear_memory()

    print("\n" + "=" * 50)
    print("All experiments completed")
    print(f"Results: {result_path}")
    print("=" * 50)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["test", "final"],
        default="test"
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=None
    )

    parser.add_argument(
        "--val-interval",
        type=int,
        default=100
    )

    args = parser.parse_args()

    if args.mode == "final":

        if args.iterations is None or args.iterations <= 0:
            parser.error(
                "Final mode requires positive --iterations"
            )

        if args.val_interval <= 0:
            parser.error(
                "--val-interval must be positive"
            )

    run(
        args.mode,
        args.iterations,
        args.val_interval
    )
