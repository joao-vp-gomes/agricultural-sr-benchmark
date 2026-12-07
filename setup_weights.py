
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"

REALESRGAN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download"
)

SWINIR_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0"
)

SRDIFF_URL = (
    "https://github.com/LeiaLi/SRDiff/releases/download/v1.0.0"
)


FILES = {
    "realesrgan": {
        "RealESRGAN_x2plus.pth":
            f"{REALESRGAN_URL}/v0.2.1/RealESRGAN_x2plus.pth",

        "RealESRGAN_x4plus.pth":
            f"{REALESRGAN_URL}/v0.1.0/RealESRGAN_x4plus.pth",

        "RealESRGAN_x2plus_netD.pth":
            f"{REALESRGAN_URL}/v0.2.2.3/RealESRGAN_x2plus_netD.pth",

        "RealESRGAN_x4plus_netD.pth":
            f"{REALESRGAN_URL}/v0.2.2.3/RealESRGAN_x4plus_netD.pth",
    },

    "swinir": {
        "SwinIR_x2.pth":
            f"{SWINIR_URL}/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth",

        "SwinIR_x4.pth":
            f"{SWINIR_URL}/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
    },

    "srdiff": {
        "SRDiff_x4.ckpt":
            f"{SRDIFF_URL}/srdiff_pretrained_div2k.zip",
    },
}


def progress(block_count, block_size, total_size):

    downloaded = block_count * block_size

    if total_size > 0:

        percentage = min(downloaded / total_size, 1)
        filled = int(percentage * 30)

        bar = "=" * filled + "-" * (30 - filled)

        print(
            f"\r[{bar}] {percentage * 100:6.2f}%",
            end="",
            flush=True,
        )

    else:

        print(
            f"\rDownloaded: {downloaded / 1024**2:.2f} MB",
            end="",
            flush=True,
        )


def download(url, path):

    if path.is_file() and path.stat().st_size > 0:

        print(f"Already exists: {path.name}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".part")

    print(f"Downloading: {path.name}")

    try:

        urlretrieve(
            url,
            str(temporary),
            reporthook=progress,
        )

        if temporary.stat().st_size == 0:
            raise ValueError("Downloaded file is empty")

        temporary.replace(path)

        print("\nDownload completed.")

    except BaseException:

        temporary.unlink(missing_ok=True)

        print("\nDownload failed.")

        raise


def download_srdiff(url, path):

    if path.is_file() and path.stat().st_size > 0:

        print(f"Already exists: {path.name}")
        return

    archive = path.parent / "srdiff_pretrained_div2k.zip"
    temporary = path.with_suffix(path.suffix + ".part")

    download(url, archive)

    print("Extracting SRDiff checkpoint...")

    try:

        with ZipFile(archive, "r") as zip_file:

            checkpoints = [
                name
                for name in zip_file.namelist()
                if Path(name).name == "model_ckpt_steps_400000.ckpt"
            ]

            if len(checkpoints) != 1:

                raise ValueError(
                    "Expected exactly one SRDiff checkpoint. "
                    f"Archive contents: {zip_file.namelist()}"
                )

            with zip_file.open(checkpoints[0]) as source:

                with temporary.open("wb") as target:

                    shutil.copyfileobj(source, target)

        if temporary.stat().st_size == 0:
            raise ValueError("Extracted checkpoint is empty")

        temporary.replace(path)

        archive.unlink()

        print("Extraction completed.")

    except BaseException:

        temporary.unlink(missing_ok=True)

        print("Extraction failed.")

        raise


def setup_weights():

    print("=" * 50)
    print("PRETRAINED WEIGHTS SETUP")
    print("=" * 50)

    for model, files in FILES.items():

        print(f"\nModel: {model}")
        print("-" * 50)

        for filename, url in files.items():

            path = WEIGHTS / model / filename

            if model == "srdiff":

                download_srdiff(url, path)

            else:

                download(url, path)

    print("\n" + "=" * 50)
    print("All pretrained weights are available.")
    print(f"Directory: {WEIGHTS}")
    print("=" * 50)


if __name__ == "__main__":

    setup_weights()
