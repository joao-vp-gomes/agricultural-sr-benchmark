# Comparative Evaluation of Super-Resolution Methods on Agricultural Images

![Python](https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/Backend-CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)
![MPS](https://img.shields.io/badge/Backend-Apple%20MPS-555555?style=flat-square&logo=apple&logoColor=white)
![Research](https://img.shields.io/badge/Research-Computer%20Vision-6366F1?style=flat-square)
![Super-Resolution](https://img.shields.io/badge/Super--Resolution-x2%20%7C%20x4-00897B?style=flat-square)

## Overview

This undergraduate research study investigates the application of Single-Image Super-Resolution (SISR) methods to agricultural imagery, particularly images acquired through aerial platforms and Unmanned Aerial Vehicles (UAVs).

The objective is to comparatively evaluate the reconstruction capabilities of different deep learning architectures on conventional super-resolution benchmarks and agricultural datasets, both before and after domain-specific fine-tuning.

A unified experimental framework provides consistent procedures for image degradation, inference, training, evaluation, checkpoint management, and automated experimental execution.

## Table of Contents

- [Models](#models)
- [Datasets](#datasets)
  - [Conventional Benchmarks](#conventional-benchmarks)
  - [Agricultural Datasets](#agricultural-datasets)
  - [Dataset Availability and Preparation](#dataset-availability-and-preparation)
- [Experimental Methodology](#experimental-methodology)
- [Image Degradation](#image-degradation)
- [Evaluation Metrics](#evaluation-metrics)
- [Qualitative Comparison](#qualitative-comparison)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Checkpoint Management](#checkpoint-management)
- [Reproducibility](#reproducibility)
- [Academic References](#academic-references)
- [Acknowledgments](#acknowledgments)
- [Author](#author)

## Models

Three super-resolution models representing distinct deep learning approaches are evaluated.

| Model | Architecture | ×2 | ×4 | Resources |
|---|---|:---:|:---:|---|
| Real-ESRGAN | Generative Adversarial Network | ✓ | ✓ | [Paper](https://arxiv.org/abs/2107.10833) · [Repository](https://github.com/xinntao/Real-ESRGAN) |
| SwinIR | Transformer | ✓ | ✓ | [Paper](https://arxiv.org/abs/2108.10257) · [Repository](https://github.com/JingyunLiang/SwinIR) |
| SRDiff | Diffusion Model | — | ✓ | [Paper](https://arxiv.org/abs/2104.14951) · [Repository](https://github.com/LeiaLi/SRDiff) |

All models are initialized with publicly available pretrained weights and integrated through a common interface for inference, fine-tuning, and checkpoint management.

The framework uses the Real-ESRGAN x2plus and x4plus models, the classical super-resolution SwinIR-M models trained on DF2K, and the SRDiff ×4 model trained on DF2K.

### Model Characteristics

| Characteristic | Real-ESRGAN | SwinIR | SRDiff |
|---|---|---|---|
| Architecture | GAN | Transformer | Diffusion |
| Inference | Deterministic | Deterministic | Stochastic |
| Training objective | Pixel, perceptual and adversarial losses | L1 reconstruction loss | Noise prediction loss |
| Fine-tuned components | Generator and discriminator | Full network | Denoising U-Net |
| Supported scales | ×2, ×4 | ×2, ×4 | ×4 |

### Unified Model Interface

Despite their architectural differences, all models implement the same abstract interface.

```mermaid
classDiagram
    class SRModel {
        <<abstract>>
        +scale
        +sr(lr)
        +learn(lr, hr)
        +save(path)
        +load(path)
    }

    SRModel <|-- RealESRGAN
    SRModel <|-- SwinIR
    SRModel <|-- SRDiff

    class RealESRGAN {
        RRDB Generator
        U-Net Discriminator
    }

    class SwinIR {
        Swin Transformer
    }

    class SRDiff {
        Frozen RRDB
        Denoising U-Net
        Gaussian Diffusion
    }
```

This abstraction allows training and evaluation procedures to operate independently of the internal architecture of each model.

## Datasets

### Conventional Benchmarks

| Dataset | Images | Academic Reference |
|---|---:|---|
| Set14 | 14 | [Paper](https://doi.org/10.1007/978-3-642-27413-8_47) |
| BSD100 | 100 | [Paper](https://doi.org/10.1109/ICCV.2001.937655) |
| Urban100 | 100 | [Paper](https://openaccess.thecvf.com/content_cvpr_2015/papers/Huang_Single_Image_Super-Resolution_2015_CVPR_paper.pdf) |
| **Total** | **214** | |

Conventional benchmarks contain high-resolution reference images and their corresponding low-resolution versions for ×2 and ×4 super-resolution.

### Agricultural Datasets

| Dataset | Training | Validation | Testing | Total | Resources |
|---|---:|---:|---:|---:|---|
| WeedsGalore | 64 | 16 | 16 | 96 | [Publication Resources](https://github.com/GFZ/weedsgalore) |
| WeedMap | 267 | 58 | 67 | 392 | [Paper](https://doi.org/10.3390/rs10091423) · [Dataset](https://projects.asl.ethz.ch/datasets/weedmap-2018/) |
| Agriculture-Vision | 4,505 | 2,046 | 1,792 | 8,343 | [Paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chiu_Agriculture-Vision_A_Large_Aerial_Image_Database_for_Agricultural_Pattern_Analysis_CVPR_2020_paper.pdf) · [Dataset](https://www.agriculture-vision.com/) |
| **Total** | **4,836** | **2,120** | **1,875** | **8,831** | |

The reported quantities correspond to the dataset subsets prepared for this research rather than the complete original datasets.

- **WeedsGalore:** multispectral and multitemporal UAV imagery of agricultural maize fields.
- **WeedMap:** aerial multispectral imagery for precision farming and weed mapping, using the RedEdge image subset.
- **Agriculture-Vision:** large-scale aerial imagery of agricultural fields, using the 2017 subset.

All prepared images are represented as 8-bit RGB PNG files. Agricultural images are organized into separate training, validation, and testing subsets.

Low-resolution agricultural images are generated dynamically using bicubic downsampling with antialiasing.

### Dataset Availability and Preparation

The prepared datasets are not distributed with this repository, and no automated dataset download or preparation script is provided. Researchers must obtain the original datasets from their respective sources, comply with their terms of use, and prepare the images locally.

The following table documents the main preparation procedures adopted in this study.

| Dataset | Preparation procedure |
|---|---|
| Set14 | Preserve the original HR images and generate ×2 and ×4 LR images using the MATLAB-compatible bicubic degradation function, with modcrop as required. |
| BSD100 | Preserve the original HR images and generate ×2 and ×4 LR images using the same degradation procedure. |
| Urban100 | Preserve the original HR and LR pairs and reorganize and rename the files. The supplied LR images are retained despite small differences from the local bicubic implementation. |
| WeedsGalore | Select the acquisitions dated 2023-05-25 and 2023-05-30, extract the RGB bands, convert 16-bit values to 8-bit using `round(value / 65535 * 255)`, and apply the official spatial splits. |
| WeedMap | Select RedEdge Tiles; assign groups 000, 002 and 003 to training, 004 to validation, and 001 to testing. Exclude images with at least 30% completely black pixels. |
| Agriculture-Vision | Select the 2017 subset, apply the field-level splits from `data2017_splits.json`, convert RGB JPEG images to PNG, and exclude images with at least 30% completely black pixels. |

Original sources and academic references are listed in the dataset tables and the Academic References section. The Agriculture-Vision 2017 archive and split file are available through the [Intelinair data portal](https://agriculture-vision.intelinair.com/). The WeedsGalore spatial split definitions are available in its [official repository](https://github.com/GFZ/weedsgalore/tree/main/src/datasets/weedsgalore/splits).

The prepared collection contains 9,473 PNG files, including the benchmark LR images. Matching these counts alone does not establish pixel-level equivalence with the original experimental collection.

## Experimental Methodology

The experimental methodology consists of three complementary experiments designed to evaluate reconstruction performance, generalization to agricultural imagery, and the effects of domain-specific fine-tuning.

```mermaid
flowchart TD
    W["Original Pretrained Weights"]

    W --> E1["Experiment 1"]
    W --> E2["Experiment 2"]
    W --> E3["Experiment 3"]

    E1 --> B["Conventional Benchmarks"]
    B --> B1["Set14"]
    B --> B2["BSD100"]
    B --> B3["Urban100"]

    E2 --> A["Agricultural Test Sets"]

    E3 --> T["Agricultural Training Sets"]
    T --> F["Domain-Specific Fine-Tuning"]
    F --> V["Validation and Checkpoint Selection"]
    V --> C["Selected Checkpoints"]
    C --> A2["Agricultural Test Sets"]

    B1 --> M["PSNR / SSIM / LPIPS"]
    B2 --> M
    B3 --> M
    A --> M
    A2 --> M

    M --> R["Comparative Results"]

    classDef experiment fill:#1d4ed8,color:#fff,stroke:#1e40af
    classDef training fill:#047857,color:#fff,stroke:#065f46
    classDef evaluation fill:#7c3aed,color:#fff,stroke:#6d28d9

    class E1,E2,E3 experiment
    class T,F,V,C training
    class M,R evaluation
```

### Experiment 1 — Conventional Benchmarks

Evaluation of pretrained models on Set14, BSD100, and Urban100.

This experiment establishes a performance reference using conventional super-resolution benchmarks.

### Experiment 2 — Agricultural Images

Evaluation of pretrained models on agricultural test sets without domain-specific fine-tuning.

This experiment investigates the generalization capabilities of the models when applied to agricultural imagery.

### Experiment 3 — Agricultural Fine-Tuning

Independent fine-tuning of each model for each agricultural dataset and supported scaling factor, followed by evaluation on the same test sets used in Experiment 2.

Each fine-tuning procedure starts from the original pretrained weights, ensuring that training on one dataset does not influence training on another.

Training uses randomly sampled image patches, while validation is used to select the best-performing checkpoint. Test sets remain excluded from training and checkpoint selection.

### Fine-Tuning Pipeline

```mermaid
flowchart TD
    A["Pretrained Model"] --> B["Initial Validation"]
    B --> C["Save Initial Checkpoint"]
    C --> D["Sample Random Training Image"]
    D --> E["Extract HR Patch"]
    E --> F["Generate LR Patch"]
    F --> G["Model Training Iteration"]
    G --> H{"Validation Interval Reached?"}

    H -->|No| K{"Training Complete?"}
    H -->|Yes| I["Evaluate Validation Set"]
    I --> J{"PSNR Improved?"}

    J -->|Yes| L["Save Best Checkpoint"]
    J -->|No| K
    L --> K

    K -->|No| D
    K -->|Yes| M["Load Best Checkpoint"]
    M --> N["Evaluate Test Set"]

    classDef checkpoint fill:#047857,color:#fff,stroke:#065f46
    classDef decision fill:#b45309,color:#fff,stroke:#92400e

    class C,L,M checkpoint
    class H,J,K decision
```

### Experimental Summary

| Component | Quantity |
|---|---:|
| Experiments | 3 |
| Datasets | 6 |
| Super-resolution models | 3 |
| Scaling factors | 2 |
| Evaluation metrics | 3 |
| Independent fine-tuning procedures | 15 |
| Valid evaluation combinations | 45 |
| Aggregated metric values | 135 |

Direct comparisons between all three models are performed at the ×4 scaling factor, since the integrated SRDiff model supports ×4 super-resolution only.

## Image Degradation

Low-resolution images are generated through bicubic downsampling with antialiasing, using a MATLAB-compatible implementation derived from BasicSR.

Before degradation, reference images are cropped when necessary to ensure that their spatial dimensions are divisible by the corresponding scaling factor.

Agricultural low-resolution images are generated dynamically during training, validation, and evaluation, without requiring additional image files to be stored.

Conventional benchmarks use their prepared high-resolution and low-resolution image pairs.

### Reconstruction and Evaluation Pipeline

```mermaid
flowchart TD
    HR["High-Resolution Image (HR)"]
    HR --> MC["Modcrop"]
    MC --> BD["Bicubic Downsampling"]
    BD --> LR["Low-Resolution Image (LR)"]

    LR --> RE["Real-ESRGAN"]
    LR --> SW["SwinIR"]
    LR --> SD["SRDiff"]

    RE --> SR1["Reconstructed Image"]
    SW --> SR2["Reconstructed Image"]
    SD --> SR3["Reconstructed Image"]

    SR1 --> EV["Image Quality Evaluation"]
    SR2 --> EV
    SR3 --> EV

    MC -. Reference Image .-> EV

    EV --> P["PSNR"]
    EV --> S["SSIM"]
    EV --> L["LPIPS"]

    classDef input fill:#334155,color:#fff,stroke:#475569
    classDef gan fill:#b45309,color:#fff,stroke:#92400e
    classDef transformer fill:#1d4ed8,color:#fff,stroke:#1e40af
    classDef diffusion fill:#7c3aed,color:#fff,stroke:#6d28d9
    classDef metric fill:#047857,color:#fff,stroke:#065f46

    class HR,LR input
    class RE,SR1 gan
    class SW,SR2 transformer
    class SD,SR3 diffusion
    class P,S,L metric
```

The diagram illustrates the agricultural image reconstruction pipeline at the ×4 scaling factor.

## Evaluation Metrics

Three complementary image quality metrics are used to evaluate reconstruction performance.

| Metric | Description | Evaluation Domain | Preferred Value |
|---|---|---|:---:|
| PSNR | Peak Signal-to-Noise Ratio | Luminance | ↑ |
| SSIM | Structural Similarity Index Measure | Luminance | ↑ |
| LPIPS | Learned Perceptual Image Patch Similarity | RGB | ↓ |

**PSNR** measures reconstruction fidelity based on the pixel-level error between the reconstructed and reference images.

**SSIM** measures structural similarity by considering luminance, contrast, and structural information.

**LPIPS** measures perceptual similarity using features extracted by a pretrained deep neural network.

PSNR and SSIM are calculated on the luminance channel (Y) of the YCbCr color space. LPIPS is calculated on RGB images using an AlexNet-based perceptual network.

Metrics are calculated individually for each reconstructed image and subsequently averaged across the corresponding evaluation dataset.

All models are evaluated using the same reference images, low-resolution inputs, and metric implementations within each dataset and scaling factor.

<!-- QUALITATIVE_COMPARISON_START -->

## Qualitative Comparison

The following examples illustrate the reconstruction capabilities of the three pretrained super-resolution models at the ×4 scaling factor.

One image is selected from each of three datasets using a fixed random seed. All models receive the same low-resolution input.

These examples provide a qualitative comparison and do not replace the complete quantitative evaluation.

### Set14

Source image: `monarch.png`

**LR:** 192 × 128 | **HR:** 768 × 512

| LR | Real-ESRGAN | SwinIR | SRDiff | HR |
|:---:|:---:|:---:|:---:|:---:|
| <img src="assets/Set14/LR.png" width="180"> | <img src="assets/Set14/RealESRGAN.png" width="180"> | <img src="assets/Set14/SwinIR.png" width="180"> | <img src="assets/Set14/SRDiff.png" width="180"> | <img src="assets/Set14/HR.png" width="180"> |

| Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Real-ESRGAN | 28.3650 | 0.9017 | 0.1609 |
| SwinIR | 34.4313 | 0.9545 | 0.1309 |
| SRDiff | 32.1786 | 0.9356 | 0.0861 |

### BSD100

Source image: `54082.png`

**LR:** 80 × 120 | **HR:** 320 × 480

| LR | Real-ESRGAN | SwinIR | SRDiff | HR |
|:---:|:---:|:---:|:---:|:---:|
| <img src="assets/bsd100/LR.png" width="180"> | <img src="assets/bsd100/RealESRGAN.png" width="180"> | <img src="assets/bsd100/SwinIR.png" width="180"> | <img src="assets/bsd100/SRDiff.png" width="180"> | <img src="assets/bsd100/HR.png" width="180"> |

| Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Real-ESRGAN | 26.7541 | 0.6644 | 0.2808 |
| SwinIR | 28.8328 | 0.7291 | 0.4305 |
| SRDiff | 27.4061 | 0.6826 | 0.2538 |

### WeedsGalore

Source image: `2023-05-25_0183.png`

**LR:** 150 × 150 | **HR:** 600 × 600

| LR | Real-ESRGAN | SwinIR | SRDiff | HR |
|:---:|:---:|:---:|:---:|:---:|
| <img src="assets/WeedsGalore/LR.png" width="180"> | <img src="assets/WeedsGalore/RealESRGAN.png" width="180"> | <img src="assets/WeedsGalore/SwinIR.png" width="180"> | <img src="assets/WeedsGalore/SRDiff.png" width="180"> | <img src="assets/WeedsGalore/HR.png" width="180"> |

| Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Real-ESRGAN | 23.3442 | 0.4291 | 0.3661 |
| SwinIR | 26.0634 | 0.6502 | 0.5138 |
| SRDiff | 23.8423 | 0.5206 | 0.2690 |

<!-- QUALITATIVE_COMPARISON_END -->

## Project Structure

```text
agricultural-super-resolution-benchmark/
├── assets/
├── datasets/
│   ├── benchmark/
│   │   ├── Set14/
│   │   ├── bsd100/
│   │   └── Urban100/
│   └── agricultural/
│       ├── WeedsGalore/
│       ├── WeedMap/
│       └── Agriculture-Vision/
│
├── functions/
│   ├── __init__.py
│   ├── degradation.py
│   ├── evaluation.py
│   ├── matlab_functions.py
│   ├── metrics.py
│   └── training.py
│
├── models/
│   ├── __init__.py
│   ├── base.py
│   ├── realesrgan/
│   ├── swinir/
│   └── srdiff/
│
├── weights/
│   ├── realesrgan/
│   ├── swinir/
│   └── srdiff/
│
├── trained_weights/
├── test_weights/
├── results/
│
├── main.py
├── setup_weights.py
├── requirements.txt
└── README.md
```

| Component | Purpose |
|---|---|
| `assets/` | Qualitative comparison images |
| `datasets/` | Prepared benchmark and agricultural datasets |
| `functions/` | Shared degradation, training, and evaluation procedures |
| `models/` | Model architectures and unified interfaces |
| `weights/` | Original pretrained model weights |
| `trained_weights/` | Fine-tuned model checkpoints |
| `test_weights/` | Checkpoints generated during functional testing |
| `results/` | Experimental results in CSV format |
| `main.py` | Automated experimental runner |
| `setup_weights.py` | Automated download and organization of official pretrained weights |
| `requirements.txt` | Python dependencies |

The `trained_weights`, `test_weights`, and `results` directories are automatically created during execution.

## Installation

### 1. Prerequisites

- Python 3.9;
- pip;
- Internet access for dependency installation and auxiliary network weight downloads;
- Sufficient storage for datasets and model checkpoints.

A compatible GPU is strongly recommended for running the complete experiments.

### 2. Create a Virtual Environment

From the project root, run:

```bash
python -m venv .venv
```

Activate the virtual environment according to your operating system.

**Windows — PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows — Command Prompt**

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

On systems where Python is available as `python3`, use that command instead.

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the appropriate CUDA-enabled PyTorch distribution before installing the remaining requirements, as described in the next section.

The project uses the following direct dependencies:

| Dependency | Version |
|---|---|
| PyTorch | 2.8.0 |
| Torchvision | 0.23.0 |
| NumPy | 2.0.2 |
| Pillow | 11.3.0 |
| Scikit-image | 0.24.0 |
| LPIPS | 0.1.4 |
| timm | 1.0.30 |
| einops | 0.8.2 |
| tqdm | 4.70.1 |

Additional dependencies are automatically installed by pip.

### 4. GPU Acceleration

The computational device is selected automatically according to hardware availability.

```mermaid
flowchart TD
    A["Initialize Model"] --> B{"CUDA Available?"}
    B -->|Yes| C["NVIDIA CUDA"]
    B -->|No| D{"MPS Available?"}
    D -->|Yes| E["Apple MPS"]
    D -->|No| F["CPU"]

    classDef cuda fill:#76b900,color:#fff,stroke:#5a9000
    classDef mps fill:#475569,color:#fff,stroke:#334155
    classDef cpu fill:#1d4ed8,color:#fff,stroke:#1e40af

    class C cuda
    class E mps
    class F cpu
```

| Backend | Hardware |
|---|---|
| CUDA | Compatible NVIDIA GPUs |
| MPS | Compatible Apple Silicon devices |
| CPU | Systems without a supported accelerator |

For NVIDIA GPUs, install a CUDA-enabled PyTorch distribution compatible with your hardware and driver.

Refer to the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) for the appropriate PyTorch 2.8.0 and Torchvision 0.23.0 installation command.

Verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Verify MPS availability:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

Check the installed PyTorch version:

```bash
python -c "import torch; print(torch.__version__)"
```

No manual source code modifications are required for computational device selection.

### 5. Prepare Datasets

Datasets are not included in the repository and must be obtained and prepared manually. Follow the original sources and the procedures described in [Dataset Availability and Preparation](#dataset-availability-and-preparation).

Conventional benchmarks must follow this directory structure:

```text
datasets/benchmark/<dataset>/
├── HR/
├── X2/
└── X4/
```

- `HR/`: high-resolution reference images.
- `X2/`: low-resolution images for ×2 super-resolution.
- `X4/`: low-resolution images for ×4 super-resolution.

Agricultural datasets must follow this directory structure:

```text
datasets/agricultural/<dataset>/
├── train/
├── val/
└── test/
```

- `train/`: high-resolution training images.
- `val/`: high-resolution validation images.
- `test/`: high-resolution testing images.

All images must be stored as RGB PNG files. Benchmark HR and LR filenames must have corresponding alphabetical ordering.

### 6. Download Pretrained Weights

The original pretrained weights are not included in the repository. To download and organize all seven required checkpoints automatically, run the following command from the project root:

```bash
python setup_weights.py
```

The script uses Python standard-library modules, creates the required directories, downloads the official checkpoints, and skips existing non-empty files. It also extracts the SRDiff checkpoint from its official ZIP archive and removes the archive after successful extraction. Existing files are not independently verified by checksum.

After successful execution, the following directory structure is expected:

```text
weights/
├── realesrgan/
│   ├── RealESRGAN_x2plus.pth
│   ├── RealESRGAN_x4plus.pth
│   ├── RealESRGAN_x2plus_netD.pth
│   └── RealESRGAN_x4plus_netD.pth
│
├── swinir/
│   ├── SwinIR_x2.pth
│   └── SwinIR_x4.pth
│
└── srdiff/
    └── SRDiff_x4.ckpt
```

Original pretrained weights are available through the official model repositories:

| Model | Pretrained Weights |
|---|---|
| Real-ESRGAN | [Official Releases](https://github.com/xinntao/Real-ESRGAN/releases) |
| SwinIR | [Official Releases](https://github.com/JingyunLiang/SwinIR/releases) |
| SRDiff | [Official Releases](https://github.com/LeiaLi/SRDiff/releases/tag/v1.0.0) |

The setup script handles the required checkpoint filenames automatically. The official release links above may also be used for manual installation.

The experimental runner assumes that the datasets and pretrained weights have already been prepared in their respective directories.

## Usage

The project provides two execution modes: `test` and `final`.

### Test Mode

```bash
python main.py --mode test
```

Test mode verifies the complete experimental pipeline with reduced computational requirements:

| Parameter | Configuration |
|---|---|
| Evaluation images | 1 per combination |
| Validation images | 1 per combination |
| Image crop size | 128 × 128 |
| Training iterations | 5 per fine-tuning procedure |
| Validation interval | 5 iterations |

Results are saved to:

```text
results/test_results.csv
```

Checkpoints are stored in:

```text
test_weights/
```

Test mode is the default execution mode and is intended for functional verification rather than scientific evaluation.

### Final Mode

```bash
python main.py --mode final --iterations 1000 --val-interval 100
```

Final mode evaluates the complete datasets at their prepared resolutions and performs the configured number of training iterations.

| Argument | Description |
|---|---|
| `--mode` | Execution mode: `test` or `final` |
| `--iterations` | Number of training iterations per fine-tuning procedure |
| `--val-interval` | Number of iterations between validations |

The command above represents an example configuration. Training parameters can be adjusted through the command line.

To display the available arguments:

```bash
python main.py --help
```

### Execution Summary

| Feature | Test Mode | Final Mode |
|---|---|---|
| Experiments | All three | All three |
| Models | All three | All three |
| Evaluation | Reduced subset | Complete test sets |
| Validation | Reduced subset | Complete validation sets |
| Image resolution | Cropped | Full prepared resolution |
| Training iterations | Fixed | Configurable |
| Scientific evaluation | No | Yes |

## Results

Experimental results are automatically exported in CSV format.

```text
results/
├── test_results.csv
└── results.csv
```

Each row contains the following fields:

| Field | Description |
|---|---|
| `experiment` | Experiment identifier |
| `dataset` | Dataset name |
| `scale` | Scaling factor |
| `model` | Model name |
| `psnr` | Mean PSNR |
| `ssim` | Mean SSIM |
| `lpips` | Mean LPIPS |
| `images` | Number of evaluated images |
| `time` | Total evaluation time in seconds |

The complete results table contains 54 rows, including nine unavailable SRDiff ×2 combinations, resulting in 135 valid aggregated metric values.

Results are saved progressively after each completed evaluation.

Interrupted executions can be resumed using the same command and experimental configuration. Previously completed combinations are automatically skipped, while interrupted combinations are restarted.

When changing experimental parameters, archive or remove the previous results file to prevent incompatible results from being combined.

## Checkpoint Management

Original pretrained weights are preserved in:

```text
weights/
```

Fine-tuned checkpoints are stored separately:

```text
trained_weights/<model>/<dataset>/X<scale>.pth
```

Checkpoints generated in test mode are stored in:

```text
test_weights/<model>/<dataset>/X<scale>.pth
```

Checkpoint selection is based on validation PSNR, including the initial pretrained model as a candidate.

The test sets are not used for checkpoint selection.

The generated `trained_weights`, `test_weights`, and `results` directories can be removed to start a new execution from scratch. Existing experimental results and checkpoints should be backed up before removal.

**The original `weights` directory must be preserved.**

## Reproducibility

The reference development environment consists of:

| Component | Configuration |
|---|---|
| Operating System | macOS |
| Python | 3.9.6 |
| PyTorch | 2.8.0 |
| Torchvision | 0.23.0 |
| Computational Backend | Apple MPS |
| Random Seed | 42 |
| Training Patch Size | 128 × 128 |
| Batch Size | 1 |

The framework uses fixed random seeds, shared image degradation functions, consistent evaluation procedures, and equivalent experimental conditions to improve reproducibility.

Each fine-tuning procedure is initialized independently from the original pretrained weights.

Numerical results may vary across hardware platforms and computational backends.

Pretrained weights can be retrieved automatically using `setup_weights.py`. However, the prepared datasets are not distributed, and independent reproduction requires manual acquisition and preparation of the original datasets. Exact equivalence with the experimental image collection is not guaranteed by the repository alone.

## Academic References

### Super-Resolution Models

**[1] Real-ESRGAN**

Wang, X., Xie, L., Dong, C., & Shan, Y. (2021). Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data. *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW).*

[Full Text](https://arxiv.org/abs/2107.10833) | [Repository](https://github.com/xinntao/Real-ESRGAN)

**[2] SwinIR**

Liang, J., Cao, J., Sun, G., Zhang, K., Van Gool, L., & Timofte, R. (2021). SwinIR: Image Restoration Using Swin Transformer. *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW).*

[Full Text](https://arxiv.org/abs/2108.10257) | [Repository](https://github.com/JingyunLiang/SwinIR)

**[3] SRDiff**

Li, H., Yang, Y., Chang, M., Chen, S., Feng, H., Xu, Z., Li, Q., & Chen, Y. (2022). SRDiff: Single Image Super-Resolution with Diffusion Probabilistic Models. *Neurocomputing, 479*, 47–59.

[DOI](https://doi.org/10.1016/j.neucom.2022.01.029) | [Full Text](https://arxiv.org/abs/2104.14951) | [Repository](https://github.com/LeiaLi/SRDiff)

### Conventional Benchmarks

**[4] Set14**

Zeyde, R., Elad, M., & Protter, M. (2012). On Single Image Scale-Up Using Sparse-Representations. *Curves and Surfaces. Lecture Notes in Computer Science, 6920*, 711–730.

[DOI](https://doi.org/10.1007/978-3-642-27413-8_47)

**[5] BSD100**

Martin, D., Fowlkes, C., Tal, D., & Malik, J. (2001). A Database of Human Segmented Natural Images and its Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics. *Proceedings of the IEEE International Conference on Computer Vision (ICCV).*

[DOI](https://doi.org/10.1109/ICCV.2001.937655) | [Dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/)

BSD100 is derived from the Berkeley Segmentation Dataset.

**[6] Urban100**

Huang, J. B., Singh, A., & Ahuja, N. (2015). Single Image Super-Resolution From Transformed Self-Exemplars. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 5197–5206.

[Full Text](https://openaccess.thecvf.com/content_cvpr_2015/papers/Huang_Single_Image_Super-Resolution_2015_CVPR_paper.pdf)

### Agricultural Datasets

**[7] WeedsGalore**

WeedsGalore: A Multispectral and Multitemporal UAV-Based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields. (2025). *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV).*

[Dataset and Publication Resources](https://github.com/GFZ/weedsgalore)

**[8] WeedMap**

Sa, I., et al. (2018). WeedMap: A Large-Scale Semantic Weed Mapping Framework Using Aerial Multispectral Imaging and Deep Neural Network for Precision Farming. *Remote Sensing, 10*(9), 1423.

[DOI](https://doi.org/10.3390/rs10091423) | [Dataset](https://projects.asl.ethz.ch/datasets/weedmap-2018/)

**[9] Agriculture-Vision**

Chiu, M. T., et al. (2020). Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).*

[Full Text](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chiu_Agriculture-Vision_A_Large_Aerial_Image_Database_for_Agricultural_Pattern_Analysis_CVPR_2020_paper.pdf) | [Dataset](https://www.agriculture-vision.com/)

### Evaluation Metrics

**[10] SSIM**

Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing, 13*(4), 600–612.

[DOI](https://doi.org/10.1109/TIP.2003.819861)

**[11] LPIPS**

Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).*

[Full Text](https://arxiv.org/abs/1801.03924) | [Repository](https://github.com/richzhang/PerceptualSimilarity)

## Acknowledgments

This research incorporates publicly available implementations, pretrained weights, and scientific resources from:

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- [SwinIR](https://github.com/JingyunLiang/SwinIR)
- [SRDiff](https://github.com/LeiaLi/SRDiff)
- [BasicSR](https://github.com/XPixelGroup/BasicSR)
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity)

The original implementations, pretrained weights, and datasets remain subject to their respective licenses and terms of use.

## Author

**João Vitor Pimenta Gomes**

Undergraduate research in deep learning, computer vision, and agricultural image processing.

---

*Comparative Evaluation of Super-Resolution Methods on Agricultural Images*