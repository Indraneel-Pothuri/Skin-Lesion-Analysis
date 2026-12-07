<div align="center">

# AI for Tele-Dermatology
### Skin Lesion Classification & Segmentation

A two-part computer vision case study exploring deep learning for skin disease classification and lesion segmentation, with a focus on robustness to real-world image variation.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Medical%20Imaging-2E8B57?style=for-the-badge)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Why This Project?](#why-this-project)
- [Datasets](#datasets)
- [Part 1 — Skin Lesion Classification](#part-1--skin-lesion-classification)
  - [Model Performance](#model-performance)
  - [Misclassification Analysis](#misclassification-analysis)
  - [Robustness to Brightness](#robustness-to-brightness)
  - [Skin-Tone Group Analysis](#skin-tone-group-analysis)
- [Part 2 — Lesion Segmentation](#part-2--lesion-segmentation)
  - [Model Performance](#model-performance-1)
  - [Performance by Lesion Size](#performance-by-lesion-size)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)
- [Author](#author)

---

## Overview

This project is an **Applied Computer Vision case study** completed as part of the B.Tech III Year curriculum. It builds and evaluates deep learning models for two related medical-imaging tasks:

1. **Skin lesion classification** — predicting the category of a skin lesion.
2. **Lesion segmentation** — identifying the lesion region at pixel level.

The experiments also examine how models respond to real-world image variation, particularly changes in brightness and differences in skin tone.

## Why This Project?

Tele-dermatology often relies on photographs captured using everyday mobile devices. Such images can vary in illumination, skin-tone appearance, image quality, noise, and device artifacts.

This project investigates the following question:

> How do brightness variation and skin-tone diversity affect classification accuracy and segmentation quality, and which task is more sensitive?

| Task | Purpose |
|---|---|
| **Classification** | Supports the question: *What is the lesion?* |
| **Segmentation** | Supports the questions: *Where is the lesion, and how large is it?* |

## Datasets

| Task | Dataset | Details |
|---|---|---|
| Classification | [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) | 10,015 dermatoscopic images across 7 classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc` |
| Segmentation | [ISIC 2018 Task 1](https://challenge.isic-archive.com/data/#2018) | 2,594 training images with binary lesion masks |

> **Note:** The datasets are not included in this repository. Download them separately and update the dataset path variables at the top of the relevant notebooks.

---

## Part 1 — Skin Lesion Classification

**Dataset:** HAM10000

### Experimental Setup

- ImageNet-pretrained backbones fine-tuned with a new 7-class classification head.
- Input resolution: `224 × 224`.
- Normalization: ImageNet statistics.
- Optimizer: Adam (`lr = 1e-4`).
- Loss function: Cross-entropy.
- Batch size: `16`.
- Training duration: `15` epochs.
- Stratified split: **7,009 training / 1,503 validation / 1,503 test images**.

### Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **ResNet50** | **0.851** | 0.847 | 0.851 | 0.845 |
| MobileNetV2 | 0.842 | 0.843 | 0.842 | 0.828 |
| EfficientNet-B4 | 0.846 | 0.842 | 0.846 | 0.841 |

<sub>Precision, recall, and F1-score are weighted averages.</sub>

### Misclassification Analysis

The most frequent ResNet50 classification errors involve the dominant benign class, `nv` (melanocytic nevi).

| Actual Class | Predicted Class | Number of Cases |
|---|---|---:|
| `mel` (melanoma) | `nv` | 50 |
| `bkl` | `nv` | 43 |
| `nv` | `mel` | 26 |
| `bkl` | `mel` | 19 |
| `akiec` | `nv` | 10 |

**Important observation:** The largest confusion is melanoma being classified as a benign nevus. This is a clinically important error and demonstrates why overall accuracy alone is not enough to evaluate a medical-imaging model.

### Robustness to Brightness

Test images were de-normalized, adjusted using a brightness factor, and re-normalized before inference with ResNet50.

| Brightness Factor | 0.5 | 0.7 | **1.0 (Baseline)** | 1.3 | 1.5 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0.703 | 0.771 | **0.851** | 0.794 | 0.709 |

**Observation:** Accuracy drops by approximately 14 percentage points at the brightness extremes, indicating that the baseline classifier is sensitive to illumination changes.

### Skin-Tone Group Analysis

The test images were divided into three equal-sized groups of 501 images each, based on mean image brightness. Brightness was used as a **proxy** for skin tone.

| Group | Dark | Medium | Light |
|---|---:|---:|---:|
| Accuracy | 0.852 | 0.864 | 0.836 |

> **Interpretation note:** These groups are based on image brightness, not clinically labelled skin-tone categories.

---

## Part 2 — Lesion Segmentation

**Dataset:** ISIC 2018 Task 1

### Experimental Setup

- Architectures: U-Net and U-Net++.
- U-Net size: approximately 31 million parameters.
- Initialization: trained from scratch.
- Loss function: `0.5 × BCE + 0.5 × Dice`.
- Optimizer: Adam (`lr = 1e-4`).
- Batch size: `8`.
- Training duration: `20` epochs.
- Random split: **70% training / 15% validation / 15% test**.
- Split sizes: **1,815 training / 389 validation / 390 test images**.
- Metrics are averaged over test batches.

### Model Performance

| Model | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| U-Net | 0.879 | 0.790 | 0.898 | 0.870 |
| U-Net + Brightness Augmentation (±30%) | **0.889** | **0.802** | N/A | N/A |
| U-Net++ | 0.857 | 0.754 | 0.928 | 0.808 |

**Observation:** U-Net++ has higher precision but lower recall, suggesting a more conservative prediction pattern that can under-segment lesion regions.

### Performance by Lesion Size

U-Net performance varies with lesion area.

| Lesion Size | Lesion Area | Dice Score |
|---|---:|---:|
| Small | Less than 500 px | 0.652 |
| Medium | 500–2,000 px | 0.820 |
| Large | More than 2,000 px | 0.884 |

**Observation:** Small lesions are substantially harder to segment accurately than medium and large lesions.

---

## Key Findings

1. **Classification performance:** All three CNN models achieve approximately 84–85% accuracy on HAM10000. MobileNetV2 performs within one percentage point of ResNet50.
2. **Important classification errors:** Misclassifications cluster around `nv`, including melanoma being predicted as a nevus. Overall accuracy can therefore hide clinically important errors.
3. **Brightness sensitivity:** Classification accuracy decreases noticeably under brightness shifts, while the brightness-augmented U-Net achieves a slightly higher Dice score than the baseline U-Net.
4. **Lesion size matters:** Segmentation quality is strongly influenced by lesion size, with small lesions being the most difficult to segment.

---

## Repository Structure

```text
Skin-Lesion-Analysis/
├── notebooks/
│   ├── Week 1.ipynb
│   ├── Week_1 final_Ham10000.ipynb
│   ├── U-Net.ipynb
│   └── UNet++.ipynb
├── report/
│   ├── Applied Computer Vision_ A Case Study.pdf
│   └── Case Report.pages
└── .gitignore
```

| File | Description |
|---|---|
| `Week 1.ipynb` | Early classification experiments on HAM10000 |
| `Week_1 final_Ham10000.ipynb` | Final classification experiments using ResNet50, MobileNetV2, and EfficientNet-B4; includes confusion matrix, brightness, and skin-tone analysis |
| `U-Net.ipynb` | U-Net segmentation, Dice/IoU/precision/recall evaluation, brightness augmentation, and lesion-size analysis |
| `UNet++.ipynb` | U-Net++ segmentation and evaluation |
| `report/` | Case study brief, rubric, and written report |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Indraneel-Pothuri/Skin-Lesion-Analysis.git
cd Skin-Lesion-Analysis
```

### 2. Install Dependencies

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn opencv-python pillow jupyter
```

### 3. Download the Datasets

Download the following datasets:

- [HAM10000 — Skin Cancer MNIST](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- [ISIC 2018 — Task 1](https://challenge.isic-archive.com/data/#2018)

The datasets are not stored in this repository.

### 4. Configure Dataset Paths

Update the `data_dir`, `image_dir`, and `mask_dir` variables near the top of the relevant notebooks so that they point to your local dataset folders.

### 5. Run the Notebooks

Open the notebooks in Jupyter and run them from the `notebooks/` directory.

The device is selected automatically (`mps` on supported Apple Silicon systems, otherwise CPU). If you have an NVIDIA GPU, you can change the device configuration to `cuda`.

---

## Limitations

- The skin-tone analysis uses mean image brightness as a proxy; it does not use Fitzpatrick or other labelled skin-tone data.
- The segmentation train/validation/test sets are random splits of the ISIC 2018 training set, not the official challenge test set.
- The brightness-augmented U-Net was trained on an augmented dataset covering all images, so its score is not strictly comparable with the baseline.
- The notebooks contain absolute local paths that must be updated before running on another machine.
- This is an academic coursework study, **not a clinically validated tool**. It must not be used for medical diagnosis.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square)

## Author

**Indraneel Pothuri**

GitHub: [@Indraneel-Pothuri](https://github.com/Indraneel-Pothuri)

---

<div align="center">

*An academic computer vision study on robustness, classification, and segmentation in tele-dermatology.*

</div>
