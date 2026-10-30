# Data Management

## 1. Overview

This directory contains documentation and metadata related to the datasets used in the Driver Distraction Detection project.

The project uses the **AUCD V2 dataset** to classify driver behaviors from in-cabin camera images.

The dataset is organized into two camera views and ten behavior classes. The original dataset already provides predefined Training and Testing sets.

This project follows a structured data management workflow to ensure data consistency, reproducibility, and fair model evaluation.

## 2. Dataset Information

| Attribute | Description |
|---|---|
| Dataset | AUCD V2 |
| Total images | 14,478 |
| Camera views | 2 |
| Behavior classes | 10 (C0–C9) |
| Original data splits | Training and Testing |
| Image format | RGB |
| Corrupted images | 0 (according to the dataset inspection report) |
| Duplicate images | 2 detected |
| Main task | Driver behavior classification |

### 2.1. Dataset Source

- Dataset website: https://heshameraqi.github.io/distraction_detection
- Research paper: https://onlinelibrary.wiley.com/doi/abs/10.1155/2019/4125865

Dataset access and usage must comply with the original provider's terms and conditions.

### 2.2. Camera Information

| Camera | Resolution | Number of images | Percentage |
|---|---|---:|---:|
| Camera 1 | Full HD | 11,678 | 80.66% |
| Camera 2 | VGA | 2,800 | 19.34% |
| **Total** | | **14,478** | **100%** |

### 2.3. Behavior Classes

| Class ID | Behavior |
|---|---|
| C0 | Safe driving |
| C1 | Texting using the right hand |
| C2 | Talking on the phone using the right hand |
| C3 | Texting using the left hand |
| C4 | Talking on the phone using the left hand |
| C5 | Operating the radio |
| C6 | Drinking |
| C7 | Reaching behind |
| C8 | Doing hair and makeup |
| C9 | Talking to passenger |

C0 represents safe driving, while C1–C9 represent distracted driving behaviors.

### 2.4. Class Distribution

- Safe driving (C0): approximately 20.244%.
- Distracted driving (C1–C9): approximately 79.756%.

The dataset has an imbalanced class distribution. Model evaluation should therefore include Precision, Recall, F1-score, and a Confusion Matrix rather than relying only on Accuracy.

## 3. Directory Structure

```text
data/
├── README.md
├── raw/
│   └── README.md
├── interim/
│   └── README.md
└── processed/
    └── README.md
```

The original image files are maintained in external storage and are not committed to this repository.

## 4. Data Management Stages

### 4.1. Raw Data

Raw data refers to the original AUCD V2 dataset.

It includes:
- Original images from Camera 1 and Camera 2.
- Original class labels (C0–C9).
- Predefined Training and Testing sets.

**Management rules:**
- Preserve the original dataset without modification.
- Do not upload the full dataset to GitHub.
- Use the shared external dataset location as the team's reference source.

### 4.2. Interim Data

Interim data contains information generated during dataset inspection and validation.

Potential contents:
- Dataset inspection reports.
- Image metadata.
- Duplicate image reports.
- Data quality reports.

This stage helps the team understand the dataset before model development.

### 4.3. Processed Data

Processed data contains information prepared for machine learning experiments.

Potential contents:
- Dataset split manifests.
- Training and Testing metadata.
- Model-specific preprocessing outputs.
- Extracted feature representations.

Large image files and model artifacts should be stored in appropriate external storage.

## 5. Original Dataset Splitting

The AUCD V2 dataset already provides Training and Testing sets.

The original split distribution is:

| Camera | Training | Testing | Total |
|---|---:|---:|---:|
| Camera 1 | 10,555 | 1,123 | 11,678 |
| Camera 2 | 2,000 | 800 | 2,800 |
| **Total** | **12,555** | **1,923** | **14,478** |

The original Testing set must be kept separate from model training and hyperparameter tuning.

If a Validation set is required, it should be created from the original Training set only.

The team must document the validation strategy and random seed to ensure reproducibility.

Driver-level independence between the original Training and Testing sets should be verified if driver identity information is available.

## 6. Dataset Quality and Image Statistics

According to the dataset inspection report:

- All 14,478 images are valid.
- Two duplicate images were detected: `1079.jpg` and `1080.jpg`, both in C4.
- All images use RGB three-channel color format.
- Two standard resolutions are present: Full HD and VGA.

### 6.1. RGB Statistics

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.3430 | 0.3326 |
| Green | 0.3359 | 0.3268 |
| Blue | 0.3405 | 0.3201 |

These statistics may be used when configuring image normalization for deep learning experiments.

## 7. Dataset Access and Storage

The original dataset is maintained in external storage, such as the team's shared Google Drive.

Team members may download the dataset locally for inspection and development, depending on available storage.

Kaggle may be used as the cloud training environment when GPU resources are required.

The GitHub repository stores:
- Dataset documentation.
- Metadata and label mappings.
- Data processing scripts.
- Lightweight reports and experiment configurations.

The full dataset must not be uploaded to GitHub.

Each team member must configure their own dataset path without committing machine-specific absolute paths.

## 8. Data Management Rules

1. Do not modify the original dataset.
2. Preserve the original C0–C9 label mapping.
3. Keep the original Training and Testing sets separate.
4. Do not use the Testing set for hyperparameter tuning.
5. Apply consistent data specifications across all team members.
6. Document all preprocessing operations.
7. Keep large datasets and model artifacts outside GitHub.
8. Record random seeds and split configurations for reproducibility.

## 9. Reproducibility

All team members must follow the same dataset specification, label mapping, and evaluation protocol.

The team should maintain consistent metadata and preprocessing configurations so that different models can be trained and compared fairly.

See the following documents for more details:

- `docs/dataset_description.md`
- `docs/preprocessing_specification.md`
- `docs/evaluation_protocol.md`
