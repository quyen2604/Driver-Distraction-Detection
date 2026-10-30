# Processed Data

## Overview

This directory contains data prepared for machine learning experiments.

## Contents

| File | Purpose |
|---|---|
| `train.csv` | Training image metadata |
| `validation.csv` | Validation image metadata |
| `test.csv` | Testing image metadata |
| `features/` | Extracted image features or embeddings |

## Preprocessing

Depending on the selected model, preprocessing may include:

- Image resizing.
- RGB normalization.
- Data augmentation (training only).
- Feature extraction.

## Data Management Rules

1. Preserve the original class mapping.
2. Keep the original Testing set separate.
3. Apply augmentation only to Training data.
4. Document preprocessing configurations.
5. Store large processed files externally when necessary.
