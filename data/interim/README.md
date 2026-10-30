# Interim Data

## Overview

This directory stores intermediate outputs generated during dataset inspection and validation.

## Contents

| File | Purpose |
|---|---|
| `dataset_report.md` | Dataset statistics and inspection results |
| `metadata.csv` | Image paths, camera IDs, labels and original splits |
| `duplicate_report.csv` | Information about detected duplicate images |

## Processing Rules

1. Preserve original image paths and class labels.
2. Record detected data quality issues.
3. Do not modify the raw dataset.
4. Keep inspection results reproducible.
