# Preprocessing handoff

## Run order
1. Mount Google Drive and configure dataset_root/output_dir.
2. P1: inspect one image, then create the 20-image sample.
3. P2: count files, check readability, compute SHA-256.
4. P3: load metadata_with_hash.csv and create grouped splits.
5. P4/P5: load preprocessing_config.json, define preprocess_image,
   then run batch checks and the train/validation Dataset audit in
   [05_P4_P5_preprocessing.ipynb](../../notebooks/05_P4_P5_preprocessing.ipynb).

## Verified results
- 14,478 images readable; all RGB.
- One exact-duplicate group: 1079.jpg and 1080.jpg,
  both in Camera 1/train/c4.
- Train: 10,045; validation: 2,510; test: 1,923.
- Original test preserved; no SHA-256 overlap across splits.
- One-image transform and inverse check passed.
- First 8 images of each split passed batch checks.
- One validation image produced identical tensors on repeated reads.
- Train and validation DataLoaders returned 8 images and their labels per checked batch.
- Saved Colab output shows 10,045/10,045 train and 2,510/2,510 validation samples passed Dataset checks, with 0 errors. Checks covered decoding, transform shape/dtype, finite values, and CSV label alignment.
- Visual spot checks found that a phone in a `c1` sample was clearer at original resolution, while the bottle in `Camera 1/train/c6/1004.jpg` was hard to see even in the original due to brightness.

## Preprocessing
RGB → aspect-ratio resize → center black padding to 224×224
→ float32 / 255 → CHW → EfficientNet-B0 ImageNet normalization.
This custom resize/padding differs from the official preset geometry.
No random augmentation.

## Limitations
- Visual review covered selected samples. Dataset checks verify labels against the CSV.
- Near-duplicates and driver independence not verified.
- The full Dataset audit covered train/validation. Test transform evidence comes from the original P5 batch check.
- Model training results are pending. The next step is a small sanity training run on train images.

## Re-running
Output cells use mode "x" to protect existing files.
Read existing artifacts when available; do not blindly rerun save cells.
Use a new output directory when deliberately creating a new version.
