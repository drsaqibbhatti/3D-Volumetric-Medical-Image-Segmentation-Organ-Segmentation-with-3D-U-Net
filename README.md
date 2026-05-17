# 3D Volumetric Medical Image Segmentation: Organ Segmentation with 3D U-Net

End-to-end PyTorch pipeline for volumetric medical image segmentation using DICOM/NIfTI input, SimpleITK/nibabel preprocessing, 3D U-Net training, inference, mesh extraction, geometric measurements, and validation metrics.

## Features

- DICOM series and NIfTI volume loading
- Spacing normalization, orientation correction, resampling, and intensity windowing
- Patch-based 3D training for limited GPU memory
- 3D U-Net architecture for organ segmentation
- Dice, Hausdorff distance, average surface distance, sensitivity, specificity, and IoU metrics
- Inference with optional sliding-window prediction
- Mesh extraction using marching cubes
- Volume, surface area, centroid, bounding box, and principal-axis measurement extraction
- Config-driven experiments
- Fast folder structure for VS Code and production extension

## Project Structure

```text
med3d_unet_pipeline/
├── configs/config.yaml
├── scripts/
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── predict.py
│   ├── extract_mesh_and_measure.py
│   └── run_full_pipeline.py
├── src/med3d/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── inference/
│   ├── mesh/
│   └── utils/
├── tests/
├── requirements.txt
├── Dockerfile
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install -e .
```

## Dataset Format

Expected prepared format:

```text
dataset/
├── imagesTr/
│   ├── case_001.nii.gz
│   └── case_002.nii.gz
├── labelsTr/
│   ├── case_001.nii.gz
│   └── case_002.nii.gz
└── imagesTs/
    └── case_100.nii.gz
```

Medical Segmentation Decathlon style datasets can be used directly after setting paths in `configs/config.yaml`.

## Train

```bash
python scripts/train.py --config configs/config.yaml
```

## Predict

```bash
python scripts/predict.py \
  --config configs/config.yaml \
  --checkpoint outputs/checkpoints/best_model.pt \
  --image dataset/imagesTs/case_100.nii.gz \
  --output outputs/predictions/case_100_mask.nii.gz
```

## Extract Mesh and Measurements

```bash
python scripts/extract_mesh_and_measure.py \
  --mask outputs/predictions/case_100_mask.nii.gz \
  --mesh-output outputs/meshes/case_100.obj \
  --json-output outputs/measurements/case_100.json
```

## Run Full Pipeline

```bash
python scripts/run_full_pipeline.py \
  --config configs/config.yaml \
  --checkpoint outputs/checkpoints/best_model.pt \
  --image dataset/imagesTs/case_100.nii.gz \
  --output-dir outputs/full_run
```

## Notes

- This package contains model code and full pipeline logic. It does not include medical datasets or pretrained weights.
- For real training, download a Medical Segmentation Decathlon dataset and update `configs/config.yaml`.
- For large 3D volumes, reduce patch size or batch size in the config.
