# Project Structure

This repository keeps the original PointNeXt/OpenPoints framework and adds a small ZPVehicles/OursVehicles workflow on top of it.

## Principle

Do not edit PointNeXt model internals unless there is a clear reason.

The current project uses the original PointNeXt-S segmentation baseline:

```text
BaseSeg
├── PointNextEncoder
├── PointNextDecoder
└── SegHead
```

The project-specific work is limited to dataset conversion, ZP binary segmentation configs, visualization, metric export, and Ours cuboid evaluation.

## Main Entry Points

```text
README_CN.md
PROJECT_STRUCTURE.md
```

`README_CN.md` is the workflow guide.  
`PROJECT_STRUCTURE.md` is the directory map.

## Project-Specific Files

```text
cfgs/zpvehicles/
  default.yaml
  pointnext-s.yaml
  README.md

openpoints/dataset/
  zpvehicles_binary.py

script/
  README_ZPVEHICLES.md
  visualize_zpvehicles_labels.py
  convert_zpvehicles_to_binary.py
  split_zpvehicles_binary.py
  visualize_binary_predictions.py
  evaluate_ours_cuboid_from_segmentation.py
  visualize_oursvehicles_confident_pseudolabels.py
```

## Data Directories

```text
openpoints/dataset/ZPVehicles/Fence_truck
```

Raw ZP samples with original point labels.

```text
openpoints/dataset/ZPVehiclesBucketBinary
```

Converted ZP binary segmentation dataset:

```text
samples/*.npz
splits/train.txt
splits/val.txt
splits/test.txt
```

```text
openpoints/dataset/OursVehicles
```

Raw Ours samples with cuboid corner annotations. Ours is used for zero-shot geometry evaluation, not for training.

## Output Directories

```text
log/zpvehicles/<run_name>/
```

Training logs, checkpoints, and copied configs.

```text
output/metrics/zpvehicles/<run_name>/
```

Structured metrics exported by `examples/segmentation/main.py`.

```text
output/seed42_pointnext_zp_test_predictions/
```

ZP test prediction visualization for the current seed-42 baseline.

```text
output/ours_cuboid_from_segmentation/
```

Ours zero-shot cuboid comparison outputs.

## Original Framework Areas

These directories are mainly original PointNeXt/OpenPoints code:

```text
openpoints/models/
openpoints/models/backbone/
openpoints/models/segmentation/
openpoints/models/layers/
examples/
cfgs/
script/main_*.sh
```

The ZP workflow should normally not require changing these model internals.
