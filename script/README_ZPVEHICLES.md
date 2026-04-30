# ZPVehicles Scripts

This file lists the project-specific scripts used by the ZP/Ours workflow.

## 1. Inspect ZP Labels

```bash
python script/visualize_zpvehicles_labels.py --sample 29H9HU --focus-label 2
```

Purpose:

- visualize original ZP point labels
- confirm which original label corresponds to the bucket

## 2. Convert ZP To Binary Segmentation

```bash
python script/convert_zpvehicles_to_binary.py
```

Purpose:

- read `openpoints/dataset/ZPVehicles/Fence_truck`
- convert original labels to:

```text
0 = non_bucket
1 = bucket
```

- write NPZ samples to `openpoints/dataset/ZPVehiclesBucketBinary`

## 3. Split Converted ZP Dataset

```bash
python script/split_zpvehicles_binary.py --seed 42
```

Purpose:

- create `splits/train.txt`
- create `splits/val.txt`
- create `splits/test.txt`

## 4. Visualize ZP Predictions

```bash
CUDA_VISIBLE_DEVICES=0 python script/visualize_binary_predictions.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  --checkpoint your_checkpoint.pth \
  --data-root openpoints/dataset/ZPVehiclesBucketBinary \
  --split test \
  --out-dir output/pointnext_zp_test_predictions \
  --num-points 1024 \
  --seed 42
```

Purpose:

- compare GT and predicted labels in XY/XZ/YZ views
- write per-sample images and `summary.csv`

## 5. Evaluate Ours Cuboids

```bash
CUDA_VISIBLE_DEVICES=0 python script/evaluate_ours_cuboid_from_segmentation.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  --checkpoint your_checkpoint.pth \
  --sample all
```

Purpose:

- run the ZP-trained segmentation model on Ours point clouds
- fit a predicted cuboid from predicted bucket points
- compare predicted corners with manual `*_pickcuboid.txt` corners

## 6. Preview Ours Cuboid-Based Labels

```bash
python script/visualize_oursvehicles_confident_pseudolabels.py --sample all
```

Purpose:

- visualize conservative cuboid-derived labels for Ours
- inspect data quality only

This script is not part of ZP training.

## Original PointNeXt Shell Scripts

The following scripts are from the original framework and are not specific to this ZP workflow:

```text
script/main_classification.sh
script/main_partseg.sh
script/main_segmentation.sh
script/profile_flops.sh
script/test_all_in_one.sh
script/download_s3dis.sh
```
