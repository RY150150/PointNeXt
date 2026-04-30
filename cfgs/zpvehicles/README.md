# ZPVehicles Configs

This folder contains the two config files used for ZP bucket binary segmentation.

## Files

```text
default.yaml
pointnext-s.yaml
```

They are loaded together through:

```python
cfg.load("cfgs/zpvehicles/pointnext-s.yaml", recursive=True)
```

`recursive=True` first loads `default.yaml`, then loads `pointnext-s.yaml`.

## Responsibilities

```text
default.yaml
```

Dataset and training settings:

- dataset name and path
- train/val/test split names
- number of classes
- batch size
- number of points
- optimizer
- learning rate
- scheduler
- epoch count

```text
pointnext-s.yaml
```

Model architecture:

- `BaseSeg`
- `PointNextEncoder`
- `PointNextDecoder`
- `SegHead`

This is the PointNeXt-S baseline architecture adapted to two classes.

## Current Task

```text
0 = non_bucket
1 = bucket
```
