# PointNeXt 中文说明：ZP 车斗二分类分割

这份说明记录当前可复现流程：将 `ZPVehicles/Fence_truck` 转换为车斗/非车斗二分类点云分割数据，并使用 PointNeXt-S 进行训练、验证、测试和可视化。

当前任务定义：

```text
0 = 非车斗
1 = 车斗
```

快速索引：

```text
PROJECT_STRUCTURE.md              项目目录说明
cfgs/zpvehicles/README.md         ZP 配置文件说明
script/README_ZPVEHICLES.md       ZP/Ours 脚本说明
```

---

## 1. 当前文件

### 数据处理脚本

```text
script/visualize_zpvehicles_labels.py
script/convert_zpvehicles_to_binary.py
script/split_zpvehicles_binary.py
script/visualize_binary_predictions.py
```

### Ours 几何评估脚本

```text
script/evaluate_ours_cuboid_from_segmentation.py
script/visualize_oursvehicles_confident_pseudolabels.py
```

其中 `evaluate_ours_cuboid_from_segmentation.py` 用于零样本跨域几何评估：模型只在 ZP 上训练，直接预测 Ours 点云中的车斗点，再拟合八角点并与 Ours 人工八角点比较。

### 数据集读取器

```text
openpoints/dataset/zpvehicles_binary.py
```

读取的数据结构：

```text
data_root/
  samples/*.npz
  splits/train.txt
  splits/val.txt
  splits/test.txt
```

每个 `.npz` 样本包含：

```python
pos: [N, 3]
x:   [N, 3]
y:   [N]
```

训练时 `x` 会被转换为模型需要的 `[B, 3, N]`。

### 配置文件

```text
cfgs/zpvehicles/default.yaml
cfgs/zpvehicles/pointnext-s.yaml
```

两者会在运行时合并：

```text
default.yaml     数据集、训练参数、优化器、batch、epoch、学习率
pointnext-s.yaml PointNeXt-S 网络结构
```

---

## 2. ZPVehicles 数据

源目录：

```text
openpoints/dataset/ZPVehicles/Fence_truck
```

转换后目录：

```text
openpoints/dataset/ZPVehiclesBucketBinary
```

当前切分：

```text
train: 74
val:   16
test:  16
```

当前标签映射：

```text
ZP 原始 label 2     -> 车斗
ZP 原始 label 0/1/3 -> 非车斗
```

这个映射来自多样本标签可视化检查。

---

## 3. 数据生成

### 3.1 转换 ZP 二分类数据

```bash
python script/convert_zpvehicles_to_binary.py
```

默认设置：

```text
源目录: openpoints/dataset/ZPVehicles/Fence_truck
目标目录: openpoints/dataset/ZPVehiclesBucketBinary
bucket 标签: [2]
```

手动指定车斗标签：

```bash
python script/convert_zpvehicles_to_binary.py --bucket-labels 2
```

### 3.2 切分 ZP 数据

```bash
python script/split_zpvehicles_binary.py
```

默认比例：

```text
train = 0.70
val   = 0.15
test  = 0.15
```

固定随机种子和比例：

```bash
python script/split_zpvehicles_binary.py \
  --seed 42 \
  --train-ratio 0.7 \
  --val-ratio 0.15 \
  --test-ratio 0.15
```

---

## 4. 标签可视化

查看 ZP 原始标签：

```bash
python script/visualize_zpvehicles_labels.py --sample 29H9HU --focus-label 2
python script/visualize_zpvehicles_labels.py --sample 29H9HU --focus-label 3
```

输出目录：

```text
openpoints/dataset/ZPVehicles/Fence_truck/visualizations
```

当前经验判断：

```text
label 2 = 车斗主体
label 3 = 驾驶室 / 车头区域
label 0/1 = 少量边缘、小部件或底部结构
```

---

## 5. 训练

推荐固定 seed，例如 `42`：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/segmentation/main.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  seed=42 \
  epochs=100 \
  batch_size=2 \
  val_batch_size=2 \
  dataloader.num_workers=0 \
  dataset.common.num_points=1024
```

最佳权重保存位置：

```text
log/zpvehicles/本次run名字/checkpoint/本次run名字_ckpt_best.pth
```

训练和验证指标会同步写入：

```text
output/metrics/zpvehicles/本次run名字/
```

主要文件：

```text
metrics_history.csv
best_val_metrics.json
val_val_metrics.json
```

---

## 6. ZP 验证和测试

### 6.1 验证集

```bash
CUDA_VISIBLE_DEVICES=0 python examples/segmentation/main.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  mode=val \
  seed=42 \
  pretrained_path=你的checkpoint路径
```

### 6.2 测试集

```bash
CUDA_VISIBLE_DEVICES=0 python examples/segmentation/main.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  mode=val \
  seed=42 \
  pretrained_path=你的checkpoint路径 \
  dataset.val.split=test
```

测试指标输出目录：

```text
output/metrics/zpvehicles/本次run名字/
```

主要文件：

```text
metrics_history.csv
val_test_metrics.json
```

---

## 7. ZP 预测可视化

```bash
CUDA_VISIBLE_DEVICES=0 python script/visualize_binary_predictions.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  --checkpoint 你的checkpoint路径 \
  --data-root openpoints/dataset/ZPVehiclesBucketBinary \
  --split test \
  --out-dir output/pointnext_zp_test_predictions \
  --num-points 1024 \
  --seed 42
```

输出内容：

```text
*_pred.png
summary.csv
```

---

## 8. Ours 零样本几何评估

Ours 原始数据目录：

```text
openpoints/dataset/OursVehicles
```

Ours 不参与训练或微调，只用于测试几何泛化。流程是：

```text
ZP 训练好的分割模型
-> 预测 Ours 点云中的车斗点
-> 拟合三维有向包围盒
-> 输出预测 8 个角点
-> 与 Ours 的 *_pickcuboid.txt 人工八角点比较
```

运行命令：

```bash
CUDA_VISIBLE_DEVICES=0 python script/evaluate_ours_cuboid_from_segmentation.py \
  --cfg cfgs/zpvehicles/pointnext-s.yaml \
  --checkpoint 你的checkpoint路径 \
  --sample all
```

输出目录：

```text
output/ours_cuboid_from_segmentation
```

主要文件：

```text
summary.csv
*_pred_corners.txt
*_manual_corners_ordered.txt
*_cuboid_compare.png
*_metrics.json
```

常用指标：

```text
corner_mean_error
center_error
size_mae
axis_mean_angle_deg
obb_iou_mc
```

---

## 9. 当前 seed 42 结果

当前 PointNeXt-S 权重：

```text
log/zpvehicles/zpvehicles-train-pointnext-s-ngpus1-20260430-162011-ka8uwBZ3R2NtcxViDyDynQ/checkpoint/zpvehicles-train-pointnext-s-ngpus1-20260430-162011-ka8uwBZ3R2NtcxViDyDynQ_ckpt_best.pth
```

ZP test 指标：

```text
OA   98.91
mACC 98.23
mIoU 97.08
IoU  [95.60, 98.57]
```

指标文件：

```text
output/metrics/zpvehicles/zpvehicles-train-pointnext-s-ngpus1-20260430-162011-ka8uwBZ3R2NtcxViDyDynQ/val_test_metrics.json
```

预测可视化：

```text
output/seed42_pointnext_zp_test_predictions
```

---

## 10. 当前结论

```text
PointNeXt-S 在 ZP 车斗/非车斗二分类分割上表现稳定。
Ours 数据没有逐点语义标注，因此更适合作为零样本跨域几何评估数据。
Ours 的人工八角点只用于测试阶段计算几何误差，不参与 ZP 训练。
```
