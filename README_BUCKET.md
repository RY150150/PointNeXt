# GeoBucketNet: Geometry-aware Bucket Segmentation Network

六类语义分割：bottom/left_side/right_side/front_panel/rear_panel/noise，并估计 length/width/height/yaw/pitch/roll。

## 安装
`pip install -r requirements.txt -r requirements_bucket.txt`

## 数据生成
`python tools/bucket/dataset_generator.py --out_dir data/bucket_sim --num_train 1000 --num_val 200 --num_test 200 --num_points 8192 --seed 42 --save_features --save_boundary`

## 训练
- PointNeXt baseline: `python tools/bucket/train_bucket.py --cfg cfgs/bucket/bucket_pointnext.yaml`
- GeoBucketNet: `python tools/bucket/train_bucket.py --cfg cfgs/bucket/bucket_pointnext_geobucketnet.yaml`

## 测试
`python tools/bucket/test_bucket.py --cfg cfgs/bucket/bucket_pointnext_geobucketnet.yaml --ckpt outputs/bucket/checkpoints/best.pth`

## 几何估计
`python tools/bucket/estimate_geometry.py --pred_dir outputs/bucket/predictions --meta_dir data/bucket_sim/test/meta --out_dir outputs/bucket/geometry`

## 可视化
`python tools/bucket/visualize_result.py --pred_npz outputs/bucket/predictions/000001_pred.npz --meta_json data/bucket_sim/test/meta/000001.json --save_dir outputs/bucket/figures`

## 图表
`python tools/bucket/generate_figures.py --log_dir outputs/bucket/logs --geometry_csv outputs/bucket/geometry/geometry_results.csv --out_dir outputs/bucket/figures`

## 最小闭环流程
按题述六条命令顺序执行即可。

> 说明：当前仓库快照的 `openpoints` 子模块为空，故本实现采用 wrapper + 轻量 PyTorch 分割主干，避免破坏原逻辑并保证可运行。
