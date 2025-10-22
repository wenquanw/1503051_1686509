# Nutrition Baseline

一个可复现的卡路里回归基线：RGB+深度 → 平面拟合/高度图 → 几何与灰度直方图（可选 LBP）→ 标准化 → 线性/树模型回归。

## 数据布局（无需更改现有数据）
```
ROOT/
  train/
    color/     dish_0000/, dish_0001/, ...
    depth_raw/ dish_0000/, dish_0001/, ...
  val/
    color/     dish_xxxx/...
    depth_raw/ dish_xxxx/...
  test/
    color/     dish_xxxx/...
    depth_raw/ dish_xxxx/...
  nutrition5k_train.csv   # 至少包含 ID 与热量列（自动探测列名）
```

## 快速开始
```bash
# 1) 安装依赖
pip install -r requirements.txt

# 2) 生成特征（把 ROOT 与 CSV 改成你的路径）
python -m src.features_split_dirs   --root /path/to/ROOT   --train-csv /path/to/nutrition5k_train.csv   --out-dir cache   --height-thresh-mm 8 --morph-radius 2 --gray-bins 16 --with-lbp

# 3) 训练（ridge 或 rf）
python -m src.training.train_regression --cfg configs/default.yaml --model ridge
# 或
python -m src.training.train_regression --cfg configs/default.yaml --model rf

# 4) 评估（验证 & 测试，导出测试预测CSV）
python -m src.training.eval_regression --cfg configs/default.yaml --model-kind ridge
```
