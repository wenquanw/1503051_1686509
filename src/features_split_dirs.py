# -*- coding: utf-8 -*-
"""
features_split_dirs.py
从图像目录树(ROOT/train|val|test)生成训练所需的特征缓存：
- 支持两种分割：
  (A) ROOT 下存在 train/ 与 val/ 与 test/：直接使用；
  (B) 缺少 val/：从 train/ 中按 --val-ratio 自动划分验证集（基于 ID 随机划分，设随机种子保证可复现）。
- 仅使用 color/ 的首张图做灰度特征（depth_raw/ 可选，不存在也不会报错）。
- 从 CSV 自动探测 ID 列与目标列（卡路里/label/target）。
- 提取简单稳健的灰度直方图 + 统计量 + 简单边缘强度；保存至 cache/。
"""
import os, argparse, csv, json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

def _list_dishes(split_dir):
    color_dir = Path(split_dir) / "color"
    if not color_dir.exists():
        return []
    return sorted([p for p in color_dir.iterdir() if p.is_dir() and p.name.startswith("dish_")])

def _first_image_in(folder: Path):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    for p in folder.rglob("*"):
        if p.suffix.lower() in exts:
            return p
    return None

def _extract_feats(gray_arr: np.ndarray, bins=16):
    arr = gray_arr.astype(np.float32) / 255.0
    hist, _ = np.histogram(arr, bins=bins, range=(0.0, 1.0), density=True)
    mean = float(arr.mean())
    std  = float(arr.std())
    p90  = float(np.quantile(arr, 0.90))
    p10  = float(np.quantile(arr, 0.10))
    # 简单“边缘”响应：相邻差分
    gx = np.zeros_like(arr); gx[:,1:] = np.abs(arr[:,1:] - arr[:,:-1])
    gy = np.zeros_like(arr); gy[1:,:] = np.abs(arr[1:,:] - arr[:-1,:])
    edge_mean = float((gx+gy).mean())
    feats = np.concatenate([hist, [mean, std, p10, p90, edge_mean]]).astype(np.float32)
    return feats

def _read_gray(img_path: Path, resize=None):
    img = Image.open(img_path).convert("L")
    if resize is not None:
        img = img.resize(resize)
    return np.array(img, dtype=np.uint8)

def _read_labels_from_csv(csv_path: str):
    cand_val = ["cal", "kcal", "calorie", "calories", "label", "target", "value"]
    cand_id = ["id", "dish_id", "name"]
    lab = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = {k.lower(): k for k in reader.fieldnames}
        id_col = next((cols[k] for k in cols if any(key in k for key in cand_id)), None)
        val_col = next((cols[k] for k in cols if any(key in k for key in cand_val)), None)
        if id_col is None or val_col is None:
            raise ValueError(f"CSV 列未找到: id_col={id_col}, val_col={val_col}; 请将列名改为 ID 与 Calories/Label")
        for row in reader:
            rid = str(row[id_col]).strip()
            if not rid.startswith("dish_"):
                # 规范化：提取数字部分
                digits = ''.join([c for c in rid if c.isdigit()])
                rid = f"dish_{digits}" if digits else rid
            try:
                v = float(row[val_col])
            except Exception:
                continue
            lab[rid] = v
    return lab

def _collect_features(dish_dirs, labels_map, bins=16, resize=None):
    X, y, ids = [], [], []
    for d in dish_dirs:
        img_p = _first_image_in(d)
        if img_p is None:
            continue
        try:
            arr = _read_gray(img_p, resize)
        except Exception:
            continue
        feats = _extract_feats(arr, bins=bins)
        X.append(feats); ids.append(d.name)
        if labels_map is not None and d.name in labels_map:
            y.append(labels_map[d.name])
    X = np.array(X, dtype=np.float32) if len(X) else np.zeros((0, bins+5), dtype=np.float32)
    y = np.array(y, dtype=np.float32) if len(y) else None
    return X, y, ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据根目录（含 train/ 与 test/，val/ 可选）")
    ap.add_argument("--train-csv", required=True, help="训练/验证标签 CSV 路径")
    ap.add_argument("--out-dir", required=True, help="特征缓存输出目录")
    ap.add_argument("--gray-bins", type=int, default=16)
    ap.add_argument("--resize", type=int, nargs=2, default=None, help="可选：在提取前对图像重采样，如 --resize 256 256")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="当缺少 val/ 时，从 train/ 自动划分的比例")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    labels_map = _read_labels_from_csv(args.train_csv)

    # 读取 train/ 与（可选）val/
    train_dirs = _list_dishes(root/"train")
    val_dirs = _list_dishes(root/"val")
    test_dirs = _list_dishes(root/"test")

    # 若缺少 val/，从 train/ 随机切分
    if len(val_dirs) == 0 and len(train_dirs) > 0:
        rnd = random.Random(args.seed)
        rnd.shuffle(train_dirs)
        k = int(round(len(train_dirs)*args.val_ratio))
        val_dirs = train_dirs[:k]
        train_dirs = train_dirs[k:]
        print(f"[Info] 未检测到 val/，已从 train/ 按 {args.val_ratio:.2f} 划分：train={len(train_dirs)}, val={len(val_dirs)}")

    Xtr, ytr, ids_tr = _collect_features(train_dirs, labels_map, bins=args.gray_bins, resize=tuple(args.resize) if args.resize else None)
    Xva, yva, ids_va = _collect_features(val_dirs,   labels_map, bins=args.gray_bins, resize=tuple(args.resize) if args.resize else None)
    Xte, _,   ids_te = _collect_features(test_dirs,  None,       bins=args.gray_bins, resize=tuple(args.resize) if args.resize else None)

    # 标准化基于训练集
    if Xtr.shape[0] == 0:
        raise RuntimeError("未从 train/ 读到有效样本，请检查目录结构 ROOT/train/color/dish_xxxx/*.png")
    mean = Xtr.mean(axis=0)
    std  = Xtr.std(axis=0) + 1e-6

    Xtr_n = (Xtr - mean) / std
    Xva_n = (Xva - mean) / std if Xva.shape[0] else Xva
    Xte_n = (Xte - mean) / std if Xte.shape[0] else Xte

    np.save(out_dir/"feats_train.npy", Xtr_n)
    if ytr is None or len(ytr)==0:
        raise RuntimeError("训练集未匹配到任何标签，请检查 CSV 的 ID 列是否与 dish_xxxx 对齐。")
    np.save(out_dir/"labels_train.npy", ytr)

    if Xva.shape[0] and (yva is None or len(yva)==0):
        raise RuntimeError("验证集未匹配到标签，请检查 CSV 与 val/ 中 dish_xxxx 是否一致。")
    np.save(out_dir/"feats_val.npy", Xva_n)
    np.save(out_dir/"labels_val.npy", yva if yva is not None else np.array([], dtype=np.float32))

    np.save(out_dir/"feats_test.npy", Xte_n)
    with open(out_dir/"feats_norm.json", "w", encoding="utf-8") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f, ensure_ascii=False, indent=2)
    with open(out_dir/"ids_test.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(ids_te))

    print(f"[OK] Saved cache to: {out_dir}")
    print("Train:", Xtr_n.shape, "Val:", Xva_n.shape, "Test:", Xte_n.shape)

if __name__ == "__main__":
    main()
