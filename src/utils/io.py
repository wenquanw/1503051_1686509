import os, json
import numpy as np

def load_cached_features(cache_dir: str):
    Xtr = np.load(os.path.join(cache_dir, "feats_train.npy"))
    ytr = np.load(os.path.join(cache_dir, "labels_train.npy"))
    Xva = np.load(os.path.join(cache_dir, "feats_val.npy"))
    yva = np.load(os.path.join(cache_dir, "labels_val.npy"))
    Xte = np.load(os.path.join(cache_dir, "feats_test.npy"))
    with open(os.path.join(cache_dir, "feats_norm.json"), "r") as f:
        norm = json.load(f)
    return (Xtr, ytr), (Xva, yva), Xte, norm

def ensure_dirs(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)
