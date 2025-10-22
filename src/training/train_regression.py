import argparse, os, yaml, joblib, json, numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.utils.io import load_cached_features, ensure_dirs
from src.models.regressors import make_regressor

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--model", default=None, help="ridge | rf")
    args = ap.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    cache_dir = cfg["paths"]["cache_dir"]
    out_dir = cfg["paths"]["outputs_dir"]
    ensure_dirs(out_dir)

    (Xtr, ytr), (Xva, yva), Xte, norm = load_cached_features(cache_dir)

    model_kind = args.model or cfg["train"].get("model", "ridge")
    model = make_regressor(model_kind, cfg["train"], cfg["train"].get("random_state", 42))
    model.fit(Xtr, ytr)

    pred_tr = model.predict(Xtr)
    pred_va = model.predict(Xva)

    metrics = {
        "train": {
            "mae": float(mean_absolute_error(ytr, pred_tr)),
            "rmse": rmse(ytr, pred_tr),
            "r2": float(r2_score(ytr, pred_tr)),
        },
        "val": {
            "mae": float(mean_absolute_error(yva, pred_va)),
            "rmse": rmse(yva, pred_va),
            "r2": float(r2_score(yva, pred_va)),
        },
        "model": model_kind,
    }

    with open(os.path.join(out_dir, f"metrics_{model_kind}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(model, os.path.join(out_dir, f"model_{model_kind}.joblib"))
    print("Saved model:", os.path.join(out_dir, f"model_{model_kind}.joblib"))
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
