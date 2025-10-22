import argparse, os, yaml, joblib, json, numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.utils.io import load_cached_features

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--model-kind", default="ridge")
    args = ap.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    cache_dir = cfg["paths"]["cache_dir"]
    out_dir = cfg["paths"]["outputs_dir"]

    (_, _), (Xva, yva), Xte, _ = load_cached_features(cache_dir)

    mdl_path = os.path.join(out_dir, f"model_{args.model_kind}.joblib")
    model = joblib.load(mdl_path)

    pred_va = model.predict(Xva)
    metrics = {
        "val": {
            "mae": float(mean_absolute_error(yva, pred_va)),
            "rmse": rmse(yva, pred_va),
            "r2": float(r2_score(yva, pred_va)),
        }
    }

    # 测试集无 label，导出预测 + id
    ids_test_path = os.path.join(cache_dir, "ids_test.txt")
    if os.path.exists(ids_test_path):
        with open(ids_test_path, "r") as f:
            ids = [line.strip() for line in f if line.strip()]
    else:
        ids = [f"sample_{i}" for i in range(len(Xte))]
    pred_te = model.predict(Xte)

    df = pd.DataFrame({"id": ids, "predicted_calories": pred_te})
    csv_path = os.path.join(out_dir, f"pred_test_{args.model_kind}.csv")
    df.to_csv(csv_path, index=False)

    with open(os.path.join(out_dir, f"eval_{args.model_kind}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", csv_path)
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
