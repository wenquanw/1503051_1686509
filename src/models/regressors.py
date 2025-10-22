from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

def make_regressor(kind: str, cfg: dict, random_state: int = 42):
    kind = (kind or "ridge").lower()
    if kind == "ridge":
        alpha = float(cfg.get("ridge", {}).get("alpha", 1.0))
        return Ridge(alpha=alpha, random_state=random_state)
    elif kind == "rf":
        c = cfg.get("rf", {})
        return RandomForestRegressor(
            n_estimators=int(c.get("n_estimators", 400)),
            max_depth=int(c.get("max_depth", 12)),
            min_samples_leaf=int(c.get("min_samples_leaf", 2)),
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")
