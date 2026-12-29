"""Compare models under a random split and under a split by chemical system."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from data import load

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODELS = {
    "Predict the median": lambda: DummyRegressor(strategy="median"),
    "Ridge regression": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))),
    "Random forest": lambda: RandomForestRegressor(300, max_features=0.33, n_jobs=-1, random_state=0),
    "XGBoost": lambda: XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=7, subsample=0.8,
                                    colsample_bytree=0.4, n_jobs=-1, random_state=0),
}


def main():
    x, y, systems = load()
    splits = {
        "random": list(KFold(5, shuffle=True, random_state=0).split(x)),
        "by chemical system": list(GroupKFold(5).split(x, groups=systems)),
    }
    summary = {"n_samples": len(y), "n_features": x.shape[1], "n_chemical_systems": systems.nunique(),
               "share_with_zero_gap": round(float((y == 0).mean()), 3), "mae_eV": {}, "metal_auc": {}}
    predictions = {}
    for name, build in MODELS.items():
        for split, folds in splits.items():
            out, scores = np.zeros(len(y)), []
            for train, test in folds:
                model = build().fit(x.iloc[train], y.iloc[train])
                # Keep predictions inside the training range; linear models extrapolate wildly otherwise.
                out[test] = np.clip(model.predict(x.iloc[test]), 0, y.iloc[train].max())
                scores.append(mean_absolute_error(y.iloc[test], out[test]))
            predictions[name, split] = out
            summary["mae_eV"].setdefault(name, {})[split] = [round(float(np.mean(scores)), 3),
                                                             round(float(np.std(scores)), 3)]
            summary["metal_auc"].setdefault(name, {})[split] = round(float(roc_auc_score(y > 0, out)), 3)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    names, position = list(MODELS), np.arange(len(MODELS))
    for offset, (split, color) in zip((-0.2, 0.2), (("random", "#9fb8c1"), ("by chemical system", "#0b5c74"))):
        values = np.array([summary["mae_eV"][n][split] for n in names])
        left.barh(position + offset, values[:, 0], 0.38, xerr=values[:, 1], color=color, label=f"split {split}")
    left.set_yticks(position, names)
    left.invert_yaxis()
    left.set(xlabel="mean absolute error (eV)", title="Five-fold cross-validation")
    left.legend(frameon=False, fontsize=8)
    right.scatter(y, predictions["Random forest", "by chemical system"], s=5, alpha=0.25, color="#0b5c74",
                  linewidths=0)
    right.plot([0, 12], [0, 12], color="#c2571a", lw=1)
    right.set(xlabel="measured gap (eV)", ylabel="predicted gap (eV)", xlim=(-0.2, 12), ylim=(-0.2, 12),
              title="Random forest, unseen chemical systems")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS / "results.png", dpi=170)


if __name__ == "__main__":
    main()
