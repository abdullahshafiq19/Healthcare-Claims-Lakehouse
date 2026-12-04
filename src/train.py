"""Train on historical discharges; evaluate on a held-out later period."""
from pathlib import Path
import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/claims-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["age", "chronic_conditions", "length_of_stay", "claim_amount", "prior_admissions", "prior_claim_amount"]


def split_data(df):
    # Purge a full label window to prevent training outcomes using test-period events.
    split = pd.Timestamp("2025-01-01")
    train = df[df.discharge_date < split - pd.Timedelta(days=30)]
    test = df[df.discharge_date >= split]
    if min(len(train), len(test)) == 0 or min(train.readmitted_30d.nunique(), test.readmitted_30d.nunique()) < 2:
        raise ValueError("Both temporal splits need rows from both outcome classes")
    return train, test


def main():
    df = pd.read_csv(ROOT / "data/gold/features.csv", parse_dates=["discharge_date"])
    train, test = split_data(df)
    model = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=.05, subsample=.8,
                          colsample_bytree=.9, random_state=42, n_jobs=2, eval_metric="logloss")
    model.fit(train[FEATURES], train.readmitted_30d)
    probability = model.predict_proba(test[FEATURES])[:, 1]
    y = test.readmitted_30d
    results = {"train_rows": len(train), "test_rows": len(test), "test_prevalence": float(y.mean()),
               "average_precision": float(average_precision_score(y, probability)),
               "roc_auc": float(roc_auc_score(y, probability)), "brier_score": float(brier_score_loss(y, probability)),
               "split_date": "2025-01-01", "purge_days": 30}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    precision, recall, _ = precision_recall_curve(y, probability)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(recall, precision, label=f"AP = {results['average_precision']:.3f}")
    axes[0].axhline(y.mean(), color="gray", linestyle="--", label="Prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Held-out precision–recall")
    axes[0].legend()
    observed, predicted = calibration_curve(y, probability, n_bins=8, strategy="quantile")
    axes[1].plot(predicted, observed, marker="o")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="Mean predicted risk", ylabel="Observed rate", title="Held-out calibration", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=150)
    plt.close(fig)
    import shap
    sample = test[FEATURES].sample(min(500, len(test)), random_state=42)
    values = shap.TreeExplainer(model).shap_values(sample)
    shap.summary_plot(values, sample, show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    model.save_model(out / "model.json")
    print(json.dumps(results, indent=2))
    print(f"Reports saved to {out}")

if __name__ == "__main__":
    main()
