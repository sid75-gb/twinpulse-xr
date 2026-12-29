import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Temp_Delta_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    # Mechanical power proxy: P = Torque * omega (rad/s)
    out["Power_W"] = out["Torque [Nm]"] * (out["Rotational speed [rpm]"] * 2 * np.pi / 60.0)
    out["Strain_Index"] = out["Torque [Nm]"] * out["Tool wear [min]"]
    out["Type_Code"] = out["Type"].map({"L": 0, "M": 1, "H": 2}).fillna(1)
    return out


def derive_fault_label(row) -> str:
    if row["Machine failure"] == 0:
        return "Healthy"
    if row["HDF"] == 1:
        return "Thermal_Overload"       # Root: Motor Stator (4722352:1)
    if row["PWF"] == 1 or row["OSF"] == 1:
        return "Cavitation_Torque"      # Root: Impeller (Pump Impaller:1)
    if row["TWF"] == 1:
        return "Bearing_Wear"           # Root: SKF 6207 Bearings
    return "General_Anomaly"


def main():
    df = pd.read_csv(DATA_PATH)
    df = add_features(df)
    df["Fault_Mode"] = df.apply(derive_fault_label, axis=1)

    feature_cols = [
        "Type_Code",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temp_Delta_K",
        "Power_W",
        "Strain_Index",
    ]

    X = df[feature_cols]
    y_bin = df["Machine failure"]
    y_mode = df["Fault_Mode"]

    X_tr, X_te, yb_tr, yb_te, ym_tr, ym_te = train_test_split(
        X, y_bin, y_mode, test_size=0.2, random_state=42, stratify=y_bin
    )

    # Stage 1: Binary failure detector (base RF for tree-path XAI + Platt-calibrated RF for true probabilities)
    base_bin_clf = RandomForestClassifier(
        n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    )
    base_bin_clf.fit(X_tr, yb_tr)

    bin_clf = CalibratedClassifierCV(
        RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        method="sigmoid",
        cv=3,
    )
    bin_clf.fit(X_tr, yb_tr)

    yb_prob = bin_clf.predict_proba(X_te)[:, 1]
    yb_pred = (yb_prob >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(yb_te, yb_prob))
    f1 = float(f1_score(yb_te, yb_pred))
    brier = float(brier_score_loss(yb_te, yb_prob))

    # Stage 2: Fault-mode classifier trained ONLY on failure rows
    fail_tr_mask = yb_tr == 1
    mode_clf = RandomForestClassifier(
        n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    mode_clf.fit(X_tr[fail_tr_mask], ym_tr[fail_tr_mask])

    # Two-stage test evaluation: Healthy if binary prob < 0.5, else Stage 2 fault mode
    two_stage_preds = np.where(yb_pred == 0, "Healthy", mode_clf.predict(X_te))

    # Save healthy baseline stats for explainable feature-deviation cards
    healthy_df = df[df["Machine failure"] == 0][feature_cols]
    healthy_baseline = {
        col: {
            "mean": round(float(healthy_df[col].mean()), 3),
            "std": round(float(healthy_df[col].std() or 1.0), 3),
        }
        for col in feature_cols
    }

    artifact = {
        "feature_cols": feature_cols,
        "binary_model": bin_clf,
        "base_binary_model": base_bin_clf,
        "mode_model": mode_clf,
        "feature_importances": dict(zip(feature_cols, base_bin_clf.feature_importances_.round(4))),
        "healthy_baseline": healthy_baseline,
    }
    joblib.dump(artifact, MODELS_DIR / "twinpulse_model.joblib")

    metrics = {
        "dataset_rows": len(df),
        "failure_rate_pct": round(float(y_bin.mean() * 100), 2),
        "binary_roc_auc": round(roc_auc, 4),
        "binary_f1_score": round(f1, 4),
        "brier_score": round(brier, 4),
        "top_features": sorted(
            artifact["feature_importances"].items(), key=lambda x: x[1], reverse=True
        )[:5],
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n=== TwinPulse XR Two-Stage ML Training Complete ===")
    print(json.dumps(metrics, indent=2))
    print("\nTwo-Stage Fault-Mode Test Report:")
    print(classification_report(ym_te, two_stage_preds, zero_division=0))


if __name__ == "__main__":
    main()