import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    accuracy_score,
    brier_score_loss,
    RocCurveDisplay,
)
from sklearn.calibration import CalibrationDisplay

from src.features import FEATURE_COLS


def train_model(X, y, seasons_col=None, model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "shot_quality_model.json")
    encoders_path = os.path.join(model_dir, "encoders.pkl")

    # Stratify by season if available, otherwise stratify by target
    stratify = seasons_col if seasons_col is not None else y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )

    print("Training XGBoost model...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    model.save_model(model_path)
    print(f"\nModel saved to {model_path}")

    evaluate_model(model, X_test, y_test, model_dir)
    return model


def evaluate_model(model, X_test, y_test, model_dir="models"):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_prob)
    ll = log_loss(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    brier = brier_score_loss(y_test, y_prob)

    print("\n=== Model Evaluation ===")
    print(f"  AUC:      {auc:.4f}")
    print(f"  Log-loss: {ll:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Brier:    {brier:.4f}")
    print(f"  Baseline FG% (naive): {y_test.mean():.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Shot Quality Model — Evaluation", fontsize=14, fontweight="bold")

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[0], name="XGBoost")
    axes[0].set_title(f"ROC Curve (AUC = {auc:.3f})")

    # Calibration curve
    CalibrationDisplay.from_predictions(y_test, y_prob, n_bins=10, ax=axes[1], name="XGBoost")
    axes[1].set_title("Calibration Curve")

    # Feature importance
    importance = pd.Series(
        model.feature_importances_, index=FEATURE_COLS
    ).sort_values(ascending=True).tail(15)
    importance.plot(kind="barh", ax=axes[2], color="steelblue")
    axes[2].set_title("Feature Importances (top 15)")
    axes[2].set_xlabel("Importance score")

    plt.tight_layout()
    out_path = os.path.join(model_dir, "evaluation.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Evaluation plots saved to {out_path}")
    plt.show()


def load_model(model_dir="models"):
    model_path = os.path.join(model_dir, "shot_quality_model.json")
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    return model
