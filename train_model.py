"""
Heart Disease Prediction — Model Training
=========================================

Trains a Logistic Regression classifier on the Cleveland heart-disease
dataset, prints diagnostics required by the assignment rubric, and
serialises the fitted model to ``model.pkl`` for the Flask API.

Run:  python train_model.py
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# 1. Paths
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart.csv"
MODEL_PATH = ROOT / "model.pkl"
SCALER_PATH = ROOT / "scaler.pkl"
FEATURES_PATH = ROOT / "feature_names.pkl"


def banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    # ------------------------------------------------------------------
    # Task 1: Data Understanding & Preprocessing
    # ------------------------------------------------------------------
    banner("Task 1 — Data Understanding & Preprocessing")

    # 1.1 Load the dataset using Pandas
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # 1.2 Display the first five records
    print("\nFirst five records:")
    print(df.head().to_string())

    # 1.3 Identify numerical features and the target variable
    numerical_features = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    target_column = "target"
    numerical_features.remove(target_column)
    print(f"\nNumerical features ({len(numerical_features)}): {numerical_features}")
    print(f"Target variable: '{target_column}' (1 = heart disease, 0 = no disease)")

    # 1.4 Check for missing values
    missing = df.isnull().sum().sum()
    print(f"\nMissing values in dataset: {missing}")
    assert missing == 0, "Dataset contains missing values — handle them before training."

    # 1.5 Train/test split — 80% training, 20% testing
    X = df[numerical_features]
    y = df[target_column]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing  set: {X_test.shape[0]} samples")

    # Standardise features for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # Task 2: Model Development
    # ------------------------------------------------------------------
    banner("Task 2 — Model Development")

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Algorithm        : Logistic Regression")
    print(f"Accuracy Score   : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['No Disease', 'Heart Disease'])}")

    # ------------------------------------------------------------------
    # Persist artefacts for the Flask API
    # ------------------------------------------------------------------
    banner("Persisting Artefacts")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(numerical_features, FEATURES_PATH)
    print(f"  ✓ model  -> {MODEL_PATH}")
    print(f"  ✓ scaler -> {SCALER_PATH}")
    print(f"  ✓ names  -> {FEATURES_PATH}")

    # Quick sanity check: load artefacts and predict on first test row
    banner("Sanity Check — Reload & Predict")
    m = joblib.load(MODEL_PATH)
    s = joblib.load(SCALER_PATH)
    sample = X_test.iloc[[0]]
    pred = m.predict(s.transform(sample))[0]
    actual = y_test.iloc[0]
    label = "Heart Disease Detected" if pred == 1 else "No Heart Disease"
    print(f"Sample features :\n{sample.to_string()}")
    print(f"Predicted class : {pred}  ({label})")
    print(f"Actual class    : {actual}")
    print("\n✅ Training complete. model.pkl is ready for the Flask API.")


if __name__ == "__main__":
    main()
