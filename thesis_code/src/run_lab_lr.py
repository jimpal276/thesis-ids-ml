#!/usr/bin/env python3
"""
Logistic Regression Robustness Evaluation Script

This script evaluates the robustness of Logistic Regression classifiers
under data corruption scenarios (label poisoning and feature noise)
using the CIC-IDS2017 dataset.

Author: Thesis Project - ML-based IDS Robustness Study
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Configuration
DATA_PATHS = [
    "data/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
]

LABEL_COL = "Label"
RANDOM_STATE = 42
MODEL_NAME = "logistic_regression"


def make_binary_label(y: pd.Series) -> np.ndarray:
    """
    Convert IDS labels to binary classification.
    
    Maps BENIGN/NORMAL/0 -> 0, all attacks -> 1.
    Handles extra spaces and mixed case.
    
    Args:
        y: Series containing original labels
        
    Returns:
        Binary numpy array (0=benign, 1=attack)
    """
    y_str = y.astype(str).str.strip().str.upper()
    return np.where(y_str.isin(["BENIGN", "NORMAL", "0"]), 0, 1).astype(int)


def build_preprocess_and_model(X: pd.DataFrame) -> Pipeline:
    """
    Build preprocessing pipeline + Logistic Regression model.
    
    Preprocessing:
        - Numeric features: median imputation + standardization
        - Categorical features: most_frequent imputation + one-hot encoding
    
    Model: Logistic Regression with balanced class weighting
    
    Args:
        X: Feature dataframe
        
    Returns:
        Sklearn Pipeline object
    """
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols)
        ],
        remainder="drop"
    )

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="liblinear"
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate comprehensive evaluation metrics.
    
    Returns confusion matrix components and derived metrics
    including FNR (False Negative Rate), which is critical for IDS evaluation.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fnr = float(fn / (fn + tp)) if (fn + tp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_attack": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_attack": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fnr": fnr
    }


def poison_labels(y_train: np.ndarray, poison_rate: float, rng: np.random.Generator) -> np.ndarray:
    """
    Apply symmetric label poisoning to training labels.
    
    Randomly flips a fraction of training labels (0↔1).
    This simulates noisy or adversarially corrupted supervision.
    
    Args:
        y_train: Training labels
        poison_rate: Fraction of labels to flip (0.0 to 1.0)
        rng: Random number generator for reproducibility
        
    Returns:
        Poisoned training labels
    """
    y = y_train.copy()
    n = len(y)
    k = int(round(poison_rate * n))

    if k <= 0:
        return y

    idx = rng.choice(n, size=k, replace=False)
    y[idx] = 1 - y[idx]  # Flip labels
    return y


def add_feature_noise(X_train: pd.DataFrame, noise_rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """
    Add Gaussian noise to numeric features in training set.
    
    Noise scale is proportional to each feature's standard deviation.
    This simulates sensor noise or data collection errors.
    
    Args:
        X_train: Training features
        noise_rate: Noise scale multiplier relative to feature std
        rng: Random number generator for reproducibility
        
    Returns:
        Training features with added noise
    """
    Xn = X_train.copy()
    num_cols = Xn.select_dtypes(include=[np.number]).columns

    if len(num_cols) == 0 or noise_rate <= 0:
        return Xn

    for col in num_cols:
        values = Xn[col].to_numpy(dtype=float)
        std = np.nanstd(values)

        if std == 0 or np.isnan(std):
            continue

        noise = rng.normal(loc=0.0, scale=noise_rate * std, size=values.shape[0])
        Xn[col] = values + noise

    return Xn


def decision_flip_rate(y_base_pred: np.ndarray, y_new_pred: np.ndarray) -> float:
    """
    Calculate decision flip rate between two prediction sets.
    
    Measures prediction instability due to training perturbations.
    
    Args:
        y_base_pred: Baseline model predictions
        y_new_pred: Perturbed model predictions
        
    Returns:
        Fraction of predictions that changed
    """
    return float(np.mean(y_base_pred != y_new_pred))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply basic cleaning to CIC-IDS2017 CSV files.
    
    - Strips whitespace from column names
    - Replaces infinite values with NaN
    
    Args:
        df: Raw dataframe
        
    Returns:
        Cleaned dataframe
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def load_and_merge_datasets(paths: list[str]) -> pd.DataFrame:
    """
    Load multiple CSV files and merge them into one dataset.
    
    Only keeps columns that exist in all files to ensure compatibility.
    Shuffles the merged data to avoid temporal clustering.
    
    Args:
        paths: List of CSV file paths to load
        
    Returns:
        Merged and shuffled dataframe
        
    Raises:
        ValueError: If no files provided or label column missing
    """
    dfs = []

    for path in paths:
        print(f"Loading: {path}")
        tmp = pd.read_csv(path)
        tmp = clean_dataframe(tmp)
        dfs.append(tmp)

    if len(dfs) == 0:
        raise ValueError("No files provided in DATA_PATHS.")

    # Find common columns across all datasets
    common_cols = set(dfs[0].columns)
    for df in dfs[1:]:
        common_cols = common_cols.intersection(set(df.columns))

    common_cols = list(common_cols)

    if LABEL_COL not in common_cols:
        raise ValueError(
            f"Label column '{LABEL_COL}' not found in common columns. "
            f"Common columns (first 25): {common_cols[:25]}"
        )

    print(f"Common columns: {len(common_cols)}")

    # Keep only common columns
    dfs = [df[common_cols] for df in dfs]

    # Merge and shuffle
    merged_df = pd.concat(dfs, ignore_index=True)
    shuffled_df = merged_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    return shuffled_df


def main():
    """Run the complete robustness evaluation pipeline."""
    # Create output directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Load and prepare data
    df = load_and_merge_datasets(DATA_PATHS)
    print(f"Total dataset shape after merge: {df.shape}")

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COL}' not found. "
            f"Available columns (first 25): {list(df.columns)[:25]}"
        )

    print("\nLabel distribution before binary mapping:")
    print(df[LABEL_COL].astype(str).str.strip().value_counts(dropna=False).head(20))

    # Prepare features and labels
    y_raw = df[LABEL_COL]
    X = df.drop(columns=[LABEL_COL])
    y = make_binary_label(y_raw)

    print("\nBinary label distribution:")
    print(pd.Series(y).value_counts())

    # Split data (64% train / 16% valid / 20% test)
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    X_train, X_valid, y_train, y_valid = train_test_split(
        X_tv, y_tv, test_size=0.20, random_state=RANDOM_STATE, stratify=y_tv
    )

    print("\nDataset shapes:")
    print(f"X_train: {X_train.shape}")
    print(f"X_valid: {X_valid.shape}")
    print(f"X_test:  {X_test.shape}")

    # Initialize random generator for reproducibility
    rng = np.random.default_rng(RANDOM_STATE)

    # Train baseline model
    print("\nTraining baseline model...")
    baseline_model = build_preprocess_and_model(X_train)
    baseline_model.fit(X_train, y_train)
    y_test_pred_baseline = baseline_model.predict(X_test)

    baseline_metrics = eval_metrics(y_test, y_test_pred_baseline)
    baseline_row = {
        "model": MODEL_NAME,
        "experiment": "baseline",
        "poison_rate": 0.0,
        "noise_rate": 0.0,
        "decision_flip_rate": 0.0,
        **baseline_metrics
    }

    # Save baseline model
    joblib.dump(baseline_model, f"models/baseline_{MODEL_NAME}.joblib")

    # Define corruption levels
    poison_levels = [0.00, 0.01, 0.03, 0.05, 0.10]
    noise_levels = [0.00, 0.02, 0.05, 0.10, 0.20]

    results = [baseline_row]

    # Experiment A: Label poisoning
    print("\nRunning label poisoning experiments...")
    for poison_rate in poison_levels:
        if poison_rate == 0.0:
            continue  # Skip baseline (already computed)
            
        y_train_poisoned = poison_labels(np.asarray(y_train, dtype=int), poison_rate, rng)

        model = build_preprocess_and_model(X_train)
        model.fit(X_train, y_train_poisoned)
        y_pred = model.predict(X_test)

        metrics = eval_metrics(y_test, y_pred)
        flip_rate = decision_flip_rate(y_test_pred_baseline, y_pred)

        results.append({
            "model": MODEL_NAME,
            "experiment": "label_poisoning",
            "poison_rate": float(poison_rate),
            "noise_rate": 0.0,
            "decision_flip_rate": float(flip_rate),
            **metrics
        })
        
        print(f"  Poison rate {poison_rate:.2f}: FNR={metrics['fnr']:.6f}")

    # Experiment B: Feature noise
    print("\nRunning feature noise experiments...")
    for noise_rate in noise_levels:
        if noise_rate == 0.0:
            continue  # Skip baseline (already computed)
            
        X_train_noisy = add_feature_noise(X_train, noise_rate, rng)

        model = build_preprocess_and_model(X_train_noisy)
        model.fit(X_train_noisy, y_train)
        y_pred = model.predict(X_test)

        metrics = eval_metrics(y_test, y_pred)
        flip_rate = decision_flip_rate(y_test_pred_baseline, y_pred)

        results.append({
            "model": MODEL_NAME,
            "experiment": "feature_noise",
            "poison_rate": 0.0,
            "noise_rate": float(noise_rate),
            "decision_flip_rate": float(flip_rate),
            **metrics
        })
        
        print(f"  Noise rate {noise_rate:.2f}: FNR={metrics['fnr']:.6f}")

    # Save results
    results_df = pd.DataFrame(results)
    output_file = f"results/metrics_{MODEL_NAME}.csv"
    results_df.to_csv(output_file, index=False)

    print(f"\nExperiment Results:")
    print(results_df)

    print(f"\nCompleted successfully!")
    print(f"Results saved to: {output_file}")
    print(f"Baseline model saved to: models/baseline_{MODEL_NAME}.joblib")


if __name__ == "__main__":
    main()
