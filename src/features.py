"""Stage 3: Feature Preparation, Leakage Prevention, and Stratified Splitting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


def prepare_features(df: pd.DataFrame, config: dict, random_state: int = 42) -> dict:
    """
    Prepares feature matrix X and target vector y without data leakage,
    splitting into train, validation, and test sets (70/15/15).
    """
    target_col = config["target_col"]
    df = df.copy()

    # Preserve network metadata prior to removal to enrich alerts in Stage 5
    meta_cols = [
        c for c in ["Src IP", "Dst IP", "Dst Port", "Protocol", target_col, "Label.1"]
        if c in df.columns
    ]
    metadata = df[meta_cols].copy()

    # Build binary target vector (y)
    mapping = config["binary_mapping"]
    if "default_positive_label" in config:
        y = df[target_col].map(
            lambda v: mapping.get(str(v).strip(), config["default_positive_label"])
        ).values
    else:
        y = df[target_col].map(mapping).values

    # Drop target and leakage-prone identifier columns
    cols_to_drop = [c for c in config["leakage_cols"] + [target_col] if c in df.columns]
    X_df = df.drop(columns=cols_to_drop)

    # Retain numerical features only
    X_df = X_df.select_dtypes(include=[np.number])
    feature_names = X_df.columns.tolist()

    # Stratified split: 70% Train / 15% Validation / 15% Test
    idx = np.arange(len(X_df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=random_state
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    # Fit scaler strictly on training set to prevent data leakage
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_df.iloc[idx_train])
    X_val = scaler.transform(X_df.iloc[idx_val])
    X_test = scaler.transform(X_df.iloc[idx_test])

    meta_test = metadata.iloc[idx_test].reset_index(drop=True)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
        "meta_test": meta_test,
    }
